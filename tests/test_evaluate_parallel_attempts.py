"""An attempt as an `Outcome`, the decision that reads it as `fill_arm` reads an exception, and
which method arms may run their attempts in a child."""

from __future__ import annotations

import logging
import pickle  # ruff: ignore[suspicious-pickle-import]
from collections.abc import Callable, Sequence
from typing import cast

import pandas as pd
import pytest

from bko.baselines.errors import BaselineError, OutputContractError, ToolError
from bko.baselines.fills import CURRENT_FILL, Fill
from bko.baselines.methods import METHODS, Runner
from bko.baselines.records import Baseline, derived_seed
from bko.baselines.request import Method, Request, plan
from bko.datasets.uci import UCI_FRAME
from bko.evaluate import workers
from bko.evaluate.experiment import PRIOR_SHIFT_ARM
from bko.evaluate.filling import Filled, ReplayError, _decide, attempt_request, fill_arm
from bko.evaluate.parallel_attempts import MethodArm, Outcome, free, outcome
from bko.evaluate.run import ARMS, method_arms
from bko.evaluate.shortfall import structural
from tests._evaluate_fixtures import FAST_ARMS, FAST_METHODS, GRADED
from tests.test_evaluate_run import shorting


REQUEST = plan(GRADED, 20, seed=3, frame=UCI_FRAME)
"""Twenty rows over `GRADED`'s smallest cells."""


def test_arms_tvae_is_free_and_pickles():
    arm = ARMS["tvae"]
    assert free(arm)
    copy = pickle.loads(pickle.dumps(arm))  # ruff: ignore[suspicious-pickle-usage]
    assert isinstance(copy, MethodArm)
    assert copy.method is Method.TVAE
    assert copy.methods is METHODS
    assert free(copy)


def test_an_arm_over_injected_methods_is_not_free():
    arm = method_arms(FAST_METHODS)["smote"]
    assert not free(arm)
    with pytest.raises(TypeError, match="only an arm over METHODS pickles"):
        pickle.dumps(arm)


def test_prior_shift_and_bench_arms_are_not_free():
    assert not free(ARMS[PRIOR_SHIFT_ARM])
    assert not free(ARMS[Method.ARF.value])
    assert not free(ARMS[Method.TABSYN.value])
    assert not free(ARMS[Method.NONE.value])
    assert free(ARMS[Method.SMOTE.value])


def test_a_method_arm_fills_as_augment_does():
    arm = MethodArm(Method.SMOTE, FAST_METHODS)
    first = arm(GRADED.copy(), REQUEST)
    again = FAST_ARMS["smote"](GRADED.copy(), REQUEST)
    pd.testing.assert_frame_equal(first.added, again.added)
    control = MethodArm(Method.NONE)(GRADED.copy(), REQUEST)
    assert control.added.empty


def _raising(exc: Exception) -> Callable[[pd.DataFrame, Request], Baseline]:
    def runner(train: pd.DataFrame, request: Request) -> Baseline:
        raise exc

    return runner


def _smote(train: pd.DataFrame, request: Request) -> Baseline:
    assert CURRENT_FILL.get() == Fill(4, "gap")
    return FAST_ARMS["smote"](train, request)


CASES = {
    "returned": (_smote, "returned", None),
    "shortfall": (shorting([]), "refused", None),
    "refused": (_raising(BaselineError("past its budget")), "refused", 2),
    "replay": (_raising(ReplayError("stored refusal")), "refused", 2),
    "contract": (_raising(OutputContractError("bad rows")), "contract", 3),
    "tool": (_raising(ToolError("fake: exit status 1")), "tool", 2),
    "ValueError": (_raising(ValueError("a bug")), "error", None),
}


@pytest.mark.parametrize("case", list(CASES))
def test_outcome_turns_each_exception_into_its_kind(case):
    runner, kind, exit_code = CASES[case]
    result = outcome(runner, GRADED, REQUEST, Fill(4, "gap"))
    assert result.kind == kind
    assert result.replay == (case == "replay")
    assert result.records == ()
    if case == "returned":
        assert result.failure is None
        assert result.message == ""
        assert result.baseline is not None
        assert len(result.baseline.added) == REQUEST.rows
        return
    assert result.failure is not None
    assert result.message == result.failure.message
    if case == "shortfall":
        assert result.baseline is not None
        assert result.short is not None
        assert len(result.baseline.added) == REQUEST.rows - sum(result.short.values())
        assert result.failure.name == "bko.baselines.errors.ShortfallError"
        return
    assert result.baseline is None
    assert result.short is None
    assert result.failure.exit_code == exit_code
    if case == "ValueError":
        assert result.failure.name == "builtins.ValueError"
        assert "a bug" in result.failure.traceback


def test_outcome_takes_the_records_the_call_logged(caplog):
    def chatty(train: pd.DataFrame, request: Request) -> Baseline:
        logging.getLogger("bko.evaluate.run").info("fitting")
        return FAST_ARMS["smote"](train, request)

    root = logging.getLogger()
    capture = workers.Capture()
    root.addHandler(capture)
    try:
        with caplog.at_level(logging.INFO, logger="bko.evaluate"):
            result = outcome(chatty, GRADED, REQUEST, Fill(4, "gap"))
    finally:
        root.removeHandler(capture)
    assert [(r.name, r.message) for r in result.records] == [("bko.evaluate.run", "fitting")]


class Scripted:
    """A runner that raises its script's exceptions in turn, then fills with SMOTE."""

    def __init__(self, script: Callable[[], Sequence[object]]) -> None:
        self.script = list(script())

    def __call__(self, train: pd.DataFrame, request: Request) -> Baseline:
        step = self.script.pop(0) if self.script else None
        if isinstance(step, Exception):
            raise step
        runner = step if callable(step) else FAST_ARMS["smote"]
        return cast("Runner", runner)(train, request)


def _by_outcomes(runner, train, request, *, attempts, kind, partial=False) -> Filled:
    """`fill_arm`'s loop through `outcome` and `_decide` alone."""
    thin = structural(train, request) if kind == "gap" else frozenset()
    for attempt in range(1, attempts + 1):
        asked = attempt_request(request, attempt)
        result = outcome(runner, train, asked, Fill(4, kind))
        filled = _decide(
            attempt,
            result,
            train=train,
            request=asked,
            holdout=4,
            attempts=attempts,
            name="smote",
            kind=kind,
            partial=partial,
            thin=thin,
        )
        if filled is not None:
            return filled
    raise AssertionError


SCRIPTS = {
    "replay": lambda: [ReplayError("stored"), ReplayError("stored")],
    "retry": lambda: [BaselineError("past its budget")],
    "shortfall": lambda: [shorting([])] * 3,
    "refused": lambda: [BaselineError("no")] * 3,
    "contract": lambda: [BaselineError("no"), OutputContractError("bad rows")],
    "tool": lambda: [ToolError("fake: exit status 1")],
}


def _run(fill: Callable[[], Filled], caplog) -> tuple[object, list[tuple[int, str]]]:
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="bko.evaluate"):
        try:
            filled = fill()
        except Exception as exc:
            result: object = (getattr(exc, "exit_code", None), str(exc))
        else:
            result = (filled.attempt, filled.line)
    return result, [(r.levelno, r.getMessage()) for r in caplog.records]


@pytest.mark.parametrize("script", list(SCRIPTS))
def test_decide_reads_an_outcome_as_fill_arm_reads_its_exception(script, caplog):
    direct = _run(
        lambda: fill_arm(
            Scripted(SCRIPTS[script]),
            GRADED,
            REQUEST,
            holdout=4,
            attempts=3,
            name="smote",
            kind="gap",
        ),
        caplog,
    )
    crossed = _run(
        lambda: _by_outcomes(Scripted(SCRIPTS[script]), GRADED, REQUEST, attempts=3, kind="gap"),
        caplog,
    )
    assert crossed == direct
    assert direct[1]


def test_decide_raises_an_error_outcome_as_a_child_crash_without_a_line(caplog):
    result = outcome(_raising(ValueError("a bug")), GRADED, REQUEST, Fill(4, "gap"))
    with caplog.at_level(logging.INFO), pytest.raises(workers.ChildCrash, match="a bug"):
        _decide(
            1,
            result,
            train=GRADED,
            request=REQUEST,
            holdout=4,
            attempts=3,
            name="smote",
            kind="gap",
            partial=False,
            thin=frozenset(),
        )
    assert caplog.messages == []


def test_a_failed_outcome_with_no_failure_is_refused():
    broken = Outcome("refused", None, "no", None, False, None, ())
    with pytest.raises(Exception, match="holds no failure"):
        _decide(
            1,
            broken,
            train=GRADED,
            request=REQUEST,
            holdout=4,
            attempts=3,
            name="smote",
            kind="gap",
            partial=False,
            thin=frozenset(),
        )


def test_attempt_request_derives_each_retry_from_the_first():
    assert attempt_request(REQUEST, 1) is REQUEST
    second, third = attempt_request(REQUEST, 2), attempt_request(REQUEST, 3)
    assert second.seed == derived_seed(REQUEST.seed, "attempt", 1)
    assert third.seed == derived_seed(REQUEST.seed, "attempt", 2)
    assert dict(third.quota) == dict(REQUEST.quota)
