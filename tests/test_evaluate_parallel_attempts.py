"""An attempt as an `Outcome`, the decision that reads it as `fill_arm` reads an exception, and
which method arms may run their attempts in a child."""

from __future__ import annotations

import logging
import multiprocessing
import os
import pickle  # ruff: ignore[suspicious-pickle-import]
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn, cast

import pandas as pd
import pytest

from bko.baselines.errors import BaselineError, OutputContractError, ToolError
from bko.baselines.fills import CURRENT_FILL, Fill
from bko.baselines.methods import METHODS, Runner
from bko.baselines.records import Baseline, derived_seed
from bko.baselines.request import Method, Request, plan
from bko.baselines.synthesizers import MAX_DRAWN_ROWS
from bko.datasets.uci import UCI_FRAME
from bko.evaluate import parallel_attempts, workers
from bko.evaluate.data import digest
from bko.evaluate.errors import EvaluationError, IdentityError
from bko.evaluate.experiment import PRIOR_SHIFT_ARM
from bko.evaluate.fill_store import KeptOrDrawn, Sources, StoredBaseline
from bko.evaluate.filling import Filled, _decide, attempt_request, fill_arm
from bko.evaluate.parallel_attempts import MethodArm, Outcome, ReplayError, free, outcome
from bko.evaluate.run import ARMS, method_arms
from bko.evaluate.run_folder import Folder
from bko.evaluate.shortfall import structural
from tests._baselines_fixtures import cell_list
from tests._evaluate_fixtures import FAST_ARMS, FAST_METHODS, FLAGGED, GRADED
from tests._log_masks import masked
from tests._pool_fixtures import guarded
from tests._retry_fixtures import Scripted as Retried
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


# Parallel attempts: `fill_arm(..., at_once=N)` over spawned children.

THIN = GRADED.drop(index=GRADED.index[[c == FLAGGED[0] for c in cell_list(GRADED)]][:1])
"""`GRADED` with one row left in `<55 female 1`: a structural stratum."""

THIN_REQUEST = plan(THIN, 20, seed=3, frame=UCI_FRAME)

PATTERNS = {
    "fills-at-1": (REQUEST, ("fill",) * 5),
    "refuse-refuse-fill": (REQUEST, ("refuse", "refuse", "fill", "fill", "fill")),
    "four-refusals-then-partial": (REQUEST, ("refuse", "replay", "refuse", "short", "short")),
    "every-attempt-refused": (REQUEST, ("refuse",) * 5),
    "structural-at-1": (THIN_REQUEST, ("short",) * 5),
    "contract-at-3-after-4": (REQUEST, ("refuse", "refuse", "wait4:contract", "fill", "fill")),
}
"""Each pattern's request and script; its training rows are the request's frame's."""


def _train(request: Request) -> pd.DataFrame:
    return THIN if request is THIN_REQUEST else GRADED


def _fill(
    script: tuple[str, ...],
    at_once: int,
    folder: Path,
    caplog,
    *,
    request: Request = REQUEST,
    method: Method = Method.SMOTE,
) -> tuple[object, list[str]]:
    """`fill_arm` of a `Scripted` runner at `at_once`: what it returned or raised, and its lines."""
    folder.mkdir(parents=True, exist_ok=True)
    runner = Retried(request.seed, script, str(folder), method)
    caplog.clear()
    for quiet in workers.QUIET:  # as `main` and every child hold them
        caplog.set_level(logging.WARNING, logger=quiet)
    with caplog.at_level(logging.INFO), guarded(GUARD_SECONDS):
        try:
            filled = fill_arm(
                runner,
                _train(request),
                request,
                holdout=4,
                attempts=len(script),
                name="smote",
                kind="gap",
                at_once=at_once,
            )
        except Exception as exc:
            result: object = exc
        else:
            result = (filled.attempt, digest(filled.baseline.added), filled.line)
    return result, [record.getMessage() for record in caplog.records]


def _same(result: object) -> object:
    """A result as two runs compare it: an exception by its type and message."""
    if isinstance(result, Exception):
        return (type(result).__name__, str(result))
    return result


GUARD_SECONDS = 120.0
"""The longest a parallel fill here may take, past which it fails."""


@pytest.mark.parametrize("requested", [2, 4, (os.cpu_count() or 1) + 1])
@pytest.mark.parametrize("pattern", list(PATTERNS))
def test_kept_fill_and_lines_equal_sequential(pattern, requested, tmp_path, caplog):
    request, script = PATTERNS[pattern]
    if pattern == "structural-at-1":
        assert structural(THIN, request)
    sequential_folder = tmp_path / "at-1"
    sequential_folder.mkdir()
    (sequential_folder / "done-4").write_text("done", encoding="utf-8")
    sequential, lines = _fill(script, 1, sequential_folder, caplog, request=request)
    parallel, parallel_lines = _fill(script, requested, tmp_path / "at-n", caplog, request=request)
    assert _same(parallel) == _same(sequential)
    assert masked(parallel_lines) == masked(lines)
    assert not any(line.startswith("parallel ") for line in lines)
    assert sum(line.startswith("parallel holdout=4 arm=smote ") for line in parallel_lines) == 1
    if pattern == "contract-at-3-after-4":
        assert (tmp_path / "at-n" / "done-4").exists()


def test_an_unexpected_error_stops_the_run_naming_the_childs_exception(tmp_path, caplog):
    script = ("refuse", "error", "fill")
    sequential, _ = _fill(script, 1, tmp_path / "at-1", caplog)
    parallel, lines = _fill(script, 3, tmp_path / "at-3", caplog)
    assert isinstance(sequential, ValueError)
    assert isinstance(parallel, workers.ChildCrash)
    assert "builtins.ValueError: a defect" in str(parallel)
    assert "Traceback (most recent call last)" in str(parallel)
    # `main` catches neither, so the command exits as the sequential run does.
    for raised in (sequential, parallel):
        assert not isinstance(raised, (*workers.FAMILIES, OSError))
    assert "attempt 2 error" in lines


def test_an_attempt_can_start_its_own_child_process(tmp_path, caplog):
    result, _ = _fill(("refuse", "spawn", "fill"), 3, tmp_path, caplog)
    assert isinstance(result, tuple)
    assert result[0] == 2


def test_a_later_attempt_finishing_first_waits_for_the_earlier(tmp_path, caplog):
    result, lines = _fill(("refuse", "wait3:fill", "fill"), 3, tmp_path, caplog)
    assert isinstance(result, tuple)
    assert result[0] == 2
    assert (tmp_path / "done-3").stat().st_mtime_ns <= (tmp_path / "done-2").stat().st_mtime_ns
    assert "attempt 3 fill" not in lines
    assert "stopped holdout=4 arm=smote attempt=3" in lines
    assert not any(line.startswith("arm holdout=4 arm=smote attempt=3 ") for line in lines)


def test_a_real_shortfall_crosses_the_process_boundary(tmp_path, caplog):
    sequential, lines = _fill(("refuse", "short"), 1, tmp_path / "at-1", caplog)
    parallel, parallel_lines = _fill(("refuse", "short"), 2, tmp_path / "at-2", caplog)
    assert parallel == sequential
    assert isinstance(parallel, tuple)
    assert parallel[0] == 2
    shortfalls = [line for line in parallel_lines if line.startswith("shortfall holdout=4 ")]
    assert shortfalls
    assert shortfalls == [line for line in lines if line.startswith("shortfall holdout=4 ")]


def _gone(pid_file: Path) -> bool:
    """Whether the process whose id `pid_file` holds no longer exists; True with no file."""
    if not pid_file.exists():
        return True
    try:
        os.kill(int(pid_file.read_text(encoding="utf-8")), 0)
    except ProcessLookupError:
        return True
    return False


def test_unread_attempts_are_stopped_and_logged(tmp_path, caplog):
    result, lines = _fill(("refuse", "fill", "hang", "hang"), 4, tmp_path, caplog)
    assert isinstance(result, tuple)
    assert result[0] == 2
    stopped = [line for line in lines if line.startswith("stopped ")]
    assert stopped == [
        "stopped holdout=4 arm=smote attempt=3",
        "stopped holdout=4 arm=smote attempt=4",
    ]
    (parallel,) = [line for line in lines if line.startswith("parallel ")]
    assert parallel.startswith("parallel holdout=4 arm=smote started=4 kept=2 stopped=2 window=4 ")
    assert lines.index(result[2]) < lines.index(stopped[0]) < lines.index(parallel)
    assert all(_gone(tmp_path / f"pid-{attempt}") for attempt in (3, 4))


def test_a_killed_attempt_stops_the_run_with_exit_2(tmp_path, caplog):
    result, lines = _fill(("refuse", "kill", "fill"), 3, tmp_path, caplog)
    assert isinstance(result, EvaluationError)
    assert result.exit_code == 2
    assert "died holdout=4 arm=smote attempt=2 exitcode=-9" in lines
    assert "stopped holdout=4 arm=smote attempt=3" in lines


@pytest.mark.parametrize(
    ("script", "raised"),
    [
        (("fill", "hang", "hang"), None),
        (("contract", "hang", "hang"), OutputContractError),
        (("interrupt", "hang", "hang"), KeyboardInterrupt),
    ],
    ids=["normal", "error", "interrupt"],
)
def test_no_process_is_left_behind(script, raised, tmp_path):
    runner = Retried(REQUEST.seed, script, str(tmp_path))
    caught: BaseException | None = None
    with guarded(GUARD_SECONDS):
        try:
            fill_arm(
                runner,
                GRADED,
                REQUEST,
                holdout=4,
                attempts=3,
                name="smote",
                kind="gap",
                at_once=3,
            )
        except (Exception, KeyboardInterrupt) as exc:
            caught = exc
    assert type(caught) is raised if raised is not None else caught is None
    assert multiprocessing.active_children() == []


def _no_process(*args: object, **kwargs: object) -> NoReturn:
    raise AssertionError("an attempt process started")


def _plain(train: pd.DataFrame, request: Request) -> Baseline:
    """A runner with no `free`, as a paid arm's."""
    return MethodArm(Method.SMOTE)(train, request)


def test_paid_stored_replaying_and_injected_runners_stay_sequential(monkeypatch, caplog):
    monkeypatch.setattr(workers.CONTEXT, "Process", _no_process)
    folder = cast("Folder", SimpleNamespace(arms={}, path=Path("absent")))
    stored = StoredBaseline("smote", {}, folder)
    kept = KeptOrDrawn("smote", {}, folder, ARMS["smote"], Sources())
    injected = method_arms(FAST_METHODS)["smote"]
    with caplog.at_level(logging.INFO):
        for runner in (_plain, kept, injected):
            assert not free(runner)
            filled = fill_arm(
                runner, GRADED, REQUEST, holdout=4, attempts=3, name="smote", kind="gap", at_once=4
            )
            assert filled.attempt == 1
        assert not free(stored)
        with pytest.raises(IdentityError):
            fill_arm(
                stored, GRADED, REQUEST, holdout=4, attempts=3, name="smote", kind="gap", at_once=4
            )
    assert not any(message.startswith("parallel ") for message in caplog.messages)


def test_current_fill_is_set_in_each_child(tmp_path, caplog):
    result, _ = _fill(("refuse", "fill"), 2, tmp_path, caplog)
    assert isinstance(result, tuple)
    assert result[0] == 2
    assert '"fill": "Fill(holdout=4, kind=\'gap\')"' in result[2]


def test_the_window_respects_the_memory_ceiling(monkeypatch):
    columns = len(GRADED.columns)
    rows = MAX_DRAWN_ROWS * columns * 8 + int(GRADED.memory_usage(deep=True).sum())
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    monkeypatch.setattr(parallel_attempts, "physical_bytes", lambda: 2 * 4 * rows * 3)
    assert parallel_attempts.window(8, 5, GRADED) == 3
    assert parallel_attempts.window(2, 5, GRADED) == 2
    assert parallel_attempts.window(8, 2, GRADED) == 2
    monkeypatch.setattr(parallel_attempts, "physical_bytes", lambda: 2 * 4 * rows * 3 - 1)
    assert parallel_attempts.window(8, 5, GRADED) == 2
    monkeypatch.setattr(parallel_attempts, "physical_bytes", lambda: 1)
    assert parallel_attempts.window(8, 5, GRADED) == 1
    monkeypatch.setattr(parallel_attempts, "physical_bytes", lambda: 1 << 60)
    monkeypatch.setattr(os, "cpu_count", lambda: 3)
    assert parallel_attempts.window(8, 5, GRADED) == 3


def test_a_window_of_1_fills_in_process(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(workers.CONTEXT, "Process", _no_process)
    monkeypatch.setattr(parallel_attempts, "physical_bytes", lambda: 1)
    result, lines = _fill(("refuse", "fill"), 4, tmp_path, caplog)
    assert isinstance(result, tuple)
    assert result[0] == 2
    assert not any(line.startswith("parallel ") for line in lines)


@pytest.mark.parametrize("method", [Method.TVAE, Method.BAYES_NET], ids=lambda m: m.value)
def test_a_fresh_child_draws_the_in_process_bytes(method, tmp_path, caplog):
    script = ("refuse", "fill")
    sequential, lines = _fill(script, 1, tmp_path / "at-1", caplog, method=method)
    parallel, parallel_lines = _fill(script, 2, tmp_path / "at-2", caplog, method=method)
    assert isinstance(parallel, tuple)
    assert parallel == sequential
    assert masked(parallel_lines) == masked(lines)
