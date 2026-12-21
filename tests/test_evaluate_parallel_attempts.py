"""An attempt as an `Outcome`, the decision that reads it as `fill_arm` reads an exception, and
which method arms may run their attempts in a child."""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import multiprocessing
import os
import pickle  # ruff: ignore[suspicious-pickle-import]
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Generator, Sequence
from multiprocessing.synchronize import sem_unlink  # ty: ignore[unresolved-import]  (a C name typeshed omits)
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, NoReturn, cast

import pandas as pd
import pytest
from joblib.externals.loky.backend.synchronize import Lock

from bko.baselines.errors import BaselineError, OutputContractError, ToolError
from bko.baselines.fills import CURRENT_FILL, Fill
from bko.baselines.methods import METHODS, Runner
from bko.baselines.records import Baseline, derived_seed
from bko.baselines.request import Method, Request, plan
from bko.baselines.synthesizers import MAX_DRAWN_ROWS
from bko.datasets.split import split
from bko.datasets.uci import UCI_FRAME
from bko.evaluate import parallel_attempts, process_group, workers
from bko.evaluate.data import digest
from bko.evaluate.errors import EvaluationError, IdentityError, ReplayError
from bko.evaluate.experiment import PRIOR_SHIFT_ARM
from bko.evaluate.fill_store import KeptOrDrawn, Sources, StoredBaseline
from bko.evaluate.filling import (
    Decision,
    Filled,
    _decide,
    _warnings_session,
    attempt_request,
    fill_arm,
)
from bko.evaluate.parallel_attempts import MethodArm, Outcome, free, outcome
from bko.evaluate.run import ARMS, method_arms, score_holdout
from bko.evaluate.run_folder import Folder
from bko.evaluate.runtime import Runtime, running
from bko.evaluate.scoring import interrupted_by_termination
from bko.evaluate.shortfall import structural
from tests._baselines_fixtures import cell_list
from tests._evaluate_fixtures import FAST_ARMS, FAST_METHODS, FLAGGED, GRADED, SMALL
from tests._log_masks import masked
from tests._pool_fixtures import guarded
from tests._retry_fixtures import Pickled, RefuseHere, Scripted, warn
from tests.test_evaluate_run import shorting


if TYPE_CHECKING:
    from multiprocessing.connection import Connection


pytestmark = pytest.mark.usefixtures("pinned")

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
        assert result.baseline is not None
        assert len(result.baseline.added) == REQUEST.rows
        return
    assert result.failure is not None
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


class InTurn:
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
        decided = Decision(train, 4, attempts, "smote", kind, partial, thin)
        filled = _decide(attempt, result, asked, decided)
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
            InTurn(SCRIPTS[script]),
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
        lambda: _by_outcomes(InTurn(SCRIPTS[script]), GRADED, REQUEST, attempts=3, kind="gap"),
        caplog,
    )
    assert crossed == direct
    assert direct[1]


DECIDED = Decision(GRADED, 4, 3, "smote", "gap", False, frozenset())
"""A gap fill of three attempts from `GRADED`."""


def test_decide_raises_an_error_outcome_as_a_child_crash_without_a_line(caplog):
    result = outcome(_raising(ValueError("a bug")), GRADED, REQUEST, Fill(4, "gap"))
    with caplog.at_level(logging.INFO), pytest.raises(workers.ChildCrash, match="a bug"):
        _decide(1, result, REQUEST, DECIDED)
    assert caplog.messages == []


@pytest.mark.parametrize("kind", ["refused", "returned"])
def test_an_outcome_with_neither_a_fill_nor_a_failure_is_refused(kind):
    broken = Outcome(kind, None, None, False, None, ())
    with pytest.raises(EvaluationError, match="holds no failure"):
        _decide(1, broken, REQUEST, DECIDED)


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
    "fill-at-2-after-contract-at-3": (
        REQUEST,
        ("refuse", "wait3:fill", "contract", "fill", "fill"),
    ),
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
    runner = Scripted(request.seed, script, str(folder), method)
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

CORES = 8
"""The cores every test here sees, so each window is exact on any machine."""


@pytest.fixture
def pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    """`CORES` cores and memory past any ceiling."""
    monkeypatch.setattr(os, "cpu_count", lambda: CORES)
    monkeypatch.setattr(parallel_attempts, "physical_bytes", lambda: 1 << 50)


def _parallel(lines: list[str]) -> str:
    (line,) = [line for line in lines if line.startswith("parallel ")]
    return line


@pytest.mark.parametrize("requested", [2, 4, CORES + 1])
@pytest.mark.parametrize("pattern", list(PATTERNS))
def test_kept_fill_and_lines_equal_sequential(pattern, requested, tmp_path, caplog):
    request, script = PATTERNS[pattern]
    if pattern == "structural-at-1":
        assert structural(THIN, request)
    sequential_folder = tmp_path / "at-1"
    sequential_folder.mkdir()
    for flag in ("done-3", "done-4"):
        (sequential_folder / flag).write_text("done", encoding="utf-8")
    sequential, lines = _fill(script, 1, sequential_folder, caplog, request=request)
    parallel, parallel_lines = _fill(script, requested, tmp_path / "at-n", caplog, request=request)
    assert _same(parallel) == _same(sequential)
    assert masked(parallel_lines) == masked(lines)
    assert not any(line.startswith("parallel ") for line in lines)
    kept = parallel[0] if isinstance(parallel, tuple) else 0
    width = min(requested, len(script), CORES)
    assert _parallel(parallel_lines).startswith("parallel holdout=4 arm=smote started=")
    assert f" kept={kept} " in _parallel(parallel_lines)
    assert f" window={width} " in _parallel(parallel_lines)
    if pattern == "every-attempt-refused":
        assert " kept=0 " in _parallel(parallel_lines)
    if pattern == "contract-at-3-after-4":
        assert (tmp_path / "at-n" / "done-4").exists()
    if pattern == "fill-at-2-after-contract-at-3":
        assert kept == 2


WARNED = {
    "repeated-within-a-fill": ((("warn:refuse", "warn:refuse", "warn:fill"), ["scripted"]),),
    "two-messages-in-one-attempt": (
        (("warnboth:refuse", "warn:refuse", "warn:fill"), ["scripted", "other"]),
    ),
    "repeated-across-fills": (
        (("warn:refuse", "warn:fill"), ["scripted"]),
        (("warn:refuse", "warn:fill"), ["scripted"]),
    ),
    "a-refused-fill-then-a-fill": (
        (("warn:refuse", "warn:refuse"), ["scripted"]),
        (("warn:refuse", "refuse", "fill"), ["scripted"]),
    ),
    "a-child-then-this-process": (
        (("refuse", "warn:fill"), ["scripted"]),
        (("warn:fill", "fill"), ["scripted"]),
    ),
    "this-process-then-a-child": (
        (("warn:fill", "fill"), ["scripted"]),
        (("refuse", "warn:fill"), ["scripted"]),
    ),
}
"""Each case's fills in order: a fill's script and the warnings its log holds, once each."""

WARNING_TEXT = re.compile(r"UserWarning: (\w+)\n")
"""A logged warning's text."""


@pytest.mark.usefixtures("logged_warnings")
@pytest.mark.parametrize("requested", [2, 3])
@pytest.mark.parametrize("case", list(WARNED))
def test_warning_lines_equal_sequential_within_and_across_fills(case, requested, tmp_path, caplog):
    def run(at_once: int) -> list[list[str]]:
        return [
            _fill(script, at_once, tmp_path / f"at-{at_once}" / str(index), caplog)[1]
            for index, (script, _) in enumerate(WARNED[case])
        ]

    sequential, parallel = run(1), run(requested)
    for (_, shown), lines, parallel_lines in zip(WARNED[case], sequential, parallel, strict=True):
        assert [text for line in lines for text in WARNING_TEXT.findall(line)] == shown
        assert masked(parallel_lines) == masked(lines)


@pytest.mark.usefixtures("logged_warnings")
def test_a_session_shows_a_warning_an_earlier_session_showed(caplog):
    """Nothing between the sessions clears a registry, so only the session's own start can."""
    shown = []
    for _ in range(2):
        caplog.clear()
        with _warnings_session():
            warn("scripted")
            warn("scripted")
        shown.append([text for r in caplog.records for text in WARNING_TEXT.findall(r.message)])
    assert shown == [["scripted"], ["scripted"]]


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


GONE_SECONDS = 10.0
"""How long a stopped process, or an orphan the system reaps, has to disappear."""


def _gone(pid_file: Path) -> bool:
    """Whether the process whose id `pid_file` holds is gone within `GONE_SECONDS`."""
    pid = int(pid_file.read_text(encoding="utf-8"))
    deadline = time.monotonic() + GONE_SECONDS
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_unread_attempts_are_stopped_and_logged(tmp_path, caplog):
    script = ("refuse", "pid-3:pid-4:fill", "hang", "hang")
    result, lines = _fill(script, 4, tmp_path, caplog)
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
    assert all((tmp_path / f"pid-{attempt}").exists() for attempt in (3, 4))
    assert all(_gone(tmp_path / f"pid-{attempt}") for attempt in (3, 4))


def test_a_stopped_attempts_grandchild_is_stopped_too(tmp_path, caplog):
    result, lines = _fill(("refuse", "grand-3:fill", "grandchild"), 3, tmp_path, caplog)
    assert isinstance(result, tuple)
    assert result[0] == 2
    assert "stopped holdout=4 arm=smote attempt=3" in lines
    assert _gone(tmp_path / "pid-3")
    assert _gone(tmp_path / "grand-3")


@contextlib.contextmanager
def _stand_in(
    attempt: int, target: Callable[..., None], *args: object
) -> Generator[tuple[parallel_attempts._Child, object]]:
    """Attempt `attempt`'s child running `target(sending, *args)`, with the first thing it sends.

    Its pipes are closed, and its group killed if `_stop` did not end it, however the block ends.
    """
    names, sending = workers.CONTEXT.Pipe(duplex=False)
    process = workers.CONTEXT.Process(target=target, args=(sending, *args), daemon=False)
    try:
        process.start()
        sending.close()
        assert names.poll(GUARD_SECONDS)
        sent = names.recv()
        pid = cast("int", process.pid)
        yield parallel_attempts._Child(attempt, process, pid, names, threading.Thread()), sent
    finally:
        names.close()
        sending.close()
        with contextlib.suppress(ValueError):  # `_stop` closed the process
            if process.is_alive():
                process_group.kill_group(cast("int", process.pid))
                process.join()


def _stopped(children: Sequence[parallel_attempts._Child]) -> None:
    """`_stop` over `children`, which must end without an error."""
    by_attempt = {child.attempt: child for child in children}
    tally = parallel_attempts.Tally()
    assert (
        parallel_attempts._stop(by_attempt, fill=Fill(4, "gap"), name="ctgan", tally=tally) is None
    )


def _hold_semaphore(names: Connection) -> None:
    """An attempt child's stand-in: its own session, a loky `SemLock`, its name sent, then block.

    The lock is created as CTGAN's joblib workers create theirs, so loky's resource tracker
    starts in this process's group and holds the name.
    """
    os.setsid()
    lock = Lock()
    names.send(lock._semlock.name)  # the name the tracker holds
    names.close()
    threading.Event().wait()


def test_a_stopped_attempts_tracker_unlinks_its_semaphores():
    with guarded(GUARD_SECONDS), _stand_in(2, _hold_semaphore) as (child, name):
        _stopped([child])
    with pytest.raises(FileNotFoundError):
        sem_unlink(name)


LINGER = """
import signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
print("ready", flush=True)
time.sleep(float(sys.argv[1]))
Path(sys.argv[2]).write_text("emptied", encoding="utf-8")
"""
"""A grandchild that ignores SIGTERM, sleeps `argv[1]` seconds, then writes the file `argv[2]`."""


def _hold_grandchild(names: Connection, seconds: float, folder: Path) -> None:
    """An attempt child's stand-in: its own session and a `LINGER` grandchild, then block.

    The grandchild's id goes to `folder/grand`, and its file is `folder/marker`; `ready` is sent
    once the grandchild ignores SIGTERM.
    """
    os.setsid()
    marker = str(folder / "marker")
    grandchild = subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true]
        [sys.executable, "-c", LINGER, str(seconds), marker], stdout=subprocess.PIPE
    )
    assert grandchild.stdout is not None
    grandchild.stdout.readline()
    (folder / "grand").write_text(str(grandchild.pid), encoding="utf-8")
    names.send("ready")
    names.close()
    threading.Event().wait()


def test_a_stop_waits_for_its_childs_group_to_empty(tmp_path):
    with guarded(GUARD_SECONDS), _stand_in(2, _hold_grandchild, 1.0, tmp_path) as (child, _):
        _stopped([child])
    assert (tmp_path / "marker").read_text(encoding="utf-8") == "emptied"


def test_a_group_left_at_the_shared_deadline_is_logged_and_killed(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(parallel_attempts, "EMPTY_SECONDS", 0.3)
    deadlines: list[float] = []
    real = process_group.emptied

    def spied(pgid: int, deadline: float) -> bool:
        deadlines.append(deadline)
        return real(pgid, deadline)

    monkeypatch.setattr(process_group, "emptied", spied)
    folders = [tmp_path / "a", tmp_path / "b"]
    for folder in folders:
        folder.mkdir()
    with (
        caplog.at_level(logging.INFO),
        guarded(GUARD_SECONDS),
        _stand_in(2, _hold_grandchild, 600.0, folders[0]) as (first, _),
        _stand_in(3, _hold_grandchild, 600.0, folders[1]) as (second, _),
    ):
        began = time.monotonic()
        _stopped([first, second])
        elapsed = time.monotonic() - began
    assert elapsed < 3.0
    assert len(deadlines) == 2
    assert deadlines[0] == deadlines[1]
    lines = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert lines == [
        f"group not emptied holdout=4 arm=ctgan attempt=2 pgid={first.pid}",
        f"group not emptied holdout=4 arm=ctgan attempt=3 pgid={second.pid}",
    ]
    assert all(_gone(folder / "grand") for folder in folders)
    assert not any((folder / "marker").exists() for folder in folders)


def test_a_killed_attempt_stops_the_run_with_exit_2(tmp_path, caplog):
    result, lines = _fill(("refuse", "kill", "fill"), 3, tmp_path, caplog)
    assert isinstance(result, EvaluationError)
    assert result.exit_code == 2
    assert (
        "died holdout=4 arm=smote attempt=2 exitcode=-9 cause=signal SIGKILL (exit status -9)"
    ) in lines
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
    runner = Scripted(REQUEST.seed, script, str(tmp_path))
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
    each = parallel_attempts.PROCESS_BYTES + 4 * rows
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    monkeypatch.setattr(parallel_attempts, "physical_bytes", lambda: 2 * each * 3)
    assert parallel_attempts.window(8, 5, GRADED) == 3
    assert parallel_attempts.window(2, 5, GRADED) == 2
    assert parallel_attempts.window(8, 2, GRADED) == 2
    monkeypatch.setattr(parallel_attempts, "physical_bytes", lambda: 2 * each * 3 - 1)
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
    assert _parallel(lines).startswith(
        "parallel holdout=4 arm=smote started=2 kept=2 stopped=0 window=1 "
    )


FREE_METHODS = tuple(Method(name) for name, arm in ARMS.items() if free(arm))
"""Every free arm's method."""


@pytest.mark.parametrize("method", FREE_METHODS, ids=lambda m: m.value)
def test_a_fresh_child_draws_the_in_process_bytes(method, tmp_path, caplog):
    script = ("refuse", "fill")
    sequential, lines = _fill(script, 1, tmp_path / "at-1", caplog, method=method)
    parallel, parallel_lines = _fill(script, 2, tmp_path / "at-2", caplog, method=method)
    assert isinstance(parallel, tuple)
    assert parallel == sequential
    assert masked(parallel_lines) == masked(lines)


@pytest.mark.parametrize("status", [0, 1])
def test_an_attempt_that_exits_without_an_outcome_stops_the_run(status, tmp_path, caplog):
    result, lines = _fill(("refuse", f"exit{status}", "hang"), 3, tmp_path, caplog)
    assert isinstance(result, EvaluationError)
    assert "attempt 2 died without a result" in str(result)
    died = f"died holdout=4 arm=smote attempt=2 exitcode={status} cause=exit status {status}"
    assert died in lines
    assert "stopped holdout=4 arm=smote attempt=3" in lines


def test_an_outcome_that_does_not_pickle_comes_back_as_its_failure(tmp_path, caplog):
    result, lines = _fill(("refuse", "unpicklable", "hang"), 3, tmp_path, caplog)
    assert isinstance(result, workers.ChildCrash)
    assert "lock" in str(result)
    assert "attempt 2 unpicklable" in lines


def test_an_outcome_that_does_not_unpickle_stops_the_run_naming_why(tmp_path, caplog):
    result, lines = _fill(("refuse", "unloadable", "hang"), 3, tmp_path, caplog)
    assert isinstance(result, EvaluationError)
    assert "this object does not unpickle" in str(result)
    (died,) = [line for line in lines if line.startswith("died ")]
    assert died.startswith("died holdout=4 arm=smote attempt=2 exitcode=")
    assert died.endswith("cause=unreadable result: ValueError: this object does not unpickle")


def test_a_task_that_fails_to_pickle_mid_run_stops_every_attempt(tmp_path):
    scripted = Scripted(REQUEST.seed, ("pid-2:refuse", "hang", "fill"), str(tmp_path))
    runner = Pickled(scripted, 1, [])
    with guarded(GUARD_SECONDS), pytest.raises(TypeError, match="past the limit"):
        fill_arm(
            runner, GRADED, REQUEST, holdout=4, attempts=3, name="smote", kind="gap", at_once=2
        )
    assert runner.pickles == [1, 1]
    assert _gone(tmp_path / "pid-2")


def test_a_sigterm_while_waiting_stops_every_attempt(tmp_path):
    runner = Scripted(REQUEST.seed, ("refuse", "pid-3:term", "hang"), str(tmp_path))
    with (
        guarded(GUARD_SECONDS),
        interrupted_by_termination(),
        pytest.raises(KeyboardInterrupt),
    ):
        fill_arm(
            runner, GRADED, REQUEST, holdout=4, attempts=3, name="smote", kind="gap", at_once=3
        )
    assert all(_gone(tmp_path / f"pid-{attempt}") for attempt in (2, 3))


def test_score_runs_gap_and_replica_fills_at_once(caplog):
    experiment = dataclasses.replace(
        SMALL,
        arms=("none", "smote"),
        candidate="smote",
        comparators=("none",),
        replica_arms=("smote",),
    )
    arms = {"none": FAST_ARMS["none"], "smote": RefuseHere(os.getpid())}
    with (
        caplog.at_level(logging.INFO),
        guarded(GUARD_SECONDS),
        running(Runtime(parallel_attempts=4)),
    ):
        score_holdout(
            split(GRADED, seed=1, axes=UCI_FRAME.cell_axes),
            experiment,
            arms,
            frame=UCI_FRAME,
            rows=(),
            source_name="",
        )
    lines = [line for line in caplog.messages if line.startswith("parallel ")]
    assert [line.split(" started=")[0] for line in lines] == [
        "parallel holdout=1 arm=smote",
        "parallel holdout=1 arm=smote-replica",
    ]
    assert all(" kept=2 " in line and " window=4 " in line for line in lines)
