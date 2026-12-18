"""Tests for `bko.evaluate.workers`: spawn pools, ordered results, log replay and rebuilt errors.

Every test that spawns a child runs under a 60 s alarm and leaves no child behind.
"""

from __future__ import annotations

import io
import logging
import multiprocessing
import os
import pickle  # ruff: ignore[suspicious-pickle-import]
import signal
import threading
import types
from collections.abc import Callable, Iterator, Sequence
from dataclasses import fields
from pathlib import Path

import pytest

from bko.baselines.synthesizers import QUIET_LOGGERS
from bko.core.child import THREADS
from bko.evaluate import __main__ as entry
from bko.evaluate import workers
from bko.evaluate.errors import EvaluationError, IdentityError
from bko.generate.api import HTTP_LOGGERS
from bko.ontology.terms import Ontology, Term
from tests import _pool_fixtures as fixtures
from tests._frame_fixtures import NONPERSON, TOY


GUARD_SECONDS = 60
KINDS = (
    "EvaluationError",
    "IdentityError",
    "BaselineError",
    "DatasetError",
    "GenerationError",
    "BKBError",
    "SamplingError",
    "StopRuleError",
    "ShortfallError",
    "filling.ReplayError",
    "generate.ReplayError",
    "FileNotFoundError",
    "ValueError",
)
EXIT_CODE_ONLY = ("StopRuleError", "ShortfallError", "FileNotFoundError")


class _Alarm(BaseException):
    """The guard's alarm fired."""


def _alarm(signum: int, frame: types.FrameType | None) -> None:
    raise _Alarm


@pytest.fixture
def spawning() -> Iterator[None]:
    """Fail a spawning test after 60 s, and fail it if it leaves a child alive."""
    previous = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, GUARD_SECONDS)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert multiprocessing.active_children() == []


def _run[T, R](function: Callable[[T], R], tasks: Sequence[T], processes: int = 2) -> list[R]:
    return list(
        workers.ordered(
            function, tasks, processes=processes, initializer=fixtures.nothing, initargs=()
        )
    )


@pytest.mark.usefixtures("spawning")
def test_results_come_in_task_order_whatever_the_completion_order(tmp_path: Path) -> None:
    flag = str(tmp_path / "flag")
    tasks = [(0, flag, "wait"), (1, flag, "none"), (2, flag, "flag")]

    assert _run(fixtures.wait_or_flag, tasks) == [0, 1, 2]


@pytest.mark.usefixtures("spawning")
def test_a_child_print_never_reaches_fd_1(capfd: pytest.CaptureFixture[str]) -> None:
    assert _run(fixtures.print_marks, [1, 2]) == [1, 2]

    out, err = capfd.readouterr()
    assert "child" not in out
    for task in (1, 2):
        assert f"child print {task}" in err
        assert f"child fd1 {task}" in err


@pytest.mark.usefixtures("spawning")
def test_captured_records_replay_with_level_and_time(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    (records,) = _run(fixtures.log_and_take, [7])
    assert [(record.name, record.levelno) for record in records] == [
        ("tests.pool", logging.INFO),
        ("tests.pool", logging.WARNING),
        ("py.warnings", logging.WARNING),
    ]
    caplog.clear()

    workers.replay(records)

    replayed = caplog.records
    assert [(entry.name, entry.levelno, entry.getMessage()) for entry in replayed] == [
        (record.name, record.levelno, record.message) for record in records
    ]
    assert [(entry.created, entry.msecs) for entry in replayed] == [
        (record.created, record.msecs) for record in records
    ]
    assert replayed[0].getMessage() == "child informed 7"
    assert "child warning 7" in replayed[2].getMessage()


def test_a_record_below_the_parents_level_is_dropped(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="tests.pool.level")
    records = [
        workers.Record("tests.pool.level", logging.INFO, "dropped", 1.0, 0.0),
        workers.Record("tests.pool.level", logging.WARNING, "kept", 2.0, 0.0),
    ]

    workers.replay(records)

    assert [entry.getMessage() for entry in caplog.records if entry.name == "tests.pool.level"] == [
        "kept"
    ]


def test_a_repeated_warning_replays_once(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    warning = workers.Record("py.warnings", logging.WARNING, "x.py:1: UserWarning: w", 1.0, 0.0)
    line = workers.Record("tests.pool", logging.INFO, "same line", 1.0, 0.0)

    workers.replay([warning, line, warning, line])

    assert [entry.getMessage() for entry in caplog.records] == [
        warning.message,
        line.message,
        line.message,
    ]


def _same_mappings(left: object, right: object) -> None:
    assert isinstance(right, types.MappingProxyType)
    assert dict(right) == dict(left)  # ty: ignore[no-matching-overload]


@pytest.mark.parametrize("frame", [TOY, NONPERSON], ids=["person", "own-axes"])
def test_frame_spec_and_ontology_round_trip_pickle(frame: object) -> None:
    copy = pickle.loads(pickle.dumps(frame))  # ruff: ignore[suspicious-pickle-usage]

    assert copy is not frame
    for field in fields(frame):  # ty: ignore[invalid-argument-type]
        held, read = getattr(frame, field.name), getattr(copy, field.name)
        if isinstance(held, types.MappingProxyType):
            _same_mappings(held, read)
        else:
            assert read == held, field.name
    for name, codes in copy.codebook.items():
        _same_mappings(frame.codebook[name], codes)  # ty: ignore[unresolved-attribute]
    if copy.axes is not None:
        axis = frame.axes.second  # ty: ignore[unresolved-attribute]
        for field in fields(axis):
            held, read = getattr(axis, field.name), getattr(copy.axes.second, field.name)
            if isinstance(held, types.MappingProxyType):
                _same_mappings(held, read)
            else:
                assert read == held, field.name

    terms = {
        "MONDO:1": Term("MONDO:1", "one", (), ("ICD9:1",), (), obsolete=False, replaced_by=()),
        "MONDO:2": Term("MONDO:2", None, ("MONDO:1",), (), (), obsolete=True, replaced_by=()),
    }
    ontology = Ontology("mondo", "2026-01-01", types.MappingProxyType(terms))
    read = pickle.loads(pickle.dumps(ontology))  # ruff: ignore[suspicious-pickle-usage]
    assert (read.name, read.version) == (ontology.name, ontology.version)
    _same_mappings(terms, read.terms)
    assert list(read.terms) == list(terms)


def _snapshot() -> dict[str, object]:
    root = logging.getLogger()
    return {
        "fd1": os.fstat(1).st_ino,
        "signals": [signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)],
        "handlers": list(root.handlers),
        "level": root.level,
        "environ": {name: os.environ.get(name) for name in THREADS},
    }


@pytest.mark.filterwarnings("ignore:child warning")
def test_the_in_process_path_leaves_fd_1_signals_and_logging_unchanged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    before = _snapshot()

    (records,) = list(
        workers.ordered(
            fixtures.log_and_take,
            [3],
            processes=1,
            initializer=fixtures.remember,
            initargs=("in process",),
        )
    )

    assert _snapshot() == before
    assert fixtures.MARK == "in process"
    assert [record.message for record in records[:2]] == ["child informed 3", "child warned 3"]
    assert "child informed 3" not in caplog.messages
    fixtures.remember("module")


@pytest.mark.usefixtures("spawning")
def test_child_setup_in_a_child_pins_threads_and_points_fd_1_at_fd_2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in THREADS:
        monkeypatch.delenv(name, raising=False)

    (child,) = _run(fixtures.state, [0])

    assert {name: os.environ.get(name) for name in THREADS} == dict.fromkeys(THREADS)
    assert isinstance(child, dict)
    assert child["pid"] != os.getpid()
    assert child["fd1_is_fd2"] is True
    assert child["signals"] == [True, True, True]
    assert child["environ_at_import"] == dict(THREADS)
    assert child["environ"] == dict(THREADS)
    threads = child["threads"]
    assert isinstance(threads, list)
    assert threads
    assert set(threads) == {1}
    assert child["handlers"] == ["Capture"]
    assert child["level"] == logging.INFO
    assert child["quiet"] == [logging.WARNING] * len(workers.QUIET)
    assert child["warnings_logged"] is True


def test_the_children_quiet_the_loggers_main_quiets() -> None:
    assert (*QUIET_LOGGERS, *HTTP_LOGGERS) == workers.QUIET


@pytest.mark.usefixtures("spawning")
def test_the_pool_uses_spawn_whatever_the_default_start_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fixtures, "MARK", "parent")
    default = multiprocessing.get_start_method(allow_none=True)
    multiprocessing.set_start_method("fork", force=True)
    try:
        marks = _run(fixtures.marked, [0, 1])
    finally:
        multiprocessing.set_start_method(default, force=True)

    assert workers.CONTEXT.get_start_method() == "spawn"
    assert marks == ["module", "module"]


@pytest.fixture(scope="module")
def child_failures() -> dict[str, workers.Failure]:
    """Each kind raised in one spawned child, as the `Failure` it crosses as."""
    previous = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, GUARD_SECONDS)
    try:
        (caught,) = _run(fixtures.failures, [KINDS])
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert multiprocessing.active_children() == []
    return dict(zip(KINDS, caught, strict=True))


def _main_on(
    exc: Exception, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> tuple[int, list[str]]:
    def other(*args: object) -> int:
        raise exc

    monkeypatch.setattr(entry, "_other", other)
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="bko.evaluate"):
        code = entry.main(["merge", "e1", "a.csv"], out=io.StringIO())
    return code, [r.getMessage() for r in caplog.records if r.name == "bko.evaluate"]


@pytest.mark.parametrize("kind", KINDS)
def test_rebuilt_gives_the_serial_exception_or_its_exit_code(
    kind: str,
    child_failures: dict[str, workers.Failure],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    original = fixtures.raised(kind)
    again = workers.rebuilt(child_failures[kind])

    if kind == "ValueError":
        assert isinstance(again, workers.ChildCrash)
        assert "builtins.ValueError: a defect" in str(again)
        assert "Traceback (most recent call last)" in str(again)
        for exc in (original, again):
            with pytest.raises(type(exc)):
                _main_on(exc, monkeypatch, caplog)
        return
    if kind in EXIT_CODE_ONLY:
        assert isinstance(again, workers.ChildFailure)
    else:
        assert type(again) is type(original)
    assert _main_on(again, monkeypatch, caplog) == _main_on(original, monkeypatch, caplog)


def test_both_replay_errors_keep_their_own_exit_codes(
    child_failures: dict[str, workers.Failure],
) -> None:
    stored = workers.rebuilt(child_failures["filling.ReplayError"])
    logged = workers.rebuilt(child_failures["generate.ReplayError"])

    assert (type(stored).__module__, type(logged).__module__) == (
        "bko.evaluate.filling",
        "bko.generate.errors",
    )
    assert (stored.exit_code, logged.exit_code) == (2, 3)  # ty: ignore[unresolved-attribute]


@pytest.mark.usefixtures("spawning")
def test_a_class_the_parent_never_imported_keeps_its_exit_code() -> None:
    with pytest.raises(workers.ChildFailure, match="a hidden class broke") as raised:
        _run(fixtures.hidden, [0])

    assert raised.value.exit_code == 3
    assert isinstance(raised.value, EvaluationError)
    assert workers.child_failure(3) is type(raised.value)


@pytest.mark.usefixtures("spawning")
def test_a_failing_task_replays_its_records_and_raises_its_rebuilt_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)

    with pytest.raises(IdentityError, match="identity broke 4"):
        _run(fixtures.log_then_fail, [4])

    assert "before failing 4" in caplog.messages


@pytest.mark.usefixtures("spawning")
def test_the_first_failure_in_task_order_stops_the_pool() -> None:
    tasks = [(index, 1) for index in range(6)]
    results = workers.ordered(
        fixtures.fail_at, tasks, processes=2, initializer=fixtures.nothing, initargs=()
    )

    assert next(results) == 0
    with pytest.raises(IdentityError, match="identity broke 1"):
        next(results)
    with pytest.raises(StopIteration):
        next(results)


def test_the_in_process_path_lets_the_exception_propagate_after_its_records(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    before = _snapshot()

    with pytest.raises(IdentityError, match="identity broke 5"):
        _run(fixtures.log_then_fail, [5], processes=1)

    assert _snapshot() == before
    assert "before failing 5" in caplog.messages


@pytest.mark.usefixtures("spawning")
def test_finished_hears_each_task_as_it_finishes(tmp_path: Path) -> None:
    flag = str(tmp_path / "flag")
    tasks = [(0, flag, "wait"), (1, flag, "none"), (2, flag, "flag")]
    heard: list[tuple[int, int]] = []

    results = workers.ordered(
        fixtures.wait_or_flag,
        tasks,
        processes=2,
        initializer=fixtures.nothing,
        initargs=(),
        finished=lambda index, value: heard.append((index, value)),
    )

    assert list(results) == [0, 1, 2]
    assert heard == [(1, 1), (2, 2), (0, 0)]


def test_finished_hears_each_task_before_it_is_yielded_in_process() -> None:
    heard: list[int] = []

    results = workers.ordered(
        fixtures.marked,
        [0, 1],
        processes=1,
        initializer=fixtures.nothing,
        initargs=(),
        finished=lambda index, _value: heard.append(index),
    )

    assert next(results) == fixtures.MARK
    assert heard == [0]
    assert list(results) == [fixtures.MARK]
    assert heard == [0, 1]


@pytest.mark.usefixtures("spawning")
def test_a_child_that_dies_breaks_the_pool_into_a_child_crash(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)

    with pytest.raises(workers.ChildCrash, match=r"^pool broken pending=0,1 error=") as raised:
        _run(fixtures.die, [0, 1])

    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert errors == [str(raised.value)]
    assert multiprocessing.active_children() == []


@pytest.mark.usefixtures("spawning")
def test_a_task_that_fails_to_pickle_breaks_the_pool_into_a_child_crash() -> None:
    with pytest.raises(workers.ChildCrash, match=r"^pool broken pending=0 error=.*pickle"):
        _run(fixtures.echo, [threading.Lock()])


@pytest.mark.usefixtures("spawning")
def test_an_initializer_argument_that_fails_to_pickle_breaks_the_pool() -> None:
    results = workers.ordered(
        fixtures.marked,
        [0, 1],
        processes=2,
        initializer=fixtures.remember,
        initargs=(threading.Lock(),),
    )

    with pytest.raises(workers.ChildCrash, match=r"^pool broken pending=0,1 error=.*pickle"):
        list(results)


def test_main_catches_the_families_workers_rebuild(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    for family in workers.FAMILIES:
        assert _main_on(family("reported"), monkeypatch, caplog) == (
            family.exit_code,
            ["reported"],
        )
    assert _main_on(OSError("unreadable"), monkeypatch, caplog) == (
        workers.OS_ERROR_EXIT,
        ["unreadable"],
    )
