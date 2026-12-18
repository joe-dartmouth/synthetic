"""`privacy --processes N`: the holdouts read in spawned workers, written as one process writes.

Every test that spawns a child runs under a `GUARD_SECONDS` alarm and leaves no child behind.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import multiprocessing
import os
import pickle  # ruff: ignore[suspicious-pickle-import]
import re
import time
import traceback
import types
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

import bko.evaluate.reference as reference_module
from bko.evaluate import distance_kernel, membership, privacy_pool, privacy_stores, workers
from bko.evaluate.experiment import REAL_ARM
from bko.evaluate.scores import parse, render
from bko.ontology.terms import Ontology, Term
from tests import _privacy_pool_fixtures as fixtures
from tests._log_masks import masked
from tests._membership_fixtures import PRIVATE
from tests._membership_fixtures import privacy as _privacy
from tests._pool_fixtures import guarded
from tests.test_evaluate_membership import QUARTET, _header, _rewrite, _sliced_runs, _slices
from tests.test_evaluate_shared import edit_log


pytestmark = [
    pytest.mark.filterwarnings("error::FutureWarning"),
    pytest.mark.usefixtures("reference", "fresh"),
]

GUARD_SECONDS = 120


@pytest.fixture
def spawning() -> Iterator[None]:
    """Fail a spawning test after `GUARD_SECONDS`, and fail it if it leaves a child alive."""
    with guarded(GUARD_SECONDS):
        yield


@pytest.fixture
def fresh() -> Iterator[None]:
    """Start and end each test with no `Spec` or store kept in this process."""
    privacy_pool._clear()
    yield
    privacy_pool._clear()


@pytest.fixture
def reference(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read `whole` against `real`."""
    monkeypatch.setattr(
        reference_module, "REFERENCE", {**reference_module.REFERENCE, "whole": REAL_ARM}
    )


@pytest.fixture
def family(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> tuple[Path, Path]:
    """The two stores of `whole`'s slices, two holdouts each."""
    return _slices(tmp_path, caplog)


@pytest.fixture
def flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The flag directory a spawned child reads from its environment."""
    folder = tmp_path / "flags"
    folder.mkdir()
    monkeypatch.setenv(fixtures.FLAGS, str(folder))
    return folder


@pytest.fixture
def flag_on(flags: Path) -> Iterator[Callable[[str], None]]:
    """Install a parent's handler that writes the flag `heard` on a message matching a pattern."""
    found = logging.getLogger("bko.evaluate")
    handlers: list[logging.Handler] = []

    def install(pattern: str) -> None:
        handlers.append(fixtures.FlagOn(pattern, flags / "heard"))
        found.addHandler(handlers[-1])

    yield install
    for handler in handlers:
        found.removeHandler(handler)


def _recorded(monkeypatch: pytest.MonkeyPatch) -> list[privacy_pool.Spec]:
    """The `Spec` each later `privacy_pool.initialize` call is given, in order."""
    seen: list[privacy_pool.Spec] = []
    real = privacy_pool.initialize

    def recording(spec: privacy_pool.Spec, held=None) -> None:
        seen.append(spec)
        real(spec, held)

    monkeypatch.setattr(privacy_pool, "initialize", recording)
    return seen


def _read(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    stores: tuple[Path, ...],
    processes: int,
    *extra: str,
) -> tuple[int, str, list[str]]:
    """`privacy whole` over `stores` at `processes`: its exit code, CSV and every message."""
    caplog.set_level(logging.INFO)
    caplog.clear()
    code, text = _privacy(
        tmp_path,
        *stores,
        run="whole",
        runs=_sliced_runs(PRIVATE),
        flags=("--processes", str(processes), *extra),
    )
    return code, text, list(caplog.messages)


def _levels(caplog: pytest.LogCaptureFixture) -> list[tuple[str, int]]:
    """Each kept message with its level, `masked`."""
    return [
        (line, record.levelno)
        for record in caplog.records
        for line in masked([record.getMessage()])
    ]


def _spec(tmp_path, caplog, family, monkeypatch) -> privacy_pool.Spec:
    """The `Spec` a one-process reading of `family` builds; `initialize` is the real one after."""
    real = privacy_pool.initialize
    seen = _recorded(monkeypatch)
    assert _read(tmp_path, caplog, family, 1)[0] == 0
    monkeypatch.setattr(privacy_pool, "initialize", real)
    (spec,) = seen
    return spec


def test_the_fixture_familys_spec_round_trips_pickle(tmp_path, caplog, family, monkeypatch):
    spec = _spec(tmp_path, caplog, family, monkeypatch)
    again = pickle.loads(pickle.dumps(spec))  # ruff: ignore[suspicious-pickle-usage]
    assert again.data.digest == spec.data.digest
    assert again.data.records.equals(spec.data.records)
    assert dataclasses.replace(again, data=spec.data) == spec
    assert spec.stores == tuple(
        (store, hashlib.sha256(store.read_bytes()).hexdigest(), None) for store in family
    )
    assert spec.store_of == ((0, 0), (1, 0), (2, 1), (3, 1))


@pytest.mark.usefixtures("spawning")
def test_a_spec_with_ontologies_crosses_to_a_worker(tmp_path, caplog, family, monkeypatch):
    spec = _spec(tmp_path, caplog, family, monkeypatch)
    terms = {
        "MONDO:1": Term("MONDO:1", "one", (), ("ICD9:1",), (), obsolete=False, replaced_by=()),
        "MONDO:2": Term("MONDO:2", None, ("MONDO:1",), (), (), obsolete=True, replaced_by=()),
    }
    toy = Ontology("mondo", "2026-01-01", types.MappingProxyType(terms))
    carried = dataclasses.replace(spec, ontologies={"mondo": toy})

    (back,) = workers.ordered(
        fixtures.kept_ontologies,
        [0],
        processes=2,
        initializer=privacy_pool.initialize,
        initargs=(carried,),
    )

    assert back is not None
    assert (back["mondo"].name, back["mondo"].version) == ("mondo", "2026-01-01")
    assert dict(back["mondo"].terms) == terms


@pytest.mark.usefixtures("spawning")
def test_csv_and_masked_log_are_equal_at_1_and_3_processes(tmp_path, caplog, family):
    code, text, messages = _read(tmp_path, caplog, family, 1)
    levels = _levels(caplog)
    assert code == 0
    assert text
    found_code, found, found_messages = _read(tmp_path, caplog, family, 3)
    assert (found_code, found) == (0, text)
    assert masked(found_messages) == masked(messages)
    assert _levels(caplog) == levels
    assert ("privacy holdout=0 arm=none added=0", logging.WARNING) in levels


@pytest.mark.usefixtures("spawning")
def test_an_early_slow_holdout_changes_nothing(
    tmp_path, caplog, family, flags, flag_on, monkeypatch
):
    _, text, messages = _read(tmp_path, caplog, family, 1)
    monkeypatch.setattr(privacy_pool, "holdout", fixtures.first_last)
    flag_on(r"privacy progress holdout=\d finished=3/4 ")
    code, slow, slow_messages = _read(tmp_path, caplog, family, 3)
    assert code == 0
    assert (flags / "heard").exists()
    assert slow == text
    assert masked(slow_messages) == masked(messages)
    finished = [m for m in slow_messages if m.startswith("privacy progress ")]
    assert finished[-1].startswith("privacy progress holdout=0 finished=4/4 ")


@pytest.mark.usefixtures("spawning")
@pytest.mark.parametrize("repeat", range(3))
def test_processes_1_2_and_more_than_cores(tmp_path, caplog, family, repeat):
    del repeat
    _, text, messages = _read(tmp_path, caplog, family, 1)
    for processes in (2, (os.cpu_count() or 1) + 1):
        code, found, found_messages = _read(tmp_path, caplog, family, processes)
        assert (code, found) == (0, text)
        assert masked(found_messages) == masked(messages)


@pytest.mark.usefixtures("spawning")
def test_fewer_holdouts_than_processes(tmp_path, caplog, family):
    _, text, messages = _read(tmp_path, caplog, family, 1)
    code, found, found_messages = _read(tmp_path, caplog, family, len(QUARTET) + 2)
    assert (code, found) == (0, text)
    assert masked(found_messages) == masked(messages)


@pytest.mark.usefixtures("spawning")
def test_one_holdout(tmp_path, caplog, family, monkeypatch):
    spec = _spec(tmp_path, caplog, family, monkeypatch)
    _, text, _ = _read(tmp_path, caplog, family, 1)
    one = dataclasses.replace(spec, store_of=((2, 1),))
    found = []
    for processes in (1, 3):
        caplog.clear()
        scores = privacy_pool.scored(one, processes=processes, begun=time.perf_counter())
        found.append((render(scores), masked(caplog.messages)))
    assert found[0] == found[1]
    assert found[0][0] == render([s for s in parse(text) if s.holdout == 2])
    assert found[0][1][-1] == "privacy holdout=2 done=1/1 seconds=X elapsed=X"


def _break_split(folder: Path, store: Path, seed: int) -> None:
    """Change holdout `seed`'s split line in `folder`'s log and rebind `store` to the log."""
    edit_log(
        folder,
        f"split seed={seed}",
        lambda line: re.sub(r"fingerprint=\w+", "fingerprint=0", line),
    )
    log = hashlib.sha256((folder / "scores.log").read_bytes()).hexdigest()
    _rewrite(store, _header("log_sha256", log))


def _errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]


@pytest.mark.usefixtures("spawning")
@pytest.mark.parametrize("processes", [1, 3])
def test_a_failing_holdout_gives_the_serial_error_exit_and_an_empty_sink(
    tmp_path, caplog, family, processes
):
    _break_split(tmp_path / "b", family[1], 2)
    code, text, messages = _read(tmp_path, caplog, family, processes)
    assert (code, text) == (3, "")
    errors = _errors(caplog)
    assert errors[0] == "privacy holdout=2 failed"
    assert f"which the store {family[1]} is bound to" in errors[-1]
    done = [m.split()[1] for m in messages if re.match(r"privacy holdout=\d+ done=", m)]
    assert done == ["holdout=0", "holdout=1"]


FAILED_PROGRESS = r"privacy progress holdout=2 failed seconds=\S+ elapsed=\S+"


@pytest.mark.usefixtures("spawning")
@pytest.mark.parametrize("processes", [1, 3])
def test_an_identity_error_exits_3_with_its_failed_lines(
    tmp_path, caplog, family, monkeypatch, processes
):
    monkeypatch.setattr(privacy_pool, "holdout", fixtures.raising)
    monkeypatch.setenv(fixtures.RAISE, "IdentityError")
    assert _read(tmp_path, caplog, family, processes)[:2] == (3, "")
    assert _errors(caplog) == ["privacy holdout=2 failed", "identity broke"]
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(re.fullmatch(FAILED_PROGRESS, m) for m in warned)


@pytest.mark.usefixtures("spawning")
@pytest.mark.parametrize("processes", [1, 3])
def test_an_os_error_exits_2_with_no_failed_line(tmp_path, caplog, family, monkeypatch, processes):
    monkeypatch.setattr(privacy_pool, "holdout", fixtures.raising)
    monkeypatch.setenv(fixtures.RAISE, "OSError")
    assert _read(tmp_path, caplog, family, processes)[:2] == (2, "")
    assert _errors(caplog) == ["[Errno 2] No such file or directory: 'absent.csv'"]


@pytest.mark.usefixtures("spawning")
@pytest.mark.parametrize("processes", [1, 3])
def test_a_value_error_propagates_with_no_failed_line(
    tmp_path, caplog, family, monkeypatch, processes
):
    monkeypatch.setattr(privacy_pool, "holdout", fixtures.raising)
    monkeypatch.setenv(fixtures.RAISE, "ValueError")
    expected = ValueError if processes == 1 else workers.ChildCrash
    with pytest.raises(expected) as raised:
        _read(tmp_path, caplog, family, processes)
    if processes == 1:
        assert type(raised.value) is ValueError
        assert str(raised.value) == "a defect"
        frames = [frame.name for frame in traceback.extract_tb(raised.value.__traceback__)]
        assert frames[-2:] == ["holdout", "boom"]
    else:
        assert "builtins.ValueError: a defect" in str(raised.value)
    assert "privacy holdout=2 failed" not in caplog.messages
    assert _errors(caplog) == []


@pytest.mark.usefixtures("spawning")
def test_two_failing_holdouts_raise_the_lower_and_log_both(
    tmp_path, caplog, family, flag_on, monkeypatch
):
    monkeypatch.setattr(privacy_pool, "holdout", fixtures.two_failures)
    flag_on(r"privacy progress holdout=3 failed ")
    code, text, messages = _read(tmp_path, caplog, family, 3)
    assert (code, text) == (3, "")
    assert _errors(caplog) == [
        "privacy holdout=1 failed",
        "privacy holdout=3 failed",
        "planted failure 1",
    ]
    assert "planting a failure at 1" in messages
    assert "planting a failure at 3" not in messages


@pytest.mark.usefixtures("spawning")
def test_a_failed_holdout_logs_a_progress_line_and_counts_as_finished(
    tmp_path, caplog, family, flag_on, monkeypatch
):
    monkeypatch.setattr(privacy_pool, "holdout", fixtures.last_fails)
    flag_on(r"privacy progress holdout=3 failed ")
    assert _read(tmp_path, caplog, family, 3)[0] == 3
    progress = [
        (r.getMessage(), r.levelno)
        for r in caplog.records
        if r.getMessage().startswith("privacy progress ")
    ]
    failed = [m for m, level in progress if level == logging.WARNING]
    assert len(failed) == 1
    assert re.fullmatch(r"privacy progress holdout=3 failed seconds=\S+ elapsed=\S+", failed[0])
    assert re.match(r"privacy progress holdout=[012] finished=4/4 ", progress[-1][0])


@pytest.mark.usefixtures("spawning")
@pytest.mark.parametrize("processes", [1, 3])
def test_a_warning_every_holdout_warns_is_logged_once(
    tmp_path, caplog, family, monkeypatch, processes
):
    monkeypatch.setattr(privacy_pool, "holdout", fixtures.warning)
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        logging.captureWarnings(True)
        try:
            assert _read(tmp_path, caplog, family, processes)[0] == 0
        finally:
            logging.captureWarnings(False)
    found = [
        r.getMessage()
        for r in caplog.records
        if r.name == "py.warnings" and "every holdout warns" in r.getMessage()
    ]
    assert len(found) == 1
    assert "_privacy_pool_fixtures.py" in found[0]


def test_one_process_reads_the_parents_stores_and_keeps_nothing_after(
    tmp_path, caplog, family, monkeypatch
):
    loaded: list[Path] = []
    real = privacy_pool.load

    def counting(path: Path, **kwargs) -> privacy_stores.Store:
        loaded.append(path)
        return real(path, **kwargs)

    monkeypatch.setattr(privacy_pool, "load", counting)
    code, _, messages = _read(tmp_path, caplog, family, 1)
    assert code == 0
    assert loaded == []
    assert sum(m.startswith("privacy store=") for m in messages) == len(family)
    assert (privacy_pool._spec, privacy_pool._loaded) == ([], {})


@pytest.mark.usefixtures("spawning")
def test_each_spawned_worker_loads_each_store_at_most_once(
    tmp_path, caplog, family, flags, monkeypatch
):
    monkeypatch.setattr(privacy_pool, "initialize", fixtures.counting_initialize)
    assert _read(tmp_path, caplog, family, 3)[0] == 0
    loads = (flags / "loads").read_text(encoding="utf-8").splitlines()
    assert len(loads) == len(set(loads))
    assert {line.split(" ", 1)[1] for line in loads} == {str(store) for store in family}


def test_a_worker_drops_its_store_before_loading_another(tmp_path, caplog, family, monkeypatch):
    spec = _spec(tmp_path, caplog, family, monkeypatch)
    resident: list[int] = []
    real = privacy_pool.load

    def spying(path: Path, **kwargs) -> privacy_stores.Store:
        resident.append(len(privacy_pool._loaded))
        return real(path, **kwargs)

    monkeypatch.setattr(privacy_pool, "load", spying)
    privacy_pool.initialize(spec)
    assert isinstance(privacy_pool.holdout(0), privacy_pool.Done)
    assert isinstance(privacy_pool.holdout(2), privacy_pool.Done)
    assert resident == [0, 0]
    assert list(privacy_pool._loaded) == [1]


@pytest.mark.usefixtures("spawning")
@pytest.mark.parametrize("processes", [1, 3])
def test_a_store_changed_after_the_parents_read_is_refused_by_a_worker(
    tmp_path, caplog, family, monkeypatch, processes
):
    _, text, _ = _read(tmp_path, caplog, family, 1)
    real = membership.read

    def changing(*args, **kwargs) -> dict:
        held = real(*args, **kwargs)
        _rewrite(family[1], _header("note", "changed"))
        return held

    monkeypatch.setattr(membership, "read", changing)
    code, found, _ = _read(tmp_path, caplog, family, processes)
    if processes == 1:
        assert (code, found) == (0, text)
        return
    assert (code, found) == (3, "")
    errors = _errors(caplog)
    assert errors[0] == "privacy holdout=2 failed"
    assert f"the store {family[1]} changed after it was read" in errors[-1]


def test_a_candidates_file_changed_after_the_parents_read_is_refused(
    tmp_path, caplog, family, monkeypatch
):
    spec = _spec(tmp_path, caplog, family, monkeypatch)
    path, sha256, candidates = spec.stores[0]
    assert candidates is None
    privacy_pool.initialize(
        dataclasses.replace(spec, stores=((path, sha256, "0" * 64), *spec.stores[1:]))
    )
    failed = privacy_pool.holdout(0)
    assert isinstance(failed, privacy_pool.Failed)
    assert failed.failure.name == "bko.evaluate.errors.IdentityError"
    named = tmp_path / "a" / "holdout-candidates.jsonl"
    assert failed.failure.message.startswith(f"the candidates file {named} changed after it was")


@pytest.mark.usefixtures("spawning")
def test_workers_run_the_kernel_at_one_thread_and_the_runtime_line_says_so(
    tmp_path, caplog, family, monkeypatch
):
    monkeypatch.setattr(privacy_pool, "initialize", fixtures.spying_initialize)
    code, _, messages = _read(tmp_path, caplog, family, 3, "--distance-threads", "4")
    assert code == 0
    assert (
        "runtime distance_threads=1 block=2048 forest_threads=1 processes=3 parallel_attempts=1"
        in messages
    )
    kernel = [m for m in messages if m.startswith("kernel ")]
    assert kernel
    assert all(m.endswith(" threads=1 runtime=1") for m in kernel)


def test_specified_runs_the_kernel_at_one_thread_above_one_process(
    tmp_path, caplog, family, monkeypatch
):
    calls: list[tuple[tuple, dict]] = []
    real = privacy_pool.specified

    def recording(*args, **kwargs) -> privacy_pool.Spec:
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(privacy_pool, "specified", recording)
    assert _read(tmp_path, caplog, family, 1)[0] == 0
    ((args, kwargs),) = calls
    for processes, threads in ((1, 4), (3, 1)):
        settings = {**kwargs, "distance_threads": 4, "processes": processes}
        assert real(*args, **settings).distance_threads == threads  # ty: ignore[invalid-argument-type]


def test_one_process_keeps_the_distance_threads(tmp_path, caplog, family, monkeypatch):
    threads: list[int] = []
    for name in ("row_minima", "both_minima"):
        real = getattr(distance_kernel, name)

        def spy(*args, _real=real, **kwargs):
            threads.append(kwargs["threads"])
            return _real(*args, **kwargs)

        monkeypatch.setattr(distance_kernel, name, spy)
    code, _, messages = _read(tmp_path, caplog, family, 1, "--distance-threads", "4")
    assert code == 0
    assert (
        "runtime distance_threads=4 block=2048 forest_threads=1 processes=1 parallel_attempts=1"
        in messages
    )
    assert threads
    assert set(threads) == {4}


@pytest.mark.usefixtures("spawning")
@pytest.mark.parametrize("processes", [1, 3])
def test_a_progress_line_follows_each_holdout_at_1_and_3_processes(
    tmp_path, caplog, family, processes
):
    _, _, messages = _read(tmp_path, caplog, family, processes)
    progress = [m for m in messages if m.startswith("privacy progress ")]
    pattern = r"privacy progress holdout=(\d) finished=(\d)/4 seconds=\S+ elapsed=\S+"
    matched = [re.fullmatch(pattern, m) for m in progress]
    assert all(matched)
    assert sorted(int(m[1]) for m in matched if m) == list(QUARTET)
    assert [int(m[2]) for m in matched if m] == [1, 2, 3, 4]
    for line, found in zip(progress, matched, strict=True):
        assert found
        read_from = messages.index("privacy read stores=2 holdouts=4")
        assert messages.index(line) > read_from


@pytest.mark.usefixtures("spawning")
def test_no_worker_is_left_behind(tmp_path, caplog, family):
    _break_split(tmp_path / "a", family[0], 0)
    assert _read(tmp_path, caplog, family, 3)[0] == 3
    assert multiprocessing.active_children() == []


class _Stop(Exception):  # ruff: ignore[error-suffix-on-exception-name]
    """Raised by a test in `scored`'s loop."""


@pytest.mark.usefixtures("spawning")
def test_scored_stopping_after_the_first_holdout_leaves_no_child(
    tmp_path, caplog, family, monkeypatch
):
    spec = _spec(tmp_path, caplog, family, monkeypatch)

    def stopping(records, warned=None) -> None:
        raise _Stop

    monkeypatch.setattr(workers, "replay", stopping)
    with pytest.raises(_Stop):
        privacy_pool.scored(spec, processes=3, begun=time.perf_counter())
    assert multiprocessing.active_children() == []


def test_the_worker_functions_run_in_process(tmp_path, caplog, family, monkeypatch):
    spec = _spec(tmp_path, caplog, family, monkeypatch)
    privacy_pool.initialize(spec)
    done = privacy_pool.holdout(2)
    assert isinstance(done, privacy_pool.Done)
    assert {score.holdout for score in done.scores} == {2}
    assert done.seconds >= 0
    failed = privacy_pool.holdout(99)
    assert isinstance(failed, privacy_pool.Failed)
    assert failed.failure.name == "bko.evaluate.errors.EvaluationError"
    assert failed.failure.message == "holdout 99 is not one of the reading's"
