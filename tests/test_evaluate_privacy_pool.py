"""`privacy --processes N`: the holdouts read in spawned workers, written as one process writes.

Every test that spawns a child runs under a 120 s alarm and leaves no child behind.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import multiprocessing
import os
import pickle  # ruff: ignore[suspicious-pickle-import]
import re
import signal
import time
import types
from collections.abc import Iterator
from pathlib import Path

import pytest

import bko.evaluate.reference as reference_module
from bko.evaluate import membership, privacy_pool, privacy_stores
from bko.evaluate.experiment import REAL_ARM
from bko.evaluate.scores import parse, render
from tests import _privacy_pool_fixtures as fixtures
from tests._log_masks import masked
from tests._membership_fixtures import PRIVATE
from tests._membership_fixtures import privacy as _privacy
from tests.test_evaluate_membership import QUARTET, _header, _rewrite, _sliced_runs, _slices
from tests.test_evaluate_shared import edit_log


pytestmark = [
    pytest.mark.filterwarnings("error::FutureWarning"),
    pytest.mark.usefixtures("reference"),
]

GUARD_SECONDS = 120


class _Alarm(BaseException):
    """The guard's alarm fired."""


def _alarm(signum: int, frame: types.FrameType | None) -> None:
    raise _Alarm


@pytest.fixture
def spawning() -> Iterator[None]:
    """Fail a spawning test after `GUARD_SECONDS`, and fail it if it leaves a child alive."""
    previous = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, GUARD_SECONDS)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert multiprocessing.active_children() == []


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


def test_the_fixture_familys_spec_round_trips_pickle(tmp_path, caplog, family, monkeypatch):
    seen: list[privacy_pool.Spec] = []
    real = privacy_pool.initialize

    def recording(spec: privacy_pool.Spec) -> None:
        seen.append(spec)
        real(spec)

    monkeypatch.setattr(privacy_pool, "initialize", recording)
    assert _read(tmp_path, caplog, family, 1)[0] == 0
    (spec,) = seen
    again = pickle.loads(pickle.dumps(spec))  # ruff: ignore[suspicious-pickle-usage]
    assert again.data.digest == spec.data.digest
    assert again.data.records.equals(spec.data.records)
    assert dataclasses.replace(again, data=spec.data) == spec
    assert spec.stores == tuple(
        (store, hashlib.sha256(store.read_bytes()).hexdigest()) for store in family
    )
    assert spec.store_of == ((0, 0), (1, 0), (2, 1), (3, 1))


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
def test_an_early_slow_holdout_changes_nothing(tmp_path, caplog, family, flags, monkeypatch):
    _, text, messages = _read(tmp_path, caplog, family, 1)
    monkeypatch.setattr(privacy_pool, "holdout", fixtures.first_last)
    code, slow, slow_messages = _read(tmp_path, caplog, family, 3)
    assert code == 0
    assert (flags / "3").exists()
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
    seen: list[privacy_pool.Spec] = []
    real = privacy_pool.initialize
    monkeypatch.setattr(privacy_pool, "initialize", lambda spec: (seen.append(spec), real(spec)))
    _, text, _ = _read(tmp_path, caplog, family, 1)
    monkeypatch.setattr(privacy_pool, "initialize", real)
    one = dataclasses.replace(seen[0], store_of=((2, 1),))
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


@pytest.mark.usefixtures("spawning")
@pytest.mark.parametrize("processes", [1, 3])
def test_a_failing_holdout_gives_the_serial_error_exit_and_an_empty_sink(
    tmp_path, caplog, family, processes
):
    _break_split(tmp_path / "b", family[1], 2)
    code, text, messages = _read(tmp_path, caplog, family, processes)
    assert (code, text) == (3, "")
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors[0] == "privacy holdout=2 failed"
    assert f"which the store {family[1]} is bound to" in errors[-1]
    done = [m.split()[1] for m in messages if re.match(r"privacy holdout=\d+ done=", m)]
    assert done == ["holdout=0", "holdout=1"]


@pytest.mark.usefixtures("spawning")
def test_two_failing_holdouts_raise_the_lower_and_log_both(
    tmp_path, caplog, family, flags, monkeypatch
):
    monkeypatch.setattr(privacy_pool, "holdout", fixtures.two_failures)
    code, text, messages = _read(tmp_path, caplog, family, 3)
    assert (code, text) == (3, "")
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors == [
        "privacy holdout=1 failed",
        "privacy holdout=3 failed",
        "planted failure 1",
    ]
    assert "planting a failure at 1" in messages
    assert "planting a failure at 3" not in messages


def test_a_worker_loads_each_store_at_most_once(tmp_path, caplog, family, monkeypatch):
    loaded: list[Path] = []
    real = privacy_pool.load

    def counting(path: Path, **kwargs) -> privacy_stores.Store:
        loaded.append(path)
        return real(path, **kwargs)

    monkeypatch.setattr(privacy_pool, "load", counting)
    code, _, messages = _read(tmp_path, caplog, family, 1)
    assert code == 0
    assert loaded == list(family)
    assert sum(m.startswith("privacy store=") for m in messages) == len(family)


def test_a_store_changed_after_the_parents_read_is_refused(tmp_path, caplog, family, monkeypatch):
    real = membership.read

    def changing(*args, **kwargs) -> dict:
        held = real(*args, **kwargs)
        _rewrite(family[1], _header("note", "changed"))
        return held

    monkeypatch.setattr(membership, "read", changing)
    code, text, _ = _read(tmp_path, caplog, family, 1)
    assert (code, text) == (3, "")
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors[0] == "privacy holdout=2 failed"
    assert f"the store {family[1]} changed after it was read" in errors[-1]


@pytest.mark.usefixtures("spawning")
def test_workers_run_the_kernel_at_one_thread_and_the_runtime_line_says_so(
    tmp_path, caplog, family, monkeypatch
):
    monkeypatch.setattr(privacy_pool, "initialize", fixtures.spying_initialize)
    code, _, messages = _read(tmp_path, caplog, family, 3, "--distance-threads", "4")
    assert code == 0
    assert "runtime distance_threads=1 block=2048 forest_threads=1 processes=3" in messages
    kernel = [m for m in messages if m.startswith("kernel ")]
    assert kernel
    assert all(m.endswith(" threads=1 runtime=1") for m in kernel)


def test_one_process_keeps_the_distance_threads(tmp_path, caplog, family):
    code, _, messages = _read(tmp_path, caplog, family, 1, "--distance-threads", "4")
    assert code == 0
    assert "runtime distance_threads=4 block=2048 forest_threads=1 processes=1" in messages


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


def test_the_worker_functions_run_in_process(tmp_path, caplog, family, monkeypatch):
    seen: list[privacy_pool.Spec] = []
    real = privacy_pool.initialize
    monkeypatch.setattr(privacy_pool, "initialize", lambda spec: (seen.append(spec), real(spec)))
    assert _read(tmp_path, caplog, family, 1)[0] == 0
    (spec,) = seen
    privacy_pool.initialize(spec)
    done = privacy_pool.holdout(2)
    assert isinstance(done, privacy_pool.Done)
    assert {score.holdout for score in done.scores} == {2}
    assert done.seconds >= 0
    failed = privacy_pool.holdout(99)
    assert isinstance(failed, privacy_pool.Failed)
    assert failed.failure.name == "builtins.KeyError"
