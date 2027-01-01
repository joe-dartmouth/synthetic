"""What a resume of a queue tag keeps and checks: a requeued job's logs, a complete job's outputs.

The outputs are damaged as a power loss leaves them: truncated, or absent.
`tests/_queue_fixtures.py` holds the fake jobs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Final

import pytest

from bko.evaluate import queue_state
from bko.evaluate.queue_jobs import Job
from bko.evaluate.queue_runner import run
from bko.evaluate.queue_state import load
from tests._queue_fixtures import COMMIT, REQUESTS, bounded, job, machine, reap, state
from tests.test_evaluate_queue_resume import _lines, _stopped


SHA: Final = hashlib.sha256(b"f/a.csv\n").hexdigest()
"""The sha256 of what the fake job `a` writes."""


@pytest.fixture
def reaped(tmp_path: Path) -> Iterator[None]:
    """Kill what a test's runners and jobs left, pass or fail."""
    yield
    reap(tmp_path)


pytestmark = pytest.mark.usefixtures("reaped")


@pytest.fixture
def lines(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    """The queue's log, its debug lines included."""
    caplog.set_level(logging.DEBUG, logger="bko.evaluate.queue")
    return caplog


def _go(tmp_path: Path, jobs: Sequence[Job], **changes: object) -> int:
    """Run `jobs` under tag `t` of `tmp_path / "runs"`, bounded by the guard."""
    return bounded(
        lambda: run(
            "t",
            REQUESTS,
            cpus=4,
            gpus=0,
            runs_dir=tmp_path / "runs",
            planner=lambda _complete: list(jobs),
            machine=machine(**changes),
        )
    )


def _kept(tmp_path: Path) -> Path:
    return tmp_path / "runs" / "queue" / "t" / "kept"


def _files(root: Path) -> dict[str, bytes]:
    """Each file under `root` with its bytes, by relative path."""
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _family(tmp_path: Path) -> list[Job]:
    """`a` writes the folder `f`, `b` links a file into it, and `c` writes `g` after `a`."""
    marks = {name: str(tmp_path / name) for name in "abc"}
    return [
        job(
            "r/a", "f", ["count", marks["a"], "touch", "f/a.csv"], outputs=["f/a.csv", "f/r-a.log"]
        ),
        job(
            *("r/b", "f", ["count", marks["b"], "touch", "f/b.csv"]),
            outputs=["f/b.csv"],
            needs=["r/a"],
            commit="files",
        ),
        job(
            *("r/c", "g", ["count", marks["c"], "touch", "g/c.csv"]),
            outputs=["g/c.csv"],
            needs=["r/a"],
        ),
    ]


def _ran(tmp_path: Path) -> tuple[int, int, int]:
    """How often each job of `_family` ran."""
    a, b, c = (_lines(tmp_path / name) for name in "abc")
    return a, b, c


# A requeued job's logs.


def test_two_requeues_keep_both_failed_logs(tmp_path: Path, lines) -> None:
    says = "import sys; print({!r}, file=sys.stderr); sys.exit(4)"
    jobs = [job("r/a", "f", [])]
    for attempt in ("first", "second", "third"):
        program = (sys.executable, "-P", "-c", says.format(attempt))
        assert _go(tmp_path, jobs, program=program) == 2
    assert _files(_kept(tmp_path)) == {
        "r.a-1/f/r-a.log": b"first\n",
        "r.a-2/f/r-a.log": b"second\n",
    }
    log = Path(state(tmp_path / "runs").jobs["r/a"].log or "")
    assert log.read_bytes() == b"third\n", "the last attempt's log stays in its stage"
    found = [m for m in lines.messages if " kept=" in m]
    assert found == [
        f"queue job=r/a kept={_kept(tmp_path) / f'r.a-{n}'} "
        f"files=f/r-a.log:{hashlib.sha256(text).hexdigest()}"
        for n, text in ((1, b"first\n"), (2, b"second\n"))
    ]


def test_a_requeue_keeps_every_log_and_no_other_file(tmp_path: Path, lines) -> None:
    """`f/a.log` is the job's standard error; its partial outputs go with the stage."""
    jobs = [job("a", "f", ["touch", "f/a.csv"], outputs=["f/a.csv"])]
    held = {"f/a.csv": "partial\n", "f/a.out": "", "f/a.log": "why\n", "f/fit.log": "fit\n"}
    stage = _stopped(tmp_path, jobs, files=held)
    assert _go(tmp_path, jobs) == 0
    assert _files(_kept(tmp_path)) == {"a-1/f/a.log": b"why\n", "a-1/f/fit.log": b"fit\n"}
    assert not stage.exists()


def test_a_requeue_with_no_log_keeps_nothing(tmp_path: Path, lines) -> None:
    jobs = [job("a", "f", ["touch", "f/a.csv"], outputs=["f/a.csv"])]
    _stopped(tmp_path, jobs, files={"f/a.csv": "partial\n"})
    assert _go(tmp_path, jobs) == 0
    assert not _kept(tmp_path).exists()
    assert not [m for m in lines.messages if " kept=" in m]


# A complete job's outputs.


def test_an_intact_complete_job_is_left_alone(tmp_path: Path, lines) -> None:
    jobs = _family(tmp_path)
    assert _go(tmp_path, jobs) == 0
    before = _files(tmp_path / "runs" / "f")
    recorded = state(tmp_path / "runs").jobs["r/a"].files
    assert recorded == {"f/a.csv": SHA, "f/r-a.log": hashlib.sha256(b"").hexdigest()}
    lines.clear()
    assert _go(tmp_path, jobs) == 0
    assert _ran(tmp_path) == (1, 1, 1)
    assert _files(tmp_path / "runs" / "f") == before
    assert not _kept(tmp_path).exists()
    named = [(r.levelno, r.getMessage()) for r in lines.records if "job=" in r.getMessage()]
    assert named == [
        (logging.DEBUG, "queue job=r/a outputs checked files=2"),
        (logging.DEBUG, "queue job=r/b outputs checked files=1"),
        (logging.DEBUG, "queue job=r/c outputs checked files=1"),
    ]


def _truncate(path: Path) -> str:
    path.write_bytes(b"")
    return hashlib.sha256(b"").hexdigest()


def _same_size(path: Path) -> str:
    """Zeros over the same length, as a lost block reads."""
    held = b"\0" * len(path.read_bytes())
    path.write_bytes(held)
    return hashlib.sha256(held).hexdigest()


def _unlink(path: Path) -> str:
    path.unlink()
    return "missing"


@pytest.mark.parametrize("damage", [_truncate, _same_size, _unlink])
def test_a_damaged_output_is_not_taken_as_complete(
    tmp_path: Path, lines, damage: Callable[[Path], str]
) -> None:
    """`a`'s folder moves aside whole, so `b`, whose file sat in it, runs again and `c` does not."""
    jobs = _family(tmp_path)
    assert _go(tmp_path, jobs) == 0
    runs = tmp_path / "runs"
    whole = _files(runs / "f")
    (runs / "f" / "note.txt").write_text("mine\n", encoding="utf-8")
    found = damage(runs / "f" / "a.csv")
    damaged = _files(runs / "f")
    lines.clear()
    assert _go(tmp_path, jobs) == 0
    assert _ran(tmp_path) == (2, 2, 1)
    assert _files(runs / "f") == whole
    assert _files(_kept(tmp_path) / "r.a-1" / "f") == damaged
    errors = [r.getMessage() for r in lines.records if r.levelno == logging.ERROR]
    b_sha = hashlib.sha256(b"f/b.csv\n").hexdigest()
    assert errors == [
        f"queue job=r/a damaged file=f/a.csv expected={SHA} found={found}",
        f"queue job=r/b damaged file=f/b.csv expected={b_sha} found=missing",
    ]
    assert f"queue job=r/a outputs kept={_kept(tmp_path) / 'r.a-1'}" in lines.messages
    requeued = "queue job=r/a requeued from=complete exit=0 signal=None reason=None"
    assert requeued in lines.messages
    assert state(runs).jobs["r/a"].files["f/a.csv"] == SHA
    lines.clear()
    assert _go(tmp_path, jobs) == 0
    assert _ran(tmp_path) == (2, 2, 1), "the repeated outputs pass the next resume's check"


def test_a_damaged_linked_file_moves_alone(tmp_path: Path, lines) -> None:
    """`b` linked one file into `a`'s folder, whose other files are not its to move."""
    jobs = _family(tmp_path)
    assert _go(tmp_path, jobs) == 0
    runs = tmp_path / "runs"
    whole = _files(runs / "f")
    (runs / "f" / "b.csv").write_bytes(b"f/b")
    assert _go(tmp_path, jobs) == 0
    assert _ran(tmp_path) == (1, 2, 1)
    assert _files(runs / "f") == whole
    assert _files(_kept(tmp_path)) == {"r.b-1/f/b.csv": b"f/b"}


def test_a_damaged_job_that_fails_again_is_not_complete(tmp_path: Path, lines) -> None:
    jobs = _family(tmp_path)
    assert _go(tmp_path, jobs) == 0
    runs = tmp_path / "runs"
    _truncate(runs / "f" / "a.csv")
    broken = [job("r/a", "f", ["exit", "3"], outputs=["f/a.csv", "f/r-a.log"]), *jobs[1:]]
    assert _go(tmp_path, broken) == 2
    recorded = state(runs).jobs
    assert [recorded[name].state for name in ("r/a", "r/b", "r/c")] == [
        *("failed", "skipped", "complete")
    ]
    assert recorded["r/a"].files == {}
    assert not (runs / "f").exists()


def test_a_marked_stage_bound_for_a_damaged_folder_runs_again(tmp_path: Path, lines) -> None:
    """`b` had its marker and no commit when `a`'s folder was lost, so its target is gone."""
    jobs = _family(tmp_path)
    assert _go(tmp_path, jobs) == 0
    runs = tmp_path / "runs"
    found = state(runs)
    stage = runs / "queue" / "t" / "stage" / "left"
    (stage / "f").mkdir(parents=True)
    (runs / "f" / "b.csv").rename(stage / "f" / "b.csv")
    queue_state.mark_complete(jobs[1], stage)
    found.jobs["r/b"].state, found.jobs["r/b"].directory = "running", str(stage)
    queue_state.save(runs / "queue" / "t", found)
    _truncate(runs / "f" / "a.csv")
    assert _go(tmp_path, jobs) == 0
    assert _ran(tmp_path) == (2, 2, 1)
    assert (runs / "f" / "b.csv").read_bytes() == b"f/b.csv\n"


@pytest.mark.parametrize("kind", ["folder", "files"])
def test_outputs_are_synced_before_the_state_says_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    runs = tmp_path / "runs"
    if kind == "files":
        (runs / "f").mkdir(parents=True)
    real, synced = os.fsync, []

    def recorded(descriptor: int) -> None:
        synced.append(os.fstat(descriptor).st_ino)
        real(descriptor)

    monkeypatch.setattr(os, "fsync", recorded)
    commit = "folder" if kind == "folder" else "files"
    jobs = [job("a", "f", ["touch", "f/a.csv"], outputs=["f/a.csv"], commit=commit)]
    assert _go(tmp_path, jobs) == 0
    saved = synced.index((runs / "queue" / "t" / "queue.json").stat().st_ino)
    parent = runs if kind == "folder" else runs / "f"
    for path in (runs / "f" / "a.csv", parent):
        assert path.stat().st_ino in synced[:saved], path


def test_a_state_written_before_outputs_were_recorded_still_loads(tmp_path: Path) -> None:
    """`queue status` reads older tags, whose records hold no `files`."""
    jobs = [job("a", "f")]
    _stopped(tmp_path, jobs, files={"f/a.csv": "partial\n"})
    directory = tmp_path / "runs" / "queue" / "t"
    held = json.loads((directory / "queue.json").read_text(encoding="utf-8"))
    del held["jobs"]["a"]["files"]
    (directory / "queue.json").write_text(json.dumps(held), encoding="utf-8")
    found = load(directory)
    assert found is not None
    assert found.commit == COMMIT[0]
    assert found.jobs["a"].files == {}
