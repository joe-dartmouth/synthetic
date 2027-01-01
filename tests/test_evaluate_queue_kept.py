"""What a resume of a queue tag keeps and checks: a requeued job's logs, a complete job's outputs.

The outputs are damaged as a power loss leaves them: truncated, or absent.
`tests/_queue_fixtures.py` holds the fake jobs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Final, Literal

import pytest

from bko.evaluate import queue_kept, queue_state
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
    held |= {"top.log": "top\n", "f/deep/er/x.log": "x\n"}
    stage = _stopped(tmp_path, jobs, files=held)
    assert _go(tmp_path, jobs) == 0
    assert _files(_kept(tmp_path)) == {
        "a-1/f/a.log": b"why\n",
        "a-1/f/fit.log": b"fit\n",
        "a-1/f/deep/er/x.log": b"x\n",
        "a-1/top.log": b"top\n",
    }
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
    """`a` runs again, and so do `b` and `c`, which need it; the next resume runs none."""
    jobs = _family(tmp_path)
    assert _go(tmp_path, jobs) == 0
    runs = tmp_path / "runs"
    whole, other = _files(runs / "f"), _files(runs / "g")
    (runs / "f" / "note.txt").write_text("mine\n", encoding="utf-8")
    found = damage(runs / "f" / "a.csv")
    damaged = _files(runs / "f")
    lines.clear()
    assert _go(tmp_path, jobs) == 0
    assert _ran(tmp_path) == (2, 2, 2)
    assert (_files(runs / "f"), _files(runs / "g")) == (whole, other)
    assert _files(_kept(tmp_path) / "r.a-1" / "f") == damaged
    assert _files(_kept(tmp_path) / "r.c-1" / "g") == other
    errors = [r.getMessage() for r in lines.records if r.levelno == logging.ERROR]
    assert errors == [f"queue job=r/a damaged file=f/a.csv expected={SHA} found={found}"]
    assert [m for m in lines.messages if " reruns after=" in m] == [
        "queue job=r/b reruns after=r/a",
        "queue job=r/c reruns after=r/a",
    ]
    assert f"queue job=r/a outputs kept={_kept(tmp_path) / 'r.a-1'}" in lines.messages
    requeued = "queue job=r/a requeued from=complete exit=0 signal=None reason=None"
    assert requeued in lines.messages
    assert state(runs).jobs["r/a"].files["f/a.csv"] == SHA
    lines.clear()
    assert _go(tmp_path, jobs) == 0
    assert _ran(tmp_path) == (2, 2, 2), "the repeated outputs pass the next resume's check"


type Shape = tuple[str, Literal["folder", "files"], tuple[str, ...], tuple[str, ...]]

SHAPE: Final[dict[str, Shape]] = {
    "score": ("s", "folder", (), ()),
    "rows": ("s-rows", "folder", ("score",), ("s/score.csv",)),
    "panel": ("s-panel", "folder", ("rows",), ("s/score.csv", "s-rows/rows.csv")),
    "truth": ("s", "files", ("rows",), ("s/score.csv", "s-rows/rows.csv")),
    "slice": ("t", "folder", (), ()),
    "merge": ("m", "folder", ("score", "slice"), ("s/score.csv", "t/slice.csv")),
    "family": ("m", "files", ("rows", "merge"), ("s-rows/rows.csv", "m/merge.csv")),
    "other": ("o", "folder", (), ()),
}
"""Each stage's folder, commit, needs and the files it reads, as `queue_jobs` plans a merged run:
`panel` and `truth` need `rows` alone and read `score`'s folder too, `merge` needs both slices'
scores, and `family` needs a `rows` and the merge, whose folder it writes into."""


def _shaped(tmp_path: Path) -> list[Job]:
    """`SHAPE`'s jobs; each fails unless every file it reads is there, and logs when it ran."""
    jobs = []
    for name, (folder, commit, needs, reads) in SHAPE.items():
        ops = ["start", str(tmp_path / f"{name}.times")]
        ops += [part for path in reads for part in ("wait", str(tmp_path / "runs" / path))]
        ops += ["touch", f"{folder}/{name}.csv", "end", str(tmp_path / f"{name}.times")]
        outputs = [f"{folder}/{name}.csv", f"{folder}/r-{name}.log"]
        needed = [f"r/{need}" for need in needs]
        jobs.append(job(f"r/{name}", folder, ops, outputs=outputs, needs=needed, commit=commit))
    return jobs


def _times(tmp_path: Path, name: str) -> list[int]:
    """Each start and end of the job `name`, in turn."""
    lines = (tmp_path / f"{name}.times").read_text(encoding="utf-8").splitlines()
    return [int(line.split()[1]) for line in lines]


@pytest.mark.parametrize(
    ("damaged", "again"),
    [
        ("s/score.csv", ("score", "rows", "panel", "truth", "merge", "family")),
        ("s-rows/rows.csv", ("rows", "panel", "truth", "family")),
        ("s/truth.csv", ("truth",)),
        ("t/slice.csv", ("slice", "merge", "family")),
        ("m/merge.csv", ("merge", "family")),
    ],
    ids=["score", "rows", "reading", "second-slice", "merge"],
)
def test_every_job_that_follows_a_damaged_one_runs_again_after_it(
    tmp_path: Path, lines, damaged: str, again: tuple[str, ...]
) -> None:
    """Through any of `needs`, however far; a job beside or before the damaged one is left alone.

    A reading's files go with the folder they sit in when the job that wrote it runs again too.
    """
    jobs = _shaped(tmp_path)
    assert _go(tmp_path, jobs) == 0
    runs = tmp_path / "runs"
    folders = sorted({folder for folder, *_ in SHAPE.values()})
    whole = {folder: _files(runs / folder) for folder in folders}
    _truncate(runs / damaged)
    lines.clear()
    assert _go(tmp_path, jobs) == 0
    for name, (_, _, needs, _) in SHAPE.items():
        times = _times(tmp_path, name)
        assert len(times) == (4 if name in again else 2), name
        for need in needs:
            assert times[-2] >= _times(tmp_path, need)[-1], f"{name} started before {need} ended"
    assert {folder: _files(runs / folder) for folder in folders} == whole
    assert [m for m in lines.messages if " reruns after=" in m] == [
        f"queue job=r/{name} reruns after=r/{again[0]}" for name in again[1:]
    ]
    kept = _files(_kept(tmp_path))
    beside = {"truth": "score", "family": "merge"}
    went = {name: beside[name] for name in again if beside.get(name) in again}
    for name in again:
        at = went.get(name, name)
        path = f"r.{at}-1/{SHAPE[name][0]}/{name}.csv"
        was_damaged = f"{SHAPE[name][0]}/{name}.csv" == damaged
        assert (kept[path] == b"") is was_damaged, path
    moved = [m for m in lines.messages if " outputs kept=" in m]
    assert len(moved) == len(again) - len(went)
    assert all(record.state == "complete" for record in state(runs).jobs.values())


def test_a_failed_rerun_skips_every_job_that_follows(tmp_path: Path, lines) -> None:
    """None of them stays complete beside an ancestor that is not."""
    jobs = _shaped(tmp_path)
    assert _go(tmp_path, jobs) == 0
    _truncate(tmp_path / "runs" / "s" / "score.csv")
    broken = [job("r/score", "s", ["exit", "3"], outputs=["s/score.csv"]), *jobs[1:]]
    assert _go(tmp_path, broken) == 2
    assert [record.state for record in state(tmp_path / "runs").jobs.values()] == [
        *("failed", "skipped", "skipped", "skipped", "complete", "skipped", "skipped", "complete")
    ]


@pytest.mark.parametrize("names", [("f/r-a.log",), ("f/a.csv", "f/r-a.log")])
def test_every_output_is_checked_and_each_damaged_one_named(
    tmp_path: Path, lines, names: tuple[str, ...]
) -> None:
    jobs = _family(tmp_path)
    assert _go(tmp_path, jobs) == 0
    for name in names:
        (tmp_path / "runs" / name).unlink()
    assert _go(tmp_path, jobs) == 0
    assert _ran(tmp_path) == (2, 2, 2)
    shas = {"f/a.csv": SHA, "f/r-a.log": hashlib.sha256(b"").hexdigest()}
    assert [r.getMessage() for r in lines.records if r.levelno == logging.ERROR] == [
        f"queue job=r/a damaged file={name} expected={shas[name]} found=missing" for name in names
    ]


def test_an_optional_output_is_recorded_when_present_and_checked(tmp_path: Path, lines) -> None:
    """As `score`'s `fills.jsonl`; an optional file that was never written is not missed."""
    ops = ["touch", "f/a.csv", "touch", "f/fills.jsonl"]
    item = job("a", "f", ops, outputs=["f/a.csv"], optional=["f/fills.jsonl", "f/never.jsonl"])
    assert _go(tmp_path, [item]) == 0
    runs = tmp_path / "runs"
    assert set(state(runs).jobs["a"].files) == {"f/a.csv", "f/fills.jsonl"}
    assert _go(tmp_path, [item]) == 0
    assert not _kept(tmp_path).exists()
    _truncate(runs / "f" / "fills.jsonl")
    assert _go(tmp_path, [item]) == 0
    assert (runs / "f" / "fills.jsonl").read_bytes() == b"f/fills.jsonl\n"
    assert (_kept(tmp_path) / "a-1").is_dir()


def test_a_complete_job_with_no_recorded_sha256_is_left_alone(tmp_path: Path, lines) -> None:
    jobs = _family(tmp_path)
    assert _go(tmp_path, jobs) == 0
    runs = tmp_path / "runs"
    found = state(runs)
    found.jobs["r/a"].files = {}
    queue_state.save(runs / "queue" / "t", found)
    _truncate(runs / "f" / "a.csv")
    assert _go(tmp_path, jobs) == 0
    assert _ran(tmp_path) == (1, 1, 1)
    assert not _kept(tmp_path).exists()


def _blocked(tmp_path: Path) -> Path:
    """A file where the kept directory goes, so no move into it can be made."""
    path = _kept(tmp_path)
    path.write_text("", encoding="utf-8")
    return path


def test_outputs_that_cannot_be_moved_stop_the_resume(tmp_path: Path, lines) -> None:
    jobs = _family(tmp_path)
    assert _go(tmp_path, jobs) == 0
    runs = tmp_path / "runs"
    _truncate(runs / "f" / "a.csv")
    before = _files(runs / "f")
    blocked = _blocked(tmp_path)
    with pytest.raises(FileExistsError):
        _go(tmp_path, jobs)
    assert _files(runs / "f") == before
    assert state(runs).jobs["r/a"].state == "complete"
    blocked.unlink()
    assert _go(tmp_path, jobs) == 0
    assert _ran(tmp_path) == (2, 2, 2)


def test_a_log_that_cannot_be_moved_stops_the_resume_and_stays(tmp_path: Path, lines) -> None:
    jobs = [job("a", "f", ["touch", "f/a.csv"], outputs=["f/a.csv"])]
    stage = _stopped(tmp_path, jobs, files={"f/a.log": "why\n"})
    _blocked(tmp_path)
    with pytest.raises(FileExistsError):
        _go(tmp_path, jobs)
    assert (stage / "f" / "a.log").read_bytes() == b"why\n"
    assert state(tmp_path / "runs").jobs["a"].state == "running"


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
        *("failed", "skipped", "skipped")
    ]
    assert recorded["r/a"].files == {}
    assert not (runs / "f").exists()


def _marked(tmp_path: Path, item: Job, *, moved: Sequence[str] = ()) -> Path:
    """Put the complete `item` back in a marked stage, recorded running, as a cut commit leaves it.

    `moved` names the outputs the commit had moved already, or the folder of a `folder` job.
    """
    runs = tmp_path / "runs"
    found = state(runs)
    stage = runs / "queue" / "t" / "stage" / "left"
    (stage / item.folder).mkdir(parents=True)
    for name in item.outputs:
        (stage / name).write_bytes((runs / name).read_bytes())
    queue_state.mark_complete(item, stage)
    if item.commit == "folder":
        shutil.rmtree((stage if moved else runs) / item.folder)
    else:
        for name in item.outputs:
            ((stage if name in moved else runs) / name).unlink()
    record = found.jobs[item.id]
    record.state, record.directory, record.files = "running", str(stage), {}
    queue_state.save(runs / "queue" / "t", found)
    return stage


@pytest.mark.parametrize("moved", [False, True])
def test_a_marked_stage_bound_for_a_damaged_folder_runs_again(
    tmp_path: Path, lines, moved: bool
) -> None:
    """`b` had its marker when `a`'s folder was lost, its one file linked into it or not."""
    jobs = _family(tmp_path)
    assert _go(tmp_path, jobs) == 0
    runs = tmp_path / "runs"
    stage = _marked(tmp_path, jobs[1], moved=["f/b.csv"] if moved else [])
    _truncate(runs / "f" / "a.csv")
    assert _go(tmp_path, jobs) == 0
    assert _ran(tmp_path) == (2, 2, 2)
    assert (runs / "f" / "b.csv").read_bytes() == b"f/b.csv\n"
    assert not stage.exists()
    assert "queue job=r/b reruns after=r/a" in lines.messages


def test_a_dependants_marked_stage_and_its_moved_folder_are_cleared(tmp_path: Path, lines) -> None:
    """`c`'s commit had renamed its folder, intact, when `a` was found damaged."""
    jobs = _family(tmp_path)
    assert _go(tmp_path, jobs) == 0
    _marked(tmp_path, jobs[2], moved=["g"])
    _truncate(tmp_path / "runs" / "f" / "a.csv")
    assert _go(tmp_path, jobs) == 0
    assert _ran(tmp_path) == (2, 2, 2)
    assert _files(_kept(tmp_path) / "r.c-1") == {
        "g/c.csv": b"g/c.csv\n",
        "g/r-c.log": b"",
        "g/r-c.out": b"",
    }


def _two_files(tmp_path: Path, commit: Literal["folder", "files"]) -> Job:
    """A job that writes two files of `f`, which is there for a `files` job."""
    if commit == "files":
        (tmp_path / "runs" / "f").mkdir(parents=True, exist_ok=True)
    ops = ["count", str(tmp_path / "a"), "touch", "f/a.csv", "touch", "f/b.csv"]
    return job("a", "f", ops, outputs=["f/a.csv", "f/b.csv", "f/a.log"], commit=commit)


CUTS: Final = pytest.mark.parametrize(
    ("commit", "moved"),
    [
        ("folder", ()),
        ("folder", ("f",)),
        ("files", ()),
        ("files", ("f/a.csv", "f/b.csv", "f/a.log")),
        ("files", ("f/a.csv",)),
        ("files", ("f/b.csv", "f/a.log")),
    ],
)
"""How far a cut commit of `_two_files` had got: nothing, all or some of it moved."""


@pytest.mark.parametrize("damage", [_truncate, _unlink])
@CUTS
def test_a_marked_stage_whose_bytes_are_lost_is_not_committed(
    tmp_path: Path,
    lines,
    commit: Literal["folder", "files"],
    moved: tuple[str, ...],
    damage: Callable[[Path], str],
) -> None:
    """`f/a.csv` is lost in the stage or, already moved, in the runs root; a second resume rests."""
    item = _two_files(tmp_path, commit)
    assert _go(tmp_path, [item]) == 0
    runs = tmp_path / "runs"
    stage = _marked(tmp_path, item, moved=moved)
    there = {f"f/{name}" for name in _files(runs / "f")} if (runs / "f").exists() else set()
    there -= {"f/a.out"}
    at_target = moved == ("f",) or "f/a.csv" in moved
    found = damage((runs if at_target else stage) / "f" / "a.csv")
    lines.clear()
    assert _go(tmp_path, [item]) == 0
    assert _lines(tmp_path / "a") == 2
    assert (runs / "f" / "a.csv").read_bytes() == b"f/a.csv\n"
    assert f"queue job=a damaged file=f/a.csv expected={SHA} found={found}" in lines.messages
    assert f"queue job=a discarded directory={stage}" in lines.messages
    assert not stage.exists()
    kept = {name.partition("/")[2] for name in _files(_kept(tmp_path))} - {"f/a.out"}
    lost = {"f/a.csv"} if found == "missing" else set()
    assert kept == (there - lost) | {"f/a.log"}, "what had moved, and the log, are kept"
    assert _go(tmp_path, [item]) == 0
    assert _lines(tmp_path / "a") == 2


@pytest.mark.parametrize("moved", [False, True])
def test_an_intact_marked_stage_is_committed_beside_an_unrelated_damaged_job(
    tmp_path: Path, lines, moved: bool
) -> None:
    """`other` follows nothing: its commit is finished, its digests recorded, and it does not rerun.

    A damaged reading, committed file by file, takes no other job with it.
    """
    jobs = _shaped(tmp_path)
    assert _go(tmp_path, jobs) == 0
    runs = tmp_path / "runs"
    recorded = state(runs).jobs["r/other"].files
    assert set(recorded) == {"o/other.csv", "o/r-other.log"}
    _marked(tmp_path, jobs[-1], moved=["o"] if moved else [])
    _truncate(runs / "s" / "truth.csv")
    assert _go(tmp_path, jobs) == 0
    assert "queue job=r/other state=complete resumed=commit" in lines.messages
    assert state(runs).jobs["r/other"].files == recorded
    assert {name: len(_times(tmp_path, name)) for name in SHAPE} == {
        name: 4 if name == "truth" else 2 for name in SHAPE
    }
    _truncate(runs / "o" / "other.csv")
    assert _go(tmp_path, jobs) == 0
    assert len(_times(tmp_path, "other")) == 4, "a commit finished on a resume is checked later"


@CUTS
def test_an_intact_marked_stage_is_committed_without_a_rerun(
    tmp_path: Path, lines, commit: Literal["folder", "files"], moved: tuple[str, ...]
) -> None:
    item = _two_files(tmp_path, commit)
    assert _go(tmp_path, [item]) == 0
    recorded = state(tmp_path / "runs").jobs["a"].files
    stage = _marked(tmp_path, item, moved=moved)
    lines.clear()
    assert _go(tmp_path, [item]) == 0
    assert _lines(tmp_path / "a") == 1
    assert "queue job=a state=complete resumed=commit" in lines.messages
    assert state(tmp_path / "runs").jobs["a"].files == recorded
    assert not [r for r in lines.records if r.levelno >= logging.WARNING]
    assert not stage.exists()
    assert not _kept(tmp_path).exists()


def _spoil(stage: Path, *, zeros: bool) -> str:
    """Leave `stage`'s marker empty, or zeros over its length; return the line a resume logs."""
    marker = stage / queue_state.COMPLETE
    marker.write_bytes(b"\0" * len(marker.read_bytes()) if zeros else b"")
    return f"damaged marker: {marker} cannot be read as a completion marker: JSONDecodeError("


@pytest.mark.parametrize("zeros", [False, True], ids=["empty", "zeros"])
@CUTS
def test_a_marked_stage_whose_marker_is_lost_runs_again(
    tmp_path: Path,
    lines,
    commit: Literal["folder", "files"],
    moved: tuple[str, ...],
    zeros: bool,
) -> None:
    """Nothing says which bytes the stage held, so none is committed, and one resume ends it."""
    item = _two_files(tmp_path, commit)
    assert _go(tmp_path, [item]) == 0
    runs = tmp_path / "runs"
    stage = _marked(tmp_path, item, moved=moved)
    (stage / "fit.log").write_text("fit\n", encoding="utf-8")
    line = _spoil(stage, zeros=zeros)
    lines.clear()
    assert _go(tmp_path, [item]) == 0
    assert _lines(tmp_path / "a") == 2
    errors = [r.getMessage() for r in lines.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert errors[0].startswith(f"queue job=a {line}")
    assert f"queue job=a discarded directory={stage}" in lines.messages
    assert not stage.exists()
    record = state(runs).jobs["a"]
    assert (record.state, record.reason) == ("complete", None)
    assert set(record.files) == set(item.outputs)
    went = {"f/a.csv", "f/b.csv", "f/a.log"} if moved == ("f",) else set(moved)
    kept = {name.partition("/")[2] for name in _files(_kept(tmp_path))} - {"f/a.out"}
    assert kept == went | {"f/a.log", "fit.log"}, "what had moved, and every log, are kept"
    assert _go(tmp_path, [item]) == 0
    assert _lines(tmp_path / "a") == 2


def test_every_job_that_follows_a_lost_marker_runs_again(tmp_path: Path, lines) -> None:
    jobs = _family(tmp_path)
    assert _go(tmp_path, jobs) == 0
    _spoil(_marked(tmp_path, jobs[0], moved=["f"]), zeros=False)
    assert _go(tmp_path, jobs) == 0
    assert _ran(tmp_path) == (2, 2, 2)
    assert [m for m in lines.messages if " reruns after=" in m] == [
        "queue job=r/b reruns after=r/a",
        "queue job=r/c reruns after=r/a",
    ]


def test_a_lost_marker_leaves_anothers_target_alone(tmp_path: Path, lines) -> None:
    item = _two_files(tmp_path, "files")
    assert _go(tmp_path, [item]) == 0
    runs = tmp_path / "runs"
    _spoil(_marked(tmp_path, item), zeros=False)
    (runs / "f" / "a.csv").write_text("theirs\n", encoding="utf-8")
    assert _go(tmp_path, [item]) == 2
    assert (runs / "f" / "a.csv").read_text(encoding="utf-8") == "theirs\n"
    assert state(runs).jobs["a"].state == "refused"


def test_a_marker_the_system_refuses_to_read_stops_the_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its bytes may be whole, so nothing is discarded, and the next resume finishes the commit."""
    item = _two_files(tmp_path, "folder")
    assert _go(tmp_path, [item]) == 0
    stage = _marked(tmp_path, item)
    with monkeypatch.context() as patch:

        def refused(directory: Path) -> dict[str, str]:
            raise PermissionError(13, "Permission denied", str(directory / queue_state.COMPLETE))

        patch.setattr(queue_kept, "recorded", refused)
        with pytest.raises(PermissionError):
            _go(tmp_path, [item])
    assert (stage / "f" / "a.csv").is_file()
    assert state(tmp_path / "runs").jobs["a"].state == "running"
    assert _go(tmp_path, [item]) == 0
    assert _lines(tmp_path / "a") == 1


def test_a_lost_staged_file_leaves_anothers_target_alone(tmp_path: Path, lines) -> None:
    """The target is no link of the staged file, so another writer's bytes stay, refused."""
    item = _two_files(tmp_path, "files")
    assert _go(tmp_path, [item]) == 0
    runs = tmp_path / "runs"
    stage = _marked(tmp_path, item)
    _truncate(stage / "f" / "a.csv")
    (runs / "f" / "a.csv").write_text("theirs\n", encoding="utf-8")
    assert _go(tmp_path, [item]) == 2
    assert (runs / "f" / "a.csv").read_text(encoding="utf-8") == "theirs\n"
    assert state(runs).jobs["a"].state == "refused"


def test_a_lost_staged_file_already_linked_moves_with_its_target(tmp_path: Path, lines) -> None:
    """The crash fell between the link and the unlink, so both names hold the lost bytes."""
    item = _two_files(tmp_path, "files")
    assert _go(tmp_path, [item]) == 0
    runs = tmp_path / "runs"
    stage = _marked(tmp_path, item)
    os.link(stage / "f" / "a.csv", runs / "f" / "a.csv")
    _truncate(stage / "f" / "a.csv")
    assert _go(tmp_path, [item]) == 0
    assert (runs / "f" / "a.csv").read_bytes() == b"f/a.csv\n"
    assert _files(_kept(tmp_path))["a-1/f/a.csv"] == b""


def test_a_refused_job_committed_on_a_resume_holds_no_reason(tmp_path: Path, lines) -> None:
    item = _two_files(tmp_path, "folder")
    assert _go(tmp_path, [item]) == 0
    runs = tmp_path / "runs"
    _marked(tmp_path, item)
    (runs / "f").mkdir()
    (runs / "f" / "theirs.csv").write_text("theirs\n", encoding="utf-8")
    assert _go(tmp_path, [item]) == 2
    assert "holds other bytes" in (state(runs).jobs["a"].reason or "")
    shutil.rmtree(runs / "f")
    assert _go(tmp_path, [item]) == 0
    record = state(runs).jobs["a"]
    assert (record.state, record.reason) == ("complete", None)
    assert _lines(tmp_path / "a") == 1


def test_moves_into_kept_are_synced_before_the_state_is_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each folder an entry left or joined, or the old folder could come back with the old state."""
    jobs = [*_family(tmp_path), job("r/d", "h", ["exit", "3"])]
    assert _go(tmp_path, jobs) == 2
    runs = tmp_path / "runs"
    _truncate(runs / "f" / "b.csv")
    _truncate(runs / "g" / "c.csv")
    real, synced, saves = os.fsync, [], []

    def recorded(descriptor: int) -> None:
        synced.append(os.fstat(descriptor).st_ino)
        real(descriptor)

    def saved(directory: Path, found: queue_state.State) -> None:
        saves.append(list(synced))
        queue_state.save(directory, found)

    left = {path: path.stat().st_ino for path in (runs, runs / "f")}
    monkeypatch.setattr(os, "fsync", recorded)
    monkeypatch.setattr("bko.evaluate.queue_runner.save", saved)
    assert _go(tmp_path, jobs) == 2
    kept = _kept(tmp_path)
    joined = (kept.parent, kept, kept / "r.b-1", kept / "r.b-1" / "f", kept / "r.c-1")
    left |= {path: path.stat().st_ino for path in (*joined, kept / "r.d-1" / "h")}
    assert {path for path, inode in left.items() if inode not in saves[0]} == set()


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


def test_every_folder_made_for_a_deep_log_is_synced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage, real, synced = tmp_path / "stage", os.fsync, []
    (stage / "f" / "deep").mkdir(parents=True)
    (stage / "f" / "deep" / "x.log").write_text("x\n", encoding="utf-8")

    def recorded(descriptor: int) -> None:
        synced.append(os.fstat(descriptor).st_ino)
        real(descriptor)

    monkeypatch.setattr(os, "fsync", recorded)
    queue_kept.keep_logs(job("a", "f"), stage, tmp_path)
    kept = tmp_path / "kept" / "a-1"
    assert (kept / "f" / "deep" / "x.log").is_file()
    for path in (kept, kept / "f", kept / "f" / "deep", stage / "f" / "deep"):
        assert path.stat().st_ino in synced, path


@pytest.mark.parametrize("commit", ["folder", "files"])
def test_a_commit_already_moved_is_synced_before_the_state_says_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commit: Literal["folder", "files"]
) -> None:
    """The crash that cut the commit may have left the move itself unsynced."""
    item = _two_files(tmp_path, commit)
    assert _go(tmp_path, [item]) == 0
    runs = tmp_path / "runs"
    _marked(tmp_path, item, moved=["f"] if commit == "folder" else item.outputs)
    real, synced, saves = os.fsync, [], []

    def recorded(descriptor: int) -> None:
        synced.append(os.fstat(descriptor).st_ino)
        real(descriptor)

    def saved(directory: Path, found: queue_state.State) -> None:
        saves.append(list(synced))
        queue_state.save(directory, found)

    monkeypatch.setattr(os, "fsync", recorded)
    monkeypatch.setattr("bko.evaluate.queue_runner.save", saved)
    assert _go(tmp_path, [item]) == 0
    assert _lines(tmp_path / "a") == 1
    parent = runs if commit == "folder" else runs / "f"
    assert parent.stat().st_ino in saves[0]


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
