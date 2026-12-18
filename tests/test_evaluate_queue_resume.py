"""Resuming a queue tag: killed runners and jobs, unmarked stages, cut commits and refusals.

It also covers requeued failed and skipped jobs, the orphan sweep, and each commit refusal.
"""

from __future__ import annotations

import json
import logging
import os
import re
import signal
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest

from bko.evaluate.errors import EvaluationError
from bko.evaluate.queue_jobs import Job
from bko.evaluate.queue_runner import run
from bko.evaluate.queue_state import (
    COMPLETE,
    Record,
    State,
    commit,
    finished,
    mark_complete,
    save,
)
from tests._queue_fixtures import (
    COMMIT,
    GUARD,
    REQUESTS,
    bounded,
    fifo,
    gone,
    job,
    machine,
    reap,
    release,
    runner_process,
    running_pid,
    state,
    until,
)


@pytest.fixture
def reaped(tmp_path: Path) -> Iterator[None]:
    """Kill what a test's runners and jobs left, pass or fail."""
    yield
    reap(tmp_path)


pytestmark = pytest.mark.usefixtures("reaped")


class CrashError(Exception):
    """A runner crash injected into a commit."""


def _go(tmp_path: Path, jobs: Sequence[Job]) -> int:
    """Run `jobs` under tag `t` of `tmp_path / "runs"`, bounded by the guard."""
    fake = machine()
    return bounded(
        lambda: run(
            "t",
            REQUESTS,
            cpus=4,
            gpus=0,
            runs_dir=tmp_path / "runs",
            planner=lambda _complete: list(jobs),
            machine=fake,
        )
    )


def _lines(path: Path) -> int:
    """How many lines `path` holds; 0 when it is absent."""
    return len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0


def _stopped(tmp_path: Path, jobs: Sequence[Job], *, files: dict[str, str], at: int = -1) -> Path:
    """A tag whose job `jobs[at]` is recorded running in a stage holding `files`.

    The jobs before it are recorded complete, and those after it queued.
    """
    runs = tmp_path / "runs"
    directory = runs / "queue" / "t"
    stage = directory / "stage" / "left"
    for name, text in files.items():
        (stage / name).parent.mkdir(parents=True, exist_ok=True)
        (stage / name).write_text(text, encoding="utf-8")
    records = {item.id: Record(item.stage, item.run, item.folder) for item in jobs}
    left = records[jobs[at].id]
    left.state, left.pid, left.started, left.directory = "running", 1, "never", str(stage)
    for item in jobs[: at % len(jobs)]:
        records[item.id].state = "complete"
    save(directory, State("t", COMMIT[0], [list(pair) for pair in REQUESTS], 4, 0, None, records))
    return stage


def test_a_killed_runner_and_job_rerun_the_job_and_skip_finished_ones(tmp_path: Path) -> None:
    runs, gate = tmp_path / "runs", fifo(tmp_path / "gate")
    first, second, ready = tmp_path / "first", tmp_path / "second", tmp_path / "ready"
    jobs = [
        job("a", "f", ["count", str(first), "touch", "f/a.csv"], outputs=["f/a.csv"]),
        job(
            "b",
            "g",
            ["count", str(second), "ready", str(ready), "wait", str(gate), "touch", "g/b.csv"],
            outputs=["g/b.csv"],
            needs=["a"],
        ),
    ]
    runner = runner_process(tmp_path, jobs)
    try:
        until(ready.exists, "the second job to start")
        pid = running_pid(runs, "b")
    finally:
        os.kill(runner.pid, signal.SIGKILL)
        runner.wait(GUARD)
    left = state(runs).jobs["b"].directory
    os.killpg(pid, signal.SIGKILL)
    until(lambda: gone(pid), "the orphaned job to exit")
    release(gate)
    assert _go(tmp_path, jobs) == 0
    assert (_lines(first), _lines(second)) == (1, 2)
    assert (runs / "g" / "b.csv").read_text(encoding="utf-8") == "g/b.csv\n"
    assert left is not None
    assert not Path(left).exists()


def test_a_stage_without_its_marker_is_rerun(tmp_path: Path) -> None:
    marks = tmp_path / "marks"
    jobs = [job("a", "f", ["count", str(marks), "touch", "f/a.csv"], outputs=["f/a.csv"])]
    stage = _stopped(tmp_path, jobs, files={"f/a.csv": "stale\n", "f/a.log": "", "f/a.out": ""})
    assert _go(tmp_path, jobs) == 0
    assert _lines(marks) == 1
    assert (tmp_path / "runs" / "f" / "a.csv").read_text(encoding="utf-8") == "f/a.csv\n"
    assert not stage.exists()


def _crash_on(call: int, real: Callable[..., None]) -> Callable[..., None]:
    """`real`, raising `CrashError` on its `call`th call instead."""
    calls = [0]

    def cut(*args: object, **kwargs: object) -> None:
        calls[0] += 1
        if calls[0] == call:
            raise CrashError
        real(*args, **kwargs)

    return cut


@pytest.mark.parametrize(
    ("kind", "outputs", "patched"),
    [
        ("folder", ["f/a.csv"], ("rename", 1)),
        ("files", ["f/a.csv", "f/b.csv"], ("link", 2)),
    ],
)
def test_a_crash_between_the_marker_and_the_commit_finishes_the_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    kind: str,
    outputs: list[str],
    patched: tuple[str, int],
) -> None:
    caplog.set_level(logging.INFO, logger="bko.evaluate.queue")
    runs, marks = tmp_path / "runs", tmp_path / "marks"
    if kind == "files":
        (runs / "f").mkdir(parents=True)
    ops = ["count", str(marks)] + [part for name in outputs for part in ("touch", name)]
    jobs = [job("a", "f", ops, outputs=outputs, commit="folder" if kind == "folder" else "files")]
    name, call = patched
    with monkeypatch.context() as patch:
        patch.setattr(os, name, _crash_on(call, getattr(os, name)))
        with pytest.raises(CrashError):
            _go(tmp_path, jobs)
    record = state(runs).jobs["a"]
    assert record.state == "running"
    assert record.directory is not None
    assert finished(Path(record.directory))
    if kind == "files":
        assert (runs / "f" / "a.csv").is_file()
        assert not (runs / "f" / "b.csv").exists()
    else:
        assert not (runs / "f").exists()
    assert _go(tmp_path, jobs) == 0
    assert _lines(marks) == 1
    for output in outputs:
        assert (runs / output).read_text(encoding="utf-8") == f"{output}\n"
    assert not Path(record.directory).exists()
    assert "queue job=a state=complete resumed=commit" in caplog.messages


def test_a_final_file_with_another_sha256_refuses(tmp_path: Path) -> None:
    runs, marks = tmp_path / "runs", tmp_path / "marks"
    jobs = [
        job("a", "f", ["count", str(marks)], outputs=["f/a.csv"], commit="files"),
        job("b", "g", ["count", str(marks)], needs=["a"]),
    ]
    stage = _stopped(tmp_path, jobs, files={"f/a.csv": "mine\n"}, at=0)
    mark_complete(jobs[0], stage)
    (runs / "f").mkdir()
    (runs / "f" / "a.csv").write_text("theirs\n", encoding="utf-8")
    assert _go(tmp_path, jobs) == 2
    recorded = state(runs).jobs
    assert (recorded["a"].state, recorded["b"].state) == ("refused", "skipped")
    assert (runs / "f" / "a.csv").read_text(encoding="utf-8") == "theirs\n"
    assert (stage / "f" / "a.csv").read_text(encoding="utf-8") == "mine\n"
    assert (stage / COMPLETE).is_file()
    assert not marks.exists()


def test_a_final_folder_that_appeared_from_elsewhere_refuses_and_is_not_overwritten(
    tmp_path: Path,
) -> None:
    runs, marks = tmp_path / "runs", tmp_path / "marks"
    jobs = [
        job("z", "e"),
        job("a", "f", ["count", str(marks)], outputs=["f/a.csv"]),
    ]
    stage = _stopped(tmp_path, jobs, files={"f/a.csv": "mine\n"})
    mark_complete(jobs[-1], stage)
    (runs / "f").mkdir()
    (runs / "f" / "a.csv").write_text("theirs\n", encoding="utf-8")
    assert _go(tmp_path, jobs) == 2
    assert state(runs).jobs["a"].state == "refused"
    assert (runs / "f" / "a.csv").read_text(encoding="utf-8") == "theirs\n"
    assert (stage / "f" / "a.csv").read_text(encoding="utf-8") == "mine\n"
    assert not marks.exists()


def test_failed_and_skipped_jobs_are_requeued_and_logged_on_resume(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="bko.evaluate.queue")
    runs = tmp_path / "runs"
    first = [job("a", "f", ["exit", "4"]), job("b", "g", needs=["a"])]
    assert _go(tmp_path, first) == 2
    assert [state(runs).jobs[name].state for name in "ab"] == ["failed", "skipped"]
    second = [
        job("a", "f", ["touch", "f/a.csv"], outputs=["f/a.csv"]),
        job("b", "g", ["touch", "g/b.csv"], outputs=["g/b.csv"], needs=["a"]),
    ]
    assert _go(tmp_path, second) == 0
    recorded = state(runs).jobs
    assert [(recorded[name].state, recorded[name].reason) for name in "ab"] == [
        ("complete", None),
        ("complete", None),
    ]
    assert "queue job=a requeued from=failed exit=4 signal=None reason=None" in caplog.messages
    assert (
        "queue job=b requeued from=skipped exit=None signal=None reason=after a, which is failed"
        in caplog.messages
    )


def test_a_stage_no_record_names_is_swept_and_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="bko.evaluate.queue")
    jobs = [job("a", "f", ["touch", "f/a.csv"], outputs=["f/a.csv"])]
    stage = _stopped(tmp_path, jobs, files={"f/a.csv": "stale\n"})
    orphan = stage.parent / "orphan"
    (orphan / "f").mkdir(parents=True)
    assert _go(tmp_path, jobs) == 0
    assert not orphan.exists()
    assert f"queue orphan={orphan} removed" in caplog.messages
    assert f"queue job=a discarded directory={stage}" in caplog.messages


def _marked(tmp_path: Path, item: Job, files: dict[str, str]) -> Path:
    """A stage of `item` holding `files`, marked complete."""
    stage = tmp_path / "stage"
    for name, text in files.items():
        (stage / name).parent.mkdir(parents=True, exist_ok=True)
        (stage / name).write_text(text, encoding="utf-8")
    mark_complete(item, stage)
    return stage


def test_a_folder_already_moved_counts_as_moved(tmp_path: Path) -> None:
    item = job("a", "f", outputs=["f/a.csv"])
    stage = _marked(tmp_path, item, {"f/a.csv": "mine\n"})
    (tmp_path / "runs").mkdir()
    (stage / "f").rename(tmp_path / "runs" / "f")
    assert commit(item, stage, tmp_path / "runs") is None


def test_a_folder_gone_from_both_sides_refuses_saying_so(tmp_path: Path) -> None:
    item = job("a", "f", outputs=["f/a.csv"])
    stage = _marked(tmp_path, item, {"f/a.csv": "mine\n"})
    (stage / "f" / "a.csv").unlink()
    (stage / "f").rmdir()
    runs = tmp_path / "runs"
    reason = commit(item, stage, runs)
    assert reason == f"neither the stage's {stage / 'f'} nor {runs / 'f'} exists"


def test_files_into_a_missing_folder_refuse(tmp_path: Path) -> None:
    item = job("a", "f", outputs=["f/a.csv"], commit="files")
    stage = _marked(tmp_path, item, {"f/a.csv": "mine\n"})
    runs = tmp_path / "runs"
    assert commit(item, stage, runs) == f"{runs / 'f'} does not exist"


def test_a_file_gone_from_the_stage_and_absent_from_its_target_refuses(tmp_path: Path) -> None:
    item = job("a", "f", outputs=["f/a.csv"], commit="files")
    stage = _marked(tmp_path, item, {"f/a.csv": "mine\n"})
    (stage / "f" / "a.csv").unlink()
    runs = tmp_path / "runs"
    (runs / "f").mkdir(parents=True)
    assert commit(item, stage, runs) == f"{runs / 'f' / 'a.csv'} does not hold the stage's bytes"


def test_a_marker_that_cannot_be_read_is_refused_naming_it(tmp_path: Path) -> None:
    item = job("a", "f", outputs=["f/a.csv"])
    stage = _marked(tmp_path, item, {"f/a.csv": "mine\n"})
    (stage / COMPLETE).write_text(json.dumps({"other": {}}), encoding="utf-8")
    with pytest.raises(EvaluationError, match=re.escape(str(stage / COMPLETE))):
        commit(item, stage, tmp_path / "runs")


def test_a_state_of_another_schema_is_refused(tmp_path: Path) -> None:
    directory = tmp_path / "runs" / "queue" / "t"
    directory.mkdir(parents=True)
    (directory / "queue.json").write_text(json.dumps({"schema": 0}), encoding="utf-8")
    with pytest.raises(EvaluationError, match="is not schema 1"):
        _go(tmp_path, [job("a", "f")])
