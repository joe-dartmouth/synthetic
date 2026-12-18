"""Resuming a queue tag: killed runners and jobs, unmarked stages, cut commits and refusals."""

from __future__ import annotations

import logging
import os
import signal
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from bko.evaluate.queue_jobs import Job
from bko.evaluate.queue_runner import run
from bko.evaluate.queue_state import COMPLETE, Record, State, finished, mark_complete, save
from tests._queue_fixtures import (
    COMMIT,
    GUARD,
    REQUESTS,
    bounded,
    fifo,
    gone,
    job,
    machine,
    release,
    runner_process,
    state,
    until,
)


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
    finally:
        os.kill(runner.pid, signal.SIGKILL)
        runner.wait(GUARD)
    pid = state(runs).jobs["b"].pid
    assert pid is not None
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
