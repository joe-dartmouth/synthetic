"""The queue runner over real child processes: chains, failures, outputs, stages and arguments.

It also covers a job that cannot start, a commit that fails, a checkout that moves mid-run, and
a job's process group killed once its leader exits.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from bko.evaluate import queue_admission, queue_runner
from bko.evaluate.queue_admission import Machine
from bko.evaluate.queue_jobs import Job
from bko.evaluate.queue_runner import run
from tests._queue_fixtures import (
    PROGRAM,
    REQUESTS,
    Started,
    bounded,
    fifo,
    gone,
    job,
    job_state,
    machine,
    reap,
    release,
    state,
    until,
)


@pytest.fixture
def reaped(tmp_path: Path) -> Iterator[None]:
    """Kill what a test's runners and jobs left, pass or fail."""
    yield
    reap(tmp_path)


pytestmark = pytest.mark.usefixtures("reaped")


def _go(tmp_path: Path, jobs: Sequence[Job], *, gpus: int = 0, **changes: object) -> int:
    """Run `jobs` under tag `t` of `tmp_path / "runs"` at 4 cores, bounded by the guard."""
    fake: Machine = machine(**changes)
    return bounded(
        lambda: run(
            "t",
            REQUESTS,
            cpus=4,
            gpus=gpus,
            runs_dir=tmp_path / "runs",
            planner=lambda _complete: list(jobs),
            machine=fake,
        )
    )


def test_a_chain_runs_to_its_end_and_its_files_sit_at_their_final_paths(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    jobs = [
        job("a", "f", ["touch", "f/scores.csv"], outputs=["f/scores.csv"]),
        job(
            "b",
            "f-rows",
            ["touch", "f-rows/rows.jsonl"],
            outputs=["f-rows/rows.jsonl"],
            needs=["a"],
        ),
        job(
            "c",
            "f",
            ["touch", "f/privacy.csv"],
            outputs=["f/privacy.csv", "f/c.log"],
            needs=["b"],
            commit="files",
        ),
    ]
    assert _go(tmp_path, jobs) == 0
    assert (runs / "f" / "scores.csv").read_text(encoding="utf-8") == "f/scores.csv\n"
    assert (runs / "f" / "a.log").is_file()
    assert (runs / "f-rows" / "rows.jsonl").read_text(encoding="utf-8") == "f-rows/rows.jsonl\n"
    assert (runs / "f" / "privacy.csv").read_text(encoding="utf-8") == "f/privacy.csv\n"
    assert (runs / "f" / "c.log").is_file()
    assert not (runs / "f" / "c.out").exists()
    recorded = state(runs)
    assert {name: record.state for name, record in recorded.jobs.items()} == dict.fromkeys(
        "abc", "complete"
    )
    assert recorded.jobs["a"].log == str(runs / "f" / "a.log")
    assert recorded.jobs["a"].directory is None
    assert list((runs / "queue" / "t" / "stage").iterdir()) == []


def test_a_failed_jobs_dependants_are_skipped_and_independents_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="bko.evaluate.queue")
    marks = tmp_path / "marks"
    jobs = [
        job("a", "f", ["exit", "3"]),
        job("b", "g", ["count", str(marks)], needs=["a"]),
        job("c", "h", ["count", str(marks)], needs=["b"]),
        job("d", "i", ["touch", "i/d.csv"], outputs=["i/d.csv"]),
    ]
    assert _go(tmp_path, jobs) == 2
    recorded = state(tmp_path / "runs").jobs
    assert [recorded[name].state for name in "abcd"] == ["failed", "skipped", "skipped", "complete"]
    assert (recorded["a"].exit, recorded["a"].signal, recorded["a"].reason) == (3, None, None)
    assert recorded["b"].reason == recorded["c"].reason == "after a, which is failed"
    assert not marks.exists()
    messages = [record.getMessage() for record in caplog.records]
    assert "queue job=b state=skipped after=a" in messages
    assert "queue job=c state=skipped after=a" in messages
    assert "queue done complete=1 failed=1 skipped=2 refused=0 queued=0 stopped=no" in messages


def test_a_job_that_exits_zero_without_an_output_fails(tmp_path: Path) -> None:
    jobs = [job("a", "f", ["touch", "f/one.csv"], outputs=["f/one.csv", "f/two.csv"])]
    assert _go(tmp_path, jobs) == 2
    record = state(tmp_path / "runs").jobs["a"]
    assert (record.state, record.exit, record.reason) == ("failed", 0, "missing f/two.csv")
    assert not (tmp_path / "runs" / "f").exists()


def test_an_optional_output_absent_is_not_a_failure(tmp_path: Path) -> None:
    jobs = [
        job("a", "f", ["touch", "f/one.csv"], outputs=["f/one.csv"], optional=["f/fills.jsonl"])
    ]
    assert _go(tmp_path, jobs) == 0
    assert not (tmp_path / "runs" / "f" / "fills.jsonl").exists()


def test_merge_does_not_start_while_a_slice_is_unfinished(tmp_path: Path) -> None:
    runs, gate, marks = tmp_path / "runs", fifo(tmp_path / "gate"), tmp_path / "merged"
    jobs = [
        job("a/score", "s1", ["wait", str(gate)]),
        job("b/score", "s2", ["touch", "s2/scores.csv"]),
        job("w/merge", "w", ["count", str(marks)], needs=["a/score", "b/score"]),
    ]
    fake = machine()
    runner = Started(
        lambda: run(
            "t", REQUESTS, cpus=4, gpus=0, runs_dir=runs, planner=lambda _c: jobs, machine=fake
        )
    )
    until(lambda: job_state(runs, "b/score") == "complete", "the second slice to complete")
    assert job_state(runs, "a/score") == "running"
    assert job_state(runs, "w/merge") == "queued"
    assert not marks.exists()
    release(gate)
    assert runner.result() == 0
    assert marks.read_text(encoding="utf-8") == "ran\n"


def test_a_jobs_working_directory_is_its_stage_without_sys_path_and_with_the_thread_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SECRET", "credential")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "worktree" / "src"))
    jobs = [job("a/privacy", "f", ["probe", "f/probe.json"], outputs=["f/probe.json"])]
    assert _go(tmp_path, jobs) == 0
    probe = json.loads((tmp_path / "runs" / "f" / "probe.json").read_text(encoding="utf-8"))
    stages = (tmp_path / "runs" / "queue" / "t" / "stage").resolve()
    cwd = Path(probe["cwd"]).resolve()
    assert cwd.parent == stages
    assert all(entry not in {"", ".", probe["cwd"]} for entry in probe["path"])
    assert all(Path(entry).resolve() != cwd for entry in probe["path"] if entry)
    assert probe["env"] == {
        "OMP_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "TMPDIR": str(tmp_path),
        "PYTHONPATH": str(tmp_path / "worktree" / "src"),
        "SECRET": None,
    }


def test_a_jobs_argv_follows_the_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = subprocess.Popen
    calls: list[tuple[object, dict[str, object]]] = []

    def spy(args: list[str], **kwargs: object) -> object:
        if args[0] != sys.executable:
            return real(args, **kwargs)  # ty: ignore[no-matching-overload]
        calls.append((args, kwargs))
        faked = [*PROGRAM, *args[len(queue_admission.PROGRAM) :]]
        return real(faked, **kwargs)  # ty: ignore[no-matching-overload]

    monkeypatch.setattr(queue_runner.subprocess, "Popen", spy)
    jobs = [job("a", "f", ["touch", "f/x.csv"], outputs=["f/x.csv"])]
    assert _go(tmp_path, jobs, program=queue_admission.PROGRAM) == 0
    [(args, _kwargs)] = calls
    assert args == [sys.executable, "-P", "-m", "bko.evaluate", "touch", "f/x.csv"]


def test_a_job_that_cannot_start_fails_and_the_queue_goes_on(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="bko.evaluate.queue")
    real = subprocess.Popen

    def refusing(args: list[str], **kwargs: object) -> object:
        if "f/a.csv" in args:
            raise PermissionError(13, "Permission denied", args[0])
        return real(args, **kwargs)  # ty: ignore[no-matching-overload]

    jobs = [
        job("a", "f", ["touch", "f/a.csv"], outputs=["f/a.csv"]),
        job("b", "g", needs=["a"]),
        job("c", "h", ["touch", "h/c.csv"], outputs=["h/c.csv"]),
    ]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(queue_runner.subprocess, "Popen", refusing)
        assert _go(tmp_path, jobs) == 2
    recorded = state(tmp_path / "runs")
    assert [recorded.jobs[name].state for name in "abc"] == ["failed", "skipped", "complete"]
    reason = recorded.jobs["a"].reason
    assert reason is not None
    assert reason.startswith("start failed: [Errno 13] Permission denied")
    assert recorded.jobs["a"].directory is None
    assert list((tmp_path / "runs" / "queue" / "t" / "stage").iterdir()) == []
    assert any(line.startswith("queue job=a state=failed") for line in caplog.messages)


def test_a_commit_that_raises_fails_its_job_and_keeps_the_marked_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: object) -> str | None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(queue_runner, "commit", broken)
    jobs = [job("a", "f", ["touch", "f/a.csv"], outputs=["f/a.csv"]), job("b", "g", needs=["a"])]
    assert _go(tmp_path, jobs) == 2
    recorded = state(tmp_path / "runs").jobs
    assert (recorded["a"].state, recorded["b"].state) == ("failed", "skipped")
    assert recorded["a"].reason == "commit failed: [Errno 28] No space left on device"
    assert recorded["a"].directory is not None
    assert (Path(recorded["a"].directory) / ".complete").is_file()


def test_a_checkout_that_moves_mid_run_refuses_the_jobs_not_yet_started(tmp_path: Path) -> None:
    heads = iter([("c0ffee", "false"), ("c0ffee", "false"), ("beef", "false")])
    jobs = [
        job("a", "f", ["touch", "f/a.csv"], outputs=["f/a.csv"]),
        job("b", "g", ["touch", "g/b.csv"], outputs=["g/b.csv"], needs=["a"]),
        job("c", "h", needs=["b"]),
    ]
    assert _go(tmp_path, jobs, commit=lambda: next(heads, ("beef", "false"))) == 2
    recorded = state(tmp_path / "runs").jobs
    assert [recorded[name].state for name in "abc"] == ["complete", "refused", "skipped"]
    assert recorded["b"].reason == (
        "the checkout is at beef with dirty=false; the tag runs at c0ffee on a clean tree"
    )
    assert not (tmp_path / "runs" / "g").exists()


def test_a_jobs_process_group_is_killed_once_its_leader_exits(tmp_path: Path) -> None:
    gate = fifo(tmp_path / "gate")
    jobs = [job("a", "f", ["orphan", str(gate), "touch", "f/a.csv"], outputs=["f/a.csv"])]
    try:
        assert _go(tmp_path, jobs) == 0
        until((tmp_path / "gate.pid").exists, "the job's child to write its pid")
        pid = int((tmp_path / "gate.pid").read_text(encoding="utf-8"))
        until(lambda: gone(pid), "the job's child to be killed with its group")
    finally:
        if not gone_or_unset(tmp_path / "gate.pid"):
            release(gate)


def gone_or_unset(path: Path) -> bool:
    """Whether the pid in `path` is gone, or `path` holds none."""
    if not path.exists() or not path.read_text(encoding="utf-8"):
        return True
    return gone(int(path.read_text(encoding="utf-8")))
