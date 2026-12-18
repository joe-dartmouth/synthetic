"""The queue runner over real child processes: chains, failures, outputs, stages and arguments."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from bko.evaluate import queue_runner
from bko.evaluate.queue_jobs import Job
from bko.evaluate.queue_runner import Machine, run
from tests._queue_fixtures import (
    GUARD,
    PROGRAM,
    REQUESTS,
    bounded,
    fifo,
    job,
    job_state,
    machine,
    release,
    started,
    state,
    until,
)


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
    assert (recorded["a"].exit, recorded["a"].signal) == (3, None)
    assert not marks.exists()
    messages = [record.getMessage() for record in caplog.records]
    assert "queue job=b state=skipped after=a" in messages
    assert "queue job=c state=skipped after=a" in messages
    assert "queue done complete=1 failed=1 skipped=2 refused=0" in messages


def test_a_job_that_exits_zero_without_an_output_fails(tmp_path: Path) -> None:
    jobs = [job("a", "f", ["touch", "f/one.csv"], outputs=["f/one.csv", "f/two.csv"])]
    assert _go(tmp_path, jobs) == 2
    record = state(tmp_path / "runs").jobs["a"]
    assert (record.state, record.exit) == ("failed", 0)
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
    thread, result = started(
        lambda: run(
            "t", REQUESTS, cpus=4, gpus=0, runs_dir=runs, planner=lambda _c: jobs, machine=fake
        )
    )
    until(lambda: job_state(runs, "b/score") == "complete", "the second slice to complete")
    assert job_state(runs, "a/score") == "running"
    assert job_state(runs, "w/merge") == "queued"
    assert not marks.exists()
    release(gate)
    thread.join(GUARD)
    assert result == [0]
    assert marks.read_text(encoding="utf-8") == "ran\n"


def test_a_jobs_working_directory_is_its_stage_without_sys_path_and_with_the_thread_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SECRET", "credential")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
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
        "SECRET": None,
    }


def test_argv_is_a_list_after_the_module_and_shell_is_never_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = subprocess.Popen
    calls: list[tuple[object, dict[str, object]]] = []

    def spy(args: list[str], **kwargs: object) -> object:
        if args[0] != sys.executable:
            return real(args, **kwargs)  # ty: ignore[no-matching-overload]
        calls.append((args, kwargs))
        faked = [*PROGRAM, *args[len(queue_runner.PROGRAM) :]]
        return real(faked, **kwargs)  # ty: ignore[no-matching-overload]

    monkeypatch.setattr(queue_runner.subprocess, "Popen", spy)
    jobs = [job("a", "f", ["touch", "f/x.csv"], outputs=["f/x.csv"])]
    assert _go(tmp_path, jobs, program=queue_runner.PROGRAM) == 0
    [(args, kwargs)] = calls
    assert args == [sys.executable, "-P", "-m", "bko.evaluate", "touch", "f/x.csv"]
    assert isinstance(args, list)
    assert "shell" not in kwargs
    assert Path(str(kwargs["cwd"])).parent == tmp_path / "runs" / "queue" / "t" / "stage"
    assert kwargs["stdin"] == subprocess.DEVNULL
    assert kwargs["start_new_session"] is True
    assert len(kwargs["pass_fds"]) == 1  # ty: ignore[invalid-argument-type]
