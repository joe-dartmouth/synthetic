"""The queue's guards: the lock, the checkout, the tag's requests, status, power, stop and CLI."""

from __future__ import annotations

import argparse
import io
import logging
import os
import signal
from collections.abc import Collection, Sequence
from pathlib import Path

import pytest

from bko.evaluate import __main__ as entry
from bko.evaluate import queue_runner
from bko.evaluate.errors import EvaluationError
from bko.evaluate.queue import gpu_slots, request
from bko.evaluate.queue_jobs import Job
from bko.evaluate.queue_runner import Machine, run
from bko.evaluate.queue_state import Record, State, save, started_of, tag_directory
from bko.evaluate.scoring import TERMINATING, interrupted_by_termination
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


def _go(
    tmp_path: Path,
    jobs: Sequence[Job],
    *,
    requests: Sequence[tuple[str, str]] = REQUESTS,
    cpus: int = 4,
    **changes: object,
) -> int:
    """Run `jobs` under tag `t` of `tmp_path / "runs"`, bounded by the guard."""
    fake: Machine = machine(**changes)
    return bounded(
        lambda: run(
            "t",
            requests,
            cpus=cpus,
            gpus=0,
            runs_dir=tmp_path / "runs",
            planner=lambda _complete: list(jobs),
            machine=fake,
        )
    )


QUICK = [job("a", "f", ["touch", "f/a.csv"], outputs=["f/a.csv"])]


def test_a_second_runner_is_refused_while_a_job_of_a_killed_runner_lives(tmp_path: Path) -> None:
    gate, ready = fifo(tmp_path / "gate"), tmp_path / "ready"
    jobs = [job("a", "f", ["ready", str(ready), "wait", str(gate)])]
    runner = runner_process(tmp_path, jobs)
    try:
        until(ready.exists, "the job to start")
    finally:
        os.kill(runner.pid, signal.SIGKILL)
        runner.wait(GUARD)
    pid = state(tmp_path / "runs").jobs["a"].pid
    assert pid is not None
    with pytest.raises(EvaluationError, match=f"a {pid}"):
        _go(tmp_path, jobs)
    release(gate)
    until(lambda: gone(pid), "the orphaned job to exit")
    release(gate)
    assert _go(tmp_path, jobs) == 0


def test_a_checkout_at_another_commit_or_dirty_is_refused(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError, match="uncommitted"):
        _go(tmp_path, QUICK, commit=lambda: ("c0ffee", "true"))
    assert _go(tmp_path, QUICK) == 0
    with pytest.raises(EvaluationError, match="runs at c0ffee; this checkout is at beef"):
        _go(tmp_path, QUICK, commit=lambda: ("beef", "false"))
    with pytest.raises(EvaluationError, match="uncommitted"):
        _go(tmp_path, QUICK, commit=lambda: ("unknown", "unknown"))


def test_a_changed_request_list_or_share_for_an_existing_tag_is_refused(tmp_path: Path) -> None:
    assert _go(tmp_path, QUICK) == 0
    with pytest.raises(EvaluationError, match="records requests"):
        _go(tmp_path, QUICK, requests=[*REQUESTS, ("other", "o-1")])
    with pytest.raises(EvaluationError, match="--cpus 4"):
        _go(tmp_path, QUICK, cpus=8)
    with pytest.raises(EvaluationError, match="not the ones the tag t records"):
        _go(tmp_path, [*QUICK, job("b", "g")])


def test_status_marks_a_vanished_job_failed_and_lost(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    pid = os.getpid()
    live = Record("score", "e1", "e1-1", "running", pid, started_of(pid), log="/l/live")
    lost = Record("rows", "e1", "e1-1-rows", "running", pid, "Mon Jan  1 00:00:00 2001")
    done = Record("panel", "e1", "e1-1-panel", "complete", 7, "x", 0, log="/l/done")
    records = {"e1/score": live, "e1/rows": lost, "e1/panel": done}
    directory = tag_directory(runs, "t")
    directory.mkdir(parents=True)
    save(directory, State("t", COMMIT[0], [["e1", "e1-1"]], 4, 0, None, records))
    out = io.StringIO()
    assert entry.main(["queue", "status", "t", "--runs-dir", str(runs)], out=out) == 0
    assert out.getvalue().splitlines() == [
        "job,stage,run,state,pid,started,exit,signal,log",
        f"e1/score,score,e1,running,{pid},{started_of(pid)},,,/l/live",
        f"e1/rows,rows,e1,failed,{pid},Mon Jan  1 00:00:00 2001,,lost,",
        "e1/panel,panel,e1,complete,7,x,0,,/l/done",
    ]


def test_status_of_a_missing_tag_is_refused(tmp_path: Path) -> None:
    out = io.StringIO()
    code = entry.main(["queue", "status", "t", "--runs-dir", str(tmp_path)], out=out)
    assert (code, out.getvalue()) == (2, "")


def test_battery_power_is_refused_and_an_unchecked_reading_proceeds(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="bko.evaluate.queue")
    with pytest.raises(EvaluationError, match="battery"):
        _go(tmp_path, QUICK, power=lambda: True)
    assert not (tmp_path / "runs").exists()
    assert _go(tmp_path, QUICK, power=lambda: None) == 0
    assert "queue power=unchecked" in caplog.messages


def test_a_stop_sends_sigterm_first_and_the_jobs_finally_runs(tmp_path: Path) -> None:
    gate, ready, last = fifo(tmp_path / "gate"), tmp_path / "ready", tmp_path / "finally"
    jobs = [job("a/rows", "f", ["finally", str(last), "ready", str(ready), "wait", str(gate)])]
    runner = runner_process(tmp_path, jobs)
    try:
        until(ready.exists, "the job to start")
        os.kill(runner.pid, signal.SIGTERM)
        code = runner.wait(GUARD)
    finally:
        if runner.poll() is None:
            os.killpg(runner.pid, signal.SIGKILL)
    log = (tmp_path / "runner.log").read_text(encoding="utf-8")
    assert code == 2, log
    assert last.read_text(encoding="utf-8") == "finally\n"
    record = state(tmp_path / "runs").jobs["a/rows"]
    assert (record.state, record.signal) == ("failed", "SIGTERM")
    assert "queue done complete=0 failed=1 skipped=0 refused=0" in log


def test_a_command_under_main_nested_twice_restores_the_handlers_it_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def mine(_number: int, _frame: object) -> None:
        return None

    inside: list[object] = []

    def nested(_args: argparse.Namespace, _context: object, _sink: object) -> int:
        inside.append(signal.getsignal(signal.SIGTERM))
        with interrupted_by_termination():
            inside.append(signal.getsignal(signal.SIGHUP))
        inside.append(signal.getsignal(signal.SIGTERM))
        return 0

    found = {number: signal.getsignal(number) for number in TERMINATING}
    try:
        for number in TERMINATING:
            signal.signal(number, mine)
        monkeypatch.setattr(entry, "_other", nested)
        assert entry.main(["queue", "status", "t"], out=io.StringIO()) == 0
        assert inside == [signal.default_int_handler] * 3
        assert all(signal.getsignal(number) is mine for number in TERMINATING)
    finally:
        for number, handler in found.items():
            signal.signal(number, handler)


def test_queue_run_plans_the_requests_and_runs_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def fake(tag: str, requests: Sequence[tuple[str, str]], **kwargs: object) -> int:
        planner = kwargs.pop("planner")
        seen.update(tag=tag, requests=list(requests), **kwargs)
        seen["jobs"] = planner(frozenset())  # ty: ignore[call-non-callable]
        return 0

    monkeypatch.setattr(queue_runner, "run", fake)
    argv = ["queue", "run", "t", "e23-synthea=e23-1", "--cpus", "2", "--gpus", "0"]
    assert entry.main([*argv, "--runs-dir", str(tmp_path)], out=io.StringIO()) == 0
    assert (seen["tag"], seen["requests"], seen["cpus"], seen["gpus"]) == (
        "t",
        [("e23-synthea", "e23-1")],
        2,
        0,
    )
    assert seen["runs_dir"] == tmp_path.resolve()
    jobs: Collection[Job] = seen["jobs"]  # ty: ignore[invalid-assignment]
    assert all(item.family == "e23-synthea" for item in jobs)


@pytest.mark.parametrize("text", ["e23", "=e23-1", "e23-synthea=", "a=b=c"])
def test_a_malformed_request_is_refused(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        request(text)


@pytest.mark.parametrize("text", ["-1", "x"])
def test_a_malformed_gpu_count_is_refused(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        gpu_slots(text)
    assert gpu_slots("0") == 0


def test_a_tag_that_is_not_one_path_component_is_refused(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError, match="not a queue tag"):
        tag_directory(tmp_path, "../x")
