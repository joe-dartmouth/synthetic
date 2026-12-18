"""Stopping a queue: each stopping signal, SIGKILL after the grace, groups and unreaped leaders."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from bko.evaluate.queue_jobs import Job
from bko.evaluate.queue_runner import run
from bko.evaluate.queue_state import load
from bko.evaluate.queue_stop import Running, send
from bko.evaluate.stopping import SIGNALS
from tests._queue_fixtures import (
    GUARD,
    REQUESTS,
    Started,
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


def _started(tmp_path: Path, jobs: Sequence[Job], **changes: object) -> Started:
    """Run `jobs` under tag `t` of `tmp_path / "runs"` on a thread, on a fake machine."""
    fake = machine(**changes)
    return Started(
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


@pytest.mark.parametrize(
    ("number", "cli"),
    [
        (signal.SIGTERM, False),
        (signal.SIGINT, False),
        (signal.SIGHUP, False),
        (signal.SIGTERM, True),
    ],
    ids=["SIGTERM", "SIGINT", "SIGHUP", "SIGTERM through the command line"],
)
def test_a_stop_sends_sigterm_first_and_the_jobs_finally_runs(
    tmp_path: Path, number: signal.Signals, cli: bool
) -> None:
    gate, ready, last = fifo(tmp_path / "gate"), tmp_path / "ready", tmp_path / "finally"
    jobs = [
        job("a/rows", "f", ["finally", str(last), "ready", str(ready), "wait", str(gate)]),
        job("b", "g", needs=["a/rows"]),
        job("c", "h", needs=["a/rows"]),
    ]
    runner = runner_process(tmp_path, jobs, cli=cli)
    try:
        until(ready.exists, "the job to start")
        running_pid(tmp_path / "runs", "a/rows")
        os.kill(runner.pid, number)
        code = runner.wait(GUARD)
    finally:
        if runner.poll() is None:
            os.killpg(runner.pid, signal.SIGKILL)
    log = (tmp_path / "runner.log").read_text(encoding="utf-8")
    assert code == 2, log
    assert last.read_text(encoding="utf-8") == "finally\n"
    record = state(tmp_path / "runs").jobs["a/rows"]
    assert (record.state, record.signal, record.reason) == ("failed", "SIGTERM", "stopped")
    assert any(line.endswith(f"queue stop signal={number.name}") for line in log.splitlines())
    assert "queue done complete=0 failed=1 skipped=0 refused=0 queued=2 stopped=yes" in log


def test_a_job_that_ignores_sigterm_is_killed_after_the_grace_on_the_machines_clock(
    tmp_path: Path,
) -> None:
    gate, ready = fifo(tmp_path / "gate"), tmp_path / "ready"
    jobs = [job("a", "f", ["ignore", "SIGTERM", "ready", str(ready), "wait", str(gate)])]
    stop, offset = threading.Event(), [0.0]

    def sleep(seconds: float) -> None:
        if stop.is_set():
            offset[0] += 3600.0
        time.sleep(seconds)

    runner = _started(
        tmp_path,
        jobs,
        stop=stop,
        grace=3600.0,
        clock=lambda: time.monotonic() + offset[0],
        sleep=sleep,
    )
    until(ready.exists, "the job to start")
    running_pid(tmp_path / "runs", "a")
    stop.set()
    assert runner.result() == 2
    record = state(tmp_path / "runs").jobs["a"]
    assert (record.state, record.exit, record.signal) == ("failed", None, "SIGTERM,SIGKILL")


def test_a_stop_kills_a_jobs_group_after_its_leader_exits(tmp_path: Path) -> None:
    gate, child, ready, last = (
        fifo(tmp_path / "gate"),
        fifo(tmp_path / "child"),
        tmp_path / "ready",
        tmp_path / "finally",
    )
    ops = ["ignore", "SIGTERM", "orphan", str(child), "finally", str(last)]
    jobs = [job("a", "f", [*ops, "ready", str(ready), "wait", str(gate)])]
    stop = threading.Event()
    runner = _started(tmp_path, jobs, stop=stop)
    pid = 0
    try:
        until(ready.exists, "the job to start")
        until((tmp_path / "child.pid").exists, "the job's child to write its pid")
        until(lambda: (tmp_path / "child.pid").read_text(encoding="utf-8") != "", "the pid")
        pid = int((tmp_path / "child.pid").read_text(encoding="utf-8"))
        running_pid(tmp_path / "runs", "a")
        stop.set()
        assert runner.result() == 2
        until(lambda: gone(pid), "the child that ignores SIGTERM to be killed with its group")
    finally:
        if pid and not gone(pid):
            release(child)
    assert state(tmp_path / "runs").jobs["a"].signal == "SIGTERM"


def test_a_signal_to_an_unreaped_leaders_group_is_no_error(tmp_path: Path) -> None:
    process = subprocess.Popen(
        [sys.executable, "-c", "pass"], stdin=subprocess.DEVNULL, start_new_session=True
    )
    os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)
    item = Running(job("a", "f"), process, tmp_path, 0.0)
    send(item, signal.SIGTERM)
    send(item, signal.SIGKILL)
    assert item.sent == ["SIGTERM", "SIGKILL"]
    assert process.wait(GUARD) == 0


def test_a_job_that_exited_before_the_stop_commits_and_the_others_are_stopped(
    tmp_path: Path,
) -> None:
    gate = fifo(tmp_path / "gate")
    jobs = [
        job("a", "f", ["touch", "f/a.csv"], outputs=["f/a.csv"]),
        job("b", "g", ["wait", str(gate)]),
    ]
    stop, runs = threading.Event(), tmp_path / "runs"

    def sleep(seconds: float) -> None:
        found = load(runs / "queue" / "t")
        records = {} if found is None else found.jobs
        if not stop.is_set() and all(records[name].state == "running" for name in "ab"):
            pid = records["a"].pid
            assert pid is not None
            os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)
            stop.set()
        time.sleep(seconds)

    assert _started(tmp_path, jobs, stop=stop, sleep=sleep).result() == 2
    recorded = state(runs).jobs
    assert (recorded["a"].state, recorded["b"].state) == ("complete", "failed")
    assert (recorded["b"].signal, recorded["b"].reason) == ("SIGTERM", "stopped")
    assert (runs / "f" / "a.csv").read_text(encoding="utf-8") == "f/a.csv\n"


def test_a_run_on_the_main_thread_restores_the_handlers_it_found(tmp_path: Path) -> None:
    def mine(_number: int, _frame: object) -> None:
        return None

    inside: list[object] = []

    def load() -> float:
        inside.append(signal.getsignal(signal.SIGTERM))
        return 0.0

    found = {number: signal.getsignal(number) for number in SIGNALS}
    try:
        for number in SIGNALS:
            signal.signal(number, mine)
        jobs = [job("a", "f", ["touch", "f/a.csv"], outputs=["f/a.csv"])]
        code = run(
            "t",
            REQUESTS,
            cpus=4,
            gpus=0,
            runs_dir=tmp_path / "runs",
            planner=lambda _complete: jobs,
            machine=machine(load=load),
        )
        assert code == 0
        assert inside
        assert all(handler is not mine for handler in inside)
        assert all(signal.getsignal(number) is mine for number in SIGNALS)
    finally:
        for number, handler in found.items():
            signal.signal(number, handler)
