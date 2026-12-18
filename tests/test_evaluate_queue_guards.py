"""The queue's guards: the lock, the checkout, the tag's requests, status, power and CLI."""

from __future__ import annotations

import argparse
import io
import logging
import os
import re
import signal
import subprocess
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import pytest

from bko.evaluate import __main__ as entry
from bko.evaluate import fit_log, queue_runner, queue_state
from bko.evaluate.errors import EvaluationError
from bko.evaluate.queue import gpu_slots, request
from bko.evaluate.queue_admission import Machine
from bko.evaluate.queue_jobs import Job
from bko.evaluate.queue_runner import run
from bko.evaluate.queue_state import (
    STATE,
    Record,
    State,
    alive,
    save,
    started_of,
    tag_directory,
)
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


def _go(
    tmp_path: Path,
    jobs: Sequence[Job],
    *,
    requests: Sequence[tuple[str, str]] = REQUESTS,
    cpus: int = 4,
    data_dir: Path | None = None,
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
            data_dir=data_dir,
        )
    )


QUICK = [job("a", "f", ["touch", "f/a.csv"], outputs=["f/a.csv"])]


def test_a_second_runner_is_refused_while_a_job_of_a_killed_runner_lives(tmp_path: Path) -> None:
    gate, ready = fifo(tmp_path / "gate"), tmp_path / "ready"
    jobs = [job("a", "f", ["ready", str(ready), "wait", str(gate)])]
    runner = runner_process(tmp_path, jobs)
    try:
        until(ready.exists, "the job to start")
        pid = running_pid(tmp_path / "runs", "a")
    finally:
        os.kill(runner.pid, signal.SIGKILL)
        runner.wait(GUARD)
    held = rf"recorded pids: runner {runner.pid} \(gone\), a {pid} \(alive\)$"
    with pytest.raises(EvaluationError, match=held):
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
    with pytest.raises(EvaluationError, match="--data-dir unset"):
        _go(tmp_path, QUICK, data_dir=tmp_path / "data")
    with pytest.raises(EvaluationError, match="not the ones the tag t records"):
        _go(tmp_path, [*QUICK, job("b", "g")])


def test_a_tag_records_its_data_root_resolved_and_refuses_another(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    assert _go(tmp_path, QUICK, data_dir=tmp_path / "data" / ".." / "data") == 0
    assert state(tmp_path / "runs").data == str((tmp_path / "data").resolve())
    assert _go(tmp_path, QUICK, data_dir=tmp_path / "data") == 0
    with pytest.raises(EvaluationError, match=f"--data-dir {re.escape(str(tmp_path.resolve()))}"):
        _go(tmp_path, QUICK, data_dir=tmp_path / "other")
    with pytest.raises(EvaluationError, match="--data-dir"):
        _go(tmp_path, QUICK)


@pytest.mark.parametrize(
    "text",
    ["{", "[]", '{"schema": 1}', '{"schema": 1, "jobs": {"a": {"bogus": 1}}}'],
    ids=["not JSON", "not an object", "missing keys", "a record of another layout"],
)
def test_a_state_that_cannot_be_read_is_refused_naming_its_file(tmp_path: Path, text: str) -> None:
    directory = tag_directory(tmp_path / "runs", "t")
    directory.mkdir(parents=True)
    (directory / STATE).write_text(text, encoding="utf-8")
    with pytest.raises(EvaluationError, match=re.escape(str(directory / STATE))):
        _go(tmp_path, QUICK)


def test_status_marks_a_vanished_job_failed_and_lost(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    pid = os.getpid()
    live = Record("score", "e1", "e1-1", "running", pid, started_of(pid), log="/l/live")
    lost = Record("rows", "e1", "e1-1-rows", "running", pid, "Mon Jan  1 00:00:00 2001")
    done = Record("panel", "e1", "e1-1-panel", "complete", 7, "x", 0, log="/l/done")
    skipped = Record("privacy", "e1", "e1-1", "skipped", reason="after e1/rows, which is failed")
    records = {"e1/score": live, "e1/rows": lost, "e1/panel": done, "e1/privacy": skipped}
    directory = tag_directory(runs, "t")
    directory.mkdir(parents=True)
    save(directory, State("t", COMMIT[0], [["e1", "e1-1"]], 4, 0, None, records))
    out = io.StringIO()
    assert entry.main(["queue", "status", "t", "--runs-dir", str(runs)], out=out) == 0
    assert out.getvalue().splitlines() == [
        "job,stage,run,state,pid,started,exit,signal,log,reason",
        f"e1/score,score,e1,running,{pid},{started_of(pid)},,,/l/live,",
        f"e1/rows,rows,e1,failed,{pid},Mon Jan  1 00:00:00 2001,,lost,,its process is gone",
        "e1/panel,panel,e1,complete,7,x,0,,/l/done,",
        'e1/privacy,privacy,e1,skipped,,,,,,"after e1/rows, which is failed"',
    ]


def test_a_start_time_ps_cannot_give_leaves_the_pids_existence_to_decide(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def slow(*_args: object, **_kwargs: object) -> object:
        raise subprocess.TimeoutExpired("/bin/ps", 30)

    pid = os.getpid()
    recorded = started_of(pid)
    monkeypatch.setattr(queue_state.subprocess, "run", slow)
    assert started_of(pid) is None
    assert alive(Record("score", "e1", "e1-1", "running", pid, recorded))
    assert alive(Record("score", "e1", "e1-1", "running", pid, None))
    assert not alive(Record("score", "e1", "e1-1", "running", 2**22 + 12345, recorded))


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
    assert "queue power=unchecked tag=t" in caplog.messages


@pytest.mark.parametrize(
    "awake",
    [lambda: nullcontext("caffeinate -i -s -w 1"), lambda: fit_log.held_awake("linux")],
    ids=["held", "elsewhere"],
)
def test_the_runner_logs_its_power_and_what_holds_it_awake_before_it_starts(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    awake: Callable[[], AbstractContextManager[str]],
) -> None:
    caplog.set_level(logging.INFO, logger="bko.evaluate.queue")
    assert _go(tmp_path, QUICK, power=lambda: False, awake=awake) == 0
    messages = caplog.messages
    with awake() as held:
        expected = f"queue awake={held} tag=t"
    start = next(i for i, m in enumerate(messages) if m.startswith("queue start "))
    assert messages.index("queue power=mains tag=t") < messages.index(expected) < start


def test_main_and_a_termination_guard_inside_it_restore_the_handlers_they_found(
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
    data = tmp_path / "data"
    argv += ["--runs-dir", str(tmp_path), "--data-dir", str(data)]
    assert entry.main(argv, out=io.StringIO()) == 0
    assert (seen["tag"], seen["requests"], seen["cpus"], seen["gpus"]) == (
        "t",
        [("e23-synthea", "e23-1")],
        2,
        0,
    )
    assert (seen["runs_dir"], seen["data_dir"]) == (tmp_path.resolve(), data)
    jobs: Collection[Job] = seen["jobs"]  # ty: ignore[invalid-assignment]
    assert jobs
    assert all(item.family == "e23-synthea" for item in jobs)
    merges = {"merge", "panel-merge"}
    assert all(
        item.argv[-2:] == ("--data-dir", str(data.absolute()))
        for item in jobs
        if item.stage not in merges
    )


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
