"""Queue admission: declared weights, measured load with recent starts, the cap and GPU slots."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from bko.evaluate.queue_admission import OVERCOMMIT, RAMP_SECONDS, admitted
from bko.evaluate.queue_runner import run
from tests._queue_fixtures import (
    REQUESTS,
    Started,
    bounded,
    fifo,
    job,
    job_state,
    machine,
    reap,
    release,
    running_pid,
    state,
    until,
)


NOW = 10_000.0
OLD = NOW - RAMP_SECONDS - 1
"""A start the load average has caught up with."""


@pytest.fixture
def reaped(tmp_path: Path) -> Iterator[None]:
    """Kill what a test's runners and jobs left, pass or fail."""
    yield
    reap(tmp_path)


pytestmark = pytest.mark.usefixtures("reaped")


def _admitted(
    cpu: int, running: list[tuple[int, float]], *, load: float, gpu: int = 0, free: int = 0
) -> str | None:
    """`admitted` for a job of `cpu` cores and `gpu` slots at 4 cores and `free` GPU slots."""
    return admitted(
        job("x", "x", cpu=cpu, gpu=gpu),
        running,
        cpus=4,
        free_gpus=free,
        load=lambda: load,
        now=NOW,
    )


def test_declared_admission_takes_a_job_that_fits_by_weight_or_runs_alone_and_no_other() -> None:
    assert _admitted(2, [(2, NOW)], load=99.0) == "declared"
    assert _admitted(9, [], load=99.0) == "declared"
    assert _admitted(9, [(1, OLD)], load=0.0) is None


def test_a_job_that_does_not_fit_by_weight_starts_when_the_load_shows_room() -> None:
    assert _admitted(1, [(4, OLD)], load=0.0) == "measured"


def test_measurement_does_not_admit_while_recent_starts_fill_the_budget() -> None:
    assert _admitted(1, [(4, NOW - 10)], load=0.0) is None
    assert _admitted(1, [(2, OLD), (2, NOW - 10)], load=1.5) is None


def test_a_start_exactly_the_ramp_ago_no_longer_counts_as_recent() -> None:
    assert _admitted(1, [(4, NOW - RAMP_SECONDS)], load=0.0) == "measured"
    assert _admitted(1, [(4, NOW - RAMP_SECONDS + 1)], load=0.0) is None


def test_measurement_does_not_admit_when_the_load_is_high() -> None:
    assert _admitted(1, [(4, OLD)], load=3.5) is None


def test_measurement_counts_the_jobs_own_weight() -> None:
    assert _admitted(3, [(4, OLD)], load=2.0) is None
    assert _admitted(2, [(4, OLD)], load=2.0) == "measured"


def test_measurement_does_not_admit_past_the_overcommit_cap() -> None:
    full = [(4, OLD)] * OVERCOMMIT
    assert _admitted(1, full, load=0.0) is None
    assert _admitted(1, [(4, OLD), (3, OLD)], load=0.0) == "measured"


def test_a_gpu_job_is_never_admitted_without_a_free_slot() -> None:
    assert _admitted(1, [(4, OLD)], load=0.0, gpu=1, free=0) is None
    assert _admitted(1, [], load=0.0, gpu=1, free=0) is None
    assert _admitted(1, [(4, OLD)], load=0.0, gpu=1, free=1) == "measured"


def test_the_runner_admits_by_measurement_once_the_recent_start_ages(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="bko.evaluate.queue")
    runs, gate, ready = tmp_path / "runs", fifo(tmp_path / "gate"), tmp_path / "ready"
    jobs = [
        job("heavy", "h", ["ready", str(ready), "wait", str(gate)], cpu=4),
        job("light", "l", ["touch", "l/x.csv"], outputs=["l/x.csv"], cpu=1),
    ]
    offset = [0.0]
    fake = machine(clock=lambda: time.monotonic() + offset[0], load=lambda: 0.0)
    runner = Started(
        lambda: run(
            "t", REQUESTS, cpus=4, gpus=0, runs_dir=runs, planner=lambda _c: jobs, machine=fake
        )
    )
    until(ready.exists, "the heavy job to start")
    running_pid(runs, "heavy")
    assert job_state(runs, "light") == "queued"
    offset[0] = RAMP_SECONDS + 1.0
    until(lambda: job_state(runs, "light") == "complete", "the light job to be admitted")
    assert job_state(runs, "heavy") == "running"
    release(gate)
    assert runner.result() == 0
    lines = [message for message in caplog.messages if message.startswith("queue job=light")]
    assert lines[0] == "queue job=light waiting busy=4 load=0.0 free_gpus=0 cpu=1 gpu=0"
    assert sum(" waiting " in line for line in lines) == 1
    [started] = [line for line in lines if " state=running " in line]
    assert " admitted=measured load=0.0 " in started


def test_two_gpu_jobs_with_one_slot_never_overlap(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    gates = {name: fifo(tmp_path / f"gate-{name}") for name in ("g1", "g2")}
    jobs = [
        job(
            name,
            name,
            [
                "start",
                str(tmp_path / f"{name}.interval"),
                "ready",
                str(tmp_path / f"{name}.ready"),
                "wait",
                str(gates[name]),
                "end",
                str(tmp_path / f"{name}.interval"),
            ],
            gpu=1,
        )
        for name in gates
    ]
    fake = machine()
    runner = Started(
        lambda: run(
            "t", REQUESTS, cpus=8, gpus=1, runs_dir=runs, planner=lambda _c: jobs, machine=fake
        )
    )
    until(
        lambda: any((tmp_path / f"{name}.ready").exists() for name in gates), "a GPU job to start"
    )
    [first] = [name for name in gates if (tmp_path / f"{name}.ready").exists()]
    running_pid(runs, first)
    running = [name for name, record in state(runs).jobs.items() if record.state == "running"]
    assert running == [first]
    for gate in gates.values():
        release(gate)
    assert runner.result() == 0
    spans = []
    for name in gates:
        lines = (tmp_path / f"{name}.interval").read_text(encoding="utf-8").split()
        spans.append((int(lines[1]), int(lines[3])))
    first, second = sorted(spans)
    assert first[1] <= second[0]


def test_a_failed_gpu_job_releases_its_slot(tmp_path: Path) -> None:
    jobs = [
        job("g1", "g1", ["exit", "1"], gpu=1),
        job("g2", "g2", ["touch", "g2/x.csv"], outputs=["g2/x.csv"], gpu=1),
    ]
    fake = machine()
    code = bounded(
        lambda: run(
            "t",
            REQUESTS,
            cpus=4,
            gpus=1,
            runs_dir=tmp_path / "runs",
            planner=lambda _c: jobs,
            machine=fake,
        )
    )
    assert code == 2
    recorded = state(tmp_path / "runs").jobs
    assert (recorded["g1"].state, recorded["g2"].state) == ("failed", "complete")


def test_a_gpu_job_without_gpu_slots_is_refused_and_its_dependants_skipped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    jobs = [
        job("g", "g", ["touch", "g/x.csv"], gpu=1),
        job("after", "a", needs=["g"]),
        job("cpu", "c", ["touch", "c/x.csv"], outputs=["c/x.csv"]),
    ]
    fake = machine()
    code = bounded(
        lambda: run(
            "t",
            REQUESTS,
            cpus=4,
            gpus=0,
            runs_dir=tmp_path / "runs",
            planner=lambda _c: jobs,
            machine=fake,
        )
    )
    assert code == 2
    recorded = state(tmp_path / "runs").jobs
    assert [recorded[name].state for name in ("g", "after", "cpu")] == [
        "refused",
        "skipped",
        "complete",
    ]
    assert "queue job=g state=refused reason=needs 1 GPU slots and the queue holds 0" in (
        caplog.messages
    )
