"""What the queue runner reaches outside its tag, and the rule by which it admits a job.

`Machine` holds each outside call the runner makes, so a test injects fakes for the checkout, the
power, the load, the clock and the jobs' program. `admitted` gives the path by which a job starts
beside the running ones: by declared weight, or by the measured load with recent starts counted
at their declared weight, under a cap (ADR `tooling/run-queue`).
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Final, Literal

from bko.core import versions
from bko.evaluate import fit_log, launch
from bko.evaluate.queue_jobs import Job
from bko.evaluate.queue_stop import GRACE_SECONDS


PROGRAM: Final = (sys.executable, "-P", "-m", "bko.evaluate")
"""What every job's argument list follows; `-P` keeps the stage out of `sys.path`."""

RAMP_SECONDS: Final = 180
"""How long a started job counts at its declared weight beside the load average."""

OVERCOMMIT: Final = 2
"""The running jobs' declared weight stays at or below this many times `--cpus`."""

type Admission = Literal["declared", "measured"]


def _load() -> float:
    """The one-minute load average."""
    return os.getloadavg()[0]


@dataclass(frozen=True, slots=True)
class Machine:
    """What the runner reaches outside its tag; tests inject each.

    Attributes:
        program: What each job's argument list follows.
        commit: The checkout's HEAD and whether its tree is dirty.
        power: Whether the machine runs on battery, or None when unchecked.
        awake: Holds the machine awake while the jobs run.
        load: The load average.
        clock: Seconds, for the recent-starts window, job durations and a stop's grace.
        sleep: Waits that many seconds between polls.
        grace: Seconds a stop waits after SIGTERM.
        stop: Set to stop the run; the stopping signals set it on the main thread.
    """

    program: Sequence[str] = PROGRAM
    commit: Callable[[], tuple[str, str]] = versions.commit
    power: Callable[[], bool | None] = launch.on_battery
    awake: Callable[[], AbstractContextManager[str]] = fit_log.held_awake
    load: Callable[[], float] = _load
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    grace: float = GRACE_SECONDS
    stop: threading.Event = field(default_factory=threading.Event)


def admitted(
    job: Job,
    running: Sequence[tuple[int, float]],
    *,
    cpus: int,
    free_gpus: int,
    load: Callable[[], float],
    now: float,
) -> Admission | None:
    """The path by which `job` starts beside `running`, each its weight and start time, or None.

    Declared: the running weights plus `job.cpu` fit `cpus`, or nothing runs. Measured: the load
    plus the weight of jobs started in the last `RAMP_SECONDS` plus `job.cpu` fit `cpus`, and the
    running weights plus `job.cpu` stay within `OVERCOMMIT * cpus`. Either path needs a free GPU
    slot for each the job holds.
    """
    if job.gpu > free_gpus:
        return None
    busy = sum(cpu for cpu, _ in running)
    if not running or busy + job.cpu <= cpus:
        return "declared"
    recent = sum(cpu for cpu, since in running if now - since < RAMP_SECONDS)
    if busy + job.cpu <= OVERCOMMIT * cpus and load() + recent + job.cpu <= cpus:
        return "measured"
    return None
