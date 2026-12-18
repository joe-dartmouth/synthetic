"""Run a queue tag's jobs: admit each when the machine has room, stage it, and commit its outputs.

`run` takes the tag's lock, checks the checkout, the power and the tag's recorded requests, plans
the jobs through the injected planner, finishes or discards what a stopped runner left, and runs
every job to its end. A job is `PROGRAM` and its argument list, never a shell, run in its own
session in a stage directory with the lock's descriptor; on exit 0 with every output present its
stage is marked, committed into the runs root, recorded complete and removed. A failed job's
dependants are skipped. SIGTERM, SIGINT or SIGHUP stops the running jobs' process groups, SIGTERM
first and SIGKILL after `GRACE_SECONDS` (ADR `tooling/run-queue`).
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import signal
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

from bko.core import versions
from bko.core.child import THREADS, child_environment
from bko.evaluate import fit_log, launch
from bko.evaluate.errors import EvaluationError
from bko.evaluate.queue_jobs import Job
from bko.evaluate.queue_state import (
    Planner,
    Record,
    State,
    acquire,
    checked,
    commit,
    finished,
    load,
    mark_complete,
    missing,
    planned,
    save,
    started_of,
    tag_directory,
)


logger = logging.getLogger("bko.evaluate.queue")

PROGRAM: Final = (sys.executable, "-P", "-m", "bko.evaluate")
"""What every job's argument list follows; `-P` keeps the stage out of `sys.path`."""

TICK_SECONDS: Final = 5
"""How often admission is checked when no job has exited."""

RAMP_SECONDS: Final = 180
"""How long a started job counts at its declared weight beside the load average."""

OVERCOMMIT: Final = 2
"""The running jobs' declared weight stays at or below this many times `--cpus`."""

GRACE_SECONDS: Final = 30
"""How long a stop waits after SIGTERM before SIGKILL."""

POLL_SECONDS: Final = 0.05
"""How often the runner looks for an exited job."""

PASSED: Final = ("TMPDIR", "JAVA_HOME")
"""The variables a job gets from the runner's environment when set, beside `THREADS`."""

STOPPING: Final = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
"""The signals that stop the runner."""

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
        clock: Seconds, for the recent-starts window and job durations.
        grace: Seconds a stop waits after SIGTERM.
        stop: Set to stop the run; the stopping signals set it on the main thread.
    """

    program: Sequence[str] = PROGRAM
    commit: Callable[[], tuple[str, str]] = versions.commit
    power: Callable[[], bool | None] = launch.on_battery
    awake: Callable[[], AbstractContextManager[str]] = fit_log.held_awake
    load: Callable[[], float] = _load
    clock: Callable[[], float] = time.monotonic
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


def run(
    tag: str,
    requests: Sequence[tuple[str, str]],
    *,
    cpus: int,
    gpus: int,
    runs_dir: Path,
    planner: Planner,
    machine: Machine | None = None,
) -> int:
    """Run the tag's jobs to their end, or resume it; 0 when every job is complete, else 2.

    Raises:
        EvaluationError: On battery, if the lock is held, the checkout is dirty or at another
            commit than the tag's, the tag records other requests, cores or GPU slots, or the
            planner refuses.
    """
    machine = machine or Machine()
    battery = machine.power()
    if battery:
        msg = "the machine runs on battery power; connect it to power and run the queue again"
        raise EvaluationError(msg)
    if battery is None:
        logger.info("queue power=unchecked")
    directory = tag_directory(runs_dir, tag)
    (directory / "stage").mkdir(parents=True, exist_ok=True)
    lock = acquire(directory)
    try:
        state = load(directory)
        head = checked(state, machine.commit(), requests, cpus, gpus)
        state = state or State(tag, head, [list(pair) for pair in requests], cpus, gpus)
        jobs = planned(planner, state)
        runner = _Runner(state, jobs, runs_dir, directory, lock, machine)
        runner.recover()
        with machine.awake():
            return runner.loop()
    finally:
        os.close(lock)


@dataclass(slots=True)
class _Running:
    """A started job: its process, stage, start time on the clock, and the signals a stop sent."""

    job: Job
    process: subprocess.Popen[bytes]
    directory: Path
    since: float
    sent: list[str] = field(default_factory=list)


class _Runner:
    """One run of a tag's jobs under its lock."""

    def __init__(
        self,
        state: State,
        jobs: list[Job],
        runs_dir: Path,
        directory: Path,
        lock: int,
        machine: Machine,
    ) -> None:
        """Hold the state, the plan, the roots, the lock's descriptor and the machine."""
        self.state, self.jobs, self.runs_dir = state, jobs, runs_dir
        self.directory, self.lock, self.machine = directory, lock, machine
        self.running: dict[str, _Running] = {}
        self.free_gpus = state.gpus
        self.exited = True

    def _save(self) -> None:
        save(self.directory, self.state)

    def recover(self) -> None:
        """Finish each marked stage's commit, discard each unmarked one, and requeue the rest."""
        marked: list[tuple[Job, Record, Path]] = []
        for job in self.jobs:
            record = self.state.jobs[job.id]
            if record.state == "complete":
                continue
            stage = Path(record.directory) if record.directory is not None else None
            if stage is not None and stage.is_dir() and finished(stage):
                marked.append((job, record, stage))
                continue
            if stage is not None:
                shutil.rmtree(stage, ignore_errors=True)
            record.requeue()
        for job, record, stage in marked:
            self._committed(job, record, stage, commit(job, stage, self.runs_dir), None)
        kept = {record.directory for record in self.state.jobs.values()}
        for orphan in (self.directory / "stage").iterdir():
            if str(orphan) not in kept:
                shutil.rmtree(orphan, ignore_errors=True)
        self.state.runner = os.getpid()
        self._save()

    def loop(self) -> int:
        """Admit, start and finish jobs until none runs; 0 when every job is complete, else 2."""
        state = self.state
        logger.info(
            "queue start tag=%s commit=%s jobs=%d cpus=%d gpus=%d",
            state.tag,
            state.commit,
            len(self.jobs),
            state.cpus,
            state.gpus,
        )
        for job in self.jobs:
            if state.jobs[job.id].state == "queued" and job.gpu > state.gpus:
                reason = f"needs {job.gpu} GPU slots and the queue holds {state.gpus}"
                self._refuse(job, state.jobs[job.id], reason)
        with self._stopping():
            try:
                self._run()
            finally:
                if self.running:
                    self._halt()
        counts = {
            name: sum(record.state == name for record in state.jobs.values())
            for name in ("complete", "failed", "skipped", "refused")
        }
        logger.info(
            "queue done complete=%(complete)d failed=%(failed)d skipped=%(skipped)d"
            " refused=%(refused)d",
            counts,
        )
        return 0 if counts["complete"] == len(state.jobs) else 2

    @contextlib.contextmanager
    def _stopping(self) -> Generator[None]:
        """Set the stop event on a stopping signal while the body runs, on the main thread."""
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        previous = {
            number: signal.signal(number, lambda *_: self.machine.stop.set()) for number in STOPPING
        }
        try:
            yield
        finally:
            for number, handler in previous.items():
                signal.signal(number, signal.SIG_DFL if handler is None else handler)

    def _run(self) -> None:
        """Poll the running jobs and admit others until none runs or a stop is asked."""
        clock = self.machine.clock
        checked = clock()
        while not self.machine.stop.is_set():
            self._reap()
            if self.exited or clock() - checked >= TICK_SECONDS:
                self.exited = False
                checked = clock()
                self._admit()
            if not self.running:
                break
            time.sleep(POLL_SECONDS)
        if self.machine.stop.is_set():
            self._halt()
            return
        for job in self.jobs:
            record = self.state.jobs[job.id]
            if record.state == "queued":
                self._refuse(job, record, "no admission path while nothing runs")

    def _admit(self) -> None:
        """Start each queued job whose needs are complete and that is admitted, in plan order."""
        records = self.state.jobs
        for job in self.jobs:
            if records[job.id].state != "queued":
                continue
            if any(records[need].state != "complete" for need in job.needs):
                continue
            path = admitted(
                job,
                [(item.job.cpu, item.since) for item in self.running.values()],
                cpus=self.state.cpus,
                free_gpus=self.free_gpus,
                load=self.machine.load,
                now=self.machine.clock(),
            )
            if path is not None:
                self._start(job, path)

    def _start(self, job: Job, path: Admission) -> None:
        """Run `job` in a new stage directory and record it running."""
        stage = Path(tempfile.mkdtemp(dir=self.directory / "stage"))
        (stage / job.folder).mkdir(parents=True)
        extra = dict(THREADS) | {name: os.environ[name] for name in PASSED if name in os.environ}
        with (stage / job.stdout).open("wb") as out, (stage / job.stderr).open("wb") as err:
            process = subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true]
                [*self.machine.program, *job.argv],
                cwd=stage,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=True,
                pass_fds=(self.lock,),
                env=child_environment(extra),
            )
        self.free_gpus -= job.gpu
        self.running[job.id] = _Running(job, process, stage, self.machine.clock())
        record = self.state.jobs[job.id]
        record.state, record.pid = "running", process.pid
        record.started = started_of(process.pid)
        record.log, record.directory = str(stage / job.stderr), str(stage)
        self._save()
        logger.info(
            "queue job=%s state=running stage=%s pid=%d admitted=%s load=%.1f log=%s",
            job.id,
            stage,
            process.pid,
            path,
            self.machine.load(),
            record.log,
        )

    def _reap(self) -> None:
        """Finish each running job that has exited."""
        for name, item in list(self.running.items()):
            code = item.process.poll()
            if code is None:
                continue
            del self.running[name]
            self.free_gpus += item.job.gpu
            self.exited = True
            self._finish(item, code)

    def _finish(self, item: _Running, code: int) -> None:
        """Commit an exit-0 job whose outputs are present; record any other as failed."""
        job, stage = item.job, item.directory
        record = self.state.jobs[job.id]
        record.exit = code if code >= 0 else None
        record.signal = signal.Signals(-code).name if code < 0 else None
        if code == 0:
            lacking = missing(job, stage)
            if not lacking:
                mark_complete(job, stage)
                seconds = self.machine.clock() - item.since
                self._committed(job, record, stage, commit(job, stage, self.runs_dir), seconds)
                return
            logger.error("queue job=%s missing=%s", job.id, ",".join(lacking))
        self._fail(job, record)

    def _committed(
        self, job: Job, record: Record, stage: Path, reason: str | None, seconds: float | None
    ) -> None:
        """Record a marked stage's commit: complete and the stage removed, or refused."""
        if reason is not None:
            self._refuse(job, record, reason)
            return
        record.state, record.log, record.directory = (
            "complete",
            str(self.runs_dir / job.stderr),
            None,
        )
        self._save()
        shutil.rmtree(stage, ignore_errors=True)
        if seconds is None:
            logger.info("queue job=%s state=complete resumed=commit", job.id)
        else:
            logger.info("queue job=%s state=complete seconds=%.1f", job.id, seconds)

    def _fail(self, job: Job, record: Record) -> None:
        """Record `job` failed and skip its dependants."""
        record.state = "failed"
        self._save()
        logger.error(
            "queue job=%s state=failed exit=%s signal=%s log=%s",
            job.id,
            record.exit,
            record.signal,
            record.log,
        )
        self._skip(job.id)

    def _refuse(self, job: Job, record: Record, reason: str) -> None:
        """Record `job` refused for `reason` and skip its dependants."""
        record.state = "refused"
        self._save()
        logger.warning("queue job=%s state=refused reason=%s", job.id, reason)
        self._skip(job.id)

    def _skip(self, root: str) -> None:
        """Skip every queued job that needs `root`, directly or through a skipped job."""
        records = self.state.jobs
        blocked = {root}
        for job in self.jobs:
            if records[job.id].state == "queued" and blocked.intersection(job.needs):
                records[job.id].state = "skipped"
                blocked.add(job.id)
                logger.info("queue job=%s state=skipped after=%s", job.id, root)
        self._save()

    def _halt(self) -> None:
        """SIGTERM every running job's group, SIGKILL what outlives the grace, record each."""
        for item in self.running.values():
            self._signal(item, signal.SIGTERM)
        deadline = time.monotonic() + self.machine.grace
        while time.monotonic() < deadline and any(
            item.process.poll() is None for item in self.running.values()
        ):
            time.sleep(POLL_SECONDS)
        for item in self.running.values():
            if item.process.poll() is None:
                self._signal(item, signal.SIGKILL)
            code = item.process.wait()
            self.free_gpus += item.job.gpu
            record = self.state.jobs[item.job.id]
            record.state = "failed"
            record.exit = code if code >= 0 else None
            record.signal = ",".join(item.sent)
            logger.error(
                "queue job=%s state=failed exit=%s signal=%s log=%s",
                item.job.id,
                record.exit,
                record.signal,
                record.log,
            )
        self.running.clear()
        self._save()

    @staticmethod
    def _signal(item: _Running, number: signal.Signals) -> None:
        """Send `number` to `item`'s process group and record it."""
        with contextlib.suppress(ProcessLookupError):
            os.killpg(item.process.pid, number)
        item.sent.append(number.name)
