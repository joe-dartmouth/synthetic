"""Run a queue tag's jobs: admit each when the machine has room, stage it, and commit its outputs.

`run` takes the tag's lock, checks the checkout, the power and the tag's recorded requests, plans
the jobs through the injected planner, finishes or discards what a stopped runner left, and runs
every job to its end, admitting each by `queue_admission.admitted`. A job is the machine's
program (`queue_admission.PROGRAM`) and its argument list, never a shell, run in its own
session in a stage directory with the lock's descriptor; before each start the checkout must
still be clean at the tag's commit, or the job is refused. When its leader exits, the job's
process group is killed; on exit 0 with every output present its stage is marked, committed into
the runs root, recorded complete and removed. A resume checks each complete job's outputs and
runs a damaged one again, keeping what it left (`queue_kept`). A failed or refused job's
dependants are skipped, and each record says why in `reason` where its exit code does not.
SIGTERM, SIGINT or SIGHUP stops the running jobs' process groups through `queue_stop` (ADR
`tooling/run-queue`).
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from bko.core.child import THREADS, child_environment
from bko.evaluate.errors import EvaluationError
from bko.evaluate.queue_admission import Admission, Machine, admitted
from bko.evaluate.queue_jobs import Job
from bko.evaluate.queue_kept import damaged, keep_logs, move_aside
from bko.evaluate.queue_state import (
    STATE,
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
    recorded,
    save,
    started_of,
    tag_directory,
)
from bko.evaluate.queue_stop import (
    POLL_SECONDS,
    Running,
    halt,
    kill_group,
    signal_name,
    stopping,
)


logger = logging.getLogger("bko.evaluate.queue")

TICK_SECONDS: Final = 5
"""How often admission is checked when no job has exited."""

PASSED: Final = ("TMPDIR", "JAVA_HOME", "PYTHONPATH")
"""The variables a job gets from the runner's environment when set, beside `THREADS`, `PATH`
and `HOME`; `PYTHONPATH` keeps a frozen worktree's jobs on the code whose commit was checked."""


def run(
    tag: str,
    requests: Sequence[tuple[str, str]],
    *,
    cpus: int,
    gpus: int,
    runs_dir: Path,
    planner: Planner,
    machine: Machine | None = None,
    data_dir: Path | None = None,
) -> int:
    """Run the tag's jobs to their end, or resume it; 0 when every job is complete, else 2.

    `data_dir` is the data root the planner gives every job, recorded resolved in the tag.

    Raises:
        EvaluationError: On battery, if the lock is held, the checkout is dirty or at another
            commit than the tag's, the tag records other requests, cores, GPU slots or data
            root, or the planner refuses.
    """
    machine = machine or Machine()
    battery = machine.power()
    if battery:
        msg = "the machine runs on battery power; connect it to power and run the queue again"
        raise EvaluationError(msg)
    directory = tag_directory(runs_dir, tag)
    (directory / "stage").mkdir(parents=True, exist_ok=True)
    lock = acquire(directory)
    logger.info("queue power=%s tag=%s", "unchecked" if battery is None else "mains", tag)
    try:
        state = load(directory)
        data = str(data_dir.resolve()) if data_dir is not None else None
        head = checked(state, machine.commit(), requests, cpus, gpus, data)
        state = state or State(tag, head, [list(pair) for pair in requests], cpus, gpus, data=data)
        jobs = planned(planner, state)
        runner = _Runner(state, jobs, runs_dir, directory, lock, machine)
        with machine.awake() as awake:
            logger.info("queue awake=%s tag=%s", awake, tag)
            runner.recover()
            return runner.loop()
    finally:
        os.close(lock)


def _remove(path: Path) -> None:
    """Remove the directory `path`, logging a failure rather than raising it."""
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        logger.warning("queue directory=%s not removed: %s", path, exc)


def _seconds(value: float | None) -> str:
    """A duration for a log line, or `none`."""
    return "none" if value is None else f"{value:.1f}"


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
        self.running: dict[str, Running] = {}
        self.free_gpus = state.gpus
        self.exited = True
        self.by: str | None = None
        self.waiting: set[str] = set()

    def _save(self, job: str | None = None) -> None:
        """Write the state; a failure is logged naming the job and the file, then raised."""
        try:
            save(self.directory, self.state)
        except OSError as exc:
            path = self.directory / STATE
            # The traceback follows when it propagates; this line names the job and the file.
            logger.error(  # ruff: ignore[error-instead-of-exception]
                "queue job=%s state not saved to %s: %s", job or "none", path, exc
            )
            raise

    def recover(self) -> None:
        """Finish each marked stage's commit, discard each unmarked one, and requeue the rest.

        A complete job is left alone unless an output is damaged. A `folder` job's folder then
        moves aside whole, so each job that linked a file into it, later in the plan, fails its
        own check, or is discarded when its stage was bound for that folder.
        """
        marked: list[tuple[Job, Record, Path]] = []
        gone: set[str] = set()
        for job in self.jobs:
            record = self.state.jobs[job.id]
            if record.state == "complete":
                if not damaged(job, record.files, self.runs_dir):
                    continue
                move_aside(job, record.files, self.runs_dir, self.directory)
                if job.commit == "folder":
                    gone.add(job.folder)
            stage = Path(record.directory) if record.directory is not None else None
            lost = job.commit == "files" and job.folder in gone
            if stage is not None and stage.is_dir() and finished(stage) and not lost:
                marked.append((job, record, stage))
                continue
            if record.state != "queued":
                logger.info(
                    "queue job=%s requeued from=%s exit=%s signal=%s reason=%s",
                    job.id,
                    record.state,
                    record.exit,
                    record.signal,
                    record.reason,
                )
            if stage is not None:
                keep_logs(job, stage, self.directory)
                logger.info("queue job=%s discarded directory=%s", job.id, stage)
                _remove(stage)
            record.requeue()
        for job, record, stage in marked:
            self._commit(job, record, stage, None)
        kept = {
            Path(record.directory).resolve()
            for record in self.state.jobs.values()
            if record.directory is not None
        }
        for orphan in (self.directory / "stage").iterdir():
            if orphan.resolve() not in kept:
                logger.info("queue orphan=%s removed", orphan)
                _remove(orphan)
        self.state.runner = os.getpid()
        self._save()

    def loop(self) -> int:
        """Admit, start and finish jobs until none runs; 0 when every job is complete, else 2."""
        state = self.state
        logger.info(
            "queue start tag=%s commit=%s jobs=%d cpus=%d gpus=%d runner=%d resumed=%d",
            state.tag,
            state.commit,
            len(self.jobs),
            state.cpus,
            state.gpus,
            os.getpid(),
            sum(record.state == "complete" for record in state.jobs.values()),
        )
        for job in self.jobs:
            if state.jobs[job.id].state == "queued" and job.gpu > state.gpus:
                reason = f"needs {job.gpu} GPU slots and the queue holds {state.gpus}"
                self._refuse(job, state.jobs[job.id], reason)
        with stopping(self._stop):
            try:
                self._run()
            finally:
                if self.running:
                    self._halt()
        counts = {
            name: sum(record.state == name for record in state.jobs.values())
            for name in ("complete", "failed", "skipped", "refused", "queued")
        }
        logger.info(
            "queue done complete=%d failed=%d skipped=%d refused=%d queued=%d stopped=%s",
            counts["complete"],
            counts["failed"],
            counts["skipped"],
            counts["refused"],
            counts["queued"],
            "yes" if self.machine.stop.is_set() else "no",
        )
        return 0 if counts["complete"] == len(state.jobs) else 2

    def _stop(self, name: str) -> None:
        """Record the first stopping signal's `name` and set the stop event."""
        if self.by is None:
            self.by = name
        self.machine.stop.set()

    def _run(self) -> None:
        """Poll the running jobs and admit others until none runs or a stop is asked."""
        clock, stop = self.machine.clock, self.machine.stop
        checked = clock()
        while not stop.is_set():
            self._reap()
            if self.exited or clock() - checked >= TICK_SECONDS:
                self.exited = False
                checked = clock()
                self._admit()
            if not self.running:
                break
            self.machine.sleep(POLL_SECONDS)
        if stop.is_set():
            logger.warning("queue stop signal=%s", self.by or "none")
            self._halt()
            return
        for job in self.jobs:
            record = self.state.jobs[job.id]
            if record.state == "queued":
                reason = (
                    f"no admission path while nothing runs: it needs {job.cpu} cores and"
                    f" {job.gpu} GPU slots; the queue holds {self.state.cpus} cores and"
                    f" {self.free_gpus} free GPU slots"
                )
                self._refuse(job, record, reason)

    def _admit(self) -> None:
        """Start each queued job whose needs are complete and that is admitted, in plan order.

        A job that waits is logged once, the first time it waits, with what kept it out.
        """
        records = self.state.jobs
        for job in self.jobs:
            record = records[job.id]
            if record.state != "queued":
                continue
            if any(records[need].state != "complete" for need in job.needs):
                continue
            running = [(item.job.cpu, item.since) for item in self.running.values()]
            path = admitted(
                job,
                running,
                cpus=self.state.cpus,
                free_gpus=self.free_gpus,
                load=self.machine.load,
                now=self.machine.clock(),
            )
            if path is None:
                if job.id not in self.waiting:
                    self.waiting.add(job.id)
                    logger.info(
                        "queue job=%s waiting busy=%d load=%.1f free_gpus=%d cpu=%d gpu=%d",
                        job.id,
                        sum(cpu for cpu, _ in running),
                        self.machine.load(),
                        self.free_gpus,
                        job.cpu,
                        job.gpu,
                    )
                continue
            moved = self._moved()
            if moved is not None:
                self._refuse(job, record, moved)
                continue
            self._start(job, path)

    def _moved(self) -> str | None:
        """Why the checkout no longer runs the tag's jobs: moved off its commit, or dirty."""
        head, dirty = self.machine.commit()
        if head == self.state.commit and dirty == "false":
            return None
        return (
            f"the checkout is at {head} with dirty={dirty}; the tag runs at {self.state.commit}"
            " on a clean tree"
        )

    def _start(self, job: Job, path: Admission) -> None:
        """Run `job` in a new stage directory and record it running, or failed if it cannot."""
        record = self.state.jobs[job.id]
        extra = dict(THREADS) | {name: os.environ[name] for name in PASSED if name in os.environ}
        stage: Path | None = None
        try:
            stage = Path(tempfile.mkdtemp(dir=self.directory / "stage"))
            (stage / job.folder).mkdir(parents=True)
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
        except OSError as exc:
            if stage is not None:
                _remove(stage)
            self._fail(job, record, f"start failed: {exc}", None)
            return
        self.free_gpus -= job.gpu
        self.running[job.id] = Running(job, process, stage, self.machine.clock())
        record.state, record.pid = "running", process.pid
        record.started = started_of(process.pid)
        record.log, record.directory = str(stage / job.stderr), str(stage)
        self._save(job.id)
        logger.info(
            "queue job=%s state=running directory=%s pid=%d admitted=%s load=%.1f log=%s",
            job.id,
            stage,
            process.pid,
            path,
            self.machine.load(),
            record.log,
        )

    def _reap(self) -> None:
        """Kill each exited job's process group and finish the job."""
        for name, item in list(self.running.items()):
            code = item.process.poll()
            if code is None:
                continue
            kill_group(item.process.pid)
            del self.running[name]
            self.free_gpus += item.job.gpu
            self.exited = True
            self._finish(item, code)

    def _finish(self, item: Running, code: int) -> None:
        """Commit an exit-0 job whose outputs are present; record any other as failed."""
        job, stage = item.job, item.directory
        record = self.state.jobs[job.id]
        seconds = self.machine.clock() - item.since
        record.exit = code if code >= 0 else None
        record.signal = signal_name(code) if code < 0 else None
        if code != 0:
            self._fail(job, record, None, seconds)
            return
        lacking = missing(job, stage)
        if lacking:
            logger.error("queue job=%s missing=%s", job.id, ",".join(lacking))
            self._fail(job, record, f"missing {','.join(lacking)}", seconds)
            return
        try:
            mark_complete(job, stage)
        except OSError as exc:
            self._fail(job, record, f"marker not written: {exc}", seconds)
            return
        self._commit(job, record, stage, seconds)

    def _commit(self, job: Job, record: Record, stage: Path, seconds: float | None) -> None:
        """Commit a marked stage: complete and removed, refused for other bytes, or failed.

        A failed commit keeps the stage and its marker, so a resume tries the moves again.
        """
        try:
            refused = commit(job, stage, self.runs_dir)
            files = recorded(stage)
        except (OSError, EvaluationError) as exc:
            self._fail(job, record, f"commit failed: {exc}", seconds)
            return
        if refused is not None:
            self._refuse(job, record, refused)
            return
        record.state, record.log, record.directory = (
            "complete",
            str(self.runs_dir / job.stderr),
            None,
        )
        record.files = files
        self._save(job.id)
        _remove(stage)
        if seconds is None:
            logger.info("queue job=%s state=complete resumed=commit", job.id)
        else:
            logger.info("queue job=%s state=complete seconds=%.1f", job.id, seconds)

    def _fail(self, job: Job, record: Record, reason: str | None, seconds: float | None) -> None:
        """Record `job` failed for `reason`, after `seconds`, and skip its dependants."""
        record.state, record.reason = "failed", reason
        logger.error(
            "queue job=%s state=failed exit=%s signal=%s seconds=%s reason=%s log=%s",
            job.id,
            record.exit,
            record.signal,
            _seconds(seconds),
            reason,
            record.log,
        )
        self._skip(job.id)
        self._save(job.id)

    def _refuse(self, job: Job, record: Record, reason: str) -> None:
        """Record `job` refused for `reason` and skip its dependants."""
        record.state, record.reason = "refused", reason
        logger.warning("queue job=%s state=refused reason=%s", job.id, reason)
        self._skip(job.id)
        self._save(job.id)

    def _skip(self, root: str) -> None:
        """Skip every queued job that needs `root`, directly or through a skipped job."""
        records = self.state.jobs
        blocked = {root}
        reason = f"after {root}, which is {records[root].state}"
        for job in self.jobs:
            if records[job.id].state == "queued" and blocked.intersection(job.needs):
                records[job.id].state, records[job.id].reason = "skipped", reason
                blocked.add(job.id)
                logger.info("queue job=%s state=skipped after=%s", job.id, root)

    def _halt(self) -> None:
        """Finish what has exited, stop the rest's groups (`queue_stop.halt`) and record each.

        A halted job is recorded failed, reason `stopped`, with the signals the stop sent.
        """
        items: list[Running] = []
        try:
            self._reap()
        finally:
            items = list(self.running.values())
            machine = self.machine
            halt(items, grace=machine.grace, clock=machine.clock, sleep=machine.sleep)
            self.running.clear()
        for item in items:
            self.free_gpus += item.job.gpu
            record = self.state.jobs[item.job.id]
            code = item.process.returncode
            record.state, record.reason = "failed", "stopped"
            record.exit = code if code is not None and code >= 0 else None
            record.signal = ",".join(item.sent)
            logger.warning(
                "queue job=%s state=failed exit=%s signal=%s reason=stopped log=%s",
                item.job.id,
                record.exit,
                record.signal,
                record.log,
            )
        self._save()
