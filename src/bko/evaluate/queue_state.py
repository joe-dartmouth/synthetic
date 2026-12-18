"""A queue tag's state, its lock, and the stage directories its jobs write in.

A tag lives in `<runs>/queue/<tag>/`: `queue.json` holds the requests, the commit, the cores and
GPU slots, and each job's record, and is replaced atomically on every transition; `lock` is the
file one runner holds an `flock` on and passes to every job, so a live job of a dead runner still
holds it; `stage/` holds each running job's stage directory. A finished stage records each output's
sha256 in `.complete` before its outputs move into the runs root, so a resume finishes a move a
crash cut short and refuses a target that holds other bytes (ADR `tooling/run-queue`).
"""

from __future__ import annotations

import csv
import fcntl
import hashlib
import io
import json
import os
import re
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import tempfile
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Final, Literal

from bko.evaluate.errors import EvaluationError
from bko.evaluate.queue_jobs import Job


SCHEMA: Final = 1
"""The version of `queue.json`'s layout."""

STATE: Final = "queue.json"
"""The state file's name in a tag's directory."""

LOCK: Final = "lock"
"""The lock file's name in a tag's directory."""

COMPLETE: Final = ".complete"
"""The marker a finished stage writes before its outputs move."""

TAG: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*", re.ASCII)
"""A tag: one path component; match it with `fullmatch`."""

type JobState = Literal["queued", "running", "complete", "failed", "skipped", "refused"]
type Planner = Callable[[Collection[str]], list[Job]]

COLUMNS: Final = ("job", "stage", "run", "state", "pid", "started", "exit", "signal", "log")
"""`queue status`'s CSV header."""


@dataclass(slots=True)
class Record:
    """One job's place in the queue.

    Attributes:
        stage: The job's command.
        run: The run it reads.
        folder: Its final folder under the runs root.
        state: Where it stands.
        pid: Its process id while it runs, or the last one.
        started: Its process's start time as `LC_ALL=C ps -o lstart=` prints it.
        exit: Its exit code, or None.
        signal: The signal that ended it, or the signals a stop sent, comma-separated.
        log: Its standard error: in its stage while it runs, under the runs root once complete.
        directory: Its stage directory while it has one.
    """

    stage: str
    run: str
    folder: str
    state: JobState = "queued"
    pid: int | None = None
    started: str | None = None
    exit: int | None = None
    signal: str | None = None
    log: str | None = None
    directory: str | None = None

    def requeue(self) -> None:
        """Clear everything but the job's identity, and queue it."""
        self.state = "queued"
        self.pid = self.started = self.exit = self.signal = self.log = self.directory = None


@dataclass(slots=True)
class State:
    """One tag's state, written to `queue.json`.

    Attributes:
        tag: The tag.
        commit: The commit every job runs at.
        requests: Each requested run and its first folder id.
        cpus: The cores the queue holds.
        gpus: The GPU slots it holds.
        runner: The process id of the runner that last held the lock.
        jobs: Each job's record by id, in plan order.
    """

    tag: str
    commit: str
    requests: list[list[str]]
    cpus: int
    gpus: int
    runner: int | None = None
    jobs: dict[str, Record] = field(default_factory=dict)


def tag_directory(runs_dir: Path, tag: str) -> Path:
    """`<runs_dir>/queue/<tag>`.

    Raises:
        EvaluationError: If `tag` is not one path component of `TAG`.
    """
    if TAG.fullmatch(tag) is None:
        msg = f"{tag!r} is not a queue tag: letters, digits, '.', '_' and '-', one component"
        raise EvaluationError(msg)
    return runs_dir / "queue" / tag


def load(directory: Path) -> State | None:
    """The state in `directory`, or None when it has none.

    Raises:
        EvaluationError: If the file is not this schema's.
    """
    path = directory / STATE
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        msg = f"{path} is not schema {SCHEMA}"
        raise EvaluationError(msg)
    jobs = {name: Record(**record) for name, record in data["jobs"].items()}
    return State(
        data["tag"],
        data["commit"],
        data["requests"],
        data["cpus"],
        data["gpus"],
        data["runner"],
        jobs,
    )


def save(directory: Path, state: State) -> None:
    """Replace `directory`'s state with `state` atomically."""
    data = {"schema": SCHEMA, **asdict(state)}
    _replace(directory / STATE, json.dumps(data, indent=1) + "\n")


def _replace(path: Path, text: str) -> None:
    """Write `text` to a temporary file beside `path`, sync it, and move it onto `path`."""
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        Path(name).replace(path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def checked(
    state: State | None,
    found: tuple[str, str],
    requests: Sequence[tuple[str, str]],
    cpus: int,
    gpus: int,
) -> str:
    """The checkout's HEAD once it is clean, at the tag's commit, and the tag's requests match.

    Raises:
        EvaluationError: Naming what differs.
    """
    head, dirty = found
    if dirty != "false":
        msg = f"the checkout at {head} has uncommitted changes or cannot be read; commit first"
        raise EvaluationError(msg)
    if state is None:
        return head
    if head != state.commit:
        msg = f"the tag {state.tag} runs at {state.commit}; this checkout is at {head}"
        raise EvaluationError(msg)
    asked = ([list(pair) for pair in requests], cpus, gpus)
    if asked != (state.requests, state.cpus, state.gpus):
        msg = (
            f"the tag {state.tag} records requests {state.requests}, --cpus {state.cpus} and"
            f" --gpus {state.gpus}; give the same or a new tag"
        )
        raise EvaluationError(msg)
    return head


def planned(planner: Planner, state: State) -> list[Job]:
    """The planner's jobs given the folders the tag records complete or has marked to commit.

    Raises:
        EvaluationError: If the plan's jobs are not the tag's recorded jobs.
    """
    pending = {
        record.folder
        for record in state.jobs.values()
        if record.state == "complete"
        or (record.directory is not None and finished(Path(record.directory)))
    }
    jobs = planner(pending)
    if state.jobs and [job.id for job in jobs] != list(state.jobs):
        msg = f"the plan's jobs are not the ones the tag {state.tag} records; start a new tag"
        raise EvaluationError(msg)
    for job in jobs:
        state.jobs.setdefault(job.id, Record(job.stage, job.run, job.folder))
    return jobs


def acquire(directory: Path) -> int:
    """Take the tag's lock without waiting and return its descriptor.

    Raises:
        EvaluationError: If a live runner or a live job of a dead one holds it, naming the
            recorded runner and running jobs' process ids.
    """
    descriptor = os.open(directory / LOCK, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(descriptor)
        state = load(directory)
        pids = [] if state is None else _holders(state)
        msg = f"the queue tag {directory.name} is held by a live runner or job; recorded pids: "
        msg += ", ".join(pids) or "none"
        raise EvaluationError(msg) from None
    return descriptor


def _holders(state: State) -> list[str]:
    """The recorded runner and running jobs, as `runner <pid>` and `<job> <pid>`."""
    held = [f"runner {state.runner}"] if state.runner is not None else []
    held += [
        f"{name} {record.pid}" for name, record in state.jobs.items() if record.state == "running"
    ]
    return held


def started_of(pid: int) -> str | None:
    """`pid`'s start time as `LC_ALL=C ps -o lstart= -p <pid>` prints it, or None if it is gone."""
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        ["/bin/ps", "-o", "lstart=", "-p", str(pid)],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        env={**os.environ, "LC_ALL": "C"},
        timeout=30,
        check=False,
    )
    text = result.stdout.strip()
    return text if result.returncode == 0 and text else None


def alive(record: Record) -> bool:
    """Whether `record`'s process still runs: its pid exists and started when recorded."""
    return (
        record.pid is not None
        and record.started is not None
        and started_of(record.pid) == record.started
    )


def status(state: State) -> str:
    """`queue status`'s CSV: one row per job; a `running` job whose process is gone reads lost."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    for name, record in state.jobs.items():
        shown, signal = record.state, record.signal
        if shown == "running" and not alive(record):
            shown, signal = "failed", "lost"
        writer.writerow(
            [
                name,
                record.stage,
                record.run,
                shown,
                *(_blank(value) for value in (record.pid, record.started, record.exit, signal)),
                _blank(record.log),
            ]
        )
    return out.getvalue()


def _blank(value: object) -> str:
    """`value` as text, None as empty."""
    return "" if value is None else str(value)


def digest(path: Path) -> str:
    """`path`'s sha256."""
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def missing(job: Job, directory: Path) -> list[str]:
    """The outputs `job` must leave that its stage `directory` lacks."""
    return [name for name in job.outputs if not (directory / name).is_file()]


def mark_complete(job: Job, directory: Path) -> None:
    """Write the stage's `COMPLETE`: each present output's path relative to it and its sha256."""
    present = [name for name in (*job.outputs, *job.optional) if (directory / name).is_file()]
    files = {name: digest(directory / name) for name in present}
    _replace(directory / COMPLETE, json.dumps({"files": files}, indent=1) + "\n")


def finished(directory: Path) -> bool:
    """Whether the stage `directory` holds `COMPLETE`."""
    return (directory / COMPLETE).is_file()


def commit(job: Job, directory: Path, runs_dir: Path) -> str | None:
    """Move a marked stage's outputs into `runs_dir`; return why it refuses, else None.

    `folder` renames the stage's folder onto an absent target; a target that holds every
    recorded sha256 counts as moved. `files` links each staged file into the existing folder,
    then unlinks the staged name; an existing target counts as linked when it holds the
    recorded sha256. Nothing is overwritten.
    """
    files: Mapping[str, str] = json.loads((directory / COMPLETE).read_text(encoding="utf-8"))[
        "files"
    ]
    if job.commit == "folder":
        staged, target = directory / job.folder, runs_dir / job.folder
        if staged.exists() and not target.exists():
            Path(staged).rename(target)
            return None
        if _holds(runs_dir, files.items()):
            return None
        return f"{target} exists and holds other bytes than the stage's"
    if not (runs_dir / job.folder).is_dir():
        return f"{runs_dir / job.folder} does not exist"
    for name, sha in files.items():
        staged, target = directory / name, runs_dir / name
        if staged.exists():
            try:
                os.link(staged, target)
            except FileExistsError:
                if digest(target) != sha:
                    return f"{target} exists and holds other bytes than the stage's"
            staged.unlink()
        elif not _holds(runs_dir, [(name, sha)]):
            return f"{target} does not hold the stage's bytes"
    return None


def _holds(runs_dir: Path, files: Iterable[tuple[str, str]]) -> bool:
    """Whether each file sits under `runs_dir` with its sha256."""
    return all(
        (runs_dir / name).is_file() and digest(runs_dir / name) == sha for name, sha in files
    )
