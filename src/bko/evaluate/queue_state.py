"""A queue tag's state, its lock, and the stage directories its jobs write in.

A tag lives in `<runs>/queue/<tag>/`: `queue.json` holds the requests, the commit, the cores and
GPU slots, the data root, and each job's record, and is replaced atomically on every transition;
`lock` is the file one runner holds an `flock` on and passes to every job, so a live job of a dead
runner still holds it; `stage/` holds each running job's stage directory, and `kept/` what a
requeued job left (`queue_kept`). A finished stage records each output's sha256 in `.complete`
before its outputs move into the runs root, so a resume finishes a move a crash cut short and
refuses a target that holds other bytes; the outputs and the folder they move into are synced
before the state says complete, and the job's record then holds each sha256 (ADR
`tooling/run-queue`). A state or marker that cannot be read is an `EvaluationError` naming its
file.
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
from collections.abc import Callable, Collection, Iterable, Sequence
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

COLUMNS: Final = (
    "job",
    "stage",
    "run",
    "state",
    "pid",
    "started",
    "exit",
    "signal",
    "log",
    "reason",
)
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
        reason: Why it is refused, skipped or failed when its exit code does not say, or None.
        files: Each output's path relative to the runs root and its sha256, once complete.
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
    reason: str | None = None
    files: dict[str, str] = field(default_factory=dict)

    def requeue(self) -> None:
        """Clear everything but the job's identity, and queue it."""
        self.state = "queued"
        self.pid = self.started = self.exit = self.signal = self.log = self.directory = None
        self.reason = None
        self.files = {}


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
        data: The resolved data root every job reads, or None for the default.
    """

    tag: str
    commit: str
    requests: list[list[str]]
    cpus: int
    gpus: int
    runner: int | None = None
    jobs: dict[str, Record] = field(default_factory=dict)
    data: str | None = None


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
        EvaluationError: If the file is not JSON of this schema's layout, naming it.
    """
    path = directory / STATE
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        schema = data.get("schema")
        if schema == SCHEMA:
            jobs = {name: Record(**record) for name, record in data["jobs"].items()}
            return State(
                data["tag"],
                data["commit"],
                data["requests"],
                data["cpus"],
                data["gpus"],
                data["runner"],
                jobs,
                data["data"],
            )
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        msg = f"{path} cannot be read as a queue state: {exc!r}"
        raise EvaluationError(msg) from None
    msg = f"{path} is not schema {SCHEMA}"
    raise EvaluationError(msg)


def save(directory: Path, state: State) -> None:
    """Replace `directory`'s state with `state` atomically."""
    data = {"schema": SCHEMA, **asdict(state)}
    _replace(directory / STATE, json.dumps(data, indent=1) + "\n")


def _replace(path: Path, text: str) -> None:
    """Write `text` to a file beside `path`, sync it, move it onto `path`, and sync its folder.

    Raises:
        OSError: As the writes, the move or the syncs.
    """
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
    _sync(path.parent)


def _sync(path: Path) -> None:
    """Sync the file or folder `path` to disk."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def checked(
    state: State | None,
    found: tuple[str, str],
    requests: Sequence[tuple[str, str]],
    cpus: int,
    gpus: int,
    data: str | None,
) -> str:
    """The checkout's HEAD once it is clean, at the tag's commit, and the tag's requests match.

    The requests, cores, GPU slots and data root `data` must be the tag's.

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
    asked = ([list(pair) for pair in requests], cpus, gpus, data)
    if asked != (state.requests, state.cpus, state.gpus, state.data):
        msg = (
            f"the tag {state.tag} records requests {state.requests}, --cpus {state.cpus},"
            f" --gpus {state.gpus} and --data-dir {state.data or 'unset'}; give the same or a"
            " new tag"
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
            recorded runner and running jobs' process ids, each marked alive or gone.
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
    """The recorded runner and running jobs, as `runner <pid> (alive)` and `<job> <pid> (gone)`."""
    held = []
    if state.runner is not None:
        held.append(f"runner {state.runner} ({'alive' if exists(state.runner) else 'gone'})")
    held += [
        f"{name} {record.pid} ({'alive' if alive(record) else 'gone'})"
        for name, record in state.jobs.items()
        if record.state == "running"
    ]
    return held


def started_of(pid: int) -> str | None:
    """`pid`'s start time as `LC_ALL=C ps -o lstart= -p <pid>` prints it.

    None when it is gone or `ps` cannot start, fails or runs past its timeout.
    """
    try:
        result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            ["/bin/ps", "-o", "lstart=", "-p", str(pid)],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            env={**os.environ, "LC_ALL": "C"},
            timeout=30,
            check=False,
        )
    except OSError, subprocess.TimeoutExpired:
        return None
    text = result.stdout.strip()
    return text if result.returncode == 0 and text else None


def exists(pid: int) -> bool:
    """Whether a process `pid` exists, whoever owns it."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def alive(record: Record) -> bool:
    """Whether `record`'s process still runs.

    Its pid must exist and, where both start times can be read, have started when recorded; a
    start time `ps` cannot give leaves the pid's existence to decide.
    """
    if record.pid is None:
        return False
    now = started_of(record.pid)
    if now is None or record.started is None:
        return exists(record.pid)
    return now == record.started


def status(state: State) -> str:
    """`queue status`'s CSV: one row per job.

    A `running` job whose process is gone reads `failed`, signal `lost`, with that reason.
    """
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    for name, record in state.jobs.items():
        shown, signal, reason = record.state, record.signal, record.reason
        if shown == "running" and not alive(record):
            shown, signal, reason = "failed", "lost", "its process is gone"
        writer.writerow(
            [
                name,
                record.stage,
                record.run,
                shown,
                *(_blank(value) for value in (record.pid, record.started, record.exit, signal)),
                _blank(record.log),
                _blank(reason),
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
    """Sync each present output, then write `COMPLETE`: its path in the stage and its sha256."""
    present = [name for name in (*job.outputs, *job.optional) if (directory / name).is_file()]
    files = {name: digest(directory / name) for name in present}
    for path in {directory / name for name in present} | {(directory / n).parent for n in present}:
        _sync(path)
    _replace(directory / COMPLETE, json.dumps({"files": files}, indent=1) + "\n")


def finished(directory: Path) -> bool:
    """Whether the stage `directory` holds `COMPLETE`."""
    return (directory / COMPLETE).is_file()


def recorded(directory: Path) -> dict[str, str]:
    """Each output the stage `directory`'s `COMPLETE` names, with its sha256.

    Raises:
        EvaluationError: If it cannot be read, naming it.
    """
    marker = directory / COMPLETE
    try:
        return dict(json.loads(marker.read_text(encoding="utf-8"))["files"])
    except (ValueError, TypeError, KeyError) as exc:
        msg = f"{marker} cannot be read as a completion marker: {exc!r}"
        raise EvaluationError(msg) from None


def commit(job: Job, directory: Path, runs_dir: Path) -> str | None:
    """Move a marked stage's outputs into `runs_dir`; return why it refuses, else None.

    `folder` renames the stage's folder onto a target it checks is absent first; a target that
    holds every recorded sha256 counts as moved. The check precedes the rename, so an empty
    folder another writer makes between the two is replaced. `files` links each staged file into
    the existing folder, which refuses an existing target for real, then unlinks the staged name;
    an existing target counts as linked when it holds the recorded sha256. The folder the outputs
    moved into is synced before it returns None.

    Raises:
        EvaluationError: As `recorded`.
    """
    files = recorded(directory)
    if job.commit == "folder":
        staged, target = directory / job.folder, runs_dir / job.folder
        if staged.exists() and not target.exists():
            staged.rename(target)
            _sync(runs_dir)
            return None
        if _holds(runs_dir, files.items()):
            _sync(runs_dir)
            return None
        if not staged.exists() and not target.exists():
            return f"neither the stage's {staged} nor {target} exists"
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
    _sync(runs_dir / job.folder)
    return None


def _holds(runs_dir: Path, files: Iterable[tuple[str, str]]) -> bool:
    """Whether each file sits under `runs_dir` with its sha256."""
    return all(
        (runs_dir / name).is_file() and digest(runs_dir / name) == sha for name, sha in files
    )
