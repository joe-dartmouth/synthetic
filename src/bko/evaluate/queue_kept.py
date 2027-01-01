"""What a resumed queue checks of a complete job, and what it keeps of a job it runs again.

A resume compares each complete job's outputs under the runs root with the sha256 its record holds,
and a marked stage's files with its marker's (`damaged`), since the state or the marker can outlive
a power loss that the bytes do not. A marked stage whose marker itself was lost is damaged too. A
damaged job runs again with every job that needs it, directly or through another, whose inputs are
then rebuilt (`requeued`). Before a job runs again its logs (`keep_logs`) and what it committed
(`move_aside`) move into
`<runs>/queue/<tag>/kept/<job>-<n>/`, `n` the first number free and the job's `/` written `.`, so
the cause of a stop is still readable and no earlier attempt's files are replaced (ADR
`tooling/run-queue`).
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Final

from bko.evaluate.errors import EvaluationError
from bko.evaluate.queue_jobs import Job
from bko.evaluate.queue_state import Record, State, digest, finished, recorded, sync


logger = logging.getLogger("bko.evaluate.queue")

KEPT: Final = "kept"
"""The directory of a tag that holds what its requeued jobs left."""


def _fresh(directory: Path, job: Job) -> Path:
    """A new empty directory for one attempt of `job` under the tag's `directory`."""
    root = directory / KEPT
    root.mkdir(exist_ok=True)
    n = 1
    while (path := root / f"{job.id.replace('/', '.')}-{n}").exists():
        n += 1
    path.mkdir()
    sync(root)
    sync(directory)
    return path


def _move(files: Collection[str], source: Path, target: Path) -> None:
    """Move each of `files`, paths relative to `source`, to the same path under `target`.

    Every folder an entry left or joined is then synced, so a power loss after the state is saved
    brings no moved file back.
    """
    changed = {target}
    for name in files:
        parent = (target / name).parent
        parent.mkdir(parents=True, exist_ok=True)
        (source / name).rename(target / name)
        changed |= {(source / name).parent, parent}
        changed |= {above for above in parent.parents if above.is_relative_to(target)}
    for folder in changed:
        sync(folder)


def keep_logs(job: Job, stage: Path, directory: Path) -> None:
    """Move the logs in `stage`, its standard error and every `.log`, under the tag's `directory`.

    Logs the kept path and each file's sha256; a stage with no log keeps nothing.

    Raises:
        OSError: If a log cannot be moved, so the stage is not removed with its log in it.
    """
    found = {stage / job.stderr, *stage.rglob("*.log")}
    logs = sorted(str(path.relative_to(stage)) for path in found if path.is_file())
    if not logs:
        return
    kept = _fresh(directory, job)
    _move(logs, stage, kept)
    logger.info(
        "queue job=%s kept=%s files=%s",
        job.id,
        kept,
        ",".join(f"{name}:{digest(kept / name)}" for name in logs),
    )


def remove(path: Path) -> None:
    """Remove the directory `path`, logging a failure rather than raising it."""
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        logger.warning("queue directory=%s not removed: %s", path, exc)


def damaged(job: Job, files: Mapping[str, str], runs_dir: Path, stage: Path | None = None) -> bool:
    """Whether an output of `job` no longer holds the sha256 recorded for it.

    Logs an error per output that is absent or holds other bytes, else one debug line.

    Args:
        job: The job.
        files: Each output's path relative to `runs_dir` and its recorded sha256.
        runs_dir: The runs root, which holds a complete job's outputs.
        stage: The marked stage of a job not yet complete, which holds the outputs its commit has
            not moved.
    """
    lost = False
    for name, sha in files.items():
        unit = job.folder if job.commit == "folder" else name
        staged = stage is not None and (stage / unit).exists()
        path = (stage if stage is not None and staged else runs_dir) / name
        found = digest(path) if path.is_file() else "missing"
        if found != sha:
            lost = True
            logger.error(
                "queue job=%s damaged file=%s expected=%s found=%s", job.id, name, sha, found
            )
    if not lost:
        logger.debug("queue job=%s outputs checked files=%d", job.id, len(files))
    return lost


def move_aside(job: Job, runs_dir: Path, directory: Path, stage: Path | None = None) -> None:
    """Move what `job` committed out of `runs_dir`, under the tag's `directory`.

    A `folder` job's whole folder moves, other files in it included; a `files` job's own files
    move and the folder stays. With `stage`, the job's marked stage, only what its commit moved or
    linked goes: a target beside a staged original is another writer's. Nothing moves when none is
    there.

    Raises:
        OSError: If one cannot be moved.
    """
    names = [job.folder] if job.commit == "folder" else [*job.outputs, *job.optional]
    held = [
        name
        for name in names
        if (runs_dir / name).exists()
        and (
            stage is None or not (stage / name).exists() or (stage / name).samefile(runs_dir / name)
        )
    ]
    if held:
        kept = _fresh(directory, job)
        _move(held, runs_dir, kept)
        logger.info("queue job=%s outputs kept=%s", job.id, kept)


def requeued(
    jobs: Sequence[Job], state: State, runs_dir: Path, directory: Path
) -> list[tuple[Job, Record, Path]]:
    """Requeue what a resume must run; return each marked stage whose commit it can finish.

    A complete job whose outputs hold, and a marked stage whose files do, are left alone. A
    damaged one, or a stage whose marker's bytes are lost, is requeued, and so is every job that
    needs it, directly or through another: what each committed moves aside, and its stage is
    discarded with its logs kept. Any other job that is not complete is requeued too.

    Args:
        jobs: The tag's jobs in plan order, each after the jobs it needs.
        state: The tag's state, whose records this changes and does not save.
        runs_dir: The runs root.
        directory: The tag's directory.

    Raises:
        OSError: If an output or marker cannot be read, or an output or log moved.
    """
    marked: list[tuple[Job, Record, Path]] = []
    after: dict[str, str] = {}
    for job in jobs:
        record = state.jobs[job.id]
        stage = Path(record.directory) if record.directory is not None else None
        staged = stage if stage is not None and finished(stage) else None
        cause = next((after[need] for need in job.needs if need in after), None)
        if cause is not None:
            after[job.id] = cause
            if record.state != "queued":
                logger.info("queue job=%s reruns after=%s", job.id, cause)
        elif record.state == "complete" or staged is not None:
            files = record.files if staged is None else _marker(job, staged)
            if files is not None and not damaged(job, files, runs_dir, staged):
                if staged is not None:
                    marked.append((job, record, staged))
                continue
            after[job.id] = job.id
        if record.state == "complete" or staged is not None:
            move_aside(job, runs_dir, directory, staged)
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
            keep_logs(job, stage, directory)
            logger.info("queue job=%s discarded directory=%s", job.id, stage)
            remove(stage)
        record.requeue()
    return marked


def _marker(job: Job, stage: Path) -> dict[str, str] | None:
    """The files `stage`'s marker records; None, logged as an error, when its bytes hold none.

    Raises:
        OSError: If the system refuses to read it, since its bytes may be whole.
    """
    try:
        return recorded(stage)
    except EvaluationError as exc:
        logger.error(  # ruff: ignore[error-instead-of-exception]
            "queue job=%s damaged marker: %s", job.id, exc
        )
        return None
