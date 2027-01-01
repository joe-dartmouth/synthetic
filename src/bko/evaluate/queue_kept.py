"""What a resumed queue checks of a complete job, and what it keeps of a job it runs again.

A resume compares each complete job's outputs under the runs root with the sha256 its record holds
(`damaged`), since a power loss can outlive the state that says complete but not the bytes. Before
a job runs again its logs (`keep_logs`), or a complete job's damaged outputs (`move_aside`), move
into `<runs>/queue/<tag>/kept/<job>-<n>/`, `n` the first number free and the job's `/` written `.`,
so the cause of a stop is still readable and no earlier attempt's files are replaced (ADR
`tooling/run-queue`).
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Final

from bko.evaluate.queue_jobs import Job
from bko.evaluate.queue_state import digest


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
    return path


def _move(files: Collection[str], source: Path, target: Path) -> None:
    """Move each of `files`, paths relative to `source`, to the same path under `target`."""
    for name in files:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).rename(target / name)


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


def damaged(job: Job, files: Mapping[str, str], runs_dir: Path) -> bool:
    """Whether an output of the complete `job` under `runs_dir` no longer holds its sha256.

    Logs an error per output that is absent or holds other bytes, else one debug line.

    Args:
        job: The job.
        files: Each output's path relative to `runs_dir` and its sha256 when it was committed.
        runs_dir: The runs root.
    """
    lost = False
    for name, sha in files.items():
        path = runs_dir / name
        found = digest(path) if path.is_file() else "missing"
        if found != sha:
            lost = True
            logger.error(
                "queue job=%s damaged file=%s expected=%s found=%s", job.id, name, sha, found
            )
    if not lost:
        logger.debug("queue job=%s outputs checked files=%d", job.id, len(files))
    return lost


def move_aside(job: Job, files: Collection[str], runs_dir: Path, directory: Path) -> None:
    """Move the complete `job`'s outputs out of `runs_dir`, under the tag's `directory`.

    A `folder` job's whole folder moves, other files in it included; a `files` job's own `files`
    move and the folder stays. Nothing moves when none is there.

    Raises:
        OSError: If one cannot be moved.
    """
    names = [job.folder] if job.commit == "folder" else list(files)
    held = [name for name in names if (runs_dir / name).exists()]
    if held:
        kept = _fresh(directory, job)
        _move(held, runs_dir, kept)
        logger.info("queue job=%s outputs kept=%s", job.id, kept)
