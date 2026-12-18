"""The fills `score --fills` keeps, and the arms a reader answers from a stored fill.

`FillsFile` keeps each kept arm's fill of a `score` run as the run draws it, one line per fill in
the `rows` store's fill-line format (`bko.evaluate.rows`), under a header whose `role` is `fills`.
`read_fills` reads it back, bound to a run, data digest and frame. `StoredBaseline` answers a
baseline arm from a store with no generator run, and `KeptOrDrawn` answers a kept arm from its
kept fills, drawing only a fill they lack. ADR `research/rebuilt-rows-store` holds the format,
which arms are kept and how `rows` reads them.
"""

from __future__ import annotations

import hashlib
import logging
import os
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Final, Self

import pandas as pd

from bko.baselines import bench
from bko.baselines.fills import CURRENT_FILL
from bko.baselines.methods import Runner
from bko.baselines.records import Baseline, unit_weights
from bko.baselines.request import Method, Request
from bko.evaluate.errors import EvaluationError, IdentityError
from bko.evaluate.experiment import PRIOR_SHIFT_ARM, REAL_ARM
from bko.evaluate.filling import Logged
from bko.evaluate.parallel_attempts import ReplayError
from bko.evaluate.rows import RowsFile
from bko.evaluate.rows_read import SCHEMA, Rows, RowsLine, frame_of, read_rows
from bko.evaluate.run_folder import BKO, KEPT_FILLS, SCORES_LOG, Folder, base, fill_key
from bko.evaluate.shared import logged_params


logger = logging.getLogger("bko.evaluate")

ROLE: Final = "fills"
"""The `role` a fills file's header names."""

REGENERATED: Final = frozenset({Method.NONE.value, Method.CLASS_WEIGHT.value, PRIOR_SHIFT_ARM})
"""The arms `panel` runs again: each adds no rows and reaches the model, if at all, through its
weights or its params, which a store does not hold."""


def kept_arm(name: str) -> bool:
    """Whether `score --fills` keeps the fill of the `arm` line's arm `name`.

    A replica fill's arm is its arm's name with `REPLICA`; the arm, less that suffix, is kept
    unless it is a BKO arm, whose rows the candidates file holds, `REAL_ARM`, which adds the
    removed rows, or `REGENERATED`.
    """
    arm = base(name)
    return arm not in BKO and arm != REAL_ARM and arm not in REGENERATED


class FillsFile:
    """A fills file being written: a `RowsFile` labelled `fills`, created at its first kept fill.

    A run with no kept fill leaves no file.
    """

    def __init__(self, path: Path, *, run: str, data: str, frame: str) -> None:
        """Hold the header for the file at `path`, which must not exist yet.

        Raises:
            FileExistsError, FileNotFoundError: As `bko.evaluate.rows.creatable`.
        """
        header = {
            "kind": "header",
            "schema": SCHEMA,
            "role": ROLE,
            "run": run,
            "data": data,
            "frame": frame,
        }
        self.path = path
        self._rows = RowsFile(path, header, label=ROLE)
        self._stopped = False

    def __enter__(self) -> Self:
        """The file."""
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Close the file, as `RowsFile` does."""
        self._rows.__exit__(kind, error, trace)

    def write_logged(self, holdout: int, logged: Logged) -> None:
        """Append `holdout`'s kept fills of `logged`, each checked against its own `arm` line.

        A write that fails with `OSError`, a full disk say, logs the `fills unwritten holdout=%d
        path=%s error=%s: %s` WARNING and stops the file: it is cut back to the holdouts synced
        before, or removed if it holds none, and later holdouts are not written, so the run goes
        on and `rows` draws the fills the file lacks. A path another process created first is
        left as it is.

        Raises:
            IdentityError: As `RowsFile.write`.
        """
        if self._stopped:
            return
        kept = [fill for fill in logged.fills if kept_arm(fill.name)]
        if not kept:
            return
        # Each fill is its own `arm` line, so `RowsFile.write`'s match against the folder holds
        # here by construction; a fills file is bound to the folder's lines when `rows` reads it.
        arms = {(holdout, fill.name): fill.line for fill in kept}
        size: int | None = None
        try:
            if self._rows.holdouts:
                size = self.path.stat().st_size
            self._rows.write(holdout, kept, arms=arms)
        except OSError as exc:
            self._stopped = True
            logger.warning(
                "fills unwritten holdout=%d path=%s error=%s: %s",
                holdout,
                self.path,
                type(exc).__name__,
                exc,
            )
            if not isinstance(exc, FileExistsError):
                self._cut(size)

    def _cut(self, size: int | None) -> None:
        """Close the file and cut it to `size` bytes, or remove it if no holdout was written.

        A `size` of None, a file whose size could not be read before the write, is left whole.
        A failure here is logged as the `fills uncut path=%s error=%s: %s` WARNING.
        """
        try:
            self._rows.__exit__(None, None, None)
            if not self._rows.holdouts:
                self.path.unlink(missing_ok=True)
            elif size is not None:
                os.truncate(self.path, size)
        except OSError as exc:
            logger.warning("fills uncut path=%s error=%s: %s", self.path, type(exc).__name__, exc)

    def done(self) -> tuple[int, str] | None:
        """The fill lines written and the file's sha256; None if the file was never created.

        Raises:
            OSError: If the file cannot be read back.
        """
        if self._rows.holdouts == 0:
            return None
        return self._rows.stored, hashlib.sha256(self.path.read_bytes()).hexdigest()


def read_fills(path: Path, *, run: str, data: str, frame: str) -> Rows:
    """The fills file at `path` read back: its fill lines by holdout and arm, and its sha256.

    Raises:
        OSError: If it cannot be read.
        IdentityError: As `bko.evaluate.rows_read.read_rows`, or if its header's role is not
            `fills` or its run, data or frame is not the one given.
    """
    rows = read_rows(path)
    for name, expected in (("role", ROLE), ("run", run), ("data", data), ("frame", frame)):
        if rows.header.get(name) != expected:
            msg = f"the fills file {path} names the {name} {rows.header.get(name)!r},"
            msg += f" not {expected!r}"
            raise IdentityError(msg)
    return rows


class StoredBaseline:
    """A baseline arm answered from stored fill lines, a `rows` store's or kept, with no generator.

    Each fill's attempts before its stored one refuse with `ReplayError`, so the harness retries
    them as the run did, logging a `replay` line for each, and logs the same `arm` line; the
    stored attempt returns the stored rows, unit weights and the `arm` line's params. A partial
    fill's stored rows return as a whole fill, so no `shortfall` line is logged.
    """

    def __init__(
        self, name: str, lines: Mapping[tuple[int, str], RowsLine], folder: Folder
    ) -> None:
        """Answer `name`'s gap and replica fills from `lines`, checked against `folder`'s."""
        self.name = name
        self._lines = lines
        self._folder = folder
        self._tries: Counter[tuple[int, str]] = Counter()

    def __call__(self, train: pd.DataFrame, request: Request) -> Baseline:
        """The fill's stored rows on its stored attempt; a refusal before it.

        Raises:
            ReplayError: On an attempt before the stored one.
            IdentityError: If the store or the folder holds no line for the fill, or as
                `frame_of` and `logged_params`.
            EvaluationError: Outside a harness fill.
        """
        fill = CURRENT_FILL.get()
        if fill is None:
            msg = f"the stored baseline {self.name} runs inside a harness fill only"
            raise EvaluationError(msg)
        key = fill_key(self.name, fill)
        arm = key[1]
        self._tries[key] += 1
        line, logged = self._lines.get(key), self._folder.arms.get(key)
        if line is None or logged is None:
            msg = f"holdout {fill.holdout}'s {arm} has no stored fill and arm line in"
            msg += f" {self._folder.path / SCORES_LOG} and its store"
            raise IdentityError(msg)
        if self._tries[key] != line.attempt:
            msg = f"{arm}'s stored attempt {self._tries[key]} did not return; holdout"
            msg += f" {fill.holdout}'s fill returned attempt {line.attempt}"
            raise ReplayError(msg)
        added = frame_of(line, arm_line=logged, frame=request.frame)
        return Baseline(added, unit_weights(train), logged_params(logged))


@dataclass(slots=True)
class Sources:
    """The fills of kept arms a `rows` or `shared` run read from its kept lines and those it drew.

    `command` names the reader, the first word of each line it logs.
    """

    command: str = "rows"
    kept: set[tuple[int, str]] = field(default_factory=set)
    drawn: set[tuple[int, str]] = field(default_factory=set)

    def log(self, lines: int) -> None:
        """Log `<command> fills used kept=%d drawn=%d unused=%d` against the `lines` kept lines.

        It is a WARNING when a kept line went unread, which a fills file of another run's
        holdouts or arms would leave.
        """
        unused = lines - len(self.kept)
        level = logging.WARNING if unused else logging.INFO
        message = "%s fills used kept=%d drawn=%d unused=%d"
        logger.log(level, message, self.command, len(self.kept), len(self.drawn), unused)


class KeptOrDrawn:
    """A kept arm answered from its kept fills, drawing only a fill they lack.

    A fill whose holdout and arm the kept lines hold goes through `StoredBaseline`, which replays
    the refusals before its kept attempt and binds its rows to the folder's `arm` line by
    `frame_of`; any other fill calls `runner`, except a comparator outside the lock's, which it
    refuses. The first call of each fill logs
    `<command> source holdout=%d arm=%s from=kept|drawn`, `command` being `sources`', and records
    it in `sources`.
    """

    def __init__(
        self,
        name: str,
        kept: Mapping[tuple[int, str], RowsLine],
        folder: Folder,
        runner: Runner,
        sources: Sources,
    ) -> None:
        """Answer `name` from `kept`, checked against `folder`'s lines, else from `runner`."""
        self.name = name
        self._kept = kept
        self._folder = folder
        self._stored = StoredBaseline(name, kept, folder)
        self._runner = runner
        self._sources = sources

    def __call__(self, train: pd.DataFrame, request: Request) -> Baseline:
        """The kept fill's rows, as `StoredBaseline`'s; `runner`'s for a fill not kept.

        Raises:
            ReplayError, IdentityError, EvaluationError: As `StoredBaseline`.
            IdentityError: For a fill not kept of a comparator outside the lock
                (`bko.baselines.bench.BENCH`), which no reader fits.
            BaselineError: As `runner`.
        """
        fill = CURRENT_FILL.get()
        if fill is None:
            return self._stored(train, request)
        key = fill_key(self.name, fill)
        kept = key in self._kept
        command = self._sources.command
        if not kept and bench.is_bench_arm(base(self.name)):
            msg = f"holdout {key[0]}'s {key[1]} is a comparator outside the lock with no kept fill"
            msg += f" in {self._folder.path / KEPT_FILLS}; {command} never fits one"
            raise IdentityError(msg)
        seen = self._sources.kept if kept else self._sources.drawn
        if key not in seen:
            seen.add(key)
            source = "kept" if kept else "drawn"
            logger.info("%s source holdout=%d arm=%s from=%s", command, key[0], key[1], source)
        if kept:
            return self._stored(train, request)
        return self._runner(train, request)


def kept_runners(
    arms: Mapping[str, Runner],
    kept: Mapping[tuple[int, str], RowsLine],
    folder: Folder,
    sources: Sources,
) -> Mapping[str, Runner]:
    """`arms`, each kept arm's a `KeptOrDrawn` over `kept` tallied in `sources`, others as given."""
    return {
        name: KeptOrDrawn(name, kept, folder, runner, sources) if kept_arm(name) else runner
        for name, runner in arms.items()
    }
