"""The sha256 citations in `docs/EVIDENCE.md`'s Runs cells, and the run files each one names.

A citation is a backticked name followed by a backticked 64-hex digest in an entry's Runs cell. A
name that is a file name or holds `/` is checked; any other token, such as `replay`, is a label.
A citation is attributed at the cell (ADR `tooling/evidence-hash-check`): its candidates are the
files of that name in the folder of every run id the cell names, in each id's `-<suffix>`
siblings and in each one's `rehearsal/`. A name holding `/` is read under `runs/`, and a
`scratchpad/` path through its base name in those folders, where the run's hard-linked copy is
(`docs/DEVELOPMENT.md`, Runs); a base name matches less narrowly than a path. A candidate whose
real path leaves `runs/` is left out. No command quoted in the register is run.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final, Literal, NamedTuple


ENTRY: Final = re.compile(r"^## (\S+?)\.", re.MULTILINE)
"""An entry's heading, such as `## E21. ...`, whose id is `E21`."""

RUNS_CELL: Final = re.compile(r"^\| Runs \| (.*) \|$", re.MULTILINE)
"""An entry's Runs row; the cell is everything between its first and last column bars, so an
escaped `\\|` inside it does not end it."""

PAIR: Final = re.compile(r"`([^`\s]+)` `([0-9a-f]{64})`")
"""A backticked name followed by a backticked sha256."""

FILE_NAME: Final = re.compile(r"[\w.-]+\.[A-Za-z0-9]+", re.ASCII)
"""A file name: a base and an extension, with no glob character; any other bare token is a label."""

RUN: Final = r"[a-z][a-z0-9]*-[0-9]+"
"""A run id's numbered form, such as `e21-159`; a suffixed id adds `-<word>` to it."""

RANGE: Final = re.compile(rf"`({RUN})` to `({RUN})`")
SINGLE: Final = re.compile(rf"`(?:runs/)?({RUN})(?:-[a-z][a-z0-9-]*)?/?`")
BRACES: Final = re.compile(r"runs/([a-z][a-z0-9]*)-\{([0-9]+)\.\.([0-9]+)\}")

Verdict = Literal["verified", "mismatch", "label"]


class Citation(NamedTuple):
    """One cited file.

    Attributes:
        entry: The entry's id, such as `E21`.
        ids: Every run id its Runs cell names.
        name: The cited name, a file name or a path under `runs/`.
        sha256: The cited digest.
    """

    entry: str
    ids: frozenset[str]
    name: str
    sha256: str


def _expanded(low: str, high: str) -> Iterator[str]:
    """The ids from `low` to `high` inclusive, when they share a prefix; else the two alone."""
    stem, _, start = low.rpartition("-")
    other, _, end = high.rpartition("-")
    if stem != other or int(end) < int(start):
        yield from (low, high)
        return
    yield from (f"{stem}-{n}" for n in range(int(start), int(end) + 1))


def run_ids(cell: str) -> frozenset[str]:
    """Every run id `cell` names: single ids, `` `a` to `b` `` ranges and `runs/a-{m..n}` braces."""
    found = {match.group(1) for match in SINGLE.finditer(cell)}
    for match in RANGE.finditer(cell):
        found.update(_expanded(match.group(1), match.group(2)))
    for match in BRACES.finditer(cell):
        stem, start, end = match.group(1), int(match.group(2)), int(match.group(3))
        found.update(f"{stem}-{n}" for n in range(start, end + 1))
    return frozenset(found)


def citations(text: str) -> list[Citation]:
    """Each sha256 citation of each entry's Runs cell in `text`, in the order they appear."""
    starts = [(match.start(), match.group(1)) for match in ENTRY.finditer(text)]
    found = []
    for match in RUNS_CELL.finditer(text):
        entry = next((name for start, name in reversed(starts) if start < match.start()), "")
        cell = match.group(1)
        ids = run_ids(cell)
        found.extend(Citation(entry, ids, name, sha) for name, sha in PAIR.findall(cell))
    return found


def _inside(runs: Path, path: Path) -> bool:
    """Whether `path`'s real location, links followed, lies under `runs`' real location."""
    return path.resolve().is_relative_to(runs.resolve())


def candidates(runs: Path, citation: Citation) -> list[Path]:
    """The files under `runs` the citation can name, each once, in sorted order."""
    if "/" in citation.name and not citation.name.startswith("scratchpad/"):
        named = runs / citation.name.removeprefix("runs/")
        return [named] if named.is_file() and _inside(runs, named) else []
    name = citation.name.rpartition("/")[2]
    folders: set[Path] = set()
    for run in citation.ids:
        folders.update(runs.glob(run))
        folders.update(runs.glob(f"{run}-*"))
    folders.update({folder / "rehearsal" for folder in folders})
    found = {
        folder / name
        for folder in folders
        if (folder / name).is_file() and _inside(runs, folder / name)
    }
    return sorted(found)


def verdict(runs: Path, citation: Citation, digest: Callable[[Path], str] | None = None) -> Verdict:
    """Whether a candidate holds the cited bytes; a name neither a file name nor a path is a label.

    Args:
        runs: The run folders' root.
        citation: The citation.
        digest: A file's sha256, by default read whole; a caller may memoize it.
    """
    if "/" not in citation.name and FILE_NAME.fullmatch(citation.name) is None:
        return "label"
    hashed = digest or sha256_of
    held = any(hashed(path) == citation.sha256 for path in candidates(runs, citation))
    return "verified" if held else "mismatch"


def sha256_of(path: Path) -> str:
    """The sha256 of `path`'s bytes, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
