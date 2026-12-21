"""The sha256 citations in `docs/EVIDENCE.md`'s Runs cells, and the run files each one names.

A citation is a backticked name followed by a backticked 64-hex digest in an entry's Runs cell. A
name that is a file name or holds `/` is checked; any other token, such as `replay`, is a label.
A citation is attributed at the cell (ADR `tooling/evidence-hash-check`): its candidates are the
files of that name in the folder of every run id the cell names, in each id's `-<suffix>`
siblings and in each one's `rehearsal/`. A name holding `/` is read under `runs/`, and a
`scratchpad/` path through its base name in those folders, where the run's hard-linked copy is
(`docs/DEVELOPMENT.md`, Runs); a base name matches less narrowly than a path. A file name is also
read in each `scratchpad/` directory the cell names a file in, and a `scratchpad/` path where it
says, since such a row's artifacts are where it says. A candidate whose real path leaves `runs/`,
or `scratchpad/` for those, is left out. A name holding a placeholder or glob character is a
label. No command quoted in the register is run.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final, Literal, NamedTuple


ENTRY: Final = re.compile(r"^## (\S+?)\.", re.MULTILINE)
"""An entry's heading, such as `## E21. ...`, whose id is `E21`."""

RUNS_CELL: Final = re.compile(r"^\| Runs \| (.*) \|$", re.MULTILINE)
"""An entry's Runs row; the cell is everything between its first and last column bars, so an
escaped `\\|` inside it does not end it."""

PAIR: Final = re.compile(r"`([^`\s]+)` \(?(?:sha256 )?`([0-9a-f]{64})`")
"""A backticked name followed by a backticked sha256, bare, after `sha256 ` or after `(sha256 `."""

FILE_NAME: Final = re.compile(r"[\w.-]+\.[A-Za-z0-9]+", re.ASCII)
"""A file name: a base and an extension, with no glob character; any other bare token is a label."""

RUN: Final = r"[a-z][a-z0-9]*-[0-9]+[a-z]?"
"""A run id's numbered form, such as `e21-159` or `e6-1c`; a suffixed id adds `-<word>` to it."""

RANGE: Final = re.compile(rf"`({RUN})` to `({RUN})`")
SINGLE: Final = re.compile(rf"`(?:runs/)?({RUN})(?:-[a-z0-9][a-z0-9-]*)?/?`")
BRACES: Final = re.compile(r"runs/([a-z][a-z0-9]*)-\{([0-9]+)\.\.([0-9]+)\}")
IN_PATH: Final = re.compile(rf"runs/({RUN})(?=[-/`])")
SCRATCH_DIR: Final = re.compile(r"`(scratchpad(?:/[\w.-]+)*)/[\w.-]+`", re.ASCII)
"""A backticked file path under `scratchpad/`, whose directory is a cell's scratch directory."""
PLACEHOLDER: Final = re.compile(r"[<>*{}]")
"""A character of a placeholder or glob, which no cited file's name holds."""

Verdict = Literal["verified", "mismatch", "label"]


class Citation(NamedTuple):
    """One cited file.

    Attributes:
        entry: The entry's id, such as `E21`.
        ids: Every run id its Runs cell names.
        name: The cited name, a file name or a path.
        sha256: The cited digest.
        scratch: Every `scratchpad/` directory its Runs cell names a file in.
    """

    entry: str
    ids: frozenset[str]
    name: str
    sha256: str
    scratch: frozenset[str] = frozenset()


def _expanded(low: str, high: str) -> Iterator[str]:
    """The ids from `low` to `high` inclusive, when they share a prefix; else the two alone."""
    stem, _, start = low.rpartition("-")
    other, _, end = high.rpartition("-")
    if stem != other or not (start.isdigit() and end.isdigit()) or int(end) < int(start):
        yield from (low, high)
        return
    yield from (f"{stem}-{n}" for n in range(int(start), int(end) + 1))


def run_ids(cell: str) -> frozenset[str]:
    """Every run id `cell` names: single ids, ids in `runs/` paths, `` `a` to `b` `` ranges and
    `runs/a-{m..n}` braces."""
    found = {match.group(1) for match in SINGLE.finditer(cell)}
    found.update(match.group(1) for match in IN_PATH.finditer(cell))
    for match in RANGE.finditer(cell):
        found.update(_expanded(match.group(1), match.group(2)))
    for match in BRACES.finditer(cell):
        stem, start, end = match.group(1), int(match.group(2)), int(match.group(3))
        found.update(f"{stem}-{n}" for n in range(start, end + 1))
    return frozenset(found)


def entry_starts(text: str) -> list[tuple[int, str]]:
    """Each entry heading's offset in `text` and its id, in order."""
    return [(match.start(), match.group(1)) for match in ENTRY.finditer(text)]


def owner(starts: Sequence[tuple[int, str]], position: int) -> str:
    """The id of the entry whose heading is the last of `starts` before `position`; "" if none."""
    return next((name for start, name in reversed(starts) if start < position), "")


def citations(text: str) -> list[Citation]:
    """Each sha256 citation of each entry's Runs cell in `text`, in the order they appear."""
    starts = entry_starts(text)
    found = []
    for match in RUNS_CELL.finditer(text):
        entry = owner(starts, match.start())
        cell = match.group(1)
        ids = run_ids(cell)
        scratch = frozenset(SCRATCH_DIR.findall(cell))
        found.extend(Citation(entry, ids, name, sha, scratch) for name, sha in PAIR.findall(cell))
    return found


def inside(runs: Path, path: Path) -> bool:
    """Whether `path`'s real location, links followed, lies under `runs`' real location."""
    return path.resolve().is_relative_to(runs.resolve())


def folder_index(runs: Path) -> Mapping[str, tuple[Path, ...]]:
    """Each run id's folder and `-<suffix>` siblings under `runs`, read in one listing.

    A folder is filed under every hyphen-cut prefix of its name, so `e1-3-replay` is found by
    `e1-3` and `e1-30` is not.
    """
    index: dict[str, list[Path]] = {}
    for folder in sorted(runs.iterdir()) if runs.is_dir() else ():
        if folder.is_dir():
            parts = folder.name.split("-")
            for end in range(1, len(parts) + 1):
                index.setdefault("-".join(parts[:end]), []).append(folder)
    return {key: tuple(folders) for key, folders in index.items()}


def candidates(
    runs: Path, citation: Citation, index: Mapping[str, tuple[Path, ...]] | None = None
) -> list[Path]:
    """The files the citation can name, each once, in sorted order.

    They lie under `runs`, or under its sibling `scratchpad/` in a directory the cell names.

    Args:
        runs: The run folders' root.
        citation: The citation.
        index: `folder_index(runs)`, which a caller checking many citations reads once.
    """
    scratchpad = runs.parent / "scratchpad"
    if "/" in citation.name and not citation.name.startswith("scratchpad/"):
        named = runs / citation.name.removeprefix("runs/")
        return [named] if named.is_file() and inside(runs, named) else []
    name = citation.name.rpartition("/")[2]
    beside = [runs.parent / folder / name for folder in citation.scratch]
    if citation.name.startswith("scratchpad/"):
        beside.append(runs.parent / citation.name)
    held = {path for path in beside if path.is_file() and inside(scratchpad, path)}
    folders_of = folder_index(runs) if index is None else index
    folders = {folder for run in citation.ids for folder in folders_of.get(run, ())}
    folders.update({folder / "rehearsal" for folder in folders})
    found = {
        folder / name
        for folder in folders
        if (folder / name).is_file() and inside(runs, folder / name)
    }
    return sorted(found | held)


def verdict(
    runs: Path,
    citation: Citation,
    digest: Callable[[Path], str] | None = None,
    index: Mapping[str, tuple[Path, ...]] | None = None,
) -> Verdict:
    """Whether a candidate holds the cited bytes; a name neither a file name nor a path is a label.

    Args:
        runs: The run folders' root.
        citation: The citation.
        digest: A file's sha256, by default read whole; a caller may memoize it.
        index: `folder_index(runs)`, which a caller checking many citations reads once.
    """
    if PLACEHOLDER.search(citation.name) or (
        "/" not in citation.name and FILE_NAME.fullmatch(citation.name) is None
    ):
        return "label"
    hashed = digest or sha256_of
    held = any(hashed(path) == citation.sha256 for path in candidates(runs, citation, index))
    return "verified" if held else "mismatch"


def sha256_of(path: Path) -> str:
    """The sha256 of `path`'s bytes, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
