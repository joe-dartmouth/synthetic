"""The Result figures of `docs/EVIDENCE.md` that a reading re-derives, and their check.

A figure is `mean [low, high]`, each signed with 6 decimals. A `Group` names one Result sentence
by its entry and an anchor phrase that occurs once in the entry's Result cell; the figures after
the anchor are the group's rows in order. Each row's reading is re-derived by calling
`bko.evaluate.__main__.main` in process with the argument list its `Reading` holds, a `runs/` path
resolved under the root's `runs/`, and the derived mean, low and high are compared with the text
at 6 decimals (ADR `tooling/evidence-hash-check`, Decision 7). No command quoted in the register is
run, and no shell is started.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, NamedTuple

from bko.evaluate.__main__ import main
from tests._evidence import ENTRY


if TYPE_CHECKING:
    from bko.evaluate.context import Context


READERS: Final = frozenset({"paired"})
"""The subcommands a reading may call."""

FIGURE: Final = re.compile(r"([+-]\d+\.\d{6}) \[([+-]\d+\.\d{6}), ([+-]\d+\.\d{6})\]")
"""One printed figure: its mean, low and high."""

RESULT_CELL: Final = re.compile(r"^\| Result \| (.*) \|$", re.MULTILINE)
"""An entry's Result row; the cell runs from its first column bar to its last."""

type Key = tuple[str, str, str]
"""A contrast in a reading's CSV: arm, against and measure."""

type Figure = tuple[str, str, str]
"""A figure's mean, low and high, as printed."""


class Reading(NamedTuple):
    """One reading of a run folder.

    Attributes:
        name: The reading's run id, such as `e13-6`, for messages.
        argv: The arguments `main` takes; the first names the reader, and a `runs/` path is read
            under the root's `runs/`.
    """

    name: str
    argv: tuple[str, ...]


class Group(NamedTuple):
    """One Result sentence's figures.

    Attributes:
        entry: The entry's id, such as `E13`.
        anchor: A phrase that occurs exactly once in the entry's Result cell.
        rows: Each figure after the anchor in order: its reading, arm, against and measure (the
            measure or kind as the reading's CSV names it).
    """

    entry: str
    anchor: str
    rows: tuple[tuple[Reading, str, str, str], ...]


def result_cell(text: str, entry: str) -> str | None:
    """The Result cell of `entry` in the register `text`, or None if it has none."""
    starts = [(match.start(), match.group(1)) for match in ENTRY.finditer(text)]
    for match in RESULT_CELL.finditer(text):
        owner = next((name for start, name in reversed(starts) if start < match.start()), "")
        if owner == entry:
            return match.group(1)
    return None


def derive(
    reading: Reading, root: Path, context: Context | None
) -> tuple[dict[Key, list[Figure]], list[str]]:
    """Each contrast `reading` derives, with the problems that stopped it.

    The reader runs only if it is in `READERS` and every `runs/` path resolves under the root's
    `runs/`, in a run folder that exists.
    """
    reader = reading.argv[0] if reading.argv else ""
    if reader not in READERS:
        return {}, [f"reading {reading.name}: reader {reader!r} is not one of {sorted(READERS)}"]
    argv = []
    for arg in reading.argv:
        if arg.startswith("runs/"):
            path = (root / arg).resolve()
            if not path.is_relative_to((root / "runs").resolve()):
                return {}, [f"reading {reading.name}: {arg} resolves outside {root / 'runs'}"]
            folder = Path(*Path(arg).parts[:2])
            if not (root / folder).is_dir():
                return {}, [f"reading {reading.name}: run folder {folder} is absent under {root}"]
            arg = str(path)
        argv.append(arg)
    out = io.StringIO()
    try:
        code = main(argv, context=context, out=out)
    except SystemExit as exc:
        code = exc.code
    if code != 0:
        return {}, [f"reading {reading.name}: {reader} exited {code}"]
    derived: dict[Key, list[Figure]] = {}
    for row in csv.DictReader(io.StringIO(out.getvalue())):
        values = [row["mean"], row["low"], row["high"]]
        mean, low, high = (
            "undefined" if v == "" or math.isnan(float(v)) else f"{float(v):+.6f}" for v in values
        )
        derived.setdefault((row["arm"], row["against"], row["measure"]), []).append(
            (mean, low, high)
        )
    return derived, []


def problems(
    text: str, groups: Sequence[Group], root: Path, *, context: Context | None = None
) -> list[str]:
    """Each way `text`'s figures in `groups` differ from what their readings derive (`check`)."""
    return check(text, groups, root, context=context)[0]


def check(
    text: str, groups: Sequence[Group], root: Path, *, context: Context | None = None
) -> tuple[list[str], int]:
    """Each way `text`'s figures in `groups` differ from what their readings derive.

    A group's figures are those after its anchor and before the next anchor of any group of the
    same entry, so a lost figure reads as a shortfall, not as the next sentence's figure.

    Args:
        text: The register.
        groups: The Result sentences to check.
        root: The repository root whose `runs/` holds the run folders.
        context: The outside world `main` reads; the real one when omitted.

    Returns:
        One line per problem, empty when every figure equals its derivation, and the number of
        figures compared with a derivation.
    """
    found: list[str] = []
    compared = 0
    readings: dict[Reading, dict[Key, list[Figure]]] = {}
    stopped: set[Reading] = set()
    for group in groups:
        where = f"{group.entry} {group.anchor!r}"
        if not group.rows:
            found.append(f"{where}: the group lists no figure")
            continue
        cell = result_cell(text, group.entry)
        if cell is None:
            found.append(f"{group.entry}: no Result cell")
            continue
        if (count := cell.count(group.anchor)) != 1:
            found.append(f"{where}: the anchor occurs {count} times in the Result cell, not once")
            continue
        start = cell.index(group.anchor) + len(group.anchor)
        end = min(
            (
                at
                for other in groups
                if other.entry == group.entry and (at := cell.find(other.anchor, start)) != -1
            ),
            default=len(cell),
        )
        printed = list(FIGURE.finditer(cell, start, end))
        if len(printed) < len(group.rows):
            found.append(
                f"{where}: {len(printed)} figure(s) after the anchor, {len(group.rows)} rows listed"
            )
            continue
        for match, (reading, arm, against, measure) in zip(printed, group.rows, strict=False):
            if reading in stopped:
                continue
            if reading not in readings:
                readings[reading], reasons = derive(reading, root, context)
                if not reasons and not readings[reading]:
                    reasons = [f"reading {reading.name}: {reading.argv[0]} derives no rows"]
                if reasons:
                    found.extend(reasons)
                    stopped.add(reading)
                    continue
            derived = readings[reading].get((arm, against, measure), [])
            if len(derived) != 1:
                found.append(
                    f"{where}: {reading.name} has {len(derived)} rows {arm}:{against} {measure}"
                )
                continue
            compared += 1
            text_figure = match.groups()
            if text_figure != derived[0]:
                found.append(
                    f"{where}: {arm}:{against} {measure} reads {' '.join(text_figure)}, "
                    f"{reading.name} derives {' '.join(derived[0])}"
                )
    return found, compared
