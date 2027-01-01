"""The Result figures of `docs/EVIDENCE.md` that a reading re-derives, and their check.

A figure is `mean [low, high]`, each signed with 6 decimals. A `Group` names one Result sentence
by its entry and an anchor phrase that occurs once in the entry's Result cell; the figures after
the anchor, up to the entry's next listed anchor or the cell's end, are the group's listed rows in
order. Each row's reading is re-derived by calling `bko.evaluate.__main__.main` in process with
the argument list its `Reading` holds, a `runs/` path resolved under the root's `runs/`, and the
derived mean, low and high are compared with the text at 6 decimals; a blank or NaN value reads as
`undefined` and never equals a printed figure (ADR `tooling/evidence-hash-check`, Decision 7). No
command quoted in the register is run, and no shell is started.

A Holm-adjusted p printed right after a listed figure, as `` (`p_holm=0.0335808`) ``, is compared as
text with the derived `p_holm` at `%.6g`, as `paired` logs it; a blank or NaN derived one equals no
text. A `p_holm` value printed elsewhere, from the anchor to the figure after the last listed one or
the group's end, is a problem, since nothing ties it to its contrast. Such a value is `p_holm`, then
any backticks, asterisks and spaces, then at most one of `=`, `:`, `≈`, `is`, `of` and `equals`,
then a number or `nan`, with or without an opening backtick. Not caught, for example: a bound
written with `<`, `>` or a word such as `above`, a number after a comma or an opening parenthesis,
and a p not spelled `p_holm`, such as "adjusted p 0.0236".
"""

from __future__ import annotations

import contextlib
import csv
import io
import logging
import math
import re
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, NamedTuple

from bko.evaluate.__main__ import main
from tests._evidence import entry_starts, inside, owner


if TYPE_CHECKING:
    from bko.evaluate.context import Context


READERS: Final = frozenset({"paired"})
"""The subcommands a reading may call."""

FIGURE: Final = re.compile(
    r"([+-]\d+\.\d{6}) \[([+-]\d+\.\d{6}), ([+-]\d+\.\d{6})\](?: \(`p_holm=([^`]+)`)?"
)
"""One printed figure: its mean, low and high, then its `p_holm`, None where none is printed."""

DETACHED: Final = re.compile(r"p_holm[`*\s]*(?:=|:|\u2248|is|of|equals)?\s*`?(?:\.?\d|nan\b)")
"""A `p_holm` value in the text around figures, such as `` `p_holm` = 0.5 ``."""

RESULT_CELL: Final = re.compile(r"^\| Result \| (.*) \|$", re.MULTILINE)
"""An entry's Result row; the cell runs from its first column bar to its last."""


class Key(NamedTuple):
    """A contrast in a reading's CSV."""

    arm: str
    against: str
    measure: str


class Figure(NamedTuple):
    """A figure's mean, low and high, each signed with 6 decimals or `undefined`."""

    mean: str
    low: str
    high: str


class Contrast(NamedTuple):
    """A derived contrast: its figure, and its `p_holm` at `%.6g` or `undefined`."""

    figure: Figure
    p_holm: str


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
        rows: Each figure after the anchor, in the group's listed row order: its reading, arm,
            against and measure (the measure or kind as the reading's CSV names it). A listed
            reading gives one row per arm, against and measure, so one scope and one source;
            printed figures after the listed rows are not checked.
        attached: How many listed figures print a `p_holm` right after them, or None to leave the
            count unchecked.
    """

    entry: str
    anchor: str
    rows: tuple[tuple[Reading, str, str, str], ...]
    attached: int | None = None


def result_cell(text: str, entry: str) -> str | None:
    """The Result cell of `entry` in the register `text`, or None if it has none."""
    starts = entry_starts(text)
    for match in RESULT_CELL.finditer(text):
        if owner(starts, match.start()) == entry:
            return match.group(1)
    return None


def derive(
    reading: Reading, root: Path, context: Context | None
) -> tuple[dict[Key, list[Contrast]], list[str]]:
    """Each contrast `reading` derives, with the problems that stopped it.

    The reader runs only if it is in `READERS`, every argument holding `/` is a `runs/` path, and
    each resolves under the root's `runs/`, in a run folder that exists. A non-zero exit, an
    exception of the reader and a CSV that cannot be read are problems, not failures.
    """
    reader = reading.argv[0] if reading.argv else ""
    if reader not in READERS:
        return {}, [f"reading {reading.name}: reader {reader!r} is not one of {sorted(READERS)}"]
    argv = []
    for arg in reading.argv:
        if "/" in arg and not arg.startswith("runs/"):
            return {}, [f"reading {reading.name}: {arg} is a path outside runs/"]
        if arg.startswith("runs/"):
            path = (root / arg).resolve()
            if not inside(root / "runs", path):
                return {}, [f"reading {reading.name}: {arg} resolves outside {root / 'runs'}"]
            folder = Path(*Path(arg).parts[:2])
            if not (root / folder).is_dir():
                return {}, [f"reading {reading.name}: run folder {folder} is absent under {root}"]
            arg = str(path)
        argv.append(arg)
    out = io.StringIO()
    errors = io.StringIO()
    handler = logging.StreamHandler(errors)
    handler.setLevel(logging.WARNING)
    logging.getLogger("bko").addHandler(handler)
    try:
        with contextlib.redirect_stderr(errors):
            code = _exit_code(main, argv, context, out, errors)
    except Exception as exc:  # any failure of the reader is a problem to report
        trace = traceback.format_exc()
        return {}, [f"reading {reading.name}: {reader} raised {type(exc).__name__}: {exc}\n{trace}"]
    finally:
        logging.getLogger("bko").removeHandler(handler)
    if code != 0:
        last = next((line for line in reversed(errors.getvalue().splitlines()) if line.strip()), "")
        return {}, [
            f"reading {reading.name}: {reader} exited {code}" + (f": {last}" if last else "")
        ]
    try:
        return _parsed(out.getvalue()), []
    except (KeyError, TypeError, ValueError) as exc:
        return {}, [f"reading {reading.name}: {reader}'s CSV cannot be read: {exc!r}"]


def _exit_code(
    reader: Callable[..., int],
    argv: list[str],
    context: Context | None,
    out: io.StringIO,
    errors: io.StringIO,
) -> int:
    """`reader`'s exit code, a `SystemExit` read as the process would: None 0, a non-int 1.

    A non-int code is written to `errors`, as the process would print it.
    """
    try:
        return reader(argv, context=context, out=out)
    except SystemExit as exc:
        if exc.code is None:
            return 0
        if isinstance(exc.code, int):
            return exc.code
        errors.write(f"{exc.code}\n")
        return 1


def _parsed(text: str) -> dict[Key, list[Contrast]]:
    """Each contrast of a paired CSV, a blank or NaN value `undefined`.

    Raises:
        KeyError: If a column is missing.
        TypeError: If a row is shorter than the header.
        ValueError: If a value is not a number.
    """
    derived: dict[Key, list[Contrast]] = {}
    for row in csv.DictReader(io.StringIO(text)):
        figure = Figure(*(_formatted(row[column], "+.6f") for column in ("mean", "low", "high")))
        contrast = Contrast(figure, _formatted(row["p_holm"], ".6g"))
        derived.setdefault(Key(row["arm"], row["against"], row["measure"]), []).append(contrast)
    return derived


def _formatted(value: str, spec: str) -> str:
    """A CSV value in the format `spec`, or `undefined` when it is blank or NaN."""
    return "undefined" if value == "" or math.isnan(float(value)) else format(float(value), spec)


def problems(
    text: str, groups: Sequence[Group], root: Path, *, context: Context | None = None
) -> list[str]:
    """Each way `text`'s figures in `groups` differ from what their readings derive (`check`)."""
    return check(text, groups, root, context=context)[0]


def check(
    text: str, groups: Sequence[Group], root: Path, *, context: Context | None = None
) -> tuple[list[str], int]:
    """Each way `text`'s figures in `groups` differ from what their readings derive.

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
    readings: dict[Reading, dict[Key, list[Contrast]]] = {}
    for group in groups:
        printed = _printed(text, group, groups, found)
        for match, (reading, arm, against, measure) in zip(printed, group.rows, strict=False):
            if reading not in readings:
                readings[reading] = _derived(reading, root, context, found)
            if not readings[reading]:
                continue
            key = Key(arm, against, measure)
            rows = readings[reading].get(key, [])
            if len(rows) != 1:
                found.append(_unmatched(group, reading, key, readings[reading]))
                continue
            compared += 1
            found.extend(_compare(group, reading, key, match, rows[0]))
    return found, compared


def _printed(
    text: str, group: Group, groups: Sequence[Group], found: list[str]
) -> list[re.Match[str]]:
    """The figures `group` checks, or none with the reason added to `found`.

    A group's figures are those after its anchor and before the next anchor of any group of the
    same entry, so between listed anchors a lost figure reads as a shortfall.
    """
    where = _where(group)
    if not group.rows:
        found.append(f"{where}: the group lists no figure")
        return []
    cell = result_cell(text, group.entry)
    if cell is None:
        found.append(f"{group.entry}: no Result cell")
        return []
    if (count := cell.count(group.anchor)) != 1:
        found.append(f"{where}: the anchor occurs {count} times in the Result cell, not once")
        return []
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
        return []
    if DETACHED.search(cell, start, printed[0].start()):
        found.append(f"{where}: a p_holm is printed before the first figure, so it is not compared")
    ends = [*(match.start() for match in printed[1:]), end]
    for match, stop, (_, *contrast) in zip(printed, ends, group.rows, strict=False):
        if DETACHED.search(cell, match.end(), stop):
            found.append(
                f"{where}: {_named(Key(*contrast))}: a p_holm is printed away from the figure it "
                "belongs to, so it is not compared"
            )
    attached = sum(match.group(4) is not None for match in printed[: len(group.rows)])
    if group.attached is not None and attached != group.attached:
        found.append(
            f"{where}: {attached} listed figure(s) print an attached p_holm, "
            f"{group.attached} expected"
        )
    return printed


def _derived(
    reading: Reading, root: Path, context: Context | None, found: list[str]
) -> dict[Key, list[Contrast]]:
    """`reading`'s contrasts, or none with the reason added to `found` once."""
    derived, reasons = derive(reading, root, context)
    if not reasons and not derived:
        reasons = [f"reading {reading.name}: {reading.argv[0]} derives no rows"]
    found.extend(reasons)
    return {} if reasons else derived


def _where(group: Group) -> str:
    """A group's name in a problem."""
    return f"{group.entry} {group.anchor!r}"


def _named(key: Key) -> str:
    """A contrast's name in a problem."""
    return f"{key.arm}:{key.against} {key.measure}"


def _unmatched(group: Group, reading: Reading, key: Key, derived: dict[Key, list[Contrast]]) -> str:
    """The problem with a contrast its reading has no single row for.

    A listed reading gives one row per arm, against and measure, so one scope and one source.
    """
    count = len(derived.get(key, []))
    if count:
        return (
            f"{_where(group)}: {reading.name} has {count} rows for {_named(key)} "
            "(several scopes or sources)"
        )
    near = [
        other
        for other in derived
        if (other.arm, other.against) == (key.arm, key.against) or other.measure == key.measure
    ]
    return f"{_where(group)}: {reading.name} has no row for {_named(key)}; its rows: " + ", ".join(
        _named(other) for other in sorted(near or derived)
    )


def _compare(
    group: Group, reading: Reading, key: Key, match: re.Match[str], derived: Contrast
) -> list[str]:
    """Each problem with one printed figure and the `p_holm` after it, if one is printed.

    An undefined derived `p_holm` equals no printed text, `undefined` included.
    """
    *values, p_holm = match.groups()
    printed = Figure(*values)
    named = f"{_where(group)}: {_named(key)}"
    found = []
    if printed != derived.figure:
        found.append(
            f"{named} reads {' '.join(printed)}, {reading.name} derives {' '.join(derived.figure)}"
        )
    if p_holm is not None and (p_holm != derived.p_holm or p_holm == "undefined"):
        found.append(
            f"{named} reads p_holm={p_holm}, {reading.name} derives p_holm={derived.p_holm}"
        )
    return found
