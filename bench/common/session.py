"""The draw session every comparator's `fit.py` serves: one fit, then one draw per command.

It uses the standard library alone, so each tool's environment runs it as it is, and it imports
nothing of `bko`. The parent (`bko.baselines.bench`) passes a pipe's descriptor in `BKO_EVENT_FD`;
events go there one JSON object per line, and the process's stdout is pointed at its stderr, so
nothing the tool prints reaches the event stream. Each command on stdin is one JSON object
`{"draw": n, "out": path}`, with `"given": {column: {"in": [codes]} | {"range": [low, high]}}` for
a tool that conditions; a blank line is skipped, and a command it cannot read ends the session
with `MALFORMED` once its reason is written to stderr. Each `drawn` event holds the rows written
and their sha256, and `dropped` when the tool reports it: the rows it generated and discarded as
unreadable, for a value that does not parse, a missing value or a code outside its column's codes.
A row never asked of the tool is not dropped. Stdout is line-buffered, so what the tool prints
reaches the log as it runs. ADR `tooling/out-of-lock-comparator-arms` records the contract.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TextIO


EVENT_FD = "BKO_EVENT_FD"
"""The variable that names the descriptor events are written to."""

MALFORMED = 2
"""The exit status of a session given a command it cannot read."""

type Draw = Callable[[int, Path], int | None]
"""Writes at most `n` rows as a CSV with a header to the path; returns the count of rows it
generated and dropped as unreadable, or None for a tool that drops none."""

type DrawGiven = Callable[[int, Path, Mapping[str, Mapping[str, list[float]]]], int | None]
"""Writes at most `n` rows drawn under the command's `given` as a CSV with a header to the path;
returns the count it dropped, as `Draw` does."""


class MalformedError(ValueError):
    """A command line the session cannot read; its message says why."""


def serve(fit: Callable[[], None], draw: Draw, *, draw_given: DrawGiven | None = None) -> int:
    """Fit once, write `ready`, then answer each command on stdin with a `drawn` event.

    A blank line between commands is skipped. A draw that returns a count of dropped rows has it
    written into its `drawn` event as `dropped`.

    Returns:
        0 at the end of stdin; `MALFORMED` at a command that is not a draw request, whose
        `given` is not conditions of the documented shape, or that names `given` when the tool
        has no `draw_given`, once the reason and the line are written to stderr.
    """
    events = os.fdopen(int(os.environ[EVENT_FD]), "w", encoding="utf-8")
    sys.stdout.flush()
    os.dup2(2, 1)
    sys.stdout.reconfigure(line_buffering=True)
    started = time.perf_counter()
    fit()
    _emit(events, {"event": "ready", "fit_seconds": time.perf_counter() - started})
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            rows, out, given = _command(line, conditional=draw_given is not None)
        except MalformedError as exc:
            sys.stderr.write(f"session: malformed command ({exc}): {line.strip()[:200]!r}\n")
            sys.stderr.flush()
            return MALFORMED
        if given is None or draw_given is None:
            dropped = draw(rows, out)
        else:
            dropped = draw_given(rows, out, given)
        data = out.read_bytes()
        event = {
            "event": "drawn",
            "rows": _records(out),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        _emit(events, event if dropped is None else {**event, "dropped": dropped})
    return 0


def _command(
    line: str, *, conditional: bool
) -> tuple[int, Path, dict[str, dict[str, list[float]]] | None]:
    """The rows, output path and `given` of a draw command to a tool that conditions or not.

    Raises:
        MalformedError: If the line is not a JSON object, not a draw request, names `given` to a
            tool that is not `conditional`, or its `given` is not each column's
            `{"in": [numbers]}` or `{"range": [low, high]}`.
    """
    try:
        found = json.loads(line)
    except (ValueError, RecursionError):
        found = None
    if not isinstance(found, dict):
        msg = "not a JSON object"
        raise MalformedError(msg)
    rows, out, given = found.get("draw"), found.get("out"), found.get("given")
    if type(rows) is not int or rows < 0 or not isinstance(out, str):
        msg = "not a draw request"
        raise MalformedError(msg)
    if given is not None and not conditional:
        msg = "this tool takes no given"
        raise MalformedError(msg)
    if given is not None and not _conditions(given):
        msg = 'its given is not {column: {"in": [numbers]} | {"range": [low, high]}}'
        raise MalformedError(msg)
    return rows, Path(out), given


def _conditions(given: object) -> bool:
    """Whether `given` maps each column name to one `in` list or one two-number `range`."""
    if not isinstance(given, dict):
        return False
    for name, condition in given.items():
        if not isinstance(name, str) or not isinstance(condition, dict) or len(condition) != 1:
            return False
        [(kind, values)] = condition.items()
        if kind not in {"in", "range"} or not isinstance(values, list):
            return False
        if not all(type(value) in {int, float} for value in values):
            return False
        if kind == "range" and len(values) != 2:
            return False
    return True


def _records(path: Path) -> int:
    """The records of the CSV at `path`, less its header."""
    with path.open(newline="", encoding="utf-8") as handle:
        return max(0, sum(1 for _ in csv.reader(handle)) - 1)


def _emit(events: TextIO, event: Mapping[str, object]) -> None:
    events.write(json.dumps(event) + "\n")
    events.flush()
