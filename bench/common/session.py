"""The draw session every comparator's `fit.py` serves: one fit, then one draw per command.

It uses the standard library alone, so each tool's environment runs it as it is, and it imports
nothing of `bko`. The parent (`bko.baselines.bench`) passes a pipe's descriptor in `BKO_EVENT_FD`;
events go there one JSON object per line, and the process's stdout is pointed at its stderr, so
nothing the tool prints reaches the event stream. Each command on stdin is one JSON object
`{"draw": n, "out": path}`, with `"given": {column: {"in": [codes]} | {"range": [low, high]}}` for
a tool that conditions. ADR `tooling/out-of-lock-comparator-arms` records the contract.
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

type Draw = Callable[[int, Path], None]
"""Writes `n` rows as a CSV with a header to the path."""

type DrawGiven = Callable[[int, Path, Mapping[str, Mapping[str, list[float]]]], None]
"""Writes `n` rows drawn under the command's `given` as a CSV with a header to the path."""


def serve(fit: Callable[[], None], draw: Draw, *, draw_given: DrawGiven | None = None) -> int:
    """Fit once, write `ready`, then answer each command on stdin with a `drawn` event.

    Returns:
        0 at the end of stdin; `MALFORMED` at a command that is not a draw request, or that
        names `given` when the tool has no `draw_given`.
    """
    events = os.fdopen(int(os.environ[EVENT_FD]), "w", encoding="utf-8")
    sys.stdout.flush()
    os.dup2(2, 1)
    started = time.perf_counter()
    fit()
    _emit(events, {"event": "ready", "fit_seconds": time.perf_counter() - started})
    for line in sys.stdin:
        command = _command(line)
        if command is None:
            return MALFORMED
        rows, out, given = command
        if given is None:
            draw(rows, out)
        elif draw_given is None:
            return MALFORMED
        else:
            draw_given(rows, out, given)
        data = out.read_bytes()
        _emit(
            events,
            {"event": "drawn", "rows": _records(out), "sha256": hashlib.sha256(data).hexdigest()},
        )
    return 0


def _command(line: str) -> tuple[int, Path, dict[str, dict[str, list[float]]] | None] | None:
    """The rows, output path and `given` of a draw command; None for anything else."""
    try:
        found = json.loads(line)
    except ValueError:
        return None
    if not isinstance(found, dict):
        return None
    rows, out, given = found.get("draw"), found.get("out"), found.get("given")
    if type(rows) is not int or rows < 0 or not isinstance(out, str):
        return None
    if given is not None and not isinstance(given, dict):
        return None
    return rows, Path(out), given


def _records(path: Path) -> int:
    """The records of the CSV at `path`, less its header."""
    with path.open(newline="", encoding="utf-8") as handle:
        return max(0, sum(1 for _ in csv.reader(handle)) - 1)


def _emit(events: TextIO, event: Mapping[str, object]) -> None:
    events.write(json.dumps(event) + "\n")
    events.flush()
