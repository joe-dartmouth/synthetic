"""What a comparator's child leaves for the runner to check, and the host its fit runs on.

`bko.baselines.bench` reads each event, drawn file and provenance file through the checks here,
each of which raises `ToolError` when the child broke the contract, and reads the child's log
for its fit's record and its errors. `host` and `utc_now` are the parent's own readings of a fit.
ADR `tooling/out-of-lock-comparator-arms` records the contract and the record's fields.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import platform
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, NoReturn

import pandas as pd

from bko.baselines.errors import OutputContractError, ToolError
from bko.core.child import CHUNK, tail
from bko.datasets.frames import FrameSpec


CHILD_FIELDS: Final = (
    "implementation",
    "freeze_sha256",
    "device",
    "gpu",
    "driver",
    "cuda",
    "torch",
    "versions",
    "settings",
)
"""The fields a tool's provenance file must hold; the runner adds the rest of a fit's record."""


def host() -> dict[str, object]:
    """The machine a fit runs on: its platform string, its architecture and its CPU count."""
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }


def utc_now() -> str:
    """Now in UTC, as ISO 8601 to the millisecond with its `+00:00` offset."""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def file_sha256(path: Path, tool: str) -> str:
    """The sha256 of the file at `path`, a file of `tool`'s directory.

    Raises:
        ToolError: If it is unreadable, naming `make <tool>-env`.
    """
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        msg = f"{tool}: {path} unread: {exc}; run make {tool}-env"
        raise ToolError(msg) from exc


def environment_problem(tool_dir: Path, tool: str) -> str | None:
    """Why the tool in `tool_dir` cannot run, or None: no interpreter, or a clone off its lock.

    The interpreter is `.venv/bin/python`; with an `upstream.lock`, `upstream/.git/HEAD` must hold
    the lock's commit, as a detached checkout's does. Each problem names `make <tool>-env`.
    """
    python = tool_dir / ".venv" / "bin" / "python"
    if not python.is_file():
        return f"{tool}: no {python}; run make {tool}-env"
    lock = tool_dir / "upstream.lock"
    if not lock.exists():
        return None
    try:
        _, commit = lock.read_text(encoding="utf-8").split()
        head = (tool_dir / "upstream" / ".git" / "HEAD").read_text(encoding="utf-8").strip()
    except (OSError, ValueError) as exc:
        return f"{tool}: its upstream checkout is unreadable: {exc}; run make {tool}-env"
    if head != commit:
        return f"{tool}: {tool_dir / 'upstream'} is at {head}, not {commit}; run make {tool}-env"
    return None


def log_summary(path: Path) -> tuple[int, str]:
    """The size in bytes of the child's log at `path` and its last lines; `0` and `""` if absent.

    The lines are `bko.core.child.tail`'s, read from the log's last `CHUNK` bytes.
    """
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - CHUNK))
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return 0, ""
    return size, tail(text)


def log_tail(path: Path) -> str:
    """The child's log's last lines under its path, for an error message."""
    return f"log {path}:\n{log_summary(path)[1]}"


def checked_event(event: Mapping[str, object], kind: str, tool: str) -> Mapping[str, object]:
    """`event`, once it is a `kind` event, and a `ready` one with a valid `fit_seconds`.

    Raises:
        ToolError: If it is another kind, or a `ready` event's `fit_seconds` is not a finite
            number of seconds at or above 0.
    """
    if event.get("event") != kind:
        _fail(tool, f"expected a {kind} event, got {dict(event)}")
    if kind == "ready":
        seconds = event.get("fit_seconds")
        if not _seconds(seconds):
            _fail(tool, f"its ready event's fit_seconds is {seconds!r}")
    return event


def drawn_rows(
    out: Path, event: Mapping[str, object], asked: int, frame: FrameSpec, tool: str
) -> pd.DataFrame:
    """The drawn file's rows, once its bytes hash to the event's sha256 and fit the frame.

    Raises:
        ToolError: If the event's `dropped`, when present, is not a whole number from 0 to
            `asked`, the bytes differ, the file does not read as CSV, its row count is not the
            event's or exceeds `asked`, or its columns are not the frame's.
        OutputContractError: If a coded value or the label is outside its codes.
    """
    dropped = event.get("dropped")
    if "dropped" in event and (type(dropped) is not int or not 0 <= dropped <= asked):
        _fail(tool, f"its drawn event's dropped is {dropped!r} for a draw of {asked}")
    try:
        data = out.read_bytes()
    except OSError as exc:
        _fail(tool, f"drawn file {out} unread: {exc}")
    if hashlib.sha256(data).hexdigest() != event.get("sha256"):
        _fail(tool, f"{out.name} does not hash to its drawn event's sha256")
    try:
        rows = pd.read_csv(io.BytesIO(data)) if data.strip() else pd.DataFrame()
    except (ValueError, pd.errors.ParserError) as exc:
        _fail(tool, f"{out.name} is not a CSV: {exc}")
    if len(rows) != event.get("rows"):
        _fail(tool, f"{out.name} holds {len(rows)} rows; its event says {event.get('rows')}")
    if len(rows) > asked:
        _fail(tool, f"{out.name} holds {len(rows)} rows for a draw of {asked}")
    if list(rows.columns) != list(frame.columns):
        _fail(tool, f"{out.name}'s columns are {list(rows.columns)}, not the frame's")
    coded = {name: set(frame.codebook[name]) for name in frame.categorical}
    for name, codes in {**coded, frame.label: set(frame.label_codes)}.items():
        outside = sorted(set(rows[name].dropna()) - codes)
        if outside:
            msg = f"the output breaks its contract: {name} holds {outside}, outside its codes"
            raise OutputContractError(msg)
    return rows


def provenance(path: Path, device: str, tool: str) -> dict[str, object]:
    """The fields `CHILD_FIELDS` names from the tool's provenance file at `path`.

    Raises:
        ToolError: If it is unreadable, not a JSON object, lacks a field, or names another
            device than `device`.
    """
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _fail(tool, f"provenance file {path.name} unread: {exc}")
    if not isinstance(found, dict):
        _fail(tool, f"provenance file {path.name} is not a JSON object")
    missing = [name for name in CHILD_FIELDS if name not in found]
    if missing:
        _fail(tool, f"provenance file {path.name} lacks {missing}")
    if found["device"] != device:
        _fail(tool, f"provenance names device {found['device']!r}, not {device!r}")
    return {name: found[name] for name in CHILD_FIELDS}


def _fail(tool: str, problem: str) -> NoReturn:
    msg = f"{tool}: {problem}"
    raise ToolError(msg)


def _seconds(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )
