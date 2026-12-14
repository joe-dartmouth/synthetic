"""`score --fits`: one provenance line per comparator fit, and the power a bench run needs.

`bko.baselines.bench` passes each fit's record to `FIT_SINK` as its fill ends; `FitsFile` buffers
the records and writes them when the harness reports the holdout (`bko.evaluate.run`'s `after`
hook), one JSON line per fit with `FIELDS` in order, the run's power reading and what holds the
machine awake beside them. A bench run refuses on battery power, and on macOS holds `caffeinate`
for its whole length (`held_awake`). ADR `tooling/out-of-lock-comparator-arms` holds the fields.
"""

from __future__ import annotations

import json
import os
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from collections.abc import Collection, Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType
from typing import IO, Final, Self

from bko.baselines import bench
from bko.evaluate.errors import EvaluationError
from bko.evaluate.filling import Logged
from bko.evaluate.launch import AWAKE, Power, on_battery


FIELDS: Final = (
    "kind",
    "holdout",
    "arm",
    "fill",
    "seed",
    "tool",
    "implementation",
    "requirements_sha256",
    "freeze_sha256",
    "weights",
    "device",
    "gpu",
    "driver",
    "cuda",
    "torch",
    "threads",
    "power",
    "awake",
    "fit_seconds",
    "draw_seconds",
    "drawn_rows",
    "kept_rows",
    "short",
    "versions",
)
"""A fit's line, in order: the fill it served, the tool's provenance, the host and the counts."""

KIND: Final = "fit"
"""Each line's `kind`."""

SUPPLY: Final = Path("/sys/class/power_supply")
"""Where Linux lists the machine's power supplies, a battery as `BAT*`."""


def bench_arms(arms: Collection[str]) -> list[str]:
    """The arms of `arms` that are comparators outside the lock (`bko.baselines.bench.BENCH`)."""
    tools = {method.value for method in bench.BENCH}
    return [arm for arm in arms if arm in tools]


def power(
    *, platform: str = sys.platform, battery: Power = on_battery, supply: Path = SUPPLY
) -> str | None:
    """`mains`, `battery`, or `none-present` on a host with no battery; None when unreadable.

    macOS reads `pmset` (`bko.evaluate.launch.on_battery`); elsewhere a `BAT*` supply whose
    `status` is `Discharging` is battery power, and a host with no `BAT*` has none.
    """
    if platform == "darwin":
        found = battery()
        return None if found is None else ("battery" if found else "mains")
    batteries = sorted(supply.glob("BAT*")) if supply.is_dir() else []
    if not batteries:
        return "none-present"
    statuses = []
    for path in batteries:
        try:
            statuses.append((path / "status").read_text(encoding="utf-8").strip())
        except OSError:
            return None
    return "battery" if "Discharging" in statuses else "mains"


def require_mains() -> str:
    """The power reading, once it is not battery.

    Raises:
        EvaluationError: On battery power, or when the reading cannot be made.
    """
    found = power()
    if found is None:
        msg = "cannot read whether the machine runs on battery; a comparator fit needs mains"
        raise EvaluationError(msg)
    if found == "battery":
        msg = "score refuses to fit a comparator on battery power; connect mains power"
        raise EvaluationError(msg)
    return found


@contextmanager
def held_awake(platform: str = sys.platform) -> Generator[str]:
    """Hold a macOS machine awake while the body runs; yield what holds it, `none` elsewhere.

    Raises:
        EvaluationError: If `caffeinate` cannot start.
    """
    if platform != "darwin":
        yield "none"
        return
    argv = [*AWAKE, "-w", str(os.getpid())]
    try:
        process = subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true]
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as exc:
        msg = f"cannot hold the machine awake with {' '.join(argv)}: {exc}"
        raise EvaluationError(msg) from exc
    try:
        yield " ".join(argv)
    finally:
        process.terminate()
        process.wait()


class FitsFile:
    """A fits file being written, created `O_EXCL` and 0600 when it opens.

    `add` is `FIT_SINK`'s target: it buffers a fit's record; `write`, the harness's `after` hook,
    writes the buffer once the holdout ends, so a holdout's lines land together.
    """

    def __init__(self, path: Path, *, power: str, awake: str) -> None:
        """Create the file at `path`, holding the run's power reading and what holds it awake.

        Raises:
            FileExistsError: If `path` exists.
            FileNotFoundError: If its directory does not.
        """
        self.path = path
        self._host = {"power": power, "awake": awake}
        self._buffer: list[Mapping[str, object]] = []
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        self._file: IO[str] = os.fdopen(descriptor, "w", encoding="utf-8")

    def __enter__(self) -> Self:
        """The file."""
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Close the file; a record a stopped holdout left in the buffer is not written."""
        self._file.close()

    def add(self, record: Mapping[str, object]) -> None:
        """Buffer one fit's record, as `bko.baselines.bench` passes it to `FIT_SINK`.

        Raises:
            ValueError: If it lacks a field of `FIELDS` the runner supplies.
        """
        line = {"kind": KIND, **record, **self._host}
        missing = [name for name in FIELDS if name not in line]
        if missing:
            msg = f"the fit record lacks {missing}"
            raise ValueError(msg)
        self._buffer.append({name: line[name] for name in FIELDS})

    def write(self, holdout: int, logged: Logged) -> None:
        """Write the buffered records once `holdout` ends, then sync the file.

        `logged` is the harness's record of the holdout's fills, which the hook's signature
        carries; the fits are the records `add` buffered while the holdout ran.
        """
        del holdout, logged
        for record in self._buffer:
            self._file.write(json.dumps(record) + "\n")
        self._buffer.clear()
        self._file.flush()
        os.fsync(self._file.fileno())
