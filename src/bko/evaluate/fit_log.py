"""`score --fits` and `panel --fits`: one provenance line per comparator fit, and its power.

`bko.baselines.bench` passes each fit's record to `FIT_SINK` as its fill ends, a failed fit's
too; `FitsFile` writes and syncs it at once, one JSON line per fit with `FIELDS` in order, the
run's power reading and what holds the machine awake beside them, so a run that stops keeps every
fit it began. `log_fits` logs the closed file's lines and sha256. A bench run refuses on battery
power, and on macOS holds `caffeinate` for its whole length (`held_awake`); `recorded` does all of
this around a reading whose classifier runs outside the lock. ADR
`tooling/out-of-lock-comparator-arms` holds the fields.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from collections.abc import Collection, Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType
from typing import IO, Final, Self

from bko.baselines import bench, bench_files
from bko.evaluate.errors import EvaluationError
from bko.evaluate.launch import AWAKE, Power, on_battery


logger = logging.getLogger(__name__)

FIELDS: Final = (
    "kind",
    "holdout",
    "arm",
    "fill",
    "seed",
    "tool",
    "implementation",
    "script_sha256",
    "requirements_sha256",
    "freeze_sha256",
    "weights",
    "device",
    "gpu",
    "driver",
    "cuda",
    "torch",
    "platform",
    "machine",
    "cpu_count",
    "threads",
    "parameters",
    "settings",
    "power",
    "awake",
    "started",
    "ended",
    "elapsed_seconds",
    "fit_seconds",
    "draw_seconds",
    "drawn_rows",
    "dropped_rows",
    "kept_rows",
    "short",
    "error",
    "log_bytes",
    "log_tail",
    "versions",
)
"""A fit's line, in order: the fill it served, the tool's provenance, the host, the times, the
counts, and how it ended: `error` null for a finished fit, and the child's log's size and last
lines either way."""

KIND: Final = "fit"
"""Each line's `kind`."""

SUPPLY: Final = Path("/sys/class/power_supply")
"""Where Linux lists the machine's power supplies, a battery as `BAT*`."""


def bench_arms(arms: Collection[str]) -> list[str]:
    """The arms of `arms` that are comparators outside the lock (`bko.baselines.bench.BENCH`)."""
    return [arm for arm in arms if bench.is_bench_arm(arm)]


def require_environments(arms: Collection[str]) -> None:
    """Refuse a bench arm of `arms` whose environment cannot run, before any download or fit.

    Raises:
        EvaluationError: Naming each problem `bko.baselines.bench.environment_problem` finds.
    """
    require_tools([spec.tool for method, spec in bench.BENCH.items() if method.value in arms])


def require_tools(tools: Collection[str]) -> None:
    """Refuse a tool of `tools`, a directory under `bench/`, whose environment cannot run.

    `panel` calls it for its models outside the lock, each named as its tool, and
    `require_environments` for a run's bench arms, before either reads or fits anything.

    Raises:
        EvaluationError: Naming each problem `bko.baselines.bench_files.environment_problem`
            finds.
    """
    root = bench.bench_root()
    problems = [
        problem
        for tool in tools
        if (problem := bench_files.environment_problem(root / tool, tool)) is not None
    ]
    if problems:
        raise EvaluationError("; ".join(problems))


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

    `add` is `FIT_SINK`'s target: it writes a fit's record and syncs the file at once.
    """

    def __init__(self, path: Path, *, power: str, awake: str) -> None:
        """Create the file at `path`, holding the run's power reading and what holds it awake.

        Raises:
            FileExistsError: If `path` exists.
            FileNotFoundError: If its directory does not.
        """
        self.path = path
        self._host = {"power": power, "awake": awake}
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
        """Close the file."""
        self._file.close()

    def add(self, record: Mapping[str, object]) -> None:
        """Write one fit's record, as `bko.baselines.bench` passes it to `FIT_SINK`, and sync.

        Raises:
            ValueError: If it lacks a field of `FIELDS` the runner supplies.
        """
        line = {"kind": KIND, **record, **self._host}
        missing = [name for name in FIELDS if name not in line]
        if missing:
            msg = f"the fit record lacks {missing}"
            raise ValueError(msg)
        self._file.write(json.dumps({name: line[name] for name in FIELDS}) + "\n")
        self._file.flush()
        os.fsync(self._file.fileno())


def log_fits(path: Path) -> None:
    """Log the closed fits file's `fits path=%s lines=%d sha256=%s`.

    The scores are rendered before it runs, so a file it cannot read is logged as a WARNING
    (`fits path=%s unread`) and the scores still go out.
    """
    try:
        data = path.read_bytes()
    except OSError as exc:
        logger.warning("fits path=%s unread error=%s: %s", path, type(exc).__name__, exc)
        return
    digest = hashlib.sha256(data).hexdigest()
    logger.info("fits path=%s lines=%d sha256=%s", path, data.count(b"\n"), digest)


@contextmanager
def recorded(path: Path) -> Generator[None]:
    """Write each fit's record to a new fits file at `path` while the body runs, held awake.

    The machine must be on mains power; the file's lines and sha256 are logged once it closes.

    Raises:
        EvaluationError: As `require_mains` and `held_awake`.
        FileExistsError: If `path` exists.
        FileNotFoundError: If its directory does not.
    """
    found = require_mains()
    with held_awake() as awake, FitsFile(path, power=found, awake=awake) as fits:
        token = bench.FIT_SINK.set(fits.add)
        try:
            yield
        finally:
            bench.FIT_SINK.reset(token)
    log_fits(path)
