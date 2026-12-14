"""Comparator arms outside the lock: one fit in a child process, then draws on demand.

Each tool lives in `bench/<tool>/` with its own environment; its `fit.py` fits once on the
training rows the runner writes, then serves draws through `bench/common/session.py`. The runner
keeps the rows by `bko.baselines.synthesizers.fill`, so quota, rejection, the codebook check and
the shortfall rule stay in the lock, and a row whose rounded measured value lies outside the
training split's range is rejected like a row outside its stratum; a conditional tool is asked
stratum by stratum through `bko.baselines.bench_given.fill_given`, and each returned row is still
keyed in the lock. A timeout, crash, malformed event or a drawn file that differs from its event
is a `ToolError`, which the harness never retries. Each fit's provenance goes to `FIT_SINK` once
its fill ends. ADR `tooling/out-of-lock-comparator-arms` records the contract.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, NoReturn, Protocol

import pandas as pd

from bko.baselines.bench_given import Given, fill_given, schema
from bko.baselines.errors import BaselineError, OutputContractError, ShortfallError
from bko.baselines.fills import fill_names
from bko.baselines.records import Baseline, unit_weights, whole, within_split
from bko.baselines.request import Method, Request
from bko.baselines.synthesizers import MAX_DRAWN_ROWS, fill, holding
from bko.core.child import ChildError, Session, child_environment, thread_caps
from bko.datasets.errors import DatasetError
from bko.datasets.fetch import UrlOpener, default_data_dir, ensure, open_https
from bko.datasets.frames import FrameSpec
from bko.datasets.sources import Source


OFFLINE: Final[Mapping[str, str]] = MappingProxyType(
    {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
)
"""Keeps a tool from downloading weights itself: every weights file is a pinned `Source`."""

CUDA: Final[Mapping[str, str]] = MappingProxyType(
    {"CUDA_VISIBLE_DEVICES": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
)
"""A `cuda` arm's device and the cuBLAS workspace deterministic algorithms need."""

CPU: Final[Mapping[str, str]] = MappingProxyType({"CUDA_VISIBLE_DEVICES": ""})
"""A `cpu` arm sees no GPU."""

PROBE_SECONDS: Final = 600.0
"""The longest `fit.py --probe` may run."""

CHILD_FIELDS: Final = (
    "implementation",
    "freeze_sha256",
    "device",
    "gpu",
    "driver",
    "cuda",
    "torch",
    "versions",
)
"""The fields a tool's provenance file must hold; the runner adds the rest of a fit's record."""

REVISION: Final = re.compile(r"/resolve/([^/]+)/")
"""A Hugging Face file URL's revision."""


@dataclass(frozen=True, slots=True)
class BenchSpec:
    """One comparator's tool, device, timeouts and draw sizes.

    Attributes:
        tool: The directory under `bench/`, and the arm's name.
        device: `cpu` or `cuda`; fixed per arm, never by a flag.
        fit_timeout: The longest the fit may run before `ready`, in seconds.
        draw_timeout: The longest one draw may run, in seconds.
        batch: Rows asked per unconditioned draw.
        limit: Rows asked per fill before a quota still short is a shortfall; at most
            `MAX_DRAWN_ROWS`.
        threads: The thread caps the tool runs under.
        conditional: Whether the tool is asked per stratum with its `given` (`fill_given`).
        parameters: The tool's settings, passed in `parameters.json`.
        weights: Each pinned weights file the tool loads, by local path.
    """

    tool: str
    device: Literal["cpu", "cuda"]
    fit_timeout: float
    draw_timeout: float
    batch: int
    limit: int
    threads: int = 1
    conditional: bool = False
    parameters: tuple[tuple[str, object], ...] = ()
    weights: tuple[Source, ...] = field(default=())

    def __post_init__(self) -> None:
        """Refuse sizes and timeouts no fill can run under.

        Raises:
            ValueError: If a timeout is not positive, `batch` or `threads` is below 1, or `limit`
                is below 1 or above `MAX_DRAWN_ROWS`.
        """
        if not (self.fit_timeout > 0 and self.draw_timeout > 0):
            msg = f"{self.tool}: timeouts must be positive"
            raise ValueError(msg)
        if self.batch < 1 or self.threads < 1:
            msg = f"{self.tool}: batch {self.batch} and threads {self.threads} must be at least 1"
            raise ValueError(msg)
        if not 1 <= self.limit <= MAX_DRAWN_ROWS:
            msg = f"{self.tool}: limit {self.limit} is outside [1, {MAX_DRAWN_ROWS}]"
            raise ValueError(msg)


class ToolError(BaselineError):
    """A comparator's child broke the contract: it timed out, crashed or wrote a bad event or file.

    The harness never retries it (`bko.evaluate.filling.fill_arm`), so it stops the run.
    """


BENCH: Final[Mapping[Method, BenchSpec]] = MappingProxyType(
    {
        Method.ARF: BenchSpec(
            "arf", "cpu", fit_timeout=604800, draw_timeout=600, batch=10_000, limit=MAX_DRAWN_ROWS
        ),
        Method.FOREST_DIFFUSION: BenchSpec(
            "forest-diffusion",
            "cpu",
            fit_timeout=604800,
            draw_timeout=3600,
            batch=10_000,
            limit=MAX_DRAWN_ROWS,
            threads=8,
            parameters=(
                ("n_t", 50),
                ("duplicate_K", 100),
                ("max_depth", 7),
                ("n_estimators", 100),
                ("eta", 0.3),
            ),
        ),
    }
)
"""Each comparator outside the lock, by method; its `tool` is the method's value. The tree
ensembles run at their authors' defaults (ADR `research/tree-ensemble-comparators`)."""

FIT_SINK: Final[ContextVar[Callable[[Mapping[str, object]], None] | None]] = ContextVar(
    "fit_sink", default=None
)
"""Where each fit's provenance record goes; None drops it (`bko.evaluate.fit_log`)."""


class Child(Protocol):
    """What the runner needs of a child: `bko.core.child.Session`'s calls."""

    def event(self, timeout: float) -> Mapping[str, object]:
        """The next event."""
        ...

    def send(self, command: Mapping[str, object]) -> None:
        """Write one command."""
        ...

    def close(self, timeout: float) -> int:
        """End the commands and return the exit status."""
        ...

    def kill(self) -> None:
        """Kill the child's group if it still runs."""
        ...


class Spawn(Protocol):
    """Starts a child: `Session` itself, or a fake in a test."""

    def __call__(self, argv: Sequence[str], *, env: Mapping[str, str], log: Path) -> Child:
        """Start `argv` with `env`, its output in `log`."""
        ...


type Runner = Callable[[pd.DataFrame, Request], Baseline]
"""As `bko.baselines.methods.Runner`."""


def bench_root() -> Path:
    """`bench/` at the root of the checkout this package runs from.

    Raises:
        UnavailableError: As `default_data_dir`, outside a checkout.
    """
    return default_data_dir().parent / "bench"


def bench_method(
    spec: BenchSpec,
    *,
    spawn: Spawn = Session,
    data_dir: Path | None = None,
    root: Path | None = None,
    open_url: UrlOpener = open_https,
) -> Runner:
    """The runner of `spec`'s tool: one fit in a child per fill, then draws until the quota is met.

    `data_dir` holds the weights snapshots and `root` the `bench/` directory; each defaults to the
    checkout's. The fill's params are the spec's parameters, device and threads.
    """

    def run(train: pd.DataFrame, request: Request) -> Baseline:
        here = bench_root() if root is None else root
        return _Fit(spec, spawn, here / spec.tool).run(train, request, data_dir, open_url)

    return run


@dataclass(slots=True)
class _Fit:
    """One fill's fit of a tool and its draws, with what its provenance record reads."""

    spec: BenchSpec
    spawn: Spawn
    tool_dir: Path
    drawn_rows: int = 0
    draw_seconds: float = 0.0
    draws: int = 0

    def run(
        self, train: pd.DataFrame, request: Request, data_dir: Path | None, open_url: UrlOpener
    ) -> Baseline:
        """Fit and fill `request` in a child, pass the fit's record to `FIT_SINK`, and return.

        Raises:
            ToolError: If the tool's environment, weights or child break the contract.
            ShortfallError: As `fill` or `fill_given`, once the record is passed on.
            OutputContractError: If a drawn row breaks the frame's codes or holds no value.
        """
        spec = self.spec
        requirements = self._requirements()
        weights = self._weights(data_dir, open_url)
        with tempfile.TemporaryDirectory(prefix=f"bko-{spec.tool}-") as name:
            added, short, fitted = self._session(train, request, Path(name), weights)
        holdout, kind = fill_names()
        record = {
            **fitted,
            "holdout": holdout,
            "fill": kind,
            "tool": spec.tool,
            "arm": spec.tool,
            "seed": request.seed,
            "requirements_sha256": requirements,
            "weights": [entry for _, entry in weights],
            "threads": spec.threads,
            "draw_seconds": self.draw_seconds,
            "drawn_rows": self.drawn_rows,
            "kept_rows": len(added),
            "short": None if short is None else dict(short.short),
        }
        sink = FIT_SINK.get()
        if sink is not None:
            sink(record)
        params = {**dict(spec.parameters), "device": spec.device, "threads": spec.threads}
        if short is not None:
            raise holding(short, train, params) from None
        return Baseline(added=added, weights=unit_weights(train), params=params)

    def _session(
        self,
        train: pd.DataFrame,
        request: Request,
        work: Path,
        weights: list[tuple[Path, dict[str, object]]],
    ) -> tuple[pd.DataFrame, ShortfallError | None, dict[str, object]]:
        """Probe a `cuda` arm, fit in a child in `work`, fill, and read the provenance file.

        Returns:
            The kept rows, the shortfall that holds them if the fill fell short, and the
            provenance file's fields with the fit's seconds.
        """
        spec = self.spec
        env = child_environment({**thread_caps(spec.threads), **OFFLINE, **self._device()})
        if spec.device == "cuda":
            self._probe(env, work)
        argv = self._argv(train, request, work, [path for path, _ in weights])
        child = self.spawn(argv, env=env, log=work / "fit.log")
        try:
            ready = self._event(child, "ready", spec.fit_timeout)
            added, short = self._fill(child, train, request, work)
            code = self._call(child.close, spec.draw_timeout)
            if code != 0:
                self._fail(f"its child exited {code}")
            provenance = self._provenance(work / "provenance.json")
        finally:
            child.kill()
        return added, short, {**provenance, "fit_seconds": ready["fit_seconds"]}

    def _fail(self, problem: str) -> NoReturn:
        msg = f"{self.spec.tool}: {problem}"
        raise ToolError(msg)

    def _requirements(self) -> str:
        path = self.tool_dir / "requirements.txt"
        try:
            return hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            msg = f"{self.spec.tool}: {path} unread: {exc}; run make {self.spec.tool}-env"
            raise ToolError(msg) from exc

    def _weights(
        self, data_dir: Path | None, open_url: UrlOpener
    ) -> list[tuple[Path, dict[str, object]]]:
        """Each weights file made present and verified, with its record entry."""
        found: list[tuple[Path, dict[str, object]]] = []
        for source in self.spec.weights:
            try:
                root = default_data_dir() if data_dir is None else data_dir
                path = ensure(source, root, open_url=open_url)
            except (DatasetError, OSError) as exc:
                msg = f"{self.spec.tool}: weights {source.name} unavailable: {exc}"
                raise ToolError(msg) from exc
            revision = REVISION.search(source.url)
            entry: dict[str, object] = {
                "source": source.name,
                "revision": None if revision is None else revision.group(1),
                "file": source.filename,
                "sha256": source.sha256,
            }
            found.append((path, entry))
        return found

    def _device(self) -> Mapping[str, str]:
        return CUDA if self.spec.device == "cuda" else CPU

    def _python(self) -> list[str]:
        return [str(self.tool_dir / ".venv" / "bin" / "python"), str(self.tool_dir / "fit.py")]

    def _probe(self, env: Mapping[str, str], work: Path) -> None:
        """Refuse a host whose tool environment's torch sees no CUDA."""
        probe = self.spawn([*self._python(), "--probe"], env=env, log=work / "probe.log")
        try:
            code = self._call(probe.close, PROBE_SECONDS)
        finally:
            probe.kill()
        if code != 0:
            self._fail(f"the environment's torch sees no CUDA (probe exited {code})")

    def _argv(
        self, train: pd.DataFrame, request: Request, work: Path, weights: list[Path]
    ) -> list[str]:
        """Write the fit's inputs into `work` and return the script's command line."""
        frame = request.frame
        train.loc[:, list(frame.columns)].to_csv(work / "train.csv", index=False)
        (work / "schema.json").write_text(json.dumps(schema(frame)), encoding="utf-8")
        parameters = {"threads": self.spec.threads, "parameters": dict(self.spec.parameters)}
        (work / "parameters.json").write_text(json.dumps(parameters), encoding="utf-8")
        argv = [
            *self._python(),
            "--train",
            str(work / "train.csv"),
            "--schema",
            str(work / "schema.json"),
            "--seed",
            str(request.seed),
            "--device",
            self.spec.device,
            "--parameters",
            str(work / "parameters.json"),
        ]
        for path in weights:
            argv += ["--weights", str(path)]
        return [*argv, "--work", str(work), "--provenance", str(work / "provenance.json")]

    def _fill(
        self, child: Child, train: pd.DataFrame, request: Request, work: Path
    ) -> tuple[pd.DataFrame, ShortfallError | None]:
        """The kept rows, or a shortfall holding them.

        A drawn row whose rounded measured value lies outside `train`'s range is rejected, as a
        row outside its stratum is: it counts against `limit` and is never kept.
        """
        spec, frame = self.spec, request.frame

        def draw(rows: int, given: Given | None = None) -> pd.DataFrame:
            out = work / f"draw-{self.draws}.csv"
            self.draws += 1
            command: dict[str, object] = {"draw": rows, "out": str(out)}
            if given is not None:
                command["given"] = given
            started = time.perf_counter()
            self._call(child.send, command)
            event = self._event(child, "drawn", spec.draw_timeout)
            self.draw_seconds += time.perf_counter() - started
            self.drawn_rows += rows
            drawn = whole(self._drawn(out, event, rows, frame), frame)
            return drawn.loc[within_split(drawn, train, frame).all(axis="columns")]

        try:
            if spec.conditional:
                added = fill_given(draw, request, method=spec.tool, limit=spec.limit)
            else:
                added = fill(draw, request, method=spec.tool, batch=spec.batch, limit=spec.limit)
        except ShortfallError as exc:
            return exc.added, exc
        return added, None

    def _drawn(
        self, out: Path, event: Mapping[str, object], asked: int, frame: FrameSpec
    ) -> pd.DataFrame:
        """The drawn file's rows, once its bytes hash to the event's sha256 and fit the frame.

        Raises:
            ToolError: If the bytes differ, the file does not read as CSV, its row count is not
                the event's or exceeds `asked`, or its columns are not the frame's.
            OutputContractError: If a coded value or the label is outside its codes.
        """
        try:
            data = out.read_bytes()
        except OSError as exc:
            self._fail(f"drawn file {out} unread: {exc}")
        if hashlib.sha256(data).hexdigest() != event.get("sha256"):
            self._fail(f"{out.name} does not hash to its drawn event's sha256")
        try:
            rows = pd.read_csv(io.BytesIO(data)) if data.strip() else pd.DataFrame()
        except (ValueError, pd.errors.ParserError) as exc:
            self._fail(f"{out.name} is not a CSV: {exc}")
        if len(rows) != event.get("rows"):
            self._fail(f"{out.name} holds {len(rows)} rows; its event says {event.get('rows')}")
        if len(rows) > asked:
            self._fail(f"{out.name} holds {len(rows)} rows for a draw of {asked}")
        if list(rows.columns) != list(frame.columns):
            self._fail(f"{out.name}'s columns are {list(rows.columns)}, not the frame's")
        coded = {name: set(frame.codebook[name]) for name in frame.categorical}
        for name, codes in {**coded, frame.label: set(frame.label_codes)}.items():
            outside = sorted(set(rows[name].dropna()) - codes)
            if outside:
                msg = f"the output breaks its contract: {name} holds {outside}, outside its codes"
                raise OutputContractError(msg)
        return rows

    def _event(self, child: Child, kind: str, timeout: float) -> Mapping[str, object]:
        event = self._call(child.event, timeout)
        if event.get("event") != kind:
            self._fail(f"expected a {kind} event, got {dict(event)}")
        if kind == "ready":
            seconds = event.get("fit_seconds")
            if not _seconds(seconds):
                self._fail(f"its ready event's fit_seconds is {seconds!r}")
        return event

    def _call[T](self, call: Callable[..., T], *args: object) -> T:
        """`call(*args)`, a child's failure raised as a `ToolError`."""
        try:
            return call(*args)
        except ChildError as exc:
            msg = f"{self.spec.tool}: {exc}"
            raise ToolError(msg) from exc

    def _provenance(self, path: Path) -> dict[str, object]:
        """The fields `CHILD_FIELDS` names from the tool's provenance file.

        Raises:
            ToolError: If it is unreadable, not a JSON object, lacks a field, or names another
                device than the spec's.
        """
        try:
            found = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self._fail(f"provenance file {path.name} unread: {exc}")
        if not isinstance(found, dict):
            self._fail(f"provenance file {path.name} is not a JSON object")
        missing = [name for name in CHILD_FIELDS if name not in found]
        if missing:
            self._fail(f"provenance file {path.name} lacks {missing}")
        if found["device"] != self.spec.device:
            self._fail(f"provenance names device {found['device']!r}, not {self.spec.device!r}")
        return {name: found[name] for name in CHILD_FIELDS}


def _seconds(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )
