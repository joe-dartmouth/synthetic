"""Comparator arms outside the lock: one fit in a child process, then draws on demand.

Each tool lives in `bench/<tool>/` with its own environment; its `fit.py` fits once on the
training rows the runner writes, then serves draws through `bench/common/session.py`. The runner
keeps the rows by `bko.baselines.synthesizers.fill`, so quota, rejection, the codebook check and
the shortfall rule stay in the lock, and a row whose rounded measured value lies outside the
training split's range is rejected like a row outside its stratum; a conditional tool is asked
stratum by stratum through `bko.baselines.bench_given.fill_given`, and each returned row is still
keyed in the lock. A timeout, crash, malformed event or a drawn file that differs from its event
is a `ToolError`, which the harness never retries. Each fit's record goes to `FIT_SINK` once its
fill ends, a failed fit's too, with its error and its log's last lines, and the fit's start, its
`ready`, each draw and its end are logged (`bench fit`, `bench ready`, `bench draw`, `bench exit`,
`bench failed`). ADR `tooling/out-of-lock-comparator-arms` records the contract.
"""

from __future__ import annotations

import json
import logging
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

from bko.baselines import bench_files
from bko.baselines.bench_files import CHILD_FIELDS, file_sha256, log_summary, log_tail
from bko.baselines.bench_given import Given, fill_given, schema
from bko.baselines.errors import ShortfallError, ToolError
from bko.baselines.fills import fill_names
from bko.baselines.records import Baseline, unit_weights, whole, within_split
from bko.baselines.request import Method, Request
from bko.baselines.synthesizers import MAX_DRAWN_ROWS, fill, holding
from bko.core.child import ChildError, Session, child_environment, exit_status, thread_caps
from bko.datasets.errors import DatasetError
from bko.datasets.fetch import UrlOpener, default_data_dir, ensure, open_https
from bko.datasets.sources import Source
from bko.datasets.synthea_run import CHILD_ENVIRONMENT


logger = logging.getLogger(__name__)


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


def is_bench_arm(name: str) -> bool:
    """Whether `name` is the arm of a comparator outside the lock, as `BENCH` holds when called."""
    return name in {method.value for method in BENCH}


def environment_problem(spec: BenchSpec) -> str | None:
    """Why `spec`'s tool cannot run from the checkout's `bench/`, or None when it can.

    Its environment's interpreter must exist, and a tool with an `upstream.lock` must have its
    clone's `HEAD` at the locked commit; each problem names `make <tool>-env`.
    """
    return bench_files.environment_problem(bench_root() / spec.tool, spec.tool)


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
    """One fill's fit of a tool and its draws, with what its record reads."""

    spec: BenchSpec
    spawn: Spawn
    tool_dir: Path
    drawn_rows: int = 0
    draw_seconds: float = 0.0
    draws: int = 0
    fit_seconds: float | None = None
    names: tuple[int, str] = (-1, "none")

    def run(
        self, train: pd.DataFrame, request: Request, data_dir: Path | None, open_url: UrlOpener
    ) -> Baseline:
        """Fit and fill `request` in a child, pass the fit's record to `FIT_SINK`, and return.

        A fit that raises passes its record too, with the error, before the error goes on.

        Raises:
            ToolError: If the tool's environment, weights or child break the contract.
            ShortfallError: As `fill` or `fill_given`, once the record is passed on.
            OutputContractError: If a drawn row breaks the frame's codes or holds no value.
        """
        spec = self.spec
        self.names = fill_names()
        record: dict[str, object] = {
            "holdout": self.names[0],
            "fill": self.names[1],
            "tool": spec.tool,
            "arm": spec.tool,
            "seed": request.seed,
            "requirements_sha256": file_sha256(self.tool_dir / "requirements.txt", spec.tool),
            "script_sha256": file_sha256(self.tool_dir / "fit.py", spec.tool),
            "threads": spec.threads,
            **bench_files.host(),
        }
        weights = self._weights(data_dir, open_url)
        record["weights"] = [entry for _, entry in weights]
        record["started"] = bench_files.utc_now()
        started = time.perf_counter()
        holdout, kind = self.names
        logger.info(
            "bench fit holdout=%d fill=%s tool=%s seed=%d device=%s threads=%d",
            *(holdout, kind, spec.tool, request.seed, spec.device, spec.threads),
        )
        with tempfile.TemporaryDirectory(prefix=f"bko-{spec.tool}-") as name:
            work = Path(name)
            try:
                added, short, fitted = self._session(train, request, work, weights)
            except BaseException as exc:
                error = f"{type(exc).__name__}: {exc}"
                elapsed = time.perf_counter() - started
                logger.warning(
                    "bench failed holdout=%d fill=%s tool=%s elapsed=%.1f error=%s",
                    *(holdout, kind, spec.tool, elapsed, error),
                )
                failed = {**dict.fromkeys(CHILD_FIELDS), "kept_rows": None, "short": None}
                self._sink({**record, **failed}, error, started, work)
                raise
            kept = {"kept_rows": len(added), "short": None if short is None else dict(short.short)}
            self._sink({**record, **fitted, **kept}, None, started, work)
        params = {**dict(spec.parameters), "device": spec.device, "threads": spec.threads}
        if short is not None:
            raise holding(short, train, params) from None
        return Baseline(added=added, weights=unit_weights(train), params=params)

    def _sink(
        self, record: dict[str, object], error: str | None, started: float, work: Path
    ) -> None:
        """Pass `record` to `FIT_SINK` with the fit's seconds, counts, end, error and log."""
        size, lines = log_summary(work / "fit.log")
        sink = FIT_SINK.get()
        if sink is not None:
            sink(
                {
                    **record,
                    "fit_seconds": self.fit_seconds,
                    "draw_seconds": self.draw_seconds,
                    "drawn_rows": self.drawn_rows,
                    "ended": bench_files.utc_now(),
                    "elapsed_seconds": time.perf_counter() - started,
                    "error": error,
                    "log_bytes": size,
                    "log_tail": lines,
                }
            )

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
            provenance file's fields.
        """
        spec = self.spec
        caps = {**CHILD_ENVIRONMENT, **thread_caps(spec.threads), **OFFLINE, **self._device()}
        env = child_environment(caps)
        if spec.device == "cuda":
            self._probe(env, work)
        argv = self._argv(train, request, work, [path for path, _ in weights])
        log = work / "fit.log"
        child = self.spawn(argv, env=env, log=log)
        started = time.perf_counter()
        try:
            ready = self._event(child, "ready", spec.fit_timeout)
            seconds = ready["fit_seconds"]
            self.fit_seconds = float(seconds) if isinstance(seconds, int | float) else None
            logger.info(
                "bench ready holdout=%d fill=%s tool=%s fit_seconds=%.1f",
                *self.names,
                spec.tool,
                self.fit_seconds,
            )
            added, short = self._fill(child, train, request, work)
            code = self._call(child.close, spec.draw_timeout)
            logger.info(
                "bench exit holdout=%d fill=%s tool=%s status=%d elapsed=%.1f",
                *self.names,
                spec.tool,
                code,
                time.perf_counter() - started,
            )
            if code != 0:
                self._fail(f"its child exited, {exit_status(code)}\n{log_tail(log)}")
            provenance = bench_files.provenance(work / "provenance.json", spec.device, spec.tool)
        finally:
            child.kill()
        return added, short, provenance

    def _fail(self, problem: str) -> NoReturn:
        msg = f"{self.spec.tool}: {problem}"
        raise ToolError(msg)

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
        log = work / "probe.log"
        probe = self.spawn([*self._python(), "--probe"], env=env, log=log)
        try:
            code = self._call(probe.close, PROBE_SECONDS)
        finally:
            probe.kill()
        if code != 0:
            problem = f"the environment's torch sees no CUDA (probe {exit_status(code)})"
            self._fail(f"{problem}\n{log_tail(log)}")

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
            seconds = time.perf_counter() - started
            self.draw_seconds += seconds
            self.drawn_rows += rows
            drawn = whole(bench_files.drawn_rows(out, event, rows, frame, spec.tool), frame)
            inside = drawn.loc[within_split(drawn, train, frame).all(axis="columns")]
            logger.info(
                "bench draw holdout=%d fill=%s tool=%s asked=%d returned=%d within=%d seconds=%.2f",
                *(*self.names, spec.tool, rows, len(drawn), len(inside), seconds),
            )
            return inside

        try:
            if spec.conditional:
                added = fill_given(draw, request, method=spec.tool, limit=spec.limit)
            else:
                added = fill(draw, request, method=spec.tool, batch=spec.batch, limit=spec.limit)
        except ShortfallError as exc:
            return exc.added, exc
        return added, None

    def _event(self, child: Child, kind: str, timeout: float) -> Mapping[str, object]:
        return bench_files.checked_event(self._call(child.event, timeout), kind, self.spec.tool)

    def _call[T](self, call: Callable[..., T], *args: object) -> T:
        """`call(*args)`, a child's failure raised as a `ToolError`."""
        try:
            return call(*args)
        except ChildError as exc:
            msg = f"{self.spec.tool}: {exc}"
            raise ToolError(msg) from exc
