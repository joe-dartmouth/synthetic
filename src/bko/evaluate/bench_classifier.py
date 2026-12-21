"""TabPFN as a classifier outside the lock: an estimator whose fit and prediction run in a child.

`BenchClassifier` is a scikit-learn estimator. `fit` only keeps the training arrays, refusing
unequal sample weights, since the tool is conditioned on the whole retained split with unit
weights. `predict_proba` writes the arrays as CSVs, makes the pinned weights file present and
verified (`bko.datasets.fetch.ensure`), probes the tool's environment for CUDA, then runs
`bench/<tool>/predict.py` through `bko.core.child.run` in the environment a comparator arm's child
gets (`bko.baselines.bench`): no credential, the device's variables, one thread per pool. It
checks one probability in [0, 1] per test row and passes the fit's record, a failed fit's too, to
`bko.baselines.bench.FIT_SINK` with the holdout and arm `SCORED` names. Importing it imports no
tool. ADRs `research/classifier-panel` and `research/modern-comparators` record why.
"""

from __future__ import annotations

import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from pathlib import Path
from subprocess import CompletedProcess  # ruff: ignore[suspicious-subprocess-import]
from typing import Final, Self

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from bko.baselines import bench_files
from bko.baselines.bench import CPU, CUDA, FIT_SINK, OFFLINE, bench_root
from bko.baselines.bench_weights import TABPFN_3_5, present
from bko.baselines.errors import ToolError
from bko.core.child import ChildError, child_environment, exit_status, tail, thread_caps
from bko.core.child import run as run_child
from bko.datasets.errors import DatasetError
from bko.datasets.fetch import UrlOpener, default_data_dir, open_https
from bko.datasets.sources import Source
from bko.datasets.synthea_run import CHILD_ENVIRONMENT
from bko.evaluate.errors import EvaluationError


TOOL: Final = "tabpfn"
"""The directory under `bench/` and the name each fit's record carries."""

TIMEOUT_SECONDS: Final = 3600.0
"""The longest one fit and prediction may run: TabPFN's ceiling, set from its quiet-machine pilot
(ADR `research/modern-comparators`, Decision)."""

PROBE_SECONDS: Final = 600.0
"""The longest `predict.py --probe` may run."""

SCORED: Final[ContextVar[tuple[int, str] | None]] = ContextVar("scored", default=None)
"""The holdout and arm whose training set is being scored; set around each arm's classifier fits
(`bko.evaluate.run_scores`), so a fit's record names them. A fit with it unset is refused."""

type Run = Callable[..., CompletedProcess[str]]
"""Runs a child as `bko.core.child.run` does: `run(argv, env=..., timeout=...)`."""


class BenchClassifier(ClassifierMixin, BaseEstimator):
    """A binary classifier whose fit and prediction are one run of `bench/<tool>/predict.py`.

    Attributes:
        categorical: The coded features' positions among the features.
        seed: The tool's random state.
        device: `cuda` for TabPFN; fixed per model, never by a flag.
        tool: The directory under `bench/`.
        weights: The pinned weights file the tool loads.
        data_dir: The data root the weights live under; the checkout's when None.
        root: The `bench/` directory; the checkout's when None.
        open_url: The HTTPS opener a missing weights file is fetched through.
        run: Runs the child.
        x_: The training features `fit` kept.
        y_: The training labels `fit` kept, each 0 or 1.
        classes_: The labels the probabilities' columns stand for, 0 then 1.
    """

    x_: npt.NDArray[np.float64]
    y_: npt.NDArray[np.int64]
    classes_: npt.NDArray[np.int64]

    def __init__(
        self,
        categorical: tuple[int, ...] = (),
        seed: int = 0,
        device: str = "cuda",
        tool: str = TOOL,
        weights: Source = TABPFN_3_5,
        data_dir: Path | None = None,
        root: Path | None = None,
        open_url: UrlOpener = open_https,
        run: Run = run_child,
    ) -> None:
        """Hold the settings; scikit-learn reads each one back by its name."""
        self.categorical = categorical
        self.seed = seed
        self.device = device
        self.tool = tool
        self.weights = weights
        self.data_dir = data_dir
        self.root = root
        self.open_url = open_url
        self.run = run

    def fit(
        self,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        sample_weight: npt.ArrayLike | None = None,
    ) -> Self:
        """Keep the training arrays for `predict_proba`.

        Raises:
            EvaluationError: If the sample weights are not all equal, or the labels are not 0
                and 1.
        """
        if sample_weight is not None:
            weights = np.asarray(sample_weight, dtype="float64")
            if weights.size and not np.all(weights == weights[0]):
                msg = f"{self.tool} is conditioned with unit weights; these weights differ"
                raise EvaluationError(msg)
        labels = np.asarray(y)
        found = np.unique(labels).tolist()
        if set(found) - {0, 1}:
            msg = f"{self.tool} scores a binary label; the labels are {found}"
            raise EvaluationError(msg)
        self.x_ = np.asarray(x, dtype="float64")
        self.y_ = labels.astype("int64")
        self.classes_ = np.array([0, 1], dtype="int64")
        return self

    def predict_proba(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Each row's P(label 0) and P(label 1), from one run of the tool.

        Raises:
            EvaluationError: If `SCORED` is unset, the weights cannot be made present, the
                environment is absent or sees no CUDA, the child fails or times out, or its output
                is not one probability in [0, 1] per row.
        """
        test = np.asarray(x, dtype="float64")
        record: dict[str, object] = self._record()
        started = time.perf_counter()
        logs: list[str] = []
        with tempfile.TemporaryDirectory(prefix=f"bko-{self.tool}-") as name:
            work = Path(name)
            try:
                positive, provenance = self._predict(test, work, record, logs)
            except BaseException as exc:
                log = "".join([*logs, _stderr(exc)])
                _sink(record, started, log, f"{type(exc).__name__}: {exc}")
                raise
            _sink({**record, **provenance}, started, "".join(logs), None)
        return np.column_stack([1.0 - positive, positive])

    def _tool_dir(self) -> Path:
        return (bench_root() if self.root is None else self.root) / self.tool

    def _record(self) -> dict[str, object]:
        """The record's fields known before the child runs; its child fields null.

        Raises:
            EvaluationError: If `SCORED` is unset, so the record could not name its holdout and
                arm.
        """
        scored = SCORED.get()
        if scored is None:
            msg = f"{self.tool}: no holdout and arm are being scored; set SCORED around the fit"
            raise EvaluationError(msg)
        holdout, arm = scored
        tool_dir = self._tool_dir()
        return {
            **dict.fromkeys(bench_files.CHILD_FIELDS),
            "holdout": holdout,
            "arm": arm,
            "fill": "score",
            "seed": self.seed,
            "tool": self.tool,
            "script_sha256": _sha256(tool_dir / "predict.py", self.tool),
            "requirements_sha256": _sha256(tool_dir / "requirements.txt", self.tool),
            "weights": [],
            "threads": 1,
            "parameters": None,
            **bench_files.host(),
            "started": bench_files.utc_now(),
            "draw_seconds": None,
            "drawn_rows": None,
            "dropped_rows": None,
            "kept_rows": None,
            "short": None,
        }

    def _predict(
        self,
        test: npt.NDArray[np.float64],
        work: Path,
        record: dict[str, object],
        logs: list[str],
    ) -> tuple[npt.NDArray[np.float64], dict[str, object]]:
        """Run the tool on the kept training arrays and `test`; its probabilities and record.

        The run's stderr, or a failed probe's, is appended to `logs` before anything else is
        checked, so a failed fit's record keeps it; a timed-out child's is on its error
        (`_stderr`).
        """
        tool_dir = self._tool_dir()
        problem = bench_files.environment_problem(tool_dir, self.tool)
        if problem is not None:
            raise EvaluationError(problem)
        weights = self._weights(record)
        device = CUDA if self.device == "cuda" else CPU
        env = child_environment({**CHILD_ENVIRONMENT, **thread_caps(1), **OFFLINE, **device})
        python = [str(tool_dir / ".venv" / "bin" / "python"), str(tool_dir / "predict.py")]
        if self.device == "cuda":
            probe = self._child([*python, "--probe"], env, PROBE_SECONDS)
            if probe.returncode != 0:
                logs.append(probe.stderr)
                msg = f"{self.tool}: the environment's torch sees no CUDA (probe "
                msg += f"{exit_status(probe.returncode)})\n{tail(probe.stderr)}"
                raise EvaluationError(msg)
        argv = self._argv(python, test, work, weights)
        started = time.perf_counter()
        done = self._child(argv, env, TIMEOUT_SECONDS)
        logs.append(done.stderr)
        seconds = time.perf_counter() - started
        if done.returncode != 0:
            msg = f"{self.tool}: its child exited, {exit_status(done.returncode)}\n"
            raise EvaluationError(msg + tail(done.stderr))
        positive = _probabilities(work / "probabilities.csv", len(test), self.tool)
        try:
            found = bench_files.provenance(work / "provenance.json", self.device, self.tool)
        except ToolError as exc:
            raise EvaluationError(str(exc)) from exc
        return positive, {**found, "fit_seconds": seconds}

    def _argv(
        self, python: list[str], test: npt.NDArray[np.float64], work: Path, weights: Path
    ) -> list[str]:
        """Write the training and test CSVs into `work`; return the tool's command line."""
        columns = [f"x{i}" for i in range(self.x_.shape[1])]
        train = pd.DataFrame(self.x_, columns=columns).assign(label=self.y_)
        train.to_csv(work / "train.csv", index=False, float_format="%.17g")
        tested = pd.DataFrame(test, columns=columns)
        tested.to_csv(work / "test.csv", index=False, float_format="%.17g")
        return [
            *python,
            "--train",
            str(work / "train.csv"),
            "--test",
            str(work / "test.csv"),
            "--weights",
            str(weights),
            "--categorical",
            ",".join(map(str, self.categorical)),
            "--device",
            self.device,
            "--seed",
            str(self.seed),
            "--out",
            str(work / "probabilities.csv"),
            "--provenance",
            str(work / "provenance.json"),
        ]

    def _child(
        self, argv: Sequence[str], env: Mapping[str, str], timeout: float
    ) -> CompletedProcess[str]:
        try:
            return self.run(argv, env=env, timeout=timeout)
        except ChildError as exc:
            found = tail(getattr(exc, "stderr", ""))
            msg = f"{self.tool}: {exc}" + (f"\n{found}" if found else "")
            raise EvaluationError(msg) from exc

    def _weights(self, record: dict[str, object]) -> Path:
        """The weights file made present and verified, its entry added to `record`."""
        source = self.weights
        try:
            root = default_data_dir() if self.data_dir is None else self.data_dir
            path, entry = present(source, root, self.open_url)
        except (DatasetError, OSError) as exc:
            msg = f"{self.tool}: weights {source.name} unavailable: {exc}"
            raise EvaluationError(msg) from exc
        record["weights"] = [entry]
        return path


def _sha256(path: Path, tool: str) -> str:
    try:
        return bench_files.file_sha256(path, tool)
    except ToolError as exc:
        raise EvaluationError(str(exc)) from exc


def _stderr(error: BaseException) -> str:
    """A timed-out child's stderr so far; empty for any other error, whose log `logs` holds."""
    found = getattr(error.__cause__, "stderr", None)
    return found if isinstance(found, str) else ""


def _probabilities(path: Path, rows: int, tool: str) -> npt.NDArray[np.float64]:
    """The `probability` column of the tool's output, once it holds one value in [0, 1] per row.

    Raises:
        EvaluationError: If the file is unreadable, lacks the column, holds another row count, or
            a value outside [0, 1] or not finite.
    """
    try:
        found = pd.read_csv(path)["probability"].to_numpy(dtype="float64")
    except (OSError, ValueError, KeyError) as exc:
        msg = f"{tool}: its probabilities are unread: {exc}"
        raise EvaluationError(msg) from exc
    if len(found) != rows:
        msg = f"{tool}: {len(found)} probabilities for {rows} test rows"
        raise EvaluationError(msg)
    if not np.all(np.isfinite(found) & (found >= 0) & (found <= 1)):
        msg = f"{tool}: a probability lies outside [0, 1]"
        raise EvaluationError(msg)
    return found


def _sink(record: Mapping[str, object], started: float, log: str, error: str | None) -> None:
    """Pass the fit's record to `FIT_SINK` with its end, elapsed time, error and log."""
    sink = FIT_SINK.get()
    if sink is None:
        return
    sink(
        {
            "fit_seconds": None,
            **record,
            "ended": bench_files.utc_now(),
            "elapsed_seconds": time.perf_counter() - started,
            "error": error,
            "log_bytes": len(log.encode()),
            "log_tail": tail(log),
        }
    )
