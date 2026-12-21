"""TabPFN as a classifier outside the lock (`bko.evaluate.bench_classifier`), with a fake child.

The gate never runs TabPFN: each test stands a fake `run` in for `bko.core.child.run`, which
answers `--probe` and writes the probabilities and provenance files a real `predict.py` writes.
`bench/tabpfn/tests/test_predict.py` runs the real tool under `make tabpfn-test`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bko.baselines.bench import FIT_SINK
from bko.core.child import ChildError, ChildTimeoutError
from bko.datasets.frames import SAMPLE_WEIGHT
from bko.datasets.uci import UCI_FRAME
from bko.evaluate.bench_classifier import SCORED, TIMEOUT_SECONDS, BenchClassifier
from bko.evaluate.classifier import BENCH_MODELS, PANEL, Model, build_tabpfn, probabilities
from bko.evaluate.errors import EvaluationError
from bko.evaluate.fit_log import FIELDS, FitsFile
from bko.evaluate.run_scores import _fitted
from bko.evaluate.scores import CALIBRATION_MEASURES, Measure, suffixed
from tests._baselines_fixtures import full_records
from tests._bench_fixtures import CHILD_PROVENANCE, WEIGHTS, fits, flag, opener, weights
from tests._corpus import REPO_ROOT


class FakeRun:
    """Stands in for `bko.core.child.run`: answers the probe, then writes P = `value` per row."""

    def __init__(
        self,
        *,
        probe: int = 0,
        code: int = 0,
        value: float = 0.25,
        extra: int = 0,
        provenance: bool = True,
    ) -> None:
        self.calls: list[tuple[list[str], dict[str, str], float]] = []
        self.probe, self.code, self.value, self.extra = probe, code, value, extra
        self.provenance = provenance

    def __call__(
        self, argv: Sequence[str], *, env: Mapping[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append((list(argv), dict(env), timeout))
        if "--probe" in argv:
            return subprocess.CompletedProcess(list(argv), self.probe, "", "no cuda here\n")
        if self.code == 0:
            rows = len(pd.read_csv(flag(argv, "--test"))) + self.extra
            out = pd.DataFrame({"probability": [self.value] * rows})
            out.to_csv(flag(argv, "--out"), index=False)
            provenance = {**CHILD_PROVENANCE, "device": flag(argv, "--device")}
            if self.provenance:
                path = Path(flag(argv, "--provenance"))
                path.write_text(json.dumps(provenance), encoding="utf-8")
        return subprocess.CompletedProcess(list(argv), self.code, "", "conditioning\n")


def tool_root(tmp_path: Path) -> Path:
    """A `bench/` root holding `tabpfn/predict.py`, its requirements and an empty interpreter."""
    root = tmp_path / "bench"
    (root / "tabpfn" / ".venv" / "bin").mkdir(parents=True)
    (root / "tabpfn" / ".venv" / "bin" / "python").write_text("", encoding="utf-8")
    (root / "tabpfn" / "predict.py").write_text("# a fake predict.py\n", encoding="utf-8")
    (root / "tabpfn" / "requirements.txt").write_text("tabpfn==10.3.0\n", encoding="utf-8")
    return root


def classifier(tmp_path: Path, run: FakeRun, data: bytes = WEIGHTS) -> BenchClassifier:
    return BenchClassifier(
        categorical=(2, 3),
        weights=weights(),
        data_dir=tmp_path / "data",
        root=tool_root(tmp_path),
        open_url=opener(data),
        run=run,
    )


X = np.array([[50.0, 1.0, 0.0, 2.0], [61.0, 0.0, 1.0, 3.0], [47.0, 1.0, 1.0, 1.0]])
Y = np.array([1, 0, 1])

pytestmark = pytest.mark.usefixtures("scored")


@pytest.fixture
def scored() -> Generator[None]:
    """Each test's fits score holdout 0's `none` arm, as `bko.evaluate.run_scores` sets it."""
    token = SCORED.set((0, "none"))
    try:
        yield
    finally:
        SCORED.reset(token)


def test_a_fit_outside_a_scored_arm_is_refused(tmp_path):
    run = FakeRun()
    token = SCORED.set(None)
    try:
        with fits() as found, pytest.raises(EvaluationError, match="no holdout and arm"):
            classifier(tmp_path, run).fit(X, Y).predict_proba(X)
    finally:
        SCORED.reset(token)
    assert (run.calls, found) == ([], [])


def test_an_arms_fit_names_its_holdout_and_arm(tmp_path):
    pipeline = build_tabpfn(UCI_FRAME)
    pipeline.set_params(
        model__weights=weights(),
        model__data_dir=tmp_path / "data",
        model__root=tool_root(tmp_path),
        model__open_url=opener(WEIGHTS),
        model__run=FakeRun(),
    )
    records = full_records().assign(**{SAMPLE_WEIGHT: 1.0})
    with fits() as found:
        _fitted(
            4,
            "bko-direct",
            records,
            records,
            factory=lambda _: pipeline,
            frame=UCI_FRAME,
            model=Model.TABPFN,
        )
    assert [(record["holdout"], record["arm"]) for record in found] == [(4, "bko-direct")]
    assert SCORED.get() == (0, "none")


def test_tabpfn_is_not_in_the_default_panel():
    assert Model.TABPFN not in PANEL
    assert set(BENCH_MODELS) == {Model.TABPFN}


def test_importing_classifier_never_imports_tabpfn():
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("PYTEST_", "COV_CORE_", "COVERAGE_"))
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['tabpfn'] = None; import bko.evaluate.classifier; print('ok')",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_unequal_sample_weights_are_refused(tmp_path):
    model = classifier(tmp_path, FakeRun())
    with pytest.raises(EvaluationError, match="unit weights"):
        model.fit(X, Y, sample_weight=[1.0, 2.0, 1.0])


def test_equal_sample_weights_are_kept_as_unit_weights(tmp_path):
    model = classifier(tmp_path, FakeRun()).fit(X, Y, sample_weight=[3.0, 3.0, 3.0])
    assert model.predict_proba(X).shape == (3, 2)


def test_the_child_gets_no_credential_and_the_pinned_weights_path(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    run = FakeRun()
    found = classifier(tmp_path, run).fit(X, Y).predict_proba(X)
    assert np.allclose(found, [[0.75, 0.25]] * 3)
    probe, fit = run.calls
    assert probe[0][-1] == "--probe"
    argv, env, timeout = fit
    assert argv[:2] == [
        str(tmp_path / "bench" / "tabpfn" / ".venv" / "bin" / "python"),
        str(tmp_path / "bench" / "tabpfn" / "predict.py"),
    ]
    path = Path(flag(argv, "--weights"))
    assert path.read_bytes() == WEIGHTS
    assert path.is_relative_to(tmp_path / "data")
    assert flag(argv, "--device") == "cuda"
    assert flag(argv, "--categorical") == "2,3"
    assert "ANTHROPIC_API_KEY" not in env
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["CUDA_VISIBLE_DEVICES"] == "0"
    assert env["OMP_NUM_THREADS"] == "1"
    assert timeout == TIMEOUT_SECONDS == 3600


def test_a_weights_file_with_another_sha256_is_never_passed(tmp_path):
    run = FakeRun()
    with pytest.raises(EvaluationError, match="fake-weights"):
        classifier(tmp_path, run, data=b"other bytes!").fit(X, Y).predict_proba(X)
    assert run.calls == []


def test_a_host_without_cuda_is_refused(tmp_path):
    run = FakeRun(probe=1)
    with pytest.raises(EvaluationError, match="sees no CUDA"):
        classifier(tmp_path, run).fit(X, Y).predict_proba(X)
    assert len(run.calls) == 1


@pytest.mark.parametrize(
    ("run", "message"),
    [
        (FakeRun(code=1), "its child exited"),
        (FakeRun(extra=1), "4 probabilities for 3 test rows"),
        (FakeRun(value=1.5), r"outside \[0, 1\]"),
    ],
    ids=["exit", "count", "range"],
)
def test_a_broken_output_is_refused(tmp_path, run, message):
    with pytest.raises(EvaluationError, match=message):
        classifier(tmp_path, run).fit(X, Y).predict_proba(X)


@pytest.mark.parametrize("labels", [[1, 0.5, 1], [1, 2, 0], ["1", "0", "1"]], ids=str)
def test_labels_other_than_0_and_1_are_refused_before_any_cast(tmp_path, labels):
    with pytest.raises(EvaluationError, match="scores a binary label"):
        classifier(tmp_path, FakeRun()).fit(X, np.array(labels, dtype=object))


def test_a_float_or_boolean_0_1_label_is_kept_as_integers(tmp_path):
    model = classifier(tmp_path, FakeRun()).fit(X, np.array([1.0, 0.0, True], dtype=object))
    assert model.y_.tolist() == [1, 0, 1]
    assert model.y_.dtype == np.int64


class Failing(FakeRun):
    """A `run` whose fit raises `error` after answering the probe."""

    def __init__(self, error: ChildError) -> None:
        super().__init__()
        self.error = error

    def __call__(
        self, argv: Sequence[str], *, env: Mapping[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        if "--probe" in argv:
            return super().__call__(argv, env=env, timeout=timeout)
        raise self.error


@pytest.mark.parametrize(
    ("error", "tail"),
    [
        (ChildError("the child broke"), ""),
        (ChildTimeoutError("ran past 1 s", seconds=1.0, stderr="epoch 3\n"), "epoch 3"),
    ],
    ids=["child", "timeout"],
)
def test_a_child_error_or_timeout_is_refused_with_its_line(tmp_path, error, tail):
    with fits() as found, pytest.raises(EvaluationError, match=f"tabpfn: {error}") as raised:
        classifier(tmp_path, Failing(error)).fit(X, Y).predict_proba(X)
    assert str(raised.value) == "\n".join(filter(None, (f"tabpfn: {error}", tail)))
    [record] = found
    assert str(record["error"]).startswith("EvaluationError: tabpfn: ")
    assert record["log_tail"] == tail


def test_a_missing_environment_is_refused_before_any_child(tmp_path):
    run = FakeRun()
    model = classifier(tmp_path, run).fit(X, Y)
    (tmp_path / "bench" / "tabpfn" / ".venv" / "bin" / "python").unlink()
    with fits() as found, pytest.raises(EvaluationError, match="run make tabpfn-env"):
        model.predict_proba(X)
    assert run.calls == []
    assert str(found[0]["error"]).startswith("EvaluationError: tabpfn: no ")


def test_an_unreadable_provenance_file_is_refused(tmp_path):
    with pytest.raises(EvaluationError, match="provenance"):
        classifier(tmp_path, FakeRun(provenance=False)).fit(X, Y).predict_proba(X)


def test_each_tabpfn_fit_writes_a_fits_line(tmp_path):
    path = tmp_path / "fits.jsonl"
    with FitsFile(path, power="mains", awake="none") as written:
        token, scored = FIT_SINK.set(written.add), SCORED.set((4, "bko-direct"))
        try:
            classifier(tmp_path, FakeRun()).fit(X, Y).predict_proba(X)
        finally:
            SCORED.reset(scored)
            FIT_SINK.reset(token)
    [line] = [json.loads(text) for text in path.read_text(encoding="utf-8").splitlines()]
    assert list(line) == list(FIELDS)
    assert (line["holdout"], line["arm"], line["tool"], line["device"]) == (
        4,
        "bko-direct",
        "tabpfn",
        "cuda",
    )
    assert line["error"] is None
    assert line["weights"][0]["revision"] == "0123abcd"
    assert line["log_tail"] == "conditioning"


def test_a_failed_tabpfn_fit_writes_its_line_with_the_error(tmp_path):
    with fits() as found, pytest.raises(EvaluationError):
        classifier(tmp_path, FakeRun(code=1)).fit(X, Y).predict_proba(X)
    [record] = found
    assert str(record["error"]).startswith("EvaluationError: tabpfn: its child exited")
    assert record["implementation"] is None
    assert set(FIELDS) - {"kind", "power", "awake"} <= set(record)


@pytest.mark.parametrize(
    ("run", "tail"),
    [
        (FakeRun(code=1), "conditioning"),
        (FakeRun(probe=1), "no cuda here"),
        (FakeRun(extra=1), "conditioning"),
        (FakeRun(provenance=False), "conditioning"),
    ],
    ids=["exit", "probe", "probabilities", "provenance"],
)
def test_a_failed_tabpfn_fits_line_keeps_the_childs_log(tmp_path, run, tail):
    with fits() as found, pytest.raises(EvaluationError):
        classifier(tmp_path, run).fit(X, Y).predict_proba(X)
    [record] = found
    assert record["log_tail"] == tail
    assert record["log_bytes"] == len(tail) + 1


def test_the_pipeline_passes_raw_features_measured_then_coded(tmp_path):
    pipeline = build_tabpfn(UCI_FRAME)
    model = pipeline.named_steps["model"]
    start = len(UCI_FRAME.numeric)
    assert model.categorical == tuple(range(start, start + len(UCI_FRAME.categorical)))
    run = FakeRun()
    pipeline.set_params(
        model__weights=weights(),
        model__data_dir=tmp_path / "data",
        model__root=tool_root(tmp_path),
        model__open_url=opener(WEIGHTS),
        model__run=run,
    )
    records = full_records().assign(**{SAMPLE_WEIGHT: 1.0})
    found = probabilities(
        records, records, factory=lambda _: pipeline, frame=UCI_FRAME, model=Model.TABPFN
    )
    assert np.allclose(found, 0.25)
    argv = run.calls[-1][0]
    assert flag(argv, "--categorical") == ",".join(map(str, model.categorical))


@pytest.mark.parametrize(
    "measure",
    [Measure.RECALL, Measure.PRECISION, Measure.AUC_PR, Measure.AUC_ROC, *CALIBRATION_MEASURES],
)
def test_every_measure_a_tabpfn_fit_writes_exists(measure):
    assert suffixed(measure, Model.TABPFN).value == f"{measure.value}-tabpfn"
