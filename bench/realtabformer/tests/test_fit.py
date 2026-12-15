"""`bench/realtabformer/fit.py` under the real REaLTabFormer on CUDA, by `make realtabformer-test`.

Not part of the gate, which never imports torch: the column-order test loads `fit.py` in the lock's
interpreter, whose pandas it passes in; the others run the package in the interpreter of
`bench/realtabformer/.venv` (`make realtabformer-env`), on the common split every comparator is
tested on, at the spec's device with its epochs cut and the critic every epoch (ADR
`research/language-model-comparators`).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pandas as pd

from bko.baselines.bench import BENCH, FIT_SINK, bench_method
from bko.baselines.bench_given import given_fields, schema
from bko.baselines.request import Method
from tests._baselines_fixtures import EVALUATION_COLUMNS, QUOTA, cells_of, common_split


HERE = Path(__file__).resolve().parents[1]
PYTHON = HERE / ".venv" / "bin" / "python"
CUT = (("epochs", 2), ("batch_size", 8), ("n_critic", 1), ("n_critic_stop", 2))


def _fit_module() -> ModuleType:
    """`fit.py` loaded in the lock's interpreter; it imports only the standard library at load."""
    spec = importlib.util.spec_from_file_location("realtabformer_fit", HERE / "fit.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fill() -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """The kept rows of one real fill of the common split, epochs cut, and its fit records."""
    assert PYTHON.is_file(), "no bench/realtabformer/.venv; run make realtabformer-env"
    train, request = common_split()
    records: list[dict[str, object]] = []
    token = FIT_SINK.set(lambda record: records.append(dict(record)))
    try:
        spec = replace(BENCH[Method.REALTABFORMER], parameters=CUT)
        baseline = bench_method(spec)(train, request)
    finally:
        FIT_SINK.reset(token)
    return baseline.added, records


CRITIC = """
import importlib.util, json, sys
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location("realtabformer_fit", sys.argv[1])
fit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fit)
schema = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
frame = fit.encoded(pd.read_csv(sys.argv[3]), schema)
bench = __import__("realtabformer.rtf_analyze", fromlist=["SyntheticDataBench"]).SyntheticDataBench
read = []
for name in ("compute_sensitivity_metric", "compute_sensitivity_threshold"):
    package = getattr(bench, name)

    def recorded(*args, _package=package, **kwargs):
        for key in ("original", "test", "train_data"):
            if key in kwargs:
                read.append(kwargs[key])
        return _package(*args, **kwargs)

    setattr(bench, name, staticmethod(recorded))
parameters = json.loads(sys.argv[4])
fit.trained(frame, parameters, 0, sys.argv[5], Path(sys.argv[6]))
rows = {tuple(row) for row in frame.astype(str).itertuples(index=False)}
seen = [
    tuple(row)
    for part in read
    for row in part.loc[:, frame.columns].astype(str).itertuples(index=False)
]
print(len(read), len(seen), sum(row not in rows for row in seen))
"""
"""Trains on the training frame with the critic's readers recorded; prints the frames read, the
rows read, and how many of them are not training rows."""


def test_the_critic_reads_only_training_rows(tmp_path):
    assert PYTHON.is_file(), "no bench/realtabformer/.venv; run make realtabformer-env"
    train, request = common_split()
    frame = request.frame
    train.loc[:, list(frame.columns)].to_csv(tmp_path / "train.csv", index=False)
    found = {**schema(frame), "given": list(given_fields(request))}
    (tmp_path / "schema.json").write_text(json.dumps(found), encoding="utf-8")
    argv = [
        str(PYTHON),
        "-c",
        CRITIC,
        str(HERE / "fit.py"),
        str(tmp_path / "schema.json"),
        str(tmp_path / "train.csv"),
        json.dumps(dict(CUT)),
        BENCH[Method.REALTABFORMER].device,
        str(tmp_path / "work"),
    ]
    done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        argv, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr[-2000:]
    frames, rows, outside = map(int, done.stdout.split()[-3:])
    assert frames > 0
    assert rows > 0
    assert outside == 0


def test_the_seed_input_columns_are_the_frames_first():
    fit = _fit_module()
    train, request = common_split()
    found = {**schema(request.frame), "given": list(given_fields(request))}
    encoded = fit.encoded(train, found)
    given = list(given_fields(request))
    assert list(encoded.columns[: len(given)]) == given
    assert sorted(encoded.columns) == sorted(request.frame.columns)
    coded = [c["name"] for c in found["columns"] if "codes" in c]
    assert all(encoded[name].map(type).eq(str).all() for name in coded)


def test_the_same_seed_gives_equal_rows_on_this_device():
    first, [record] = fill()
    second, _ = fill()
    assert first.to_csv() == second.to_csv()
    assert list(first.columns) == EVALUATION_COLUMNS
    assert cells_of(first) == QUOTA
    assert record["device"] == BENCH[Method.REALTABFORMER].device
    assert str(record["implementation"]).startswith("REaLTabFormer realtabformer 0.2.4, ")
    assert record["error"] is None
    assert record["torch"] is not None
