"""`bench/tabsyn/fit.py` under the real TabSyn on CUDA, run by `make tabsyn-test`.

Not part of the gate, which never imports torch: this drives the script through the in-lock
runner, `bko.baselines.bench`, with the interpreter of `bench/tabsyn/.venv` (`make tabsyn-env`),
on the common split every comparator is tested on, at the spec's device with its epochs and
sampling steps cut (ADR `research/modern-comparators`). The `zero` shim runs in the tool's
interpreter, and the script's data writing, selection split and refusals run on fixtures.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from bko.baselines.bench import BENCH, FIT_SINK, bench_method
from bko.baselines.request import Method
from tests._baselines_fixtures import EVALUATION_COLUMNS, QUOTA, cells_of, common_split


HERE = Path(__file__).resolve().parents[1]
PYTHON = HERE / ".venv" / "bin" / "python"
LOCK = HERE / "upstream.lock"
CUT = (("vae_epochs", 3), ("diffusion_epochs", 3), ("steps", 5))


def _fit_module() -> ModuleType:
    """`fit.py` loaded in the lock's interpreter; it imports only the standard library at load."""
    spec = importlib.util.spec_from_file_location("tabsyn_fit", HERE / "fit.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fill() -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """The kept rows of one real fill of the common split, epochs cut, and its fit records."""
    assert PYTHON.is_file(), "no bench/tabsyn/.venv; run make tabsyn-env"
    train, request = common_split()
    records: list[dict[str, object]] = []
    token = FIT_SINK.set(lambda record: records.append(dict(record)))
    try:
        baseline = bench_method(replace(BENCH[Method.TABSYN], parameters=CUT))(train, request)
    finally:
        FIT_SINK.reset(token)
    return baseline.added, records


ZERO = """
import importlib.util, json, random, sys
spec = importlib.util.spec_from_file_location("tabsyn_fit", sys.argv[1])
fit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fit)
sys.path.insert(0, str(fit.HERE))
import numpy as np, torch, zero
state = zero.random.get_state()
first = (random.random(), float(np.random.random()), float(torch.rand(1)))
zero.random.set_state(state)
again = (random.random(), float(np.random.random()), float(torch.rand(1)))
print(json.dumps({
    "file": zero.__file__,
    "restored": first == again,
    "batches": [list(batch) for batch in zero.iter_batches(list(range(7)), 3)],
    "gpus": len(zero.hardware.get_gpus_info()["devices"]),
    "count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
}))
"""
"""Imports `zero` from the directory `fit.py` puts first on `sys.path`, then calls its four
functions."""


def test_zero_is_the_local_module_and_stands_in_for_libzero():
    assert PYTHON.is_file(), "no bench/tabsyn/.venv; run make tabsyn-env"
    done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [str(PYTHON), "-I", "-c", ZERO, str(HERE / "fit.py")],
        capture_output=True,
        text=True,
        check=True,
        cwd="/",
    )
    found = json.loads(done.stdout)
    assert Path(found["file"]) == HERE / "zero" / "__init__.py"
    assert found["restored"]
    assert found["batches"] == [[0, 1, 2], [3, 4, 5], [6]]
    assert found["gpus"] == found["count"]
    bare = "import importlib.util; print(importlib.util.find_spec('zero'))"
    done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [str(PYTHON), "-I", "-c", bare], capture_output=True, text=True, check=True, cwd="/"
    )
    assert done.stdout.strip() == "None"


SCHEMA = {
    "frame": "toy",
    "label": "y",
    "columns": [
        {"name": "age", "kind": "whole", "range": [0, 120]},
        {"name": "sex", "kind": "categorical", "codes": [0, 1]},
        {"name": "chol", "kind": "fractional", "range": [0.0, 600.0]},
        {"name": "y", "kind": "label", "codes": [0, 1]},
    ],
}
TOY = pd.DataFrame(
    {
        "age": [50, 61, 47, 39, 58] * 4,
        "sex": [1, 0, 1, 0, 1] * 4,
        "chol": [200.5, 180.0, 240.25, 199.0, 210.0] * 4,
        "y": [1, 0, 1, 0, 0] * 4,
    }
)


def test_the_data_folder_holds_upstreams_arrays_and_info(tmp_path):
    fit = _fit_module()
    columns = fit._write_data(SCHEMA, TOY, 7, tmp_path / "frame", np)
    assert columns == ["age", "sex", "chol", "y"]
    info = json.loads((tmp_path / "frame" / "info.json").read_text(encoding="utf-8"))
    assert (info["num_col_idx"], info["cat_col_idx"], info["target_col_idx"]) == ([0, 2], [1], [3])
    assert info["idx_mapping"] == {"0": 0, "1": 2, "2": 1, "3": 3}
    assert info["idx_name_mapping"] == {"0": "age", "1": "sex", "2": "chol", "3": "y"}
    train = np.load(tmp_path / "frame" / "X_num_train.npy")
    test = np.load(tmp_path / "frame" / "X_num_test.npy")
    assert train.dtype == np.float32
    assert (len(train), len(test)) == (18, 2)
    assert np.load(tmp_path / "frame" / "y_train.npy").dtype.kind == "U"


@pytest.mark.parametrize("kind", ["whole", "categorical"])
def test_a_frame_without_numeric_or_categorical_features_is_refused(tmp_path, kind):
    columns = [c for c in SCHEMA["columns"] if c["kind"] in {kind, "label"}]
    with pytest.raises(SystemExit, match="needs numeric and categorical features; toy lacks one"):
        _fit_module()._write_data({**SCHEMA, "columns": columns}, TOY, 7, tmp_path, np)


def test_no_selection_split_keeping_every_code_is_refused():
    train = pd.DataFrame({"c": list(range(10))})
    with pytest.raises(SystemExit, match="no selection split of 1000"):
        _fit_module()._selection(train, ["c"], 7, np)


def test_a_drawn_frame_is_written_in_the_frames_columns_and_codes(tmp_path):
    fit = _fit_module()
    drawn = pd.DataFrame({0: [50.0], 1: ["1"], 2: [200.5], 3: ["0"]})
    fit._written(drawn, SCHEMA, ["age", "sex", "chol", "y"], tmp_path / "out.csv", pd)
    found = pd.read_csv(tmp_path / "out.csv")
    assert list(found.columns) == ["age", "sex", "chol", "y"]
    assert found.to_dict("records") == [{"age": 50.0, "sex": 1, "chol": 200.5, "y": 0}]
    fit._written(None, SCHEMA, ["age", "sex", "chol", "y"], tmp_path / "empty.csv", pd)
    assert (tmp_path / "empty.csv").read_text(encoding="utf-8") == "age,sex,chol,y\n"


def test_the_selection_split_is_carved_from_train():
    train, _ = common_split()
    fit = _fit_module()
    selection, kept = fit._selection(train, ["sex", "cp", "target"], 7, np)
    assert len(selection) == round(fit.SELECTION * len(train))
    assert sorted([*selection.index, *kept.index]) == sorted(train.index)
    for name in ("sex", "cp", "target"):
        assert set(kept[name]) == set(train[name])
    again, _ = fit._selection(train, ["sex", "cp", "target"], 7, np)
    assert list(again.index) == list(selection.index)


def test_a_missing_value_is_not_a_code_the_selection_split_must_keep():
    train = pd.DataFrame({"x": [1.0, 2.0] * 10, "c": [*[1.0, 2.0] * 9, np.nan, 1.0]})
    selection, kept = _fit_module()._selection(train, ["c"], 7, np)
    assert len(selection) + len(kept) == len(train)
    assert set(kept["c"].dropna()) == {1.0, 2.0}


def test_each_capped_module_calls_range_once_with_one_argument():
    """`_patched` caps every one-argument `range` of the module, which must be its epoch loop."""
    for module in ("tabsyn/main.py", "tabsyn/vae/main.py"):
        tree = ast.parse((HERE / "upstream" / module).read_text(encoding="utf-8"))
        calls = [
            len(node.args)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "range"
        ]
        assert calls == [1], module


def test_the_same_seed_gives_equal_rows_on_this_device():
    first, [record] = fill()
    second, _ = fill()
    assert first.to_csv() == second.to_csv()
    assert record["device"] == BENCH[Method.TABSYN].device
    url, commit = LOCK.read_text(encoding="utf-8").split()
    assert str(record["implementation"]).startswith(f"TabSyn {url}@{commit}, ")
    assert record["error"] is None
    assert record["torch"] is not None


def test_a_draw_returns_the_frames_columns():
    added, [record] = fill()
    assert list(added.columns) == EVALUATION_COLUMNS
    assert cells_of(added) == QUOTA
    assert record["kept_rows"] == sum(QUOTA.values())
