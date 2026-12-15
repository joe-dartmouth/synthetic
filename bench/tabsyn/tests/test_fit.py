"""`bench/tabsyn/fit.py` under the real TabSyn on CUDA, run by `make tabsyn-test`.

Not part of the gate, which never imports torch: this drives the script through the in-lock
runner, `bko.baselines.bench`, with the interpreter of `bench/tabsyn/.venv` (`make tabsyn-env`),
on the common split every comparator is tested on, at the spec's device with its epochs and
sampling steps cut (ADR `research/modern-comparators`).
"""

from __future__ import annotations

import ast
import importlib.util
import subprocess
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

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


def test_zero_is_the_local_module():
    assert PYTHON.is_file(), "no bench/tabsyn/.venv; run make tabsyn-env"
    code = "import zero, sys; print(zero.__file__)"
    done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [str(PYTHON), "-c", code], capture_output=True, text=True, check=True, cwd=HERE
    )
    assert Path(done.stdout.strip()) == HERE / "zero" / "__init__.py"
    bare = "import importlib.util; print(importlib.util.find_spec('zero'))"
    done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [str(PYTHON), "-I", "-c", bare], capture_output=True, text=True, check=True, cwd="/"
    )
    assert done.stdout.strip() == "None"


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
