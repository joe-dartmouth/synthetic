"""`bench/great/fit.py` under the real GReaT on CUDA, run by `make great-test`.

Not part of the gate, which never imports torch: the parsing and prompt tests load `fit.py` in the
lock's interpreter, whose pandas and NumPy they pass in; the others drive the script through the
in-lock runner, `bko.baselines.bench`, with the interpreter of `bench/great/.venv`
(`make great-env`), on the common split every comparator is tested on, at the spec's device with
its epochs cut. The runner fetches GPT-2 medium's pinned files into `data/` once (ADR
`research/language-model-comparators`).
"""

from __future__ import annotations

import importlib.util
import subprocess
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from bko.baselines.bench import BENCH, FIT_SINK, bench_method
from bko.baselines.bench_given import given_of
from bko.baselines.request import Method
from bko.datasets.fetch import default_data_dir, ensure
from tests._baselines_fixtures import EVALUATION_COLUMNS, QUOTA, cells_of, common_split


HERE = Path(__file__).resolve().parents[1]
PYTHON = HERE / ".venv" / "bin" / "python"
CUT = (("epochs", 10), ("batch_size", 8), ("learning_rate", 5e-5), ("temperature", 0.7))
"""The spec's settings with its epochs cut to 10, at which GPT-2 medium writes the common split's
`column is value` rows; at one epoch it writes none that parse."""


def _fit_module() -> ModuleType:
    """`fit.py` loaded in the lock's interpreter; it imports only the standard library at load."""
    spec = importlib.util.spec_from_file_location("great_fit", HERE / "fit.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fill() -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """The kept rows of one real fill of the common split, epochs cut, and its fit records."""
    assert PYTHON.is_file(), "no bench/great/.venv; run make great-env"
    train, request = common_split()
    records: list[dict[str, object]] = []
    token = FIT_SINK.set(lambda record: records.append(dict(record)))
    try:
        baseline = bench_method(replace(BENCH[Method.GREAT], parameters=CUT))(train, request)
    finally:
        FIT_SINK.reset(token)
    return baseline.added, records


NO_NETWORK = """
import importlib.util, socket, sys

def refuse(*args, **kwargs):
    raise OSError("a network connection was attempted")

socket.socket.connect = refuse
socket.create_connection = refuse
spec = importlib.util.spec_from_file_location("great_fit", sys.argv[1])
fit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fit)
great = importlib.import_module("be_great.great")
fit.offline(great)
directory = fit.model_directory(sys.argv[3:], __import__("pathlib").Path(sys.argv[2]))
model = great.GReaT(str(directory), experiment_dir=sys.argv[2] + "-trainer", epochs=1)
print(type(model.model).__name__, model.model.num_parameters())
"""
"""Loads GReaT from the pinned files with every socket connection refused."""


def test_no_hub_request_is_made(tmp_path):
    assert PYTHON.is_file(), "no bench/great/.venv; run make great-env"
    paths = [str(ensure(source, default_data_dir())) for source in BENCH[Method.GREAT].weights]
    done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [str(PYTHON), "-c", NO_NETWORK, str(HERE / "fit.py"), str(tmp_path / "gpt2"), *paths],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
    )
    assert done.returncode == 0, done.stderr
    name, parameters = done.stdout.split()
    assert name == "GPT2LMHeadModel"
    assert 350_000_000 < int(parameters) < 360_000_000


def test_unparseable_rows_are_dropped_and_counted():
    fit = _fit_module()
    frame = pd.DataFrame(
        {
            "age": ["54", "placeholder", "61", "47", "58"],
            "sex": ["1", "0", "7", "1", None],
            "target": ["0", "1", "1", "x", "1"],
        }
    )
    tiny = {
        "columns": [
            {"name": "age", "kind": "whole", "range": [18, 100]},
            {"name": "sex", "kind": "categorical", "codes": [0, 1]},
            {"name": "target", "kind": "label", "codes": [0, 1]},
        ]
    }
    kept, dropped = fit.clean(frame, tiny, pd)
    assert dropped == 4
    assert kept.to_dict(orient="records") == [{"age": 54.0, "sex": 1, "target": 0}]


def test_each_prompt_names_the_given_columns():
    fit = _fit_module()
    train, request = common_split()
    given = given_of(next(iter(request.quota)), request)
    prompts = fit.prompts_for(given, train, 5, np.random.default_rng(0))
    assert len(prompts) == 5
    for prompt in prompts:
        assert prompt.endswith(",")
        pairs = [part.split(" is ") for part in prompt[:-1].split(", ")]
        assert [name for name, _ in pairs] == list(given)
        for name, value in pairs:
            [(kind, bounds)] = given[name].items()
            number = float(value)
            assert bounds[0] <= number <= bounds[1] if kind == "range" else number in bounds
    again = fit.prompts_for(given, train, 5, np.random.default_rng(0))
    assert again == prompts


def test_the_same_seed_gives_equal_rows_on_this_device():
    first, [record] = fill()
    second, _ = fill()
    assert first.to_csv() == second.to_csv()
    assert list(first.columns) == EVALUATION_COLUMNS
    assert cells_of(first) == QUOTA
    assert record["device"] == BENCH[Method.GREAT].device
    assert str(record["implementation"]).startswith("GReaT be-great 0.0.14, ")
    assert [entry["file"] for entry in record["weights"]] == [  # type: ignore[union-attr]
        source.filename for source in BENCH[Method.GREAT].weights
    ]
    assert record["error"] is None
