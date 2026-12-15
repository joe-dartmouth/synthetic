"""`bench/great/fit.py` under the real GReaT on CUDA, run by `make great-test`.

Not part of the gate, which runs the script's own logic on stand-ins
(`tests/test_bench_fit_scripts.py`): these drive the script through the in-lock runner,
`bko.baselines.bench`, with the interpreter of `bench/great/.venv` (`make great-env`), on the common
split every comparator is tested on, at the spec's device with its epochs cut. The runner fetches
GPT-2 medium's pinned files into `data/` once (ADR `research/language-model-comparators`).
"""

from __future__ import annotations

import subprocess
from dataclasses import replace
from pathlib import Path

import pandas as pd

from bko.baselines.bench import BENCH, FIT_SINK, bench_method
from bko.baselines.request import Method
from bko.datasets.fetch import default_data_dir, ensure
from tests._baselines_fixtures import EVALUATION_COLUMNS, QUOTA, cells_of, common_split


HERE = Path(__file__).resolve().parents[1]
PYTHON = HERE / ".venv" / "bin" / "python"
CUT = (("epochs", 10), ("batch_size", 8), ("learning_rate", 5e-5), ("temperature", 0.7))
"""The spec's settings with its epochs cut to 10, at which GPT-2 medium writes the common split's
`column is value` rows; at one epoch it writes none that parse."""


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
socket.getaddrinfo = refuse
spec = importlib.util.spec_from_file_location("great_fit", sys.argv[1])
fit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fit)
great = importlib.import_module("be_great.great")
fit._offline(great)
directory = fit._model_directory(sys.argv[3:], __import__("pathlib").Path(sys.argv[2]))
model = great.GReaT(str(directory), experiment_dir=sys.argv[2] + "-trainer", epochs=1)
print(type(model.model).__name__, model.model.num_parameters())
"""
"""Loads GReaT from the pinned files with every socket connection and name lookup refused."""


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
    settings = record["settings"]
    assert settings["torch_compile"] is True  # type: ignore[index]
    assert settings["compiled_graphs"] > 0  # type: ignore[index,operator]
