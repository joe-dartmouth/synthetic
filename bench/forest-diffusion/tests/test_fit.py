"""`bench/forest-diffusion/fit.py` under the real ForestDiffusion, run by
`make forest-diffusion-test`.

Not part of the gate, which never imports ForestDiffusion: this drives the script through the
in-lock runner, `bko.baselines.bench`, with the interpreter of `bench/forest-diffusion/.venv`
(`make forest-diffusion-env`), on the common split every comparator is tested on (ADR
`research/tree-ensemble-comparators`). The fit runs at the spec's parameters on 2 threads, not the
spec's 8, so the test leaves a shared machine's other work room.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from bko.baselines.bench import BENCH, FIT_SINK, bench_method
from bko.baselines.request import Method
from tests._baselines_fixtures import EVALUATION_COLUMNS, QUOTA, cells_of, common_split


PYTHON = Path(__file__).resolve().parents[1] / ".venv" / "bin" / "python"

SPEC = dataclasses.replace(BENCH[Method.FOREST_DIFFUSION], threads=2)


def fill() -> tuple[bytes, list[dict[str, object]]]:
    """The kept rows of one real fill of the common split, as CSV bytes, and its fit records."""
    train, request = common_split()
    records: list[dict[str, object]] = []
    token = FIT_SINK.set(lambda record: records.append(dict(record)))
    try:
        baseline = bench_method(SPEC)(train, request)
    finally:
        FIT_SINK.reset(token)
    added = baseline.added
    assert list(added.columns) == EVALUATION_COLUMNS
    assert cells_of(added) == QUOTA
    return added.to_csv().encode(), records


def test_a_real_fit_fills_the_quota_and_one_seed_gives_equal_bytes():
    assert PYTHON.is_file(), "no bench/forest-diffusion/.venv; run make forest-diffusion-env"
    first, [record] = fill()
    second, _ = fill()
    assert first == second
    assert record["device"] == "cpu"
    assert str(record["implementation"]).startswith(
        "ForestDiffusion 1.0.6, clean_onehot_data fixed"
    )
    assert record["error"] is None
    assert "forest-diffusion: fitted t=" in str(record["log_tail"])
    assert record["threads"] == 2
    assert record["kept_rows"] == sum(QUOTA.values())
