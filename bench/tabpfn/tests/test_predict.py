"""`bench/tabpfn/predict.py` under the real TabPFN on CUDA, run by `make tabpfn-test`.

Not part of the gate, which never imports TabPFN: this scores the common split every comparator
is tested on (`tests/_baselines_fixtures.py`, `common_split`) through the in-lock estimator,
`bko.evaluate.bench_classifier`, with the interpreter of `bench/tabpfn/.venv`
(`make tabpfn-env`). The pinned weights file is fetched into `data/` if absent, 876 MB, under
the licence ADR `research/modern-comparators` records.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bko.baselines.bench import FIT_SINK
from bko.datasets.frames import SAMPLE_WEIGHT
from bko.evaluate.bench_classifier import SCORED
from bko.evaluate.classifier import Model, build_tabpfn, probabilities
from tests._baselines_fixtures import common_split


PYTHON = Path(__file__).resolve().parents[1] / ".venv" / "bin" / "python"


def test_one_probability_in_0_1_per_test_row_and_one_record():
    assert PYTHON.is_file(), "no bench/tabpfn/.venv; run make tabpfn-env"
    train, request = common_split()
    records: list[dict[str, object]] = []
    token, scored = (
        FIT_SINK.set(lambda record: records.append(dict(record))),
        SCORED.set((0, "none")),
    )
    try:
        found = probabilities(
            train.assign(**{SAMPLE_WEIGHT: 1.0}),
            train,
            factory=build_tabpfn,
            frame=request.frame,
            model=Model.TABPFN,
        )
    finally:
        SCORED.reset(scored)
        FIT_SINK.reset(token)
    assert len(found) == len(train)
    assert np.all((found >= 0) & (found <= 1))
    [record] = records
    assert record["error"] is None
    assert record["device"] == "cuda"
    assert (record["holdout"], record["arm"]) == (0, "none")
    assert str(record["implementation"]).startswith("tabpfn 10.3.0, weights tabpfn-v3.5")
