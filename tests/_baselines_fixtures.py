"""Full-feature training frames, Cleveland text built from them, and a hand-written oracle.

The oracle bands ages itself rather than through `cell_keys`, and takes the evaluation frame's
columns and dtypes from the UCI loader, not from `bko.baselines`. `fake_bench` runs a comparator
outside the lock through a fake child, and `common_split` is the split every comparator's real
test (`bench/<tool>/tests/`) fits on.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from bko.baselines.bench import BENCH, Runner, bench_method
from bko.baselines.diffusion import Parameters
from bko.baselines.request import Method, Request, Stratum
from bko.datasets.cells import AGE_BAND_EDGES, LABEL
from bko.datasets.uci import (
    CATEGORICAL,
    CODEBOOK,
    FEATURES,
    FRACTIONAL,
    NUMERIC,
    UCI_FRAME,
    complete_records,
    parse_cleveland,
)
from tests._datasets_fixtures import cleveland_line, records


EDGE = AGE_BAND_EDGES[0]

EVALUATION = complete_records(parse_cleveland(cleveland_line() + "\n"))
"""One real-layout record through the UCI loader: the evaluation frame's columns and dtypes."""

EVALUATION_COLUMNS = list(EVALUATION.columns)
EVALUATION_DTYPES = EVALUATION.dtypes.astype(str).to_dict()

QUOTA: dict[Stratum, int] = {
    (f">={EDGE}", "female", 1): 5,
    (f"<{EDGE}", "female", 1): 3,
    (f">={EDGE}", "male", 0): 2,
}
"""Rows to add in three cells, given out of grid order."""

TINY_CTGAN = MappingProxyType(
    {
        "epochs": 2,
        "batch_size": 20,
        "pac": 10,
        "embedding_dim": 8,
        "generator_dim": (16,),
        "discriminator_dim": (16,),
    }
)
"""A small CTGAN for the gate; the batch is even and a multiple of `pac`, as ctgan asserts."""

TINY_TVAE = MappingProxyType(
    {
        "epochs": 2,
        "batch_size": 20,
        "embedding_dim": 4,
        "compress_dims": (16,),
        "decompress_dims": (16,),
    }
)
"""A small TVAE for the gate."""

TINY_TABDDPM = Parameters(
    steps=2, timesteps=4, layers=(16,), dim_t=8, dropout=0.0, lr=1e-3, weight_decay=0.0, batch=32
)
"""A small TabDDPM for the gate: 2 steps over 4 timesteps."""


def full_records(per_cell: int = 14) -> pd.DataFrame:
    """`per_cell` records in each of the 8 cells, two ages per band, every predictor varied.

    Ages 54 and 55 straddle the band edge, so a row placed in the wrong band is caught. Coded
    predictors cycle through every code inside each cell, so a codebook check has teeth; measured
    ones come from a fixed generator. Fewer than 500 rows keeps CTGAN's transformer in one process.
    """
    ages = (44, EDGE - 1, EDGE, 63)
    spec = {(age, sex, label): per_cell // 2 for age in ages for sex in (0, 1) for label in (0, 1)}
    frame = records(spec)
    position = frame.groupby([frame["age"] >= EDGE, "sex", LABEL]).cumcount()
    for offset, name in enumerate(CATEGORICAL):
        if name != "sex":
            codes = sorted(CODEBOOK[name])
            frame[name] = [codes[(p + offset) % len(codes)] for p in position]
    rng = np.random.default_rng(0)
    n = len(frame)
    frame["trestbps"] = rng.integers(94, 201, n)
    frame["chol"] = rng.integers(126, 565, n)
    frame["thalach"] = rng.integers(71, 203, n)
    frame["oldpeak"] = np.round(rng.uniform(0.0, 6.2, n), 1)
    return frame.loc[:, EVALUATION_COLUMNS].astype(EVALUATION_DTYPES)


def cleveland_text(frame: pd.DataFrame) -> str:
    """Write `frame` as `processed.cleveland.data` lines, `num` 1 for a positive label."""
    lines = []
    for _, row in frame.iterrows():
        fields = {name: f"{float(row[name])}" for name in FEATURES if name not in {"age", "sex"}}
        age, sex, label = int(row["age"]), int(row["sex"]), int(row[LABEL])
        lines.append(cleveland_line(age=age, sex=sex, num=label, **fields))
    return "\n".join(lines) + "\n"


CLI_TEXT = cleveland_text(full_records(per_cell=8))
"""8 records per cell: 2 held out and 6 in training, enough for SMOTE's 5 neighbours."""

UNBALANCED_TEXT = cleveland_text(full_records(per_cell=8).query(f"{LABEL} == 1 or sex == 1"))
"""Without women free of disease: 12 training records with label 0 against 24 with label 1."""


def cell_list(frame: pd.DataFrame) -> list[tuple[str, str, int]]:
    """Each row's cell, in row order, banded by hand."""
    sexes = {0: "female", 1: "male"}
    return [
        (f">={EDGE}" if age >= EDGE else f"<{EDGE}", sexes[sex], label)
        for age, sex, label in zip(frame["age"], frame["sex"], frame[LABEL], strict=True)
    ]


def cells_of(frame: pd.DataFrame) -> Counter[tuple[str, str, int]]:
    """How many rows each cell holds, banded by hand."""
    return Counter(cell_list(frame))


def assert_contract(added: pd.DataFrame, train: pd.DataFrame, quota: Mapping[Stratum, int]) -> None:
    """Every promise of `Baseline.added`, checked by hand."""
    assert list(added.columns) == EVALUATION_COLUMNS
    assert added.dtypes.astype(str).to_dict() == EVALUATION_DTYPES
    assert added.index.tolist() == list(range(-1, -len(added) - 1, -1))
    assert cells_of(added) == Counter(quota)
    for name in CATEGORICAL:
        assert added[name].isin(list(CODEBOOK[name])).all(), name
    for name in NUMERIC:
        assert added[name].between(train[name].min(), train[name].max()).all(), name
    for name in FRACTIONAL:
        tenths = added[name].to_numpy() * 10
        assert np.allclose(tenths, np.rint(tenths)), name


def common_split() -> tuple[pd.DataFrame, Request]:
    """`full_records()` and `QUOTA` over the UCI frame: the split each comparator is tested on."""
    return full_records(), Request(quota=QUOTA, frame=UCI_FRAME)


class _FakeChild:
    """A comparator's child that answers each draw with the training rows in order, wrapping."""

    def __init__(self, argv: Sequence[str]) -> None:
        self.argv = list(argv)
        self.train = pd.read_csv(self._flag("--train"))
        self.offset = 0
        self.pending: list[Mapping[str, object]] = [{"event": "ready", "fit_seconds": 1.0}]

    def _flag(self, name: str) -> str:
        return self.argv[self.argv.index(name) + 1]

    def event(self, timeout: float) -> Mapping[str, object]:
        return self.pending.pop(0)

    def send(self, command: Mapping[str, object]) -> None:
        asked = int(str(command["draw"]))
        picks = [(self.offset + i) % len(self.train) for i in range(asked)]
        self.offset += asked
        text = self.train.iloc[picks].to_csv(index=False)
        Path(str(command["out"])).write_text(text, encoding="utf-8")
        sha256 = hashlib.sha256(text.encode()).hexdigest()
        self.pending.append({"event": "drawn", "rows": asked, "sha256": sha256})

    def close(self, timeout: float) -> int:
        provenance = {
            "implementation": "fake",
            "freeze_sha256": "0" * 64,
            "device": self._flag("--device"),
            "gpu": None,
            "driver": None,
            "cuda": None,
            "torch": None,
            "versions": {},
            "settings": {},
        }
        Path(self._flag("--provenance")).write_text(json.dumps(provenance), encoding="utf-8")
        return 0

    def kill(self) -> None:
        """Nothing runs, so nothing is killed."""


class _FakeProbe:
    """A `cuda` arm's probe that finds CUDA: it exits 0, and is sent nothing."""

    def event(self, timeout: float) -> Mapping[str, object]:
        msg = f"a probe writes no event (asked with timeout {timeout})"
        raise AssertionError(msg)

    def send(self, command: Mapping[str, object]) -> None:
        msg = f"a probe is sent no command: {command}"
        raise AssertionError(msg)

    def close(self, timeout: float) -> int:
        return 0

    def kill(self) -> None:
        """Nothing runs, so nothing is killed."""


def fake_spawn(
    argv: Sequence[str], *, env: Mapping[str, str], log: Path
) -> _FakeChild | _FakeProbe:
    return _FakeProbe() if "--probe" in argv else _FakeChild(argv)


def fake_bench(method: Method) -> Runner:
    """`method`'s bench runner, as `METHODS` holds it, with a fake child in place of its tool.

    The child's rows are training rows, so they hold only codebook values; the runner's quota,
    rejection and contract checks run as they do for the real tool. The spec's weights are left
    out, so no test fetches a pinned weights file; `tests/test_baselines_bench.py` runs the weights
    path on a fake pin.
    """
    return bench_method(replace(BENCH[method], weights=()), spawn=fake_spawn)
