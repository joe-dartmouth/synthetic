"""A toy evaluation frame: three features, other codes, ranges, decimals and band edges than UCI's.

It proves a stage reads the frame it is given rather than UCI's constants.
"""

from __future__ import annotations

import pandas as pd

from bko.datasets.cells import CellAxes, CodedAxis
from bko.datasets.frames import FrameSpec, RangeConstraint
from bko.datasets.split import split


def _range(field: str, unit: str, low: float, high: float) -> RangeConstraint:
    return RangeConstraint(field=field, unit=unit, low=low, high=high, source="toy", limits="toy")


TOY = FrameSpec(
    name="toy",
    features=("age", "sex", "level"),
    numeric=("age", "level"),
    fractional=("level",),
    fraction_digits=2,
    categorical=("sex",),
    codebook={"sex": {0: "female", 1: "male"}},
    descriptions={
        "age": "age at the visit",
        "sex": "recorded sex",
        "level": "toy marker level",
        "target": "whether the toy condition is present",
    },
    ranges=(_range("age", "a", 30, 90), _range("level", "mg/dL", 0.5, 4.5)),
    label_codes=(0, 1),
    label_meanings={0: "toy condition absent", 1: "toy condition present"},
    edges=(45, 70),
    study="toy-condition prediction",
    cohort="adult seen at a toy clinic",
)
"""The toy frame."""


def toy_records() -> pd.DataFrame:
    """25 records per toy cell, but 6 in each `45-69` cell with the condition."""
    rows: list[dict[str, int | float]] = []
    for age in (35, 50, 75):
        for sex in (0, 1):
            for target in (0, 1):
                size = 6 if (age, target) == (50, 1) else 25
                for i in range(size):
                    level = round(0.5 + ((i * 37 + age + 11 * sex + 5 * target) % 400) / 100, 2)
                    rows.append({"age": age + i % 9, "sex": sex, "level": level, "target": target})
    frame = pd.DataFrame(rows).astype(dict(TOY.dtypes))
    frame.index = pd.RangeIndex(1, len(frame) + 1, name="record_id")
    return frame


TOY_PARTS = split(toy_records(), seed=0, axes=TOY.cell_axes)
"""The toy records' split at seed 0, under the toy edges."""

TOY_TRAIN = TOY_PARTS.train
"""Its training records."""

SHORT = (("45-69", "female", 1), ("45-69", "male", 1))
"""The toy cells under 20 training records, in grid order."""


_VECTORS = {0: "network", 1: "adjacent", 2: "local"}
_ACCESS = {0: "low", 1: "high"}

NONPERSON_AXES = CellAxes(
    CodedAxis("vector", "route", _VECTORS), CodedAxis("access", "complexity", _ACCESS)
)
"""The non-person frame's cell axes: an attack vector by an access complexity.

Each axis's name, `route` and `complexity`, differs from the field it reads, `vector` and `access`,
so a test proves a stage reads fields from records and names from cell keys.
"""

NONPERSON = FrameSpec(
    name="nonperson",
    features=("vector", "access", "load"),
    numeric=("load",),
    fractional=(),
    fraction_digits=0,
    categorical=("vector", "access"),
    codebook={"vector": _VECTORS, "access": _ACCESS},
    descriptions={
        "vector": "how the weakness is reached",
        "access": "how hard the weakness is to reach",
        "load": "toy exploit load",
        "target": "whether the weakness was exploited",
    },
    ranges=(_range("load", "1", 0, 100),),
    label_codes=(0, 1),
    label_meanings={0: "not exploited", 1: "exploited"},
    edges=(),
    study="toy exploit prediction",
    cohort="toy software weakness",
    axes=NONPERSON_AXES,
)
"""A frame that names its own two coded cell axes, neither an age nor a sex."""


def nonperson_records() -> pd.DataFrame:
    """25 records per non-person cell, but 6 in each `local` cell with the label set."""
    rows: list[dict[str, int]] = []
    for vector in (0, 1, 2):
        for access in (0, 1):
            for target in (0, 1):
                size = 6 if (vector, target) == (2, 1) else 25
                for i in range(size):
                    load = (i * 37 + 13 * vector + 7 * access + 5 * target) % 101
                    rows.append(
                        {"vector": vector, "access": access, "load": load, "target": target}
                    )
    frame = pd.DataFrame(rows).astype(dict(NONPERSON.dtypes))
    frame.index = pd.RangeIndex(1, len(frame) + 1, name="record_id")
    return frame
