"""The VCDB frame: its own cell axes, victim sector by victim size, and one flag per variety.

`sector` and `size` are coded by their values' position in `bko.datasets.vcdb.SECTORS` and
`SIZES`, and the cells cross them, so the frame names its own axes (ADR
`research/generalised-cell-axes`). Every action and asset variety VERIS enumerates is a 0/1 flag.
ADR `research/vcdb-frame` records the frame.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import pandas as pd

from bko.datasets.cells import LABEL, LABEL_CODES, CellAxes, CodedAxis
from bko.datasets.frames import FrameSpec
from bko.datasets.vcdb import FEATURES, SECTOR, SECTORS, SIZE, SIZES, VCDB_NAME
from bko.datasets.vcdb_varieties import ACTION_FLAGS, ASSET_FLAGS


FLAG: Final[Mapping[int, str]] = MappingProxyType({0: "no", 1: "yes"})
"""Each variety flag's codes."""

_SECTOR_BOOK: Final[Mapping[int, str]] = MappingProxyType(dict(enumerate(SECTORS)))
_SIZE_BOOK: Final[Mapping[int, str]] = MappingProxyType(dict(enumerate(SIZES)))

_DESCRIPTIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        SECTOR: (
            "the victim's NAICS sector, the first two digits of its code, 31-33, 44-45 and 48-49 "
            "each one sector (multiple = codes in several sectors)"
        ),
        SIZE: "the victim's size: small up to 1,000 employees, large above",
        **{
            column: f"the incident's {category} action of variety {variety}"
            for column, (category, variety) in ACTION_FLAGS.items()
        },
        **{
            column: f"an asset of variety {variety} was affected"
            for column, variety in ASSET_FLAGS.items()
        },
        LABEL: "a breach: the incident's data disclosure is confirmed",
    }
)

if tuple(name for name in _DESCRIPTIONS if name != LABEL) != FEATURES:
    msg = f"the VCDB descriptions name {tuple(_DESCRIPTIONS)}, not FEATURES {FEATURES}"
    raise RuntimeError(msg)


VCDB_FRAME: Final = FrameSpec(
    name=VCDB_NAME,
    features=FEATURES,
    numeric=(),
    fractional=(),
    fraction_digits=0,
    categorical=FEATURES,
    codebook={
        SECTOR: _SECTOR_BOOK,
        SIZE: _SIZE_BOOK,
        **dict.fromkeys((*ACTION_FLAGS, *ASSET_FLAGS), FLAG),
    },
    descriptions=_DESCRIPTIONS,
    ranges=(),
    label_codes=tuple(sorted(LABEL_CODES)),
    label_meanings={0: "no confirmed data disclosure", 1: "confirmed data disclosure"},
    edges=(),
    study="whether a security incident is a breach",
    cohort="security incident recorded in the VERIS Community Database",
    axes=CellAxes(CodedAxis(SECTOR, SECTOR, _SECTOR_BOOK), CodedAxis(SIZE, SIZE, _SIZE_BOOK)),
)
"""The VCDB frame: every feature coded, breach as label, cells of `sector` by `size`."""


def vcdb_frame(records: pd.DataFrame) -> FrameSpec:
    """`VCDB_FRAME`, whose codes do not depend on `records`, the output of `load_vcdb`."""
    del records
    return VCDB_FRAME
