"""The NVD frame: its own cell axes, severity by attack vector, and the codebook of its records.

Each metric field is coded by its values' position in `bko.datasets.nvd.METRICS`, and the cells
cross `severity` with `attack_vector`, so the frame names its own axes (ADR
`research/generalised-cell-axes`). The three weakness slots share one codebook, the codes the
loaded records hold: a CWE id's number, the two placeholders, and `EMPTY`. ADR
`research/nvd-frame` records the frame.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import pandas as pd

from bko.datasets.cells import LABEL, LABEL_CODES, CellAxes, CodedAxis
from bko.datasets.frames import FrameSpec
from bko.datasets.nvd import (
    CWE_COLUMNS,
    EMPTY,
    FEATURES,
    METRICS,
    NVD_NAME,
    ORDINALS,
    PLACEHOLDERS,
    VERSION_CODES,
    YEARS,
)


_PLACEHOLDER_MEANINGS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "NVD-CWE-noinfo": "NVD-CWE-noinfo (the NVD holds too little information to name a CWE id)",
        "NVD-CWE-Other": "NVD-CWE-Other (no CWE id the NVD uses fits)",
    }
)

if set(_PLACEHOLDER_MEANINGS) != set(PLACEHOLDERS):
    msg = (
        f"the placeholder meanings name {sorted(_PLACEHOLDER_MEANINGS)}, not {sorted(PLACEHOLDERS)}"
    )
    raise RuntimeError(msg)

_DESCRIPTIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "severity": "CVSS v3 base severity",
        "attack_vector": "CVSS v3 attack vector",
        "attack_complexity": "CVSS v3 attack complexity",
        "privileges_required": "CVSS v3 privileges required",
        "user_interaction": "CVSS v3 user interaction",
        "scope": "CVSS v3 scope",
        "confidentiality": "CVSS v3 confidentiality impact",
        "integrity": "CVSS v3 integrity impact",
        "availability": "CVSS v3 availability impact",
        "cvss_version": "the CVSS v3 version the metrics come from",
        **{
            name: (
                f"the record's {position} weakness, the NVD's own first, as a CWE id's number "
                f"({EMPTY} = no weakness in this slot)"
            )
            for name, position in zip(CWE_COLUMNS, ORDINALS, strict=True)
        },
        LABEL: "listed in CISA's Known Exploited Vulnerabilities catalog",
    }
)

if tuple(name for name in _DESCRIPTIONS if name != LABEL) != FEATURES:
    msg = f"the NVD descriptions name {tuple(_DESCRIPTIONS)}, not FEATURES {FEATURES}"
    raise RuntimeError(msg)

_METRIC_BOOKS: Final[Mapping[str, Mapping[int, str]]] = MappingProxyType(
    {name: MappingProxyType(dict(enumerate(values))) for name, (_, values) in METRICS.items()}
)


def _weakness_meaning(code: int) -> str:
    """What a weakness slot's `code` means."""
    if code == EMPTY:
        return "no weakness in this slot"
    for value, held in PLACEHOLDERS.items():
        if code == held:
            return _PLACEHOLDER_MEANINGS[value]
    return f"CWE-{code}"


def nvd_frame(records: pd.DataFrame) -> FrameSpec:
    """The frame of `records`, the output of `load_nvd`.

    Args:
        records: The frame records; the codes of their weakness slots make the slots' codebook.

    Returns:
        The NVD frame: every feature coded, KEV membership as label, cells of `severity` by
        `attack_vector`.
    """
    present = sorted({int(code) for name in CWE_COLUMNS for code in records[name].unique()})
    weaknesses = MappingProxyType({code: _weakness_meaning(code) for code in present})
    return FrameSpec(
        name=NVD_NAME,
        features=FEATURES,
        numeric=(),
        fractional=(),
        fraction_digits=0,
        categorical=FEATURES,
        codebook={
            **_METRIC_BOOKS,
            "cvss_version": {code: version for version, code in VERSION_CODES.items()},
            **dict.fromkeys(CWE_COLUMNS, weaknesses),
        },
        descriptions=_DESCRIPTIONS,
        ranges=(),
        label_codes=tuple(sorted(LABEL_CODES)),
        label_meanings={0: "not in the KEV catalog", 1: "in the KEV catalog"},
        edges=(),
        study="known exploitation of a published software vulnerability",
        cohort=(
            f"CVE record of the years {YEARS[0]} to {YEARS[-1]} that the NVD scored under CVSS v3"
        ),
        axes=CellAxes(
            CodedAxis("severity", "severity", _METRIC_BOOKS["severity"]),
            CodedAxis("attack_vector", "attack_vector", _METRIC_BOOKS["attack_vector"]),
        ),
    )
