"""The NVD frame's field rows: each live CWE weakness in each weakness slot.

The generated `bko.ontology.cwe_codes_low`, `cwe_codes_mid` and `cwe_codes_high` hold one row per
live weakness of the pinned CWE release; each maps, in each slot, the code that is its id to the
weakness. A placeholder, an empty slot, a grouping, a view and a retired id show nothing. Labels
are the release's names. ADR `research/nvd-frame` records the rows.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Final

from bko.datasets.nvd import CWE_COLUMNS, ORDINALS
from bko.datasets.sources_security import CWE_5_0
from bko.ontology.cwe_codes_high import CWE_CODES as HIGH
from bko.ontology.cwe_codes_low import CWE_CODES as LOW
from bko.ontology.cwe_codes_mid import CWE_CODES as MID
from bko.ontology.schema import Codes, CweCode, FieldMapping


CWE_CODES: Final[tuple[CweCode, ...]] = (*LOW, *MID, *HIGH)
"""Every live weakness of the pinned CWE release, in id order."""

_POSITIONS: Final = MappingProxyType(dict(zip(CWE_COLUMNS, ORDINALS, strict=True)))


def _weakness(row: CweCode, column: str) -> FieldMapping:
    return FieldMapping(
        when=(Codes(column, frozenset({row.code})),),
        concept=row.concept,
        label=row.label,
        source=CWE_5_0.name,
        limits=(
            f"CWE-{row.code} as the record's {_POSITIONS[column]} weakness; the NVD's own "
            "weaknesses fill the slots first, and a record naming more than the slots hold "
            "loses the rest"
        ),
    )


NVD_FIELD_ROWS: Final[tuple[FieldMapping, ...]] = tuple(
    _weakness(row, column) for column in CWE_COLUMNS for row in CWE_CODES
)
"""One `Codes(slot, {CWE id})` row per weakness slot and live weakness."""
