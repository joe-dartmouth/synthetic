"""The VCDB frame's field rows: each action and asset variety's flag to its VERIS term.

A flag set to 1 shows the variety's term of `bko.ontology.veris`, labelled with its name in the
release; a flag at 0 shows nothing. A variety VCDB's incidents name outside the pinned
enumerations has no flag and shows nothing. ADR `research/vcdb-frame` records the rows.
"""

from __future__ import annotations

from typing import Final

from bko.datasets.sources_security import VERIS_VCDB
from bko.datasets.vcdb_varieties import ACTION_FLAGS, ASSET_FLAGS
from bko.ontology.schema import Codes, FieldMapping
from bko.ontology.veris import action_variety, asset_variety, variety_name


def _flag(column: str, concept: str, label: str) -> FieldMapping:
    return FieldMapping(
        when=(Codes(column, frozenset({1})),),
        concept=concept,
        label=label,
        source=VERIS_VCDB.name,
        limits="the incident records the variety; an incident silent on it shows nothing",
    )


VCDB_FIELD_ROWS: Final[tuple[FieldMapping, ...]] = (
    *(
        _flag(column, action_variety(category, variety), variety_name(category, variety))
        for column, (category, variety) in ACTION_FLAGS.items()
    ),
    *(
        _flag(column, asset_variety(variety), variety_name("asset", variety))
        for column, variety in ASSET_FLAGS.items()
    ),
)
"""One `Codes(flag, {1})` row per action variety, then per asset variety, in enumeration order."""
