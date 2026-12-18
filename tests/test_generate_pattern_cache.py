"""`bko.generate.patterns`' per-record concept cache: each record's concepts once per `Sources`."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from itertools import chain, combinations
from typing import Any

import numpy as np
import pytest

from bko.datasets.uci import UCI_FRAME
from bko.gaps.observe import by_concept
from bko.generate import patterns
from bko.generate.donors import _Source
from bko.generate.fields import FieldGroup, field_groups
from bko.ontology.frames import DIABETES_FIELD_ROWS, DIABETES_FRAME
from bko.ontology.mapping import FIELD_MAPPINGS
from bko.ontology.schema import AtLeast, Codes, FieldMapping, shown
from tests.test_generate_direct import (
    BY_CONCEPT,
    CP_EXANG,
    LABEL_1_TWO_PATTERNS,
    YOUNG_WOMEN_1,
    _sources,
)


def _drawn(group: FieldGroup) -> list[frozenset[str]]:
    """Every set of the group's concepts a draw may hold."""
    concepts = group.concepts
    return [
        frozenset(c)
        for c in chain.from_iterable(combinations(concepts, k) for k in range(len(concepts) + 1))
    ]


def _uncached(
    group: FieldGroup, present: frozenset[str], records: Sequence[_Source], rows: Any
) -> list[_Source]:
    shows = patterns.pattern(group, present, rows)
    return [r for r in records if shows(r[1])]


def _values(rows: Sequence[FieldMapping]) -> dict[str, list[float]]:
    """Per field the rows read: values on each side of every clause, and NaN."""
    values: dict[str, set[float]] = {}
    for row in rows:
        for clause in row.when:
            found = values.setdefault(clause.field, set())
            if isinstance(clause, Codes):
                found |= {float(c) for c in clause.codes} | {float(max(clause.codes) + 1)}
            elif isinstance(clause, AtLeast):
                found |= {clause.value - 1, clause.value, clause.value + 1}
    return {field: [*sorted(found), math.nan] for field, found in values.items()}


def _records(rows: Sequence[FieldMapping], count: int, seed: int) -> list[_Source]:
    rng = np.random.default_rng(seed)
    values = _values(rows)
    return [
        (index, {f: float(rng.choice(v)) for f, v in values.items()})
        for index in range(1, count + 1)
    ]


def _with(own: list[_Source], group: list[_Source], everyone: list[_Source]) -> patterns.Sources:
    return patterns.Sources(
        cell=YOUNG_WOMEN_1,
        share={},
        pairs={},
        own=own,
        group=group,
        banded=[],
        trees={},
        everyone=lambda: everyone,
    )


def test_each_record_is_evaluated_once_per_sources(monkeypatch):
    calls = 0
    applies = FieldMapping.applies

    def counted(self: FieldMapping, record: Mapping[str, float]) -> bool:
        nonlocal calls
        calls += 1
        return applies(self, record)

    monkeypatch.setattr(FieldMapping, "applies", counted)
    records = _records(FIELD_MAPPINGS, 40, seed=0)
    sources = _with(records[:15], records[10:], records)
    for group in field_groups(FIELD_MAPPINGS, frame=UCI_FRAME):
        for present in _drawn(group):
            patterns.matching(group, present, sources, BY_CONCEPT)
            patterns.widen(group, present, sources, BY_CONCEPT)
    rows = sum(len(mapped) for mapped in BY_CONCEPT.values())
    assert calls == len(records) * rows


@pytest.mark.parametrize(
    ("rows", "frame"),
    [(FIELD_MAPPINGS, UCI_FRAME), (DIABETES_FIELD_ROWS, DIABETES_FRAME)],
    ids=["uci", "diabetes"],
)
def test_the_cached_filter_equals_pattern(rows, frame):
    by = by_concept(rows)
    records = _records(rows, 80, seed=1)
    assert any(len(shown(r[1], rows)) > 1 for r in records), "a record shows several concepts"
    assert any(math.isnan(v) for r in records for v in r[1].values())
    own, group = records[:30], records[20:]
    sources = _with(own, group, records)
    for field_group in field_groups(rows, frame=frame):
        held = set(field_group.concepts)
        for present in _drawn(field_group):
            assert patterns.matching(field_group, present, sources, by) == (
                _uncached(field_group, present, own, by),
                _uncached(field_group, present, group, by),
            )
            either = _uncached(field_group, present, records, by)
            apart = [
                len(patterns.concepts_shown(field_group, r[1], by) ^ (present & held))
                for r in group
            ]
            nearest = [r for r, d in zip(group, apart, strict=True) if d == min(apart)]
            expected = either or nearest
            assert patterns.widen(field_group, present, sources, by)[0] == expected


def test_no_state_is_carried_between_draws():
    first = _sources(LABEL_1_TWO_PATTERNS)
    patterns.matching(CP_EXANG, set(CP_EXANG.concepts), first, BY_CONCEPT)
    flipped = [{**r, "cp": 4 if r["cp"] == 1 else 1, "exang": 1} for r in LABEL_1_TWO_PATTERNS]
    second = _sources(flipped)
    assert [s for s, _ in first.group] == [s for s, _ in second.group], "the ids coincide"
    for present in _drawn(CP_EXANG):
        assert patterns.matching(CP_EXANG, present, second, BY_CONCEPT) == (
            [],
            _uncached(CP_EXANG, present, second.group, BY_CONCEPT),
        )
