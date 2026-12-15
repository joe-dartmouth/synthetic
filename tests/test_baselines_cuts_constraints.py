"""CuTS's constraints state K and nothing else: mapped fields, their codes, and pinned pairs."""

from __future__ import annotations

from typing import NoReturn

import pytest

from bko.baselines.cuts_constraints import DIABETES_PAIRS, constraints
from bko.datasets.fetch import default_data_dir
from bko.gaps.contradictions import is_a_pairs
from bko.gaps.scope import load_scope
from bko.ontology.frames import DIABETES_FIELD_ROWS, DIABETES_FRAME
from bko.ontology.mapping import RELEASES
from bko.ontology.schema import AtLeast, Codes, FieldMapping


def _lines(found: dict[str, object], key: str) -> tuple[str, ...]:
    lines = found[key]
    assert isinstance(lines, tuple)
    return tuple(str(line) for line in lines)


def _named(lines: tuple[str, ...]) -> list[str]:
    return [line.split()[0] for line in lines]


def test_constraints_name_only_mapped_fields_and_pinned_pairs():
    found = dict(constraints(DIABETES_FIELD_ROWS, DIABETES_PAIRS, DIABETES_FRAME))
    mapped = list(dict.fromkeys(c.field for row in DIABETES_FIELD_ROWS for c in row.when))
    assert found["frame"] == DIABETES_FRAME.name
    assert _named(_lines(found, "row_constraints")) == mapped
    assert DIABETES_FRAME.label not in mapped
    assert _lines(found, "implications") == (
        "diabetic_kidney_disease == 1 IMPLIES chronic_kidney_disease == 1",
        "chronic_bronchitis == 1 IMPLIES chronic_obstructive_pulmonary_disease == 1",
    )
    assert "A1Cresult in {0, 1, 2, 3}" in _lines(found, "row_constraints")


def test_no_constraint_reads_a_record_or_the_label_rate():
    rows = (
        FieldMapping(
            when=(Codes("sex", frozenset({1})), AtLeast("age", 60.0)),
            concept="MONDO:1",
            label="narrow",
            source="test",
            limits="none",
        ),
        FieldMapping(
            when=(Codes("A1Cresult", frozenset({2, 3})),),
            concept="MONDO:1",
            label="narrow",
            source="test",
            limits="none",
        ),
        FieldMapping(
            when=(Codes("max_glu_serum", frozenset({3})),),
            concept="MONDO:2",
            label="broad",
            source="test",
            limits="none",
        ),
    )
    found = dict(constraints(rows, (("MONDO:1", "MONDO:2"),), DIABETES_FRAME))
    low, high = next((r.low, r.high) for r in DIABETES_FRAME.ranges if r.field == "age")
    assert _lines(found, "row_constraints")[1] == f"age >= {low} AND age <= {high}"
    assert _lines(found, "implications") == (
        "((sex == 1 AND age >= 60.0) OR (A1Cresult in {2, 3})) IMPLIES max_glu_serum == 3",
    )
    text = repr(found)
    assert "target" not in text
    assert "rate" not in text


def test_an_unmapped_pair_or_a_foreign_field_is_refused():
    with pytest.raises(ValueError, match="no row maps MONDO:9"):
        constraints(DIABETES_FIELD_ROWS, (("MONDO:9", "MONDO:0005300"),), DIABETES_FRAME)
    foreign = FieldMapping(
        when=(Codes("cp", frozenset({1})),),
        concept="MONDO:3",
        label="foreign",
        source="test",
        limits="none",
    )
    with pytest.raises(ValueError, match="lacks"):
        constraints((foreign,), (), DIABETES_FRAME)


def _never(url: str, timeout: float) -> NoReturn:
    msg = f"the releases test fetched {url} ({timeout}s)"
    raise AssertionError(msg)


@pytest.mark.releases
def test_diabetes_pairs_are_the_pinned_releases_is_a_pairs():
    concepts = sorted({row.concept for row in DIABETES_FIELD_ROWS})
    ontologies, _ = load_scope(concepts, default_data_dir(), releases=RELEASES, open_url=_never)
    assert is_a_pairs(concepts, ontologies) == DIABETES_PAIRS
