"""The `diabetes-groups` rows and their `is_a` pairs against the pinned MONDO under the data root.

It is skipped unless `--releases` is passed, since the gate reads no `data/`; an absent release
fails it rather than skipping it.
"""

from __future__ import annotations

import functools
from collections import Counter
from typing import NoReturn

import pytest

from bko.datasets.fetch import default_data_dir
from bko.evaluate.context import Context
from bko.evaluate.data import Dataset, field_rows
from bko.gaps.contradictions import is_a_pairs
from bko.gaps.scope import load_scope
from bko.gaps.shares import nested
from bko.ontology.check import check
from bko.ontology.icd9 import GROUP_MAPPINGS
from bko.ontology.mapping import RELEASES
from bko.ontology.terms import Ontology


pytestmark = [pytest.mark.releases, pytest.mark.integration]

CARDIOVASCULAR = "MONDO:0004995"
CEREBROVASCULAR = "MONDO:0011057"
COPD = "MONDO:0005002"
OCCLUSION = "MONDO:0000944"

KEPT = {
    ("MONDO:0001134", CARDIOVASCULAR),
    ("MONDO:0004781", CARDIOVASCULAR),
    ("MONDO:0005252", CARDIOVASCULAR),
    (CEREBROVASCULAR, CARDIOVASCULAR),
    ("MONDO:0005607", COPD),
    ("MONDO:0004849", COPD),
    (OCCLUSION, CEREBROVASCULAR),
    ("MONDO:0005016", "MONDO:0005300"),
}
"""The pairs the transitive reduction keeps (ADR `research/diabetes-groups-frame`)."""

IMPLIED = {(OCCLUSION, CARDIOVASCULAR)}
"""The one pair a chain of kept pairs implies."""


def _no_fetch(url: str, timeout: float) -> NoReturn:
    pytest.fail(f"a release is absent from the data root, and this test never fetches: {url}")


@functools.cache
def _ontologies() -> dict[str, Ontology]:
    concepts = {row.concept for row in field_rows(Dataset.DIABETES_GROUPS, Context())}
    ontologies, _ = load_scope(concepts, default_data_dir(), releases=RELEASES, open_url=_no_fetch)
    return dict(ontologies)


def test_groups_rows_pass_the_ontology_check() -> None:
    verdicts = check(GROUP_MAPPINGS, _ontologies())
    assert [(v.subject, v.concept, v.problem) for v in verdicts] == [
        ("ICD9:420-429", CARDIOVASCULAR, None),
        ("ICD9:430-438", CEREBROVASCULAR, None),
        ("ICD9:492", "MONDO:0004849", None),
    ]


def test_groups_pairs() -> None:
    concepts = sorted({row.concept for row in field_rows(Dataset.DIABETES_GROUPS, Context())})
    pairs = is_a_pairs(concepts, _ontologies())
    assert len(pairs) == 9
    assert set(pairs) == KEPT | IMPLIED
    implied = {
        (narrow, broad)
        for narrow, broad in pairs
        if any((narrow, via) in pairs and (via, broad) in pairs for via in concepts)
    }
    assert implied == IMPLIED
    narrow = Counter(broad for _, broad in set(pairs) - implied)
    assert narrow == {CARDIOVASCULAR: 4, COPD: 2, CEREBROVASCULAR: 1, "MONDO:0005300": 1}


def test_groups_holds_no_nested_pair() -> None:
    assert nested(field_rows(Dataset.DIABETES_GROUPS, Context())) == {}
