"""VCDB's pinned VERIS labels under `data/`: their terms, the parse line and the committed
enumerations.

`tests/test_ontology_veris.py` checks the reader against labels built in the test, so a new
release or a changed reader passes `make check`. These cases read the pinned labels and are
skipped unless `--releases` is passed, since the gate reads no `data/`. They read and never
fetch: an absent snapshot fails them rather than skipping them. ADR `research/vcdb-frame` records
the figures.
"""

from __future__ import annotations

import functools
import json
import logging

import pytest

from bko.datasets.fetch import default_data_dir, read_verified
from bko.datasets.sources_security import VCDB_COMMIT, VERIS_VCDB
from bko.datasets.vcdb_varieties import ACTION_VARIETIES, ASSET_VARIETIES
from bko.ontology.terms import Ontology
from bko.ontology.vcdb_rows import VCDB_FIELD_ROWS
from bko.ontology.veris import load_veris


pytestmark = [pytest.mark.releases, pytest.mark.integration]


@functools.cache
def _release() -> Ontology:
    return load_veris(VERIS_VCDB, default_data_dir())


def test_the_committed_enumerations_are_the_pinned_labels() -> None:
    labels = json.loads(read_verified(VERIS_VCDB, default_data_dir()))
    assert {
        category: tuple(fields.get("variety", {})) for category, fields in labels["action"].items()
    } == ACTION_VARIETIES
    assert tuple(labels["asset"]["assets"]["variety"]) == ASSET_VARIETIES


def test_the_parse_line_counts_the_terms_and_varieties(caplog) -> None:
    caplog.set_level(logging.INFO, logger="bko.ontology.veris")
    load_veris(VERIS_VCDB, default_data_dir())
    assert caplog.messages == [
        (
            f"veris parse release=veris-vcdb version={VCDB_COMMIT} terms=296 "
            "action_varieties=179 asset_varieties=100"
        )
    ]


def test_every_row_names_a_live_term_by_its_name() -> None:
    terms = _release().terms
    for row in VCDB_FIELD_ROWS:
        term = terms[row.concept]
        assert (term.name, term.obsolete) == (row.label, False), row
        assert len(term.parents) == 1, row
