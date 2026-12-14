"""The pinned CWE 5.0 release under `data/`: its entries, its hierarchy and the committed rows.

`tests/test_ontology_cwe.py` checks the reader and the renderer against catalogs built in the
test, so a new release or a changed reader passes `make check`. These cases read the pinned
release and regenerate each part of the rows from it, and are skipped unless `--releases` is
passed, since the gate reads no `data/`. They read and never fetch: an absent snapshot fails them
rather than skipping them. ADR `research/nvd-frame` records the figures.
"""

from __future__ import annotations

import functools
import logging
from collections import Counter
from pathlib import Path

import pytest

from bko.datasets.fetch import default_data_dir
from bko.datasets.sources_security import CWE_5_0
from bko.ontology import cwe_codes_high, cwe_codes_low, cwe_codes_mid
from bko.ontology.cwe import PARTS, load_cwe, part, render, weakness_codes
from bko.ontology.terms import ENTRY_KIND, Ontology


pytestmark = [pytest.mark.releases, pytest.mark.integration]

MODULES = dict(zip(PARTS, (cwe_codes_low, cwe_codes_mid, cwe_codes_high), strict=True))


@functools.cache
def _release() -> Ontology:
    return load_cwe(CWE_5_0, default_data_dir())


def test_the_release_holds_its_entries_by_kind_and_status() -> None:
    ontology = _release()
    assert ontology.version == "5.0"
    kinds = Counter(
        (term.annotation(ENTRY_KIND)[0], term.obsolete) for term in ontology.terms.values()
    )
    assert kinds == {
        ("Weakness", False): 956,
        ("Weakness", True): 28,
        ("Grouping", False): 310,
        ("Grouping", True): 121,
        ("View", False): 46,
        ("View", True): 16,
    }


def test_the_hierarchy_is_view_1000s_child_of_on_weaknesses_only() -> None:
    ontology = _release()
    terms = ontology.terms.values()
    assert sum(len(term.parents) for term in terms) == 1104
    assert sum(bool(term.parents) for term in terms) == 944
    assert all(not ontology.terms[parent].obsolete for term in terms for parent in term.parents)
    assert ontology.terms["CWE:378"].parents == ontology.terms["CWE:379"].parents == ()
    assert all(term.annotation(ENTRY_KIND) == ("Weakness",) for term in terms if term.parents)


def test_the_parse_line_counts_the_dropped_links_to_cwe_377(caplog) -> None:
    caplog.set_level(logging.INFO, logger="bko.ontology.cwe")
    load_cwe(CWE_5_0, default_data_dir())
    assert caplog.messages == [
        "cwe parse release=cwe version=5.0 entries=1477 hierarchy_links=1106 retired_links=2"
    ]


@pytest.mark.parametrize("which", PARTS)
def test_the_rendered_modules_are_the_committed_ones(which) -> None:
    ontology = _release()
    rows = [row for row in weakness_codes(ontology) if part(row) == which]
    assert len(rows) == {"low": 341, "mid": 359, "high": 256}[which]
    text = render(rows, which, version=ontology.version)
    assert Path(MODULES[which].__file__).read_text(encoding="utf-8") == text
