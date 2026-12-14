"""VCDB's pinned VERIS labels under `data/`: their terms, the parse line and the committed
enumerations.

`tests/test_ontology_veris.py` checks the reader against labels built in the test, so a new
release or a changed reader passes `make check`. These cases read the pinned labels and are
skipped unless `--releases` is passed, since the gate reads no `data/`. They read and never
fetch: an absent snapshot fails them rather than skipping them. ADR `research/vcdb-frame` records
the figures.
"""

from __future__ import annotations

import collections
import functools
import json
import logging
from typing import Any

import pytest

from bko.datasets.fetch import default_data_dir, read_verified
from bko.datasets.sources_security import VCDB_COMMIT, VERIS_VCDB
from bko.datasets.vcdb_varieties import ACTION_VARIETIES, ASSET_VARIETIES
from bko.ontology.terms import Ontology
from bko.ontology.vcdb_rows import VCDB_FIELD_ROWS
from bko.ontology.veris import ASSET_CATEGORIES, load_veris, variety_links


pytestmark = [pytest.mark.releases, pytest.mark.integration]


@functools.cache
def _release() -> Ontology:
    return load_veris(VERIS_VCDB, default_data_dir())


@functools.cache
def _labels() -> dict[str, Any]:
    return json.loads(read_verified(VERIS_VCDB, default_data_dir()))


def test_the_committed_enumerations_are_the_pinned_labels() -> None:
    labels = _labels()
    assert {
        category: tuple(fields.get("variety", {})) for category, fields in labels["action"].items()
    } == ACTION_VARIETIES
    assert tuple(labels["asset"]["assets"]["variety"]) == ASSET_VARIETIES


def test_the_parse_line_counts_the_terms_and_varieties(caplog) -> None:
    caplog.set_level(logging.INFO, logger="bko.ontology.veris")
    load_veris(VERIS_VCDB, default_data_dir())
    assert caplog.messages == [
        (
            "veris left_out release=veris-vcdb enumeration=action.malware.variety "
            "child='Backdoor' parent='RAT'"
        ),
        (
            "veris left_out release=veris-vcdb enumeration=action.malware.variety "
            "child='Trojan' parent='RAT'"
        ),
        (
            f"veris parse release=veris-vcdb version={VCDB_COMMIT} terms=296 "
            "action_varieties=179 asset_varieties=100 links=48 conditional=2"
        ),
    ]


def test_the_labels_state_48_links_and_two_conditional_ones() -> None:
    labels = _labels()
    hacking, hacking_out = variety_links(labels["action"]["hacking"]["variety"], "hacking")
    malware, malware_out = variety_links(labels["action"]["malware"]["variety"], "malware")
    assets = labels["asset"]["assets"]["variety"]
    users, users_out = variety_links({k: v for k, v in assets.items() if k[:4] == "U - "}, "U")
    people, people_out = variety_links({k: v for k, v in assets.items() if k[:4] == "P - "}, "P")
    assert len(hacking) == 39
    assert {parent for _, parent in hacking} == {"Exploit vuln"}
    assert malware == {
        ("Backdoor", "Backdoor or C2"),
        ("C2", "Backdoor or C2"),
        ("Click fraud", "Click fraud and cryptocurrency mining"),
        ("Cryptocurrency mining", "Click fraud and cryptocurrency mining"),
        ("AitM", "Exploit vuln"),
    }
    assert malware_out == {("Backdoor", "RAT"), ("Trojan", "RAT")}
    assert users == {
        ("U - Desktop", "U - Desktop or laptop"),
        ("U - Laptop", "U - Desktop or laptop"),
    }
    assert people == {
        ("P - End-user", "P - End-user or employee"),
        ("P - Other employee", "P - End-user or employee"),
    }
    assert (hacking_out, users_out, people_out) == (frozenset(), frozenset(), frozenset())
    others = [
        variety_links(fields["variety"], category)
        for category, fields in labels["action"].items()
        if category not in {"hacking", "malware"} and "variety" in fields
    ]
    others += [
        variety_links({k: v for k, v in assets.items() if k[:1] == letter}, letter)
        for letter in ASSET_CATEGORIES
        if letter not in {"U", "P"}
    ]
    assert all(not kept and not out for kept, out in others)


def test_each_asset_categorys_name_is_the_prefix_most_of_its_texts_carry() -> None:
    assets = _labels()["asset"]["assets"]["variety"]
    prefixes: dict[str, collections.Counter[str]] = {}
    for variety, text in assets.items():
        if " - " in variety and " - " in text:
            prefixes.setdefault(variety[0], collections.Counter())[
                text.split(" - ")[0].strip()
            ] += 1
    assert {letter: held.most_common(1)[0][0] for letter, held in prefixes.items()} == dict(
        ASSET_CATEGORIES
    )
    assert prefixes["P"] == {"People": 18, "Person": 2}


def test_every_row_names_a_live_term_by_its_name() -> None:
    terms = _release().terms
    for row in VCDB_FIELD_ROWS:
        term = terms[row.concept]
        assert (term.name, term.obsolete) == (row.label, False), row
        assert len(term.parents) == 1, row
