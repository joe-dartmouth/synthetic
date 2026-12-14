"""The VERIS labels reader, its terms and the VCDB frame's field rows, over labels built here."""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path

import pytest

from bko.bkb.serialize import parse, render
from bko.datasets.errors import ContractError
from bko.datasets.sources_security import VCDB_COMMIT, VERIS_VCDB
from bko.datasets.vcdb_varieties import ACTION_FLAGS, ACTION_VARIETIES, ASSET_FLAGS
from bko.ontology.check import check
from bko.ontology.fragments import is_a_fragment, scope_of
from bko.ontology.mapping import CHECKED_ROWS
from bko.ontology.releases import READERS, load_releases
from bko.ontology.schema import Codes
from bko.ontology.terms import ancestors
from bko.ontology.vcdb_rows import VCDB_FIELD_ROWS
from bko.ontology.veris import (
    ACTION,
    ASSET,
    action_category,
    action_variety,
    asset_category,
    asset_variety,
    load_veris,
    parse_veris,
    variety_links,
)
from tests._datasets_fixtures import pin, plant
from tests._ontology_fixtures import RoutingOpener
from tests._vcdb_fixtures import labels


SMALL = json.dumps(
    labels(
        {"hacking": ["SQLi", "Use of stolen creds"], "unknown": []},
        ["S - Web application", "U - Laptop", "Unknown"],
    )
)
"""Labels of two hacking varieties, an action category with none, and three asset varieties."""


def _parse(text: str = SMALL):
    return parse_veris(text, name="veris-vcdb", version="c0ffee")


def test_the_trees_hold_categories_then_varieties() -> None:
    ontology = _parse()
    assert (ontology.name, ontology.version) == ("veris-vcdb", "c0ffee")
    assert list(ontology.terms) == sorted(ontology.terms)
    sqli = ontology.terms["VERIS:action.hacking.variety.SQLi"]
    assert (sqli.name, sqli.parents) == ("hacking variety SQLi", ("VERIS:action.hacking",))
    creds = action_variety("hacking", "Use of stolen creds")
    assert creds == "VERIS:action.hacking.variety.Use%20of%20stolen%20creds"
    assert ancestors(ontology, creds) == {"VERIS:action.hacking", ACTION}
    assert ontology.terms[action_category("unknown")].parents == (ACTION,)
    web = asset_variety("S - Web application")
    assert web == "VERIS:asset.variety.S%20-%20Web%20application"
    assert ontology.terms[web].name == "asset variety S - Web application"
    assert ancestors(ontology, web) == {asset_category("S"), ASSET}
    assert ontology.terms[asset_category("S")].name == "Server"
    assert ontology.terms[asset_category("P")].name == "People"
    assert ontology.terms[asset_variety("Unknown")].parents == (ASSET,)
    assert ontology.terms[ACTION].parents == ontology.terms[ASSET].parents == ()
    assert not any(term.obsolete for term in ontology.terms.values())
    assert len(ontology.terms) == 2 + 2 + 2 + 7 + 3


def test_the_parse_line_counts_the_terms_and_varieties(caplog) -> None:
    caplog.set_level(logging.INFO, logger="bko.ontology.veris")
    _parse()
    assert caplog.messages == [
        (
            "veris parse release=veris-vcdb version=c0ffee terms=16 action_varieties=2 "
            "asset_varieties=3 links=0 conditional=0"
        )
    ]


LINKED = json.dumps(
    {
        "action": {
            "hacking": {
                "variety": {
                    "Exploit vuln": "Exploit vulnerability. Parent of many hacking varieties.",
                    "SQLi": "SQL injection. Child of 'Exploit vuln'.",
                    "XSS": "Cross-site scripting.",
                }
            },
            "malware": {
                "variety": {
                    "Backdoor": (
                        "Backdoor. Child of 'RAT' when combined with 'Trojan'. "
                        "Child of 'Backdoor or C2'."
                    ),
                    "Backdoor or C2": "Either. Parent of 'C2' and 'Backdoor'.",
                    "C2": "Command and control. Child of 'Backdoor or C2'.",
                    "RAT": "Remote Access Trojan.  Parent of 'Backdoor' and 'Trojan'",
                    "Trojan": "Trojan. Child of 'RAT' when combined with 'Backdoor'",
                }
            },
        },
        "asset": {
            "assets": {
                "variety": {
                    "U - Desktop": "User Device - Desktop. Child to 'U - Desktop or laptop'",
                    "U - Desktop or laptop": (
                        "User Device - Parent to 'U - Desktop' and 'U - Laptop'"
                    ),
                    "U - Laptop": "User Device - Laptop. Child to 'U - Desktop or laptop'",
                    "P - End-user": "People - End-user. Child of 'P - End-user or employee'",
                    "P - End-user or employee": (
                        "Person - Either. Parent of 'P - End-user' or 'P - Other employee'"
                    ),
                    "P - Other employee": "People - Other employee.",
                    "Unknown": "Unknown type of asset",
                }
            }
        },
    }
)
"""Labels whose texts state links between varieties of one category, two of them conditional."""


def test_a_stated_link_makes_a_variety_the_child_of_another() -> None:
    terms = _parse(LINKED).terms
    vuln = action_variety("hacking", "Exploit vuln")
    either = action_variety("malware", "Backdoor or C2")
    laptop_or_desktop = asset_variety("U - Desktop or laptop")
    employee = asset_variety("P - End-user or employee")
    parents = {
        action_variety("hacking", "SQLi"): (vuln,),
        action_variety("hacking", "XSS"): (action_category("hacking"),),
        vuln: (action_category("hacking"),),
        action_variety("malware", "Backdoor"): (either,),
        action_variety("malware", "C2"): (either,),
        action_variety("malware", "RAT"): (action_category("malware"),),
        action_variety("malware", "Trojan"): (action_category("malware"),),
        asset_variety("U - Desktop"): (laptop_or_desktop,),
        asset_variety("U - Laptop"): (laptop_or_desktop,),
        laptop_or_desktop: (asset_category("U"),),
        asset_variety("P - End-user"): (employee,),
        asset_variety("P - Other employee"): (employee,),
        asset_variety("Unknown"): (ASSET,),
    }
    assert {curie: terms[curie].parents for curie in parents} == parents
    sqli = _parse(LINKED)
    assert ancestors(sqli, action_variety("hacking", "SQLi")) == {
        vuln,
        action_category("hacking"),
        ACTION,
    }
    assert ancestors(sqli, asset_variety("U - Desktop")) == {
        laptop_or_desktop,
        asset_category("U"),
        ASSET,
    }


def test_the_links_of_an_enumeration_are_kept_or_left_out_as_conditional() -> None:
    malware = json.loads(LINKED)["action"]["malware"]["variety"]
    assert variety_links(malware, "w") == (
        frozenset({("Backdoor", "Backdoor or C2"), ("C2", "Backdoor or C2")}),
        frozenset({("Backdoor", "RAT"), ("Trojan", "RAT")}),
    )


def test_the_parse_line_counts_the_links_and_each_left_out_one_is_logged(caplog) -> None:
    caplog.set_level(logging.INFO, logger="bko.ontology.veris")
    _parse(LINKED)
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
            "veris parse release=veris-vcdb version=c0ffee terms=26 action_varieties=8 "
            "asset_varieties=7 links=7 conditional=2"
        ),
    ]


@pytest.mark.parametrize(
    ("varieties", "assets", "problem"),
    [
        ({"SQLi": "Child of 'Exploit vuln'."}, {"Other": "x"}, "'SQLi' links to 'Exploit vuln'"),
        ({"SQLi": "Child of 'SQLi'."}, {"Other": "x"}, "'SQLi' links to 'SQLi'"),
        (
            {"SQLi": "x"},
            {"U - Laptop": "Child to 'S - Database'", "S - Database": "x"},
            "'U - Laptop' links to 'S - Database'",
        ),
        (
            {"SQLi": "x"},
            {"Other": "Parent of 'U - Laptop'", "U - Laptop": "x"},
            "'Other' links to 'U - Laptop'",
        ),
    ],
)
def test_a_link_outside_its_category_is_refused(
    varieties: dict[str, str], assets: dict[str, str], problem: str
) -> None:
    text = json.dumps(
        {"action": {"hacking": {"variety": varieties}}, "asset": {"assets": {"variety": assets}}}
    )
    with pytest.raises(ContractError, match=f"{problem}, which is not another variety of its"):
        _parse(text)


def test_a_value_with_a_slash_or_percent_is_one_id_segment() -> None:
    text = json.dumps(labels({"malware": ["Spyware/Keylogger", "50% off"]}, ["Other"]))
    ontology = _parse(text)
    assert "VERIS:action.malware.variety.Spyware%2FKeylogger" in ontology.terms
    assert "VERIS:action.malware.variety.50%25%20off" in ontology.terms


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("{not json", "not VERIS labels"),
        pytest.param("[" * 200_000 + "]" * 200_000, "not VERIS labels", id="deep"),
        ('{"action": {}, "action": {}}', "repeats the key 'action'"),
        ("[]", "the labels is not a JSON object"),
        ('{"asset": {"assets": {"variety": {"Other": "x"}}}}', "action is not a JSON object"),
        (
            json.dumps(labels({"Hacking": ["SQLi"]}, ["Other"])),
            "action category 'Hacking' is not lowercase letters",
        ),
        (
            json.dumps({**labels({}, ["Other"]), "action": {"hacking": {"variety": ["SQLi"]}}}),
            "action.hacking.variety is not a JSON object",
        ),
        (
            json.dumps({**labels({}, ["Other"]), "action": {"hacking": {"variety": {"SQLi": 1}}}}),
            "action.hacking.variety maps a value to something other than text",
        ),
        (json.dumps(labels({"hacking": ["SQLi"]}, ["Q - Quantum"])), "asset variety 'Q - Quantum'"),
        (json.dumps(labels({"hacking": ["SQLi"]}, ["Web application"])), "neither '<letter>"),
        (json.dumps({"action": {}, "asset": {}}), "asset.assets is not a JSON object"),
        (json.dumps(labels({"unknown": []}, ["Other"])), "enumerate 0 action and 1 asset"),
        (json.dumps(labels({"hacking": ["SQLi"]}, [])), "enumerate 1 action and 0 asset"),
    ],
)
def test_malformed_labels_are_refused(text: str, problem: str) -> None:
    with pytest.raises(ContractError, match=f"^veris-vcdb c0ffee: .*{problem}"):
        _parse(text)


def test_load_veris_reads_the_pin_at_the_commit_and_releases_dispatch_to_it(
    tmp_path: Path,
) -> None:
    data = SMALL.encode()
    source = dataclasses.replace(pin(data, "veris-vcdb"), filename="vcdb-labels.json")
    assert READERS[VERIS_VCDB.name] is load_veris
    loaded = load_releases(
        {"VERIS": source}, tmp_path / "a", open_url=RoutingOpener({source.url: data})
    )
    assert loaded["VERIS"].terms == _parse().terms
    assert loaded["VERIS"].version == VCDB_COMMIT
    bad = dataclasses.replace(pin(b"\xff{}", "veris-vcdb"), filename="vcdb-labels.json")
    plant(tmp_path / "b", bad, b"\xff{}")
    with pytest.raises(ContractError, match=r"^veris-vcdb: the labels are not UTF-8 text"):
        load_veris(bad, tmp_path / "b")


def test_a_veris_term_id_is_a_valid_bkb_node_name() -> None:
    ontology = _parse()
    concepts = [
        action_variety("hacking", "Use of stolen creds"),
        asset_variety("S - Web application"),
    ]
    fragment = is_a_fragment(ontology, scope_of(ontology, concepts, prefix="VERIS"), prefix="VERIS")
    assert set(concepts) <= set(fragment.components())
    assert parse(render(fragment)) == fragment
    assert all(" " not in curie for curie in ontology.terms)


def test_each_flag_has_one_row_mapping_its_variety() -> None:
    assert len(VCDB_FIELD_ROWS) == len(ACTION_FLAGS) + len(ASSET_FLAGS)
    expected = {
        **{column: action_variety(*pair) for column, pair in ACTION_FLAGS.items()},
        **{column: asset_variety(variety) for column, variety in ASSET_FLAGS.items()},
    }
    held = {}
    for row in VCDB_FIELD_ROWS:
        [clause] = row.when
        assert isinstance(clause, Codes)
        assert clause.codes == frozenset({1}), row
        assert row.source == VERIS_VCDB.name, row
        held[clause.field] = row.concept
    assert held == expected
    assert len(set(held.values())) == len(held)
    assert set(VCDB_FIELD_ROWS) <= set(CHECKED_ROWS)


def test_the_rows_check_clean_against_labels_of_the_pinned_enumerations() -> None:
    ontology = _parse(json.dumps(labels()))
    verdicts = check(VCDB_FIELD_ROWS, {"VERIS": ontology})
    assert [v.problem for v in verdicts] == [None] * len(VCDB_FIELD_ROWS)
    assert {v.table for v in verdicts} == {"field"}
    assert verdicts[0].subject == "action_hacking_abuse_of_functionality in 1"
    renamed = labels({**ACTION_VARIETIES, "hacking": ["SQL injection"]})
    problems = [v.problem for v in check(VCDB_FIELD_ROWS, {"VERIS": _parse(json.dumps(renamed))})]
    assert problems.count("absent from veris-vcdb c0ffee") == len(ACTION_VARIETIES["hacking"])
