"""The CWE reader and its rows generator over catalogs built in memory; no test reads `data/`."""

from __future__ import annotations

import ast
import dataclasses
import logging
from pathlib import Path
from types import MappingProxyType

import pytest

from bko.datasets.errors import ContractError
from bko.ontology import cwe
from bko.ontology.check import _kind_problem, check
from bko.ontology.cwe import (
    NAMESPACE,
    SPLITS,
    load_cwe,
    parse_cwe,
    part,
    render,
    weakness_codes,
)
from bko.ontology.releases import READERS, load_releases
from bko.ontology.schema import CweCode
from bko.ontology.terms import ENTRY_KIND, Ontology, Term, ancestors
from tests._datasets_fixtures import archive, pin
from tests._ontology_fixtures import RoutingOpener


def weakness(number: int, name: str, *relations: str, status: str = "Draft") -> str:
    """A `Weakness` entry; each relation is `Nature:CWE_ID:View_ID`."""
    related = "".join(
        f'<Related_Weakness Nature="{nature}" CWE_ID="{target}" View_ID="{view}" '
        'Ordinal="Primary"/>'
        for nature, target, view in (relation.split(":") for relation in relations)
    )
    return (
        f'<Weakness ID="{number}" Name="{name}" Abstraction="Base" Structure="Simple" '
        f'Status="{status}"><Description>d <xhtml:p>x</xhtml:p></Description>'
        f"<Related_Weaknesses>{related}</Related_Weaknesses></Weakness>"
    )


def catalog(
    weaknesses: str = "",
    groupings: str = "",
    views: str = "",
    *,
    namespace: str = NAMESPACE,
    version: str = ' Version="5.0"',
    prolog: str = "",
) -> str:
    """A CWE catalog holding the given entries' markup."""
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>{prolog}'
        f'<Weakness_Catalog Name="CWE"{version} Date="2026-10-28" xmlns="{namespace}" '
        'xmlns:xhtml="http://www.w3.org/1999/xhtml">'
        f"<Weaknesses>{weaknesses}</Weaknesses><Groupings>{groupings}</Groupings>"
        f"<Views>{views}</Views>"
        '<External_References><External_Reference Reference_ID="REF-1"><Title>t</Title>'
        "</External_Reference></External_References></Weakness_Catalog>"
    )


LADDER = catalog(
    weaknesses=(
        weakness(20, "Improper Input Validation", "ChildOf:707:1000")
        + weakness(
            79,
            "Cross-site Scripting",
            "ChildOf:74:1000",
            "ChildOf:20:1000",
            "ChildOf:20:1000",
            "ChildOf:1347:699",
            "PeerOf:352:1000",
            "CanPrecede:494:1000",
        )
        + weakness(74, "Injection", "ChildOf:707:1000")
        + weakness(707, "Improper Neutralization")
        + weakness(352, "Cross-Site Request Forgery", "ChildOf:345:1000")
        + weakness(483, "Old", status="Deprecated")
        + weakness(484, "Older", status="Obsolete")
    ),
    groupings='<Grouping ID="16" Name="Configuration" Status="Obsolete"><Relationships>'
    '<Has_Member CWE_ID="20" View_ID="1000"/></Relationships></Grouping>'
    '<Grouping ID="1347" Name="OWASP A03" Status="Draft"/>',
    views='<View ID="1000" Name="Research Concepts" Type="Graph" Status="Draft"/>',
)
"""Five live weaknesses, two retired ones, two groupings and a view."""


def test_view_1000_child_of_is_every_parent_sorted_and_nothing_else_is() -> None:
    ontology = parse_cwe(LADDER, name="cwe")
    assert ontology.name == "cwe"
    assert ontology.terms["CWE:79"].parents == ("CWE:20", "CWE:74")
    assert ontology.terms["CWE:20"].parents == ("CWE:707",)
    assert ontology.terms["CWE:707"].parents == ()
    assert ancestors(ontology, "CWE:79", prefix="CWE") == {"CWE:20", "CWE:74", "CWE:707"}
    assert ontology.terms["CWE:79"].name == "Cross-site Scripting"


def test_a_child_of_link_to_a_retired_entry_is_dropped_and_a_live_one_kept(caplog) -> None:
    """CWE 5.0 keeps deprecated CWE-377 as the only view-1000 parent of CWE-378 and CWE-379."""
    caplog.set_level(logging.INFO, logger="bko.ontology.cwe")
    retired = catalog(
        weaknesses=(
            weakness(378, "Temporary File With Insecure Permissions", "ChildOf:377:1000")
            + weakness(379, "Temporary File in Insecure Directory", "ChildOf:376:1000")
            + weakness(380, "Both", "ChildOf:377:1000", "ChildOf:20:1000")
            + weakness(377, "DEPRECATED: Insecure Temporary File", status="Deprecated")
            + weakness(376, "Retired", status="Obsolete")
            + weakness(20, "Improper Input Validation", status="Stable")
        )
    )
    terms = parse_cwe(retired, name="cwe").terms
    assert terms["CWE:378"].parents == ()
    assert terms["CWE:379"].parents == ()
    assert terms["CWE:380"].parents == ("CWE:20",)
    assert terms["CWE:377"].obsolete
    assert caplog.messages == [
        "cwe parse release=cwe version=5.0 entries=6 hierarchy_links=4 retired_links=3"
    ]


def test_deprecated_and_obsolete_entries_are_obsolete() -> None:
    terms = parse_cwe(LADDER, name="cwe").terms
    assert {curie for curie, term in terms.items() if term.obsolete} == {
        "CWE:483",
        "CWE:484",
        "CWE:16",
    }


def test_groupings_and_views_are_terms_with_no_parent() -> None:
    terms = parse_cwe(LADDER, name="cwe").terms
    assert list(terms) == sorted(terms)
    assert len(terms) == 10
    for curie, kind in (("CWE:16", "Grouping"), ("CWE:1347", "Grouping"), ("CWE:1000", "View")):
        assert terms[curie].parents == ()
        assert terms[curie].annotation(ENTRY_KIND) == (kind,)
    assert terms["CWE:79"].annotation(ENTRY_KIND) == ("Weakness",)


def test_the_version_comes_from_the_root() -> None:
    assert parse_cwe(LADDER, name="cwe").version == "5.0"
    with pytest.raises(ContractError, match="cwe: the root has no Version"):
        parse_cwe(catalog(weakness(1, "a"), version=""), name="cwe")


@pytest.mark.parametrize(
    "prolog",
    [
        "<!DOCTYPE Weakness_Catalog>",
        '<!DOCTYPE Weakness_Catalog [<!ENTITY lol "lol">]>',
        '<!DOCTYPE Weakness_Catalog SYSTEM "file:///etc/passwd">',
    ],
)
def test_a_doctype_or_an_entity_is_refused(prolog: str) -> None:
    with pytest.raises(ContractError, match="declares a document type"):
        parse_cwe(catalog(weakness(1, "a"), prolog=prolog), name="cwe")


def test_an_entity_declaration_handler_refuses_too() -> None:
    reader = cwe._Catalog("cwe")
    with pytest.raises(ContractError, match="declares an entity"):
        reader.entity("lol", 0, "lol", None, None, None, None)


def test_a_wrong_namespace_is_refused() -> None:
    with pytest.raises(
        ContractError, match=r"not Weakness_Catalog in http://cwe\.mitre\.org/cwe-8"
    ):
        parse_cwe(catalog(weakness(1, "a"), namespace="http://cwe.mitre.org/cwe-7"), name="cwe")


def test_a_duplicate_id_is_refused() -> None:
    text = catalog(weakness(1, "a"), groupings='<Grouping ID="1" Name="b" Status="Draft"/>')
    with pytest.raises(ContractError, match="CWE-1 is listed more than once"):
        parse_cwe(text, name="cwe")


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        (catalog(), "holds no entry"),
        (catalog(weakness(1, "")), "a Weakness entry's ID"),
        (catalog(weakness(1, "a", "ChildOf:x:1000")), "CWE-1 names the parent 'x'"),
        ("<Weakness_Catalog", "not well-formed XML"),
    ],
)
def test_a_malformed_catalog_is_refused(text: str, problem: str) -> None:
    with pytest.raises(ContractError, match=problem):
        parse_cwe(text, name="cwe")


def test_load_cwe_reads_the_zips_member_and_releases_dispatch_to_it(tmp_path: Path) -> None:
    data = archive(LADDER, member="cwec_v5.0.xml")
    source = dataclasses.replace(pin(data, "cwe"), filename="cwec_v5.0.xml.zip")
    opener = RoutingOpener({source.url: data})
    assert READERS["cwe"] is load_cwe
    loaded = load_releases({"CWE": source}, tmp_path, open_url=opener)
    assert loaded["CWE"].terms == parse_cwe(LADDER, name="cwe").terms
    assert load_cwe(source, tmp_path).version == "5.0"


def test_a_renamed_xml_release_with_no_reader_is_refused(tmp_path: Path) -> None:
    data = archive(LADDER, member="cwec_v5.0.xml")
    source = dataclasses.replace(pin(data, "cwe-renamed"), filename="cwec_v5.0.xml.zip")
    opener = RoutingOpener({source.url: data})
    with pytest.raises(ContractError, match=r"^cwe-renamed: cwec_v5\.0\.xml\.zip is not OBO"):
        load_releases({"CWE": source}, tmp_path, open_url=opener)


def test_weakness_codes_are_the_live_weaknesses_by_id() -> None:
    rows = weakness_codes(parse_cwe(LADDER, name="cwe"))
    assert rows == (
        CweCode(20, "Improper Input Validation"),
        CweCode(74, "Injection"),
        CweCode(79, "Cross-site Scripting"),
        CweCode(352, "Cross-Site Request Forgery"),
        CweCode(707, "Improper Neutralization"),
    )
    assert rows[0].concept == "CWE:20"
    assert [part(row) for row in rows] == ["low", "low", "low", "low", "mid"]
    assert SPLITS == (400, 1000)
    assert [part(CweCode(code, "a")) for code in (399, 400, 999, 1000)] == [
        "low",
        "mid",
        "mid",
        "high",
    ]


def test_render_writes_a_module_holding_its_parts_rows() -> None:
    rows = weakness_codes(parse_cwe(LADDER, name="cwe"))
    low = [row for row in rows if part(row) == "low"]
    text = render([*low, CweCode(78, 'Say "hi" \\ there')], "low", version="5.0")
    namespace: dict[str, object] = {}
    exec(compile(ast.parse(text), "cwe_codes_low", "exec"), namespace)  # ruff: ignore[exec-builtin]
    assert namespace["CWE_CODES"] == (*low, CweCode(78, 'Say "hi" \\ there'))
    assert "generated from CWE 5.0" in text
    with pytest.raises(ValueError, match="CWE-707 belongs to the mid part"):
        render(rows, "low", version="5.0")
    with pytest.raises(ValueError, match="CWE-1: its name"):
        render([CweCode(1, "a\nb")], "low", version="5.0")


def test_main_prints_a_part_and_logs_its_digest(tmp_path: Path, capsysbinary, caplog) -> None:
    caplog.set_level(logging.INFO)
    data = archive(LADDER, member="cwec_v5.0.xml")
    source = dataclasses.replace(pin(data, "cwe"), filename="cwec_v5.0.xml.zip")
    opener = RoutingOpener({source.url: data})
    argv = ["codes", "--part", "mid", "--data-dir", str(tmp_path)]
    assert cwe.main(argv, source=source, open_url=opener) == 0
    out = capsysbinary.readouterr().out.decode()
    assert '    (707, "Improper Neutralization"),\n' in out
    assert "(79," not in out
    closing = "cwe codes part=mid release=cwe version=5.0 rows=1 "
    assert any(message.startswith(closing) for message in caplog.messages)
    bad = RoutingOpener({source.url: b"x" * source.size})
    argv[-1] = str(tmp_path / "other")
    assert cwe.main(argv, source=source, open_url=bad) == 3


def test_check_reads_a_cwe_row_against_its_weakness() -> None:
    ontology = parse_cwe(LADDER, name="cwe")
    rows = (
        CweCode(79, "Cross-site Scripting"),
        CweCode(79, "XSS"),
        CweCode(1347, "OWASP A03"),
        CweCode(483, "Old"),
        CweCode(9, "Absent"),
    )
    verdicts = check(rows, {"CWE": ontology})
    assert (verdicts[0].table, verdicts[0].subject, verdicts[0].concept) == (
        "cwe-code",
        "CWE-79",
        "CWE:79",
    )
    assert [v.problem for v in verdicts] == [
        None,
        "named 'Cross-site Scripting' in cwe 5.0",
        "cwe 5.0 gives CWE:1347 entry kind Grouping, not a weakness",
        "obsolete in cwe 5.0; replaced by nothing",
        "absent from cwe 5.0",
    ]


@pytest.mark.parametrize(
    ("kinds", "problem"),
    [
        (("Weakness",), None),
        (("Category",), "cwe 5.0 gives CWE:79 entry kind Category, not a weakness"),
        (("View",), "cwe 5.0 gives CWE:79 entry kind View, not a weakness"),
        (("Compound_Element",), "cwe 5.0 gives CWE:79 entry kind Compound_Element, not a weakness"),
        ((), "cwe 5.0 gives CWE:79 entry kind none, not a weakness"),
        (
            ("Weakness", "Grouping"),
            "cwe 5.0 gives CWE:79 entry kind Weakness, Grouping, not a weakness",
        ),
    ],
)
def test_check_passes_a_cwe_row_only_on_one_weakness_kind(
    kinds: tuple[str, ...], problem: str | None
) -> None:
    term = Term(
        curie="CWE:79",
        name="Cross-site Scripting",
        parents=(),
        xrefs=(),
        matches=(),
        obsolete=False,
        replaced_by=(),
        annotations=tuple((ENTRY_KIND, kind) for kind in kinds),
    )
    ontology = Ontology(name="cwe", version="5.0", terms=MappingProxyType({"CWE:79": term}))
    [verdict] = check((CweCode(79, "Cross-site Scripting"),), {"CWE": ontology})
    assert verdict.problem == problem


def test_the_cwe_kind_check_reads_an_absent_concept_as_no_kind() -> None:
    ontology = Ontology(name="cwe", version="5.0", terms=MappingProxyType({}))
    row = CweCode(79, "Cross-site Scripting")
    found = _kind_problem(row, ontology, "cwe 5.0", frozenset(), {})
    assert found == "cwe 5.0 gives CWE:79 entry kind none, not a weakness"
