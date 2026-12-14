"""VCDB's archive selection, loader and frame over archives built in memory; no `data/` read."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd
import pytest

from bko.datasets import vcdb
from bko.datasets.archive import tar_selected
from bko.datasets.cells import LABEL
from bko.datasets.errors import ContractError
from bko.datasets.frames import check_records
from bko.datasets.vcdb import (
    EMPLOYEE_COUNTS,
    FEATURES,
    SECTORS,
    SIZES,
    VALIDATED,
    frame_records,
    load_vcdb,
    sector,
    size,
)
from bko.datasets.vcdb_frame import FLAG, VCDB_FRAME, vcdb_frame
from bko.datasets.vcdb_varieties import (
    ACTION_FLAGS,
    ASSET_FLAGS,
    action_column,
    asset_column,
    flag_fields,
)
from bko.evaluate.experiment import Experiment
from bko.evaluate.run import run
from tests._datasets_fixtures import plant
from tests._vcdb_fixtures import (
    ROOT,
    VALIDATED_DIR,
    archive_source,
    body,
    incident,
    members_digest,
    mixed,
    planted,
    repository,
    tar,
    validated,
)


DEEP = 200_000
"""A nesting depth past what the JSON parser recurses through."""


def _records(*documents: dict) -> pd.DataFrame:
    return frame_records(validated(*documents))


def _load(tmp_path: Path, monkeypatch, *documents: dict | bytes) -> pd.DataFrame:
    return load_vcdb(tmp_path, sources=[planted(tmp_path, monkeypatch, validated(*documents))])


def test_tar_selected_reads_the_pattern_only_and_skips_other_members_unread() -> None:
    members = validated(*mixed()[:2])
    data = tar(repository(members))
    found = list(tar_selected(data, VALIDATED, archive_source(data)))
    assert found == members


def test_both_extension_cases_are_read() -> None:
    lower = validated(incident())
    upper = [(f"{VALIDATED_DIR}/J0001.JSON", body(incident(industry="52")))]
    data = tar(repository(lower + upper))
    assert [name for name, _ in tar_selected(data, VALIDATED, archive_source(data))] == [
        lower[0][0],
        upper[0][0],
    ]


@pytest.mark.parametrize(
    "link", [f"{ROOT}/data/json/validated/I9999.json", f"{ROOT}/docs/elsewhere"]
)
def test_a_symlink_anywhere_is_refused(link: str) -> None:
    data = tar(repository(validated(incident())), links=[(link, "/etc/passwd")])
    with pytest.raises(ContractError, match="not a regular file"):
        list(tar_selected(data, VALIDATED, archive_source(data)))


@pytest.mark.parametrize("name", ["/abs/I.json", f"{ROOT}/../I.json"])
def test_an_absolute_or_parent_path_anywhere_is_refused(name: str) -> None:
    data = tar([(name, b"{}")])
    with pytest.raises(ContractError, match="an absolute or parent path"):
        list(tar_selected(data, VALIDATED, archive_source(data)))


def test_the_caps_count_the_selected_members_only(monkeypatch) -> None:
    members = validated(incident())
    held = len(members[0][1])
    data = tar([(f"{ROOT}/big.bin", b"x" * 4 * held), *members])
    monkeypatch.setattr("bko.datasets.archive.MEMBER_LIMIT", held)
    monkeypatch.setattr("bko.datasets.archive.TOTAL_LIMIT", held)
    assert list(tar_selected(data, VALIDATED, archive_source(data))) == members
    more = tar([*members, (f"{VALIDATED_DIR}/I0009.json", b"{}")])
    with pytest.raises(ContractError, match=f"bytes in all, over the {held}-byte cap"):
        list(tar_selected(more, VALIDATED, archive_source(more)))
    big = tar([(f"{VALIDATED_DIR}/I0009.json", b" " * (held + 1))])
    with pytest.raises(ContractError, match=f"over the {held}-byte cap"):
        list(tar_selected(big, VALIDATED, archive_source(big)))


def test_a_damaged_archive_is_refused() -> None:
    with pytest.raises(ContractError, match="cannot read the archive"):
        list(tar_selected(b"not a tar", VALIDATED, archive_source(b"")))


@pytest.mark.parametrize(
    ("industry", "expected"),
    [
        ("622110", "62"),
        ("62", "62"),
        ("000", "unknown"),
        ("00", "unknown"),
        ("99", "unknown"),
        ("38", "unknown"),
        ("48-49", "48-49"),
        ("311", "31-33"),
        ("336411", "31-33"),
        ("4411;4521", "44-45"),
        ("481;49", "48-49"),
        ("5112;622", "multiple"),
        ("5112; 000", "51"),
        ("", "unknown"),
        ("6", "unknown"),
        ("NA", "unknown"),
        (None, "unknown"),
    ],
)
def test_the_sector_of_an_industry(industry: str | None, expected: str) -> None:
    assert sector(industry) == expected


def test_the_sectors_are_censuss_twenty_then_multiple_and_unknown() -> None:
    expected = (
        *("11", "21", "22", "23", "42", "51", "52", "53", "54", "55", "56", "61", "62", "71"),
        *("72", "81", "92", "31-33", "44-45", "48-49", "multiple", "unknown"),
    )
    assert expected == SECTORS


def test_the_size_table_splits_at_1000_employees() -> None:
    assert dict(EMPLOYEE_COUNTS) == {
        "Small": "small",
        "1 to 10": "small",
        "11 to 100": "small",
        "101 to 1000": "small",
        "Large": "large",
        "1001 to 10000": "large",
        "10001 to 25000": "large",
        "25001 to 50000": "large",
        "50001 to 100000": "large",
        "Over 100000": "large",
        "Unknown": "unknown",
    }
    assert (size("101 to 1000"), size("1001 to 10000")) == ("small", "large")
    assert size(None) == "unknown"
    with pytest.raises(ContractError, match="'1000 to 2000' is not one of"):
        size("1000 to 2000")


@pytest.mark.parametrize(
    ("disclosure", "label"),
    [("Yes", 1), ("Potentially", 0), ("No", 0), ("Unknown", 0), (None, 0)],
)
def test_the_label_is_a_confirmed_disclosure(disclosure: str | None, label: int) -> None:
    assert _records(incident(disclosure=disclosure))[LABEL].tolist() == [label]


@pytest.mark.parametrize(
    ("column", "expected"),
    [
        (action_column("hacking", "SQLi"), "action_hacking_sqli"),
        (action_column("hacking", "Use of stolen creds"), "action_hacking_use_of_stolen_creds"),
        (action_column("malware", "Spyware/Keylogger"), "action_malware_spyware_keylogger"),
        (asset_column("S - Web application"), "asset_s_web_application"),
        (asset_column("U - Desktop or laptop"), "asset_u_desktop_or_laptop"),
        (asset_column("Unknown"), "asset_unknown"),
    ],
)
def test_a_flag_field_is_its_variety_lowercased_with_one_underscore_per_run(
    column: str, expected: str
) -> None:
    assert column == expected


def test_two_varieties_sharing_a_flag_field_are_refused() -> None:
    assert dict(flag_fields([("a_b", 1), ("a_c", 2)])) == {"a_b": 1, "a_c": 2}
    with pytest.raises(RuntimeError, match="two VERIS varieties share the flag field 'a_b'"):
        flag_fields([("a_b", "A b"), ("a_b", "A-b")])


def test_each_variety_sets_its_flag_and_nothing_else() -> None:
    records = _records(
        incident(
            actions={"hacking": ["SQLi", "XSS"], "social": ["Phishing"]}, assets=("U - Laptop",)
        ),
        incident(actions={"unknown": []}, assets=()),
    )
    first, second = (records.loc[n] for n in records.index)
    flagged = {column for column in (*ACTION_FLAGS, *ASSET_FLAGS) if first[column]}
    assert flagged == {
        action_column("hacking", "SQLi"),
        action_column("hacking", "XSS"),
        action_column("social", "Phishing"),
        asset_column("U - Laptop"),
    }
    assert not second[list(ACTION_FLAGS) + list(ASSET_FLAGS)].any()


def test_the_cohort_line_counts_each_share(caplog) -> None:
    caplog.set_level(logging.INFO, logger="bko.datasets.vcdb")
    documents = [
        incident(sub_source="phidbr", notes="Encoded by AI from the article."),
        incident(sub_source="priority", kind="Suspected"),
        incident(sub_source="covid19", disclosure="Potentially", industry=None),
        incident(kind="Near miss", employees=None, industry="5112;622"),
        incident(kind="False positive", assets=("S - Remote access", "S - Database")),
        {
            **incident(
                notes="Encoded by AI", industry="99", actions={"hacking": ["Quantum tunnelling"]}
            ),
            "asset": {"assets": [{"variety": "S - Database"}, {"amount": 2}]},
        },
    ]
    _records(*documents)
    assert caplog.messages == [
        (
            "cohort dataset=vcdb records=6 breach=5 duplicates=0 non_random=2 covid19=1 ai=2 "
            "confirmed=3 suspected=1 near_miss=1 false_positive=1 sector_unknown=2 "
            "sector_unmapped=1 sector_multiple=1 size_unknown=1 unlisted=2 asset_no_variety=1"
        ),
        "unlisted dataset=vcdb field=action.hacking.variety value='Quantum tunnelling' incidents=1",
        "unlisted dataset=vcdb field=asset.assets.variety value='S - Remote access' incidents=1",
    ]


def test_a_later_byte_identical_copy_is_dropped_and_ids_are_positions(caplog) -> None:
    caplog.set_level(logging.INFO, logger="bko.datasets.vcdb")
    copy = incident(industry="52")
    records = _records(incident(), copy, copy, incident(disclosure="No"))
    assert records.index.tolist() == [0, 1, 3]
    assert records.index.name == "record_id"
    assert caplog.messages[0] == (
        f"duplicate dataset=vcdb member={VALIDATED_DIR}/I0002.json of={VALIDATED_DIR}/I0001.json"
    )
    assert "duplicates=1" in caplog.messages[1]


def test_the_records_follow_stem_order_whatever_the_archive_order(tmp_path, monkeypatch) -> None:
    members = validated(*mixed())
    forward = _load(tmp_path / "a", monkeypatch, *mixed())
    data = tar(repository(list(reversed(members))))
    source = archive_source(data)
    plant(tmp_path / "b", source, data)
    assert load_vcdb(tmp_path / "b", sources=[source]).equals(forward)


def test_a_stem_repeated_ignoring_case_is_refused(tmp_path, monkeypatch) -> None:
    members = [
        (f"{VALIDATED_DIR}/ABC.json", body(incident())),
        (f"{VALIDATED_DIR}/abc.JSON", body(incident(industry="52"))),
    ]
    source = planted(tmp_path, monkeypatch, members)
    with pytest.raises(ContractError, match="the stem 'abc' is repeated ignoring case"):
        load_vcdb(tmp_path, sources=[source])


def test_an_inner_digest_mismatch_is_refused(tmp_path, monkeypatch, caplog) -> None:
    caplog.set_level(logging.INFO, logger="bko.datasets.vcdb")
    source = planted(tmp_path, monkeypatch, validated(incident()))
    monkeypatch.setattr(vcdb, "VALIDATED_SHA256", "0" * 64)
    with pytest.raises(
        ContractError, match=r"validated members' sha256 is [0-9a-f]{64}, not 0{64}"
    ):
        load_vcdb(tmp_path, sources=[source])
    assert not caplog.messages


def test_the_selection_line_gives_the_members_and_their_digest(
    tmp_path, monkeypatch, caplog
) -> None:
    members = validated(*mixed())
    source = planted(tmp_path, monkeypatch, members)
    caplog.set_level(logging.INFO, logger="bko.datasets.vcdb")
    load_vcdb(tmp_path, sources=[source])
    assert caplog.messages[0] == (
        f"selection dataset=vcdb source=vcdb members=12 sha256={members_digest(members)}"
    )


@pytest.mark.parametrize(
    ("document", "problem"),
    [
        (b"\xff not UTF-8", "not UTF-8 JSON: UnicodeDecodeError"),
        (b"{not json", "not UTF-8 JSON: JSONDecodeError"),
        (b"[1, 2]", "holds list, not an incident object"),
        pytest.param(b"[" * DEEP + b"]" * DEEP, "not UTF-8 JSON: RecursionError", id="deep"),
        (b'{"a": 1, "a": 2}', "not UTF-8 JSON: ValueError: a JSON object repeats the key 'a'"),
        (incident(kind="Maybe"), "security_incident 'Maybe' is not one of"),
        (incident(employees="Huge"), "employee_count 'Huge' is not one of"),
        (incident(actions={"Hacking": ["SQLi"]}), "action category 'Hacking' is not one of"),
        (
            {**incident(), "action": {"hacking": {"variety": "SQLi"}}},
            "action.hacking.variety is 'SQLi', not a list",
        ),
        ({**incident(), "victim": {"industry": 622}}, "victim.industry is 622, not text"),
        ({**incident(), "victim": ["x"]}, r"victim.industry passes through \['x'\]"),
        ({**incident(), "action": ["hacking"]}, r"action is \['hacking'\], not an object"),
        ({**incident(), "action": []}, r"action is \[\], not an object"),
        ({**incident(), "asset": {"assets": {"variety": "x"}}}, "asset.assets is .*, not a list"),
        ({**incident(), "asset": {"assets": {}}}, r"asset.assets is \{\}, not a list"),
        (
            {**incident(), "asset": {"assets": ["x"]}},
            r"asset.assets is \[.x.\], not a list of objects",
        ),
        ({**incident(), "asset": ["x"]}, r"asset.assets passes through \['x'\]"),
        ({**incident(), "asset": {"assets": [{"variety": 3}]}}, "asset.assets.variety is 3"),
        (
            {**incident(), "plus": {"analyst_notes": ["x"]}},
            r"plus.analyst_notes is \['x'\], not text",
        ),
    ],
)
def test_a_malformed_incident_is_refused_naming_its_member(document, problem: str) -> None:
    raw = document if isinstance(document, bytes) else body(document)
    with pytest.raises(ContractError, match=f"^{re.escape(VALIDATED_DIR)}/I0000.json: {problem}"):
        frame_records(validated(raw))


@pytest.mark.parametrize(
    "document",
    [
        {**incident(), "victim": None},
        {**incident(), "action": None},
        {**incident(), "action": {"hacking": None}},
        {**incident(), "action": {"hacking": {"variety": None}}},
        {**incident(), "asset": None},
        {**incident(), "asset": {"assets": None}},
        {**incident(), "asset": {"assets": [{"amount": 1}]}},
    ],
    ids=[
        "victim-null",
        "action-null",
        "category-null",
        "variety-null",
        "asset-null",
        "assets-null",
        "asset-without-variety",
    ],
)
def test_an_absent_step_reads_as_no_value(document: dict) -> None:
    [row] = frame_records(validated(document)).to_dict("records")
    flags = {column for column in (*ACTION_FLAGS, *ASSET_FLAGS) if row[column]}
    expected = {action_column("hacking", "SQLi"), asset_column("S - Database")}
    if document["victim"] is None:
        assert (SECTORS[row["sector"]], SIZES[row["size"]]) == ("unknown", "unknown")
    else:
        assert flags < expected
    assert flags <= expected


def test_load_refuses_other_than_one_archive(tmp_path) -> None:
    with pytest.raises(ValueError, match="one archive, not 0"):
        load_vcdb(tmp_path, sources=[])


def test_load_refuses_an_archive_with_no_incident_or_no_breach(tmp_path, monkeypatch) -> None:
    with pytest.raises(ContractError, match="holds no validated incident"):
        load_vcdb(tmp_path / "a", sources=[planted(tmp_path / "a", monkeypatch, [])])
    with pytest.raises(ContractError, match="holds no breach"):
        _load(tmp_path / "b", monkeypatch, incident(disclosure="No"))


def test_the_frame_codes_every_field_and_crosses_its_own_axes(tmp_path, monkeypatch) -> None:
    records = _load(tmp_path, monkeypatch, *mixed())
    frame = vcdb_frame(records)
    assert frame is VCDB_FRAME
    assert frame.columns == (*FEATURES, LABEL)
    assert frame.features[:2] == ("sector", "size")
    assert len(FEATURES) == 281
    assert frame.cell_axes.columns == ("sector", "size", LABEL)
    assert frame.codebook["size"] == dict(enumerate(SIZES))
    assert frame.codebook[action_column("hacking", "SQLi")] == FLAG == {0: "no", 1: "yes"}
    assert len(frame.cell_axes.grid(frame.label_codes)) == len(SECTORS) * len(SIZES) * 2
    check_records(records, frame)
    assert records.dtypes.eq("int64").all()
    assert records["sector"].map(dict(enumerate(SECTORS))).tolist()[:3] == ["62", "52", "unknown"]


def test_score_refuses_the_vcdb_frame() -> None:
    records = _records(*mixed())
    experiment = Experiment(
        holdout_seeds=(0, 1),
        arms=("none", "class-weight"),
        candidate="class-weight",
        comparators=("none",),
        replica_arms=(),
    )
    with pytest.raises(ContractError, match=r"^score reads person cells .* sector"):
        run(records, experiment, frame=vcdb_frame(records), rows=(), source_name="vcdb")
