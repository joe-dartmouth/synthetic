"""NVD's feed reader and frame over feeds built in memory; no test reads `data/`."""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import logging
from pathlib import Path

import pandas as pd
import pytest

from bko.datasets import nvd
from bko.datasets.archive import gzip_bytes
from bko.datasets.cells import LABEL, cell_keys
from bko.datasets.errors import ContractError
from bko.datasets.frames import check_records, digest
from bko.datasets.nvd import (
    COHORTS,
    CWE_COLUMNS,
    ENTERING,
    FEATURES,
    JSON_LIMIT,
    NOTICE,
    SLOTS,
    YEARS,
    frame_records,
    load_nvd,
    parse_feed,
    record_id,
)
from bko.datasets.nvd_frame import nvd_frame
from bko.datasets.sources_security import NVD, NVD_RELEASE
from bko.evaluate.experiment import Experiment
from bko.evaluate.run import run
from tests._datasets_fixtures import plant
from tests._nvd_fixtures import (
    KEV,
    cve,
    entry,
    feed_source,
    feed_text,
    gz,
    mixed,
    planted_feeds,
    weakness,
)


def _records(*items: dict, year: int = 2016) -> pd.DataFrame:
    return frame_records(parse_feed(feed_text(*items), year=year))


def _load(tmp_path: Path, monkeypatch, *feeds: tuple[int, str]) -> pd.DataFrame:
    sources, published = planted_feeds(tmp_path, *feeds)
    monkeypatch.setattr(nvd, "FEED_JSON_SHA256", published)
    return load_nvd(tmp_path, sources=sources)


def _cohort(caplog) -> str:
    [line] = [m for m in caplog.messages if m.startswith("cohort ")]
    return line


def test_record_id_is_the_year_then_the_sequence() -> None:
    assert record_id("CVE-2016-0001") == 2016 * 10**8 + 1
    assert record_id("CVE-2023-12345678") == 2023 * 10**8 + 12345678
    for bad in ("CVE-2016-1", "cve-2016-0001", "CVE-2016-0001 ", "CVE-16-0001"):
        with pytest.raises(ContractError, match="not a CVE id"):
            record_id(bad)


def test_the_pins_are_the_projects_release_of_each_year() -> None:
    assert tuple(source.name for source in NVD) == tuple(f"nvd-{year}" for year in YEARS)
    assert tuple(range(2016, 2024)) == YEARS
    for source, year in zip(NVD, YEARS, strict=True):
        assert source.url == f"{NVD_RELEASE}/nvdcve-2.0-{year}.json.gz"
        assert source.agreement is None
        assert nvd.feed_year(source) == year
    assert set(nvd.FEED_JSON_SHA256) == {source.name for source in NVD}


def test_primary_v31_maps_to_its_cells(caplog) -> None:
    caplog.set_level(logging.INFO)
    records = _records(
        cve("2016-0001", v31=[entry(baseSeverity="CRITICAL", attackVector="PHYSICAL")]),
        cve("2016-0002", v31=[entry(baseSeverity="LOW", attackVector="ADJACENT_NETWORK")]),
    )
    assert list(records.columns) == [*FEATURES, LABEL]
    assert records.index.tolist() == [201600000001, 201600000002]
    assert records[["severity", "attack_vector", "cvss_version"]].to_numpy().tolist() == [
        [3, 3, 1],
        [0, 1, 1],
    ]
    frame = nvd_frame(records)
    keys = cell_keys(records, axes=frame.cell_axes)
    assert keys.to_numpy().tolist() == [["CRITICAL", "PHYSICAL", 0], ["LOW", "ADJACENT_NETWORK", 0]]


def test_the_primary_entry_is_taken_wherever_it_sits() -> None:
    secondary_first = [entry("Secondary", baseSeverity="LOW"), entry(baseSeverity="CRITICAL")]
    records = _records(cve("2016-0001", v31=secondary_first))
    assert records["severity"].tolist() == [3]


def test_v30_is_the_fallback_coded_and_counted(caplog) -> None:
    caplog.set_level(logging.INFO)
    records = _records(
        cve("2016-0001", v31=[], v30=[entry(version="3.0", baseSeverity="MEDIUM")]),
        cve(
            "2016-0002",
            v31=[entry("Secondary", baseSeverity="LOW")],
            v30=[entry(version="3.0", baseSeverity="HIGH")],
        ),
        cve("2016-0003"),
    )
    assert records["cvss_version"].tolist() == [0, 0, 1]
    assert records["severity"].tolist() == [1, 2, 2]
    assert " v30=2 " in _cohort(caplog)


def test_secondary_only_rejected_and_unscored_records_are_left_out_and_counted(caplog) -> None:
    caplog.set_level(logging.INFO)
    records = _records(
        cve("2016-0001"),
        cve("2016-0002", v31=[entry("Secondary")], **KEV),
        cve("2016-0003", v31=[entry("Secondary")], v30=[entry("Secondary", version="3.0")]),
        cve("2016-0004", status="Rejected", v31=[entry(), entry()], weaknesses=[], **KEV),
        cve("2016-0005", v31=[], **KEV),
    )
    assert records.index.tolist() == [201600000001]
    assert _cohort(caplog) == (
        "cohort dataset=nvd records=1 kev=0 v30=0 rejected=1 secondary_only=2 no_v3=1 "
        "kev_excluded=3 overflow=0 dropped=0"
    )


def test_each_raw_cohort_is_one_of_cohorts_and_the_entering_ones_follow_versions() -> None:
    raw = parse_feed(
        feed_text(
            cve("2016-0001"),
            cve("2016-0002", v31=[], v30=[entry(version="3.0")]),
            cve("2016-0003", v31=[entry("Secondary")]),
            cve("2016-0004", v31=[]),
            cve("2016-0005", status="Rejected"),
        ),
        year=2016,
    )
    assert raw["cohort"].tolist() == ["v31", "v30", "secondary", "none", "rejected"]
    assert set(raw["cohort"]) == set(COHORTS)
    assert dict(ENTERING) == {"3.1": "v31", "3.0": "v30"}


def test_kev_is_one_only_where_cisa_exploit_add_holds_a_value() -> None:
    records = _records(
        cve("2016-0001", **KEV),
        cve("2016-0002"),
        cve("2016-0003", cisaExploitAdd=None),
    )
    assert records[LABEL].tolist() == [1, 0, 0]


def test_two_primary_entries_are_refused_naming_the_cve() -> None:
    with pytest.raises(ContractError, match=r"CVE-2016-0002: 2 Primary entries in cvssMetricV31"):
        parse_feed(feed_text(cve("2016-0001"), cve("2016-0002", v31=[entry(), entry()])), year=2016)


def test_a_none_severity_is_refused() -> None:
    with pytest.raises(ContractError, match=r"CVE-2016-0001: baseSeverity is 'NONE'"):
        _records(cve("2016-0001", v31=[entry(baseSeverity="NONE")]))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("attackVector", "ADJACENT"),
        ("attackComplexity", "MEDIUM"),
        ("privilegesRequired", "REQUIRED"),
        ("userInteraction", "PASSIVE"),
        ("scope", "NONE"),
        ("confidentialityImpact", "PARTIAL"),
        ("integrityImpact", "COMPLETE"),
        ("availabilityImpact", ""),
    ],
)
def test_a_metric_value_outside_its_values_is_refused(key: str, value: str) -> None:
    with pytest.raises(ContractError, match=f"CVE-2016-0001: {key} is '{value}', not one of"):
        _records(cve("2016-0001", v31=[entry(**{key: value})]))


def test_every_metric_field_is_coded_by_its_values_position() -> None:
    for name, (key, values) in nvd.METRICS.items():
        items = [
            cve(f"2016-{n + 1:04d}", v31=[entry(**{key: value})]) for n, value in enumerate(values)
        ]
        assert _records(*items)[name].tolist() == list(range(len(values))), name


@pytest.mark.parametrize(
    "item",
    [
        cve("2016-0001", v31=[{"cvssData": {}}]),
        cve("2016-0001", v31=[{"type": "Primary"}]),
        cve("2016-0001", weaknesses=[{"description": [{"value": "CWE-79"}]}]),
        cve("2016-0001", weaknesses=[{"source": "nvd@nist.gov"}]),
        cve("2016-0001", weaknesses=[{"source": "nvd@nist.gov", "description": [{}]}]),
        cve("2016-0001", v31=[{"type": "Primary", "cvssData": {"version": "3.1"}}]),
    ],
)
def test_a_metric_or_weakness_entry_lacking_a_field_is_refused(item: dict) -> None:
    with pytest.raises(ContractError, match=r"CVE-2016-0001: a metric or weakness entry lacks"):
        parse_feed(feed_text(item), year=2016)


@pytest.mark.parametrize(
    ("item", "problem"),
    [
        ({}, "a record has no cve id: KeyError"),
        ({"cve": {}}, "a record has no cve id: KeyError"),
        ({"cve": None}, "a record has no cve id: TypeError"),
        ({"cve": {"id": 20160001}}, "a record's cve id is 20160001, not text"),
    ],
)
def test_a_record_without_a_textual_cve_id_is_refused(item: dict, problem: str) -> None:
    with pytest.raises(ContractError, match=f"^nvd feed 2016: {problem}"):
        parse_feed(feed_text(item), year=2016)


def test_a_metric_list_holding_another_version_is_refused() -> None:
    with pytest.raises(ContractError, match=r"a 3\.1 metric list holds version '3\.0'"):
        _records(cve("2016-0001", v31=[entry(version="3.0")]))


@pytest.mark.parametrize("value", ["CWE-0", "CWE-79x", "NVD-CWE-other", "CVE-2016-0001", ""])
def test_an_unknown_weakness_value_is_refused(value: str) -> None:
    with pytest.raises(ContractError, match=r"CVE-2016-0001: weakness .* is neither a CWE id"):
        _records(cve("2016-0001", weaknesses=[weakness(value)]))


def test_the_placeholders_and_an_unused_slot_take_their_codes() -> None:
    records = _records(
        cve("2016-0001", weaknesses=[weakness("NVD-CWE-noinfo")]),
        cve("2016-0002", weaknesses=[weakness("NVD-CWE-Other", "CWE-20")]),
        cve("2016-0003", weaknesses=[]),
    )
    assert records[list(CWE_COLUMNS)].to_numpy().tolist() == [[-1, 0, 0], [-2, 20, 0], [0, 0, 0]]


def test_slots_fill_with_the_nvds_weaknesses_first_and_log_the_overflow(caplog) -> None:
    caplog.set_level(logging.INFO)
    assert SLOTS == 3
    records = _records(
        cve(
            "2016-0001",
            weaknesses=[
                weakness("CWE-787", source="cna@example.org"),
                weakness("CWE-79", "CWE-89"),
                weakness("CWE-79", source="cna@example.org", kind="Secondary"),
                weakness("CWE-20", "CWE-22"),
            ],
        ),
        cve("2016-0002", weaknesses=[weakness("CWE-1", source="x"), weakness("CWE-2")]),
    )
    assert records[list(CWE_COLUMNS)].to_numpy().tolist() == [[79, 89, 20], [2, 1, 0]]
    assert _cohort(caplog).endswith(" overflow=1 dropped=2")


def test_a_cve_of_another_year_is_refused() -> None:
    with pytest.raises(ContractError, match="nvd feed 2016: CVE-2015-0001 is not a CVE of 2016"):
        parse_feed(feed_text(cve("2016-0001"), cve("2015-0001")), year=2016)
    for year in (2015, 2024):
        with pytest.raises(ContractError, match=f"CVE years 2016 to 2023, not {year}"):
            parse_feed(feed_text(cve(f"{year}-0001")), year=year)


def test_a_cve_listed_twice_in_one_feed_is_refused() -> None:
    with pytest.raises(ContractError, match="CVE-2016-0001 is listed more than once"):
        parse_feed(feed_text(cve("2016-0001"), cve("2016-0001")), year=2016)


def test_a_total_results_mismatch_is_refused() -> None:
    with pytest.raises(ContractError, match="totalResults is 3 but it holds 2 records"):
        parse_feed(feed_text(cve("2016-0001"), cve("2016-0002"), total=3), year=2016)


@pytest.mark.parametrize(
    "text", ["[]", "{}", '{"format": "NVD_CVE", "version": "1.1", "totalResults": 0}', "not json"]
)
def test_text_that_is_not_a_feed_is_refused(text: str) -> None:
    with pytest.raises(ContractError, match="nvd feed 2016: "):
        parse_feed(text, year=2016)


def test_load_reads_each_feed_and_logs_the_notice_first(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    caplog.set_level(logging.INFO)
    feeds = (mixed(), [cve("2017-0001", **KEV)])
    records = _load(
        tmp_path,
        monkeypatch,
        (2016, feed_text(*feeds[0])),
        (2017, feed_text(*feeds[1])),
    )
    assert len(records) == 11
    assert records.index[-1] == 201700000001
    assert caplog.messages[0] == f"notice dataset=nvd {NOTICE}"
    first, second = (hashlib.sha256(feed_text(*items).encode()).hexdigest() for items in feeds)
    assert [m for m in caplog.messages if m.startswith("feed ")] == [
        f"feed dataset=nvd source=nvd-2016-0 year=2016 records=10 json_sha256={first}",
        f"feed dataset=nvd source=nvd-2017-1 year=2017 records=1 json_sha256={second}",
    ]
    check_records(records, nvd_frame(records))


def test_record_bytes_do_not_depend_on_feed_order(tmp_path: Path, monkeypatch) -> None:
    feeds = ((2016, feed_text(*mixed())), (2017, feed_text(cve("2017-0001", **KEV))))
    first = _load(tmp_path / "a", monkeypatch, *feeds)
    again = _load(tmp_path / "b", monkeypatch, *reversed(feeds))
    assert digest(again) == digest(first)


def test_a_cve_in_two_feeds_is_refused(tmp_path: Path, monkeypatch) -> None:
    text = feed_text(cve("2016-0001", **KEV))
    with pytest.raises(ContractError, match="CVE-2016-0001 is listed in two feeds"):
        _load(tmp_path, monkeypatch, (2016, text), (2016, text))


def test_an_inner_sha256_mismatch_is_refused(tmp_path: Path, monkeypatch) -> None:
    sources, published = planted_feeds(tmp_path, (2016, feed_text(*mixed())))
    monkeypatch.setattr(nvd, "FEED_JSON_SHA256", dict.fromkeys(published, "0" * 64))
    with pytest.raises(ContractError, match=r"its JSON's sha256 is [0-9a-f]{64}, not NVD's"):
        load_nvd(tmp_path, sources=sources)
    monkeypatch.setattr(nvd, "FEED_JSON_SHA256", {})
    with pytest.raises(ContractError, match=r"^nvd-2016-0: FEED_JSON_SHA256 holds no published"):
        load_nvd(tmp_path, sources=sources)


def test_the_inner_sha256_is_of_the_decompressed_bytes(tmp_path: Path, monkeypatch) -> None:
    body = b"\xff not utf-8"
    source = feed_source(gzip.compress(body, mtime=0), 2016)
    plant(tmp_path, source, gzip.compress(body, mtime=0))
    monkeypatch.setattr(nvd, "FEED_JSON_SHA256", {source.name: hashlib.sha256(body).hexdigest()})
    with pytest.raises(ContractError, match=r"^nvd-2016: its JSON is not UTF-8 text"):
        load_nvd(tmp_path, sources=[source])


def test_feeds_with_no_record_or_no_kev_member_are_refused(tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(ContractError, match="no KEV member"):
        _load(tmp_path / "a", monkeypatch, (2016, feed_text(cve("2016-0001"))))
    with pytest.raises(ContractError, match="no record that enters"):
        _load(tmp_path / "b", monkeypatch, (2016, feed_text(cve("2016-0001", v31=[]))))


def test_a_feed_file_name_without_its_year_is_refused(tmp_path: Path) -> None:
    bad = dataclasses.replace(feed_source(gz(feed_text()), 2016), filename="feed.json.gz")
    with pytest.raises(ContractError, match=r"feed\.json\.gz is not an NVD yearly feed"):
        load_nvd(tmp_path, sources=[bad])
    with pytest.raises(ValueError, match="not none"):
        load_nvd(tmp_path, sources=[])


def test_gzip_bytes_refuses_a_stream_past_its_limit_before_reading_it_whole() -> None:
    source = feed_source(b"", 2016)
    body = b"x" * 4096
    assert gzip_bytes(gzip.compress(body), source, limit=len(body)) == body
    with pytest.raises(ContractError, match=f"over the {len(body) - 1}-byte cap"):
        gzip_bytes(gzip.compress(body), source, limit=len(body) - 1)
    truncated = gzip.compress(body * 64)[:-200]
    with pytest.raises(ContractError, match=r"cannot read the gzip stream: EOFError"):
        gzip_bytes(truncated, source, limit=len(body) * 64)
    with pytest.raises(ContractError, match=f"over the {len(body)}-byte cap"):
        gzip_bytes(truncated, source, limit=len(body))
    with pytest.raises(ContractError, match="cannot read the gzip stream"):
        gzip_bytes(b"not gzip", source, limit=JSON_LIMIT)


def test_score_refuses_the_nvd_frame() -> None:
    records = _records(*mixed())
    experiment = Experiment(
        holdout_seeds=(0, 1),
        arms=("none", "class-weight"),
        candidate="class-weight",
        comparators=("none",),
        replica_arms=(),
    )
    with pytest.raises(ContractError, match=r"^score reads person cells .* severity"):
        run(records, experiment, frame=nvd_frame(records), rows=(), source_name="nvd")


def test_the_frame_codes_every_field_and_crosses_its_own_axes() -> None:
    records = _records(*mixed(), cve("2016-0011", weaknesses=[weakness("NVD-CWE-Other")]))
    frame = nvd_frame(records)
    assert frame.columns == (*FEATURES, LABEL)
    assert frame.cell_axes.columns == ("severity", "attack_vector", LABEL)
    assert frame.codebook["severity"] == {0: "LOW", 1: "MEDIUM", 2: "HIGH", 3: "CRITICAL"}
    assert frame.codebook["cvss_version"] == {0: "3.0", 1: "3.1"}
    assert dict(frame.codebook["cwe_1"]) == {
        -2: "NVD-CWE-Other (no CWE id the NVD uses fits)",
        0: "no weakness in this slot",
        20: "CWE-20",
        79: "CWE-79",
        89: "CWE-89",
    }
    assert frame.codebook["cwe_3"] == frame.codebook["cwe_1"]
    assert len(frame.cell_axes.grid(frame.label_codes)) == 4 * 4 * 2
    check_records(records, frame)
