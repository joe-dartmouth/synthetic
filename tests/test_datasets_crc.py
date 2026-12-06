"""The CRC excerpts' pinned bundle, the SDNist data root, the loader, the frame and the writer."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import stat
import zipfile

import pandas as pd
import pytest

from bko.datasets import crc
from bko.datasets.crc import (
    CRC_FIELDS,
    DERIVED,
    EXCERPTS,
    Excerpt,
    check_fields,
    data_root,
    derived_lookup,
    excerpt_records,
    excerpt_text,
    extracted,
    load_crc_ma,
    load_crc_national,
    load_crc_tx,
)
from bko.datasets.crc_frame import coded_records, crc_frame
from bko.datasets.errors import ContractError, DatasetError, UnavailableError
from bko.datasets.fetch import default_data_dir, read_verified
from bko.datasets.frames import FrameSpec, check_records
from bko.datasets.sources import CRC_EXCERPTS_2_3_0, HPO
from bko.datasets.split import split
from bko.evaluate.runs_published import P4
from bko.ontology.acs_rows import DISABILITY_ROWS
from bko.ontology.catalog import CATALOG
from bko.ontology.schema import rows_digest
from tests._datasets_fixtures import pin
from tests._ontology_fixtures import RoutingOpener


ROOT = "diverse_communities_data_excerpts"


def test_the_crc_bundle_source_is_pinned():
    assert CRC_EXCERPTS_2_3_0.url == (
        "https://github.com/usnistgov/SDNist/releases/download/v2.3.0/"
        "diverse_communities_data_excerpts.zip"
    )
    assert CRC_EXCERPTS_2_3_0.filename == "diverse_communities_data_excerpts.zip"
    assert CRC_EXCERPTS_2_3_0.size == 615_847
    assert CRC_EXCERPTS_2_3_0.sha256 == (
        "2c244e4f7e61b1e15dffc3e6f6bea5ec755f34106253cf5c42bf422f6964d3c9"
    )
    assert CRC_EXCERPTS_2_3_0.agreement is None


def test_each_excerpt_names_its_member_target_and_pin():
    assert dict(EXCERPTS) == {
        "crc-ma": Excerpt(
            member=f"{ROOT}/massachusetts/ma2019.csv",
            target="MA",
            sha256="4f1e49c938674f6f623a86f6abef75c6c466012cc9296df21c3d678fb08ad0b0",
        ),
        "crc-tx": Excerpt(
            member=f"{ROOT}/texas/tx2019.csv",
            target="TX",
            sha256="33b17bc20ea97c7b1752e1d42cd90dbd1b368700c88ea4273b0b95466e9a579f",
        ),
        "crc-national": Excerpt(
            member=f"{ROOT}/national/national2019.csv",
            target="NATIONAL",
            sha256="b49ba83e18472b6b76438bb511a01668bdbe2c1ace54521614a32edcc748f79a",
        ),
    }


CSV = b"PUMA,AGEP\r\n25-00503,40\r\n"


def bundle(members: dict[str, bytes]) -> bytes:
    """A zip holding `members` by name."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, body in members.items():
            archive.writestr(name, body)
    return buffer.getvalue()


def pins(body: bytes) -> dict[str, Excerpt]:
    """One excerpt whose member holds `body`, pinned to `body`'s digest."""
    digest = hashlib.sha256(body).hexdigest()
    return {
        "crc-ma": Excerpt(member=f"{ROOT}/massachusetts/ma2019.csv", target="MA", sha256=digest)
    }


def test_a_member_whose_digest_differs_is_refused(tmp_path):
    data = bundle({f"{ROOT}/massachusetts/ma2019.csv": CSV + b"1,2\r\n"})
    with pytest.raises(ContractError, match=r"massachusetts/ma2019\.csv"):
        extracted(data, tmp_path / "out", pins(CSV))
    assert not (tmp_path / "out" / ROOT).exists()


def test_a_missing_member_is_refused(tmp_path):
    data = bundle({f"{ROOT}/config.json": b"{}"})
    with pytest.raises(ContractError, match=r"massachusetts/ma2019\.csv"):
        extracted(data, tmp_path / "out", pins(CSV))


def test_a_parent_path_is_refused(tmp_path):
    data = bundle({f"{ROOT}/massachusetts/ma2019.csv": CSV, f"{ROOT}/../escape.txt": b"x"})
    with pytest.raises(ContractError, match=r"escape\.txt"):
        extracted(data, tmp_path / "out", pins(CSV))
    assert not (tmp_path / "escape.txt").exists()


def test_the_data_root_holds_no_archive_metadata(tmp_path):
    data = bundle(
        {
            f"{ROOT}/config.json": b"{}",
            f"{ROOT}/massachusetts/ma2019.csv": CSV,
            f"{ROOT}/.DS_Store": b"\x00\x01",
            f"{ROOT}/massachusetts/.DS_Store": b"\x00\x01",
            f"__MACOSX/{ROOT}/._config.json": b"\x00\x05",
        }
    )
    root = extracted(data, tmp_path / "out", pins(CSV))
    assert root == tmp_path / "out" / ROOT
    found = sorted(path.relative_to(tmp_path / "out").as_posix() for path in root.parent.rglob("*"))
    assert found == [
        ROOT,
        f"{ROOT}/config.json",
        f"{ROOT}/massachusetts",
        f"{ROOT}/massachusetts/ma2019.csv",
    ]
    assert (root / "massachusetts" / "ma2019.csv").read_bytes() == CSV


def test_the_data_root_needs_the_verified_snapshot(tmp_path):
    with pytest.raises(UnavailableError, match=CRC_EXCERPTS_2_3_0.name):
        data_root(tmp_path / "data", tmp_path / "out")


@pytest.mark.releases
@pytest.mark.integration
def test_each_excerpt_member_matches_its_pinned_digest(tmp_path):
    root = data_root(default_data_dir(), tmp_path)
    for excerpt in EXCERPTS.values():
        path = tmp_path / excerpt.member
        assert path.is_relative_to(root)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == excerpt.sha256


FIXTURE = (
    "PUMA,AGEP,SEX,MSP,HISP,RAC1P,NOC,NPF,HOUSING_TYPE,OWN_RENT,DENSITY,INDP,INDP_CAT,EDU,PINCP,"
    "PINCP_DECILE,POVPIP,DVET,DREM,DPHY,DEYE,DEAR,PWGTP,WGTP\r\n"
    "25-00503,18,1,6,0,1,N,N,3,0,2872.7,8680,14,5,7000.0,1,N,N,2,2,2,2,72,0\r\n"
    "25-00703,70,2,3,0,1,0,2,1,1,2195.3,N,N,6,60000.0,9,501,N,1,1,1,2,10,5\r\n"
    "25-00503,3,2,N,0,2,N,4,1,2,2872.7,N,N,N,N,N,250,N,N,N,2,2,15,15\r\n"
    "25-00703,45,1,1,4,6,2,4,1,1,2195.3,8680,14,7,-100.0,0,120,1,2,2,2,1,20,15\r\n"
)
"""An invented excerpt in the real layout: CRLF line ends, `N` where the files write it."""

MEMBER = f"{ROOT}/massachusetts/ma2019.csv"


def fixture_text() -> pd.DataFrame:
    """The fixture excerpt's text records, read from a bundle pinned to it."""
    body = FIXTURE.encode()
    return excerpt_records(bundle({MEMBER: body}), "crc-ma", pins(body))


def fixture_frame() -> tuple[pd.DataFrame, FrameSpec]:
    """The fixture excerpt's coded records and its frame."""
    text = fixture_text()
    frame = crc_frame(text, name="crc-ma")
    return coded_records(text, frame), frame


def test_an_excerpt_missing_a_read_field_is_refused():
    columns = [name for name in CRC_FIELDS if name not in {"DEAR", "PINCP"}]
    with pytest.raises(DatasetError, match=r"crc-ma.*PINCP.*DEAR"):
        check_fields(columns, "crc-ma")


def test_an_excerpt_member_missing_a_field_is_refused():
    body = FIXTURE.replace(",WGTP\r\n", "\r\n", 1).encode()
    with pytest.raises(DatasetError, match=r"WGTP"):
        excerpt_records(bundle({MEMBER: body}), "crc-ma", pins(body))


def test_a_loaded_excerpt_holds_the_frames_columns():
    text = fixture_text()
    assert tuple(text.columns) == CRC_FIELDS
    assert list(text.index) == [0, 1, 2, 3]
    assert text.index.name == "record_id"
    assert text.loc[2, "PINCP"] == "N"
    records, frame = fixture_frame()
    assert tuple(records.columns) == frame.columns
    assert list(records.index) == [0, 1, 2, 3]
    assert set(records.dtypes.astype(str)) == {"int64"}
    assert list(records["age"]) == [18, 70, 3, 45]
    assert list(records["sex"]) == [1, 0, 0, 1]


def test_the_frame_holds_the_excerpts_fields():
    _, frame = fixture_frame()
    read = {"age": "AGEP", "sex": "SEX"}
    fields = [read.get(name, name) for name in frame.features]
    assert fields == [name for name in CRC_FIELDS if name not in DERIVED]
    assert sorted([*fields, *DERIVED]) == sorted(CRC_FIELDS)
    assert DERIVED == {"INDP_CAT": "INDP", "DENSITY": "PUMA"}
    assert frame.numeric == ("age",)
    assert frame.edges == (18, 45, 65)
    assert frame.name == "crc-ma"


def test_the_disability_items_keep_their_codes():
    _, frame = fixture_frame()
    assert dict(frame.codebook["DEAR"]) == {1: "1", 2: "2"}
    assert dict(frame.codebook["DREM"]) == {1: "1", 2: "2", 3: "N"}


def test_income_is_coded_in_numeric_order():
    records, frame = fixture_frame()
    assert dict(frame.codebook["PINCP"]) == {0: "-100.0", 1: "7000.0", 2: "60000.0", 3: "N"}
    assert list(records["PINCP"]) == [1, 2, 3, 0]
    assert dict(frame.codebook["PUMA"]) == {0: "25-00503", 1: "25-00703"}


def test_n_income_reads_as_label_zero():
    records, _ = fixture_frame()
    assert list(records["target"]) == [0, 1, 0, 0]


def test_the_writer_round_trips_the_excerpt():
    text = fixture_text()
    records, frame = fixture_frame()
    assert excerpt_text(records, frame, lookup=derived_lookup(text)) == FIXTURE


def test_a_derived_field_that_is_no_function_is_refused():
    text = fixture_text()
    text.loc[3, "DENSITY"] = "1.0"
    with pytest.raises(ContractError, match=r"DENSITY.*PUMA"):
        derived_lookup(text)


def test_the_frame_fields_match_the_acs_mapping():
    _, frame = fixture_frame()
    assert CATALOG["crc-ma"].rows is DISABILITY_ROWS
    for row in DISABILITY_ROWS:
        [clause] = row.when
        assert clause.field in frame.features
        assert frame.codebook[clause.field][1] == "1"
    assert rows_digest(DISABILITY_ROWS) == (
        "42fb27eb180c190cc49341d66ce3df5df7027be5be4b4740eee550e484f00e39"
    )
    for name in EXCERPTS:
        entry = CATALOG[name]
        assert entry.sources == (CRC_EXCERPTS_2_3_0,)
        assert entry.rows is DISABILITY_ROWS
        assert dict(entry.releases or {}) == {"HP": HPO}


def _real_text(name: str) -> pd.DataFrame:
    loader = {"crc-ma": load_crc_ma, "crc-tx": load_crc_tx, "crc-national": load_crc_national}
    return loader[name](default_data_dir(), sources=(CRC_EXCERPTS_2_3_0,))


def _real_bytes(name: str) -> bytes:
    with zipfile.ZipFile(io.BytesIO(read_verified(CRC_EXCERPTS_2_3_0, default_data_dir()))) as z:
        return z.read(EXCERPTS[name].member)


@pytest.mark.releases
@pytest.mark.integration
@pytest.mark.parametrize("name", list(EXCERPTS))
def test_the_writer_round_trips_each_real_excerpt(name):
    text = _real_text(name)
    frame = crc_frame(text, name=name)
    records = coded_records(text, frame)
    written = excerpt_text(records, frame, lookup=derived_lookup(text))
    assert written.encode() == _real_bytes(name)


@pytest.mark.releases
@pytest.mark.integration
@pytest.mark.parametrize("name", list(EXCERPTS))
def test_the_derived_fields_are_functions_of_their_determinants(name):
    text = _real_text(name)
    for field, determinant in (("INDP_CAT", "INDP"), ("DENSITY", "PUMA")):
        assert text.groupby(determinant)[field].nunique().max() == 1


@pytest.mark.releases
@pytest.mark.integration
def test_the_decile_is_no_function_of_income_on_the_national_file():
    text = _real_text("crc-national")
    assert text.groupby("PINCP")["PINCP_DECILE"].nunique().max() > 1


def _refusing_opener(url: str, timeout: float):
    msg = f"no download in this test: {url} ({timeout} s)"
    raise AssertionError(msg)


@pytest.mark.releases
@pytest.mark.integration
@pytest.mark.parametrize(
    ("name", "records", "flagged"),
    [("crc-ma", 7_634, 202), ("crc-tx", 9_276, 150), ("crc-national", 27_253, 542)],
)
def test_the_flagged_cell_holds_the_planned_training_counts(name, records, flagged):
    loaded, frame = CATALOG[name].read(default_data_dir(), open_url=_refusing_opener)
    assert len(loaded) == records
    for seed in (0, 1):
        train = split(loaded, seed=seed, axes=frame.cell_axes).train
        cell = (train["age"] >= 65) & (train["sex"] == 0) & (train["target"] == 1)
        assert int(cell.sum()) == flagged
    assert P4[name.replace("crc-", "p4-")].fill_to == flagged + 1


# The loader's refusals, the extraction's guards and the frame's refusals.


def test_a_member_that_is_no_readable_csv_is_refused():
    body = (FIXTURE + '"' + "x" * 200_000 + '"\r\n').encode()
    with pytest.raises(ContractError, match="not readable CSV"):
        excerpt_records(bundle({MEMBER: body}), "crc-ma", pins(body))


def test_a_row_whose_width_is_not_the_headers_is_refused():
    body = (FIXTURE + "25-00503,40\r\n").encode()
    with pytest.raises(ContractError, match=r"crc-ma line 6: 2 fields, expected 24"):
        excerpt_records(bundle({MEMBER: body}), "crc-ma", pins(body))


def test_an_empty_member_is_refused():
    with pytest.raises(ContractError, match="empty"):
        excerpt_records(bundle({MEMBER: b""}), "crc-ma", pins(b""))


def test_a_repeated_header_name_is_refused():
    body = FIXTURE.replace("PWGTP,WGTP\r\n", "PWGTP,WGTP,PUMA\r\n", 1)
    body = "\r\n".join(
        line if index == 0 or not line else f"{line},25-00503"
        for index, line in enumerate(body.split("\r\n"))
    ).encode()
    with pytest.raises(ContractError, match=r"repeats PUMA"):
        excerpt_records(bundle({MEMBER: body}), "crc-ma", pins(body))


def test_a_loader_reads_one_source_only(tmp_path):
    with pytest.raises(ValueError, match="one bundle, not 2"):
        load_crc_ma(tmp_path, sources=(CRC_EXCERPTS_2_3_0, CRC_EXCERPTS_2_3_0))


def test_an_absolute_path_is_refused(tmp_path):
    data = bundle({MEMBER: CSV, f"/{ROOT}/x.txt": b"x"})
    with pytest.raises(ContractError, match="an absolute or parent path"):
        extracted(data, tmp_path / "out", pins(CSV))


def test_a_member_outside_the_root_is_refused(tmp_path):
    data = bundle({MEMBER: CSV, "elsewhere/x.txt": b"x"})
    with pytest.raises(ContractError, match=rf"elsewhere/x\.txt: outside {ROOT}/"):
        extracted(data, tmp_path / "out", pins(CSV))
    assert not (tmp_path / "out").exists()


def test_a_member_stating_more_than_the_cap_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(crc, "MEMBER_LIMIT", len(CSV) - 1)
    with pytest.raises(ContractError, match=rf"{len(CSV)} bytes, over the"):
        extracted(bundle({MEMBER: CSV}), tmp_path / "out", pins(CSV))


def test_a_member_reading_past_the_cap_is_refused(tmp_path, monkeypatch):
    data = bundle({MEMBER: CSV})

    def opened(self, info, *args, **kwargs):
        return io.BytesIO(b"x" * (crc.MEMBER_LIMIT + 1))

    monkeypatch.setattr(zipfile.ZipFile, "open", opened)
    with pytest.raises(ContractError, match=r"ma2019\.csv: over the"):
        extracted(data, tmp_path / "out", pins(CSV))


def _linked(name: str, target: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(MEMBER, CSV)
        info = zipfile.ZipInfo(name)
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(info, target)
    return buffer.getvalue()


def test_a_link_member_is_refused(tmp_path):
    data = _linked(f"{ROOT}/link", b"/etc/passwd")
    with pytest.raises(ContractError, match=rf"{ROOT}/link: not a regular file"):
        extracted(data, tmp_path / "out", pins(CSV))
    assert not (tmp_path / "out").exists()


def test_a_repeated_member_is_refused(tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(MEMBER, CSV)
        with pytest.warns(UserWarning, match="Duplicate"):
            archive.writestr(MEMBER, b"PUMA\r\n")
    with pytest.raises(ContractError, match="a repeated name"):
        extracted(buffer.getvalue(), tmp_path / "out", pins(CSV))


@pytest.mark.parametrize("name", ["", "."])
def test_an_empty_member_name_is_refused(tmp_path, name):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(MEMBER, CSV)
        archive.writestr(zipfile.ZipInfo(name), b"x")
    with pytest.raises(ContractError, match="an empty name"):
        extracted(buffer.getvalue(), tmp_path / "out", pins(CSV))


def test_a_corrupt_member_is_refused(tmp_path):
    data = bytearray(bundle({MEMBER: CSV}))
    at = bytes(data).index(CSV)
    data[at] ^= 0xFF
    with pytest.raises(ContractError, match="BadZipFile"):
        extracted(bytes(data), tmp_path / "out", pins(CSV))


def test_a_truncated_bundle_is_refused(tmp_path):
    data = bundle({MEMBER: CSV})
    with pytest.raises(ContractError, match="BadZipFile"):
        extracted(data[: len(data) // 2], tmp_path / "out", pins(CSV))


def test_the_label_is_strictly_above_the_threshold():
    text = fixture_text()
    text.loc[0, "PINCP"] = "50000.0"
    text.loc[1, "PINCP"] = "50000.5"
    frame = crc_frame(text, name="crc-ma")
    assert list(coded_records(text, frame)["target"]) == [0, 1, 0, 0]


def test_a_non_numeric_income_is_refused():
    text = fixture_text()
    text.loc[0, "PINCP"] = "seven"
    with pytest.raises(ContractError, match=r"PINCP holds 'seven'"):
        crc_frame(text, name="crc-ma")
    frame = crc_frame(fixture_text(), name="crc-ma")
    with pytest.raises(ContractError, match=r"PINCP holds 'seven'"):
        coded_records(text, dataclasses.replace(frame, codebook=_with(frame, "PINCP", "seven")))


def _with(frame: FrameSpec, field: str, literal: str) -> dict[str, dict[int, str]]:
    """`frame`'s codebook with `literal` added to `field`'s under a new code."""
    book = {name: dict(codes) for name, codes in frame.codebook.items()}
    book[field][max(book[field]) + 1] = literal
    return book


@pytest.mark.parametrize(
    ("field", "literal", "message"),
    [
        ("MSP", "06", "MSP holds '06', not integer text"),
        ("NOC", "1.0", "NOC holds '1.0', not integer text"),
        ("AGEP", "018", "AGEP holds a value that is not integer text"),
        ("AGEP", "x", "AGEP holds a value that is not integer text"),
        ("SEX", "3", r"SEX holds \['3'\], not 1 or 2"),
    ],
)
def test_a_literal_off_its_fields_form_is_refused(field, literal, message):
    text = fixture_text()
    text.loc[0, field] = literal
    with pytest.raises(ContractError, match=message):
        crc_frame(text, name="crc-ma")


def test_a_literal_the_frame_has_not_seen_is_refused_when_coding_and_writing():
    text = fixture_text()
    frame = crc_frame(text, name="crc-ma")
    unseen = text.copy()
    unseen.loc[0, "MSP"] = "4"
    with pytest.raises(KeyError, match="'4'"):
        coded_records(unseen, frame)
    records = coded_records(text, frame)
    records.loc[0, "MSP"] = 99
    with pytest.raises(KeyError, match="99"):
        excerpt_text(records, frame, lookup=derived_lookup(text))


def test_the_age_range_is_the_records_least_and_greatest():
    _, frame = fixture_frame()
    [age] = frame.ranges
    assert (age.field, age.low, age.high) == ("age", 3, 70)


FIXTURE_ARCHIVE = bundle({MEMBER: FIXTURE.encode()})
FIXTURE_PIN = pin(FIXTURE_ARCHIVE, "crc-excerpts-2-3-0")


def test_the_catalogued_entry_reads_a_fixture_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(crc, "EXCERPTS", pins(FIXTURE.encode()))
    entry = dataclasses.replace(CATALOG["crc-ma"], sources=(FIXTURE_PIN,))
    opener = RoutingOpener({FIXTURE_PIN.url: FIXTURE_ARCHIVE})
    records, frame = entry.read(tmp_path, open_url=opener)
    assert frame.name == "crc-ma"
    assert tuple(records.columns) == frame.columns
    assert set(records.dtypes.astype(str)) == {"int64"}
    assert len(records) == 4
    check_records(records, frame)
