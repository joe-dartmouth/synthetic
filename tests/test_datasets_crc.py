"""The CRC excerpts' pinned bundle and the SDNist data root extracted from it."""

from __future__ import annotations

import hashlib
import io
import zipfile

import pytest

from bko.datasets.crc import EXCERPTS, Excerpt, data_root, extracted
from bko.datasets.errors import ContractError, UnavailableError
from bko.datasets.fetch import default_data_dir
from bko.datasets.sources import CRC_EXCERPTS_2_3_0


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
