"""The pinned downloads of the security datasets and their ontologies.

They are NVD's CVE feeds and the CWE release, and VCDB's archive and its VERIS labels.

The rule of `bko.datasets.sources` holds here: a download is trusted only once its size and sha256
match the values here. ADRs `research/nvd-frame` and `research/vcdb-frame` record the snapshots.
"""

from __future__ import annotations

from typing import Final

from bko.datasets.sources import Source


NVD_RELEASE: Final = (
    "https://github.com/joe-dartmouth/synthetic/releases/download/data-nvd-2026-12-14"
)
"""The project's release holding NVD's yearly JSON 2.0 feeds, mirrored unmodified with their
`.meta` files and NVD's notice, since NVD rewrites its yearly feeds in place."""


def _nvd(year: int, size: int, sha256: str) -> Source:
    """One year's NVD CVE JSON 2.0 feed as the project's release serves it."""
    return Source(
        name=f"nvd-{year}",
        url=f"{NVD_RELEASE}/nvdcve-2.0-{year}.json.gz",
        filename=f"nvdcve-2.0-{year}.json.gz",
        size=size,
        sha256=sha256,
        agreement=None,
    )


NVD_2016: Final = _nvd(
    2016, 5_172_256, "7e50f4820785f73999c91831e3953474ef54962addc076fa5bcb06062832fcdd"
)
NVD_2017: Final = _nvd(
    2017, 7_711_157, "569fd76c9f08e79f85b2206052be9cb6d1e5efd9d5e98d72e5f226733d932f9c"
)
NVD_2018: Final = _nvd(
    2018, 8_275_500, "f650fef49cc93a636f957ec19dd0a1e3716a900f70561dea2c3b7bb20c829774"
)
NVD_2019: Final = _nvd(
    2019, 10_203_937, "b1ff79a0632cd160feab595e8e3b108f72f9c57c516f1987ea793b69a6dca0c5"
)
NVD_2020: Final = _nvd(
    2020, 14_019_156, "95558051b16df5a37b2d7112f9d8d1cf3a8bacc43a725797175c49bacb4fab81"
)
NVD_2021: Final = _nvd(
    2021, 16_873_425, "f9e8830c3d46f829875afa6a32f3d73fcdbd394819f4e3bbf395916b281651ce"
)
NVD_2022: Final = _nvd(
    2022, 18_470_679, "6a90f5e86668a1edcdadc75c9da0c7332cf53203e190569c3add1d53f045ed18"
)
NVD_2023: Final = _nvd(
    2023, 20_338_332, "6f0945582a8c8058b0e47d7b8671a716017d847e656c6932401bc49d6230fda5"
)
NVD: Final = (NVD_2016, NVD_2017, NVD_2018, NVD_2019, NVD_2020, NVD_2021, NVD_2022, NVD_2023)
"""NVD's CVE JSON 2.0 feeds for CVE years 2016 to 2023, which `bko.datasets.nvd` reads in this
order.

Each size and sha256 was measured from the bytes the release asset serves, after each gzip's size
and decompressed sha256 matched NVD's own `.meta` file. NVD's terms bind by attribution, not by
an agreement, so they are open data.
"""

CWE_5_0: Final = Source(
    name="cwe",
    url="https://cwe.mitre.org/data/xml/cwec_v5.0.xml.zip",
    filename="cwec_v5.0.xml.zip",
    size=2_119_263,
    sha256="bcda44c9abf61ff977f50c3c6649eea5a97a7b0626b0396c2c3ec4bfb973a3dc",
    agreement=None,
)
"""CWE 5.0 as MITRE serves it, one member `cwec_v5.0.xml`, which `bko.ontology.cwe` reads.

Size and sha256 were measured from the bytes the host serves.
"""

VCDB_COMMIT: Final = "2c5d47e91c646725835bc9f7bec5b810627561ad"
"""The VCDB repository's commit (github.com/vz-risk/VCDB) whose archive and labels are pinned."""

VCDB: Final = Source(
    name="vcdb",
    url=f"https://codeload.github.com/vz-risk/VCDB/tar.gz/{VCDB_COMMIT}",
    filename=f"VCDB-{VCDB_COMMIT}.tar.gz",
    size=54_122_326,
    sha256="addec1574ec1fd1f05d0914580b07926b375f6838a1ea7c4a1273607be131da8",
    agreement=None,
)
"""The VCDB repository at `VCDB_COMMIT` as GitHub's codeload serves its gzipped tar, which
`bko.datasets.vcdb` reads.

Size and sha256 were measured from the bytes the host serves. GitHub builds the archive on
request, so `bko.datasets.vcdb.VALIDATED_SHA256` also pins the members read, whatever the gzip.
"""

VERIS_VCDB: Final = Source(
    name="veris-vcdb",
    url=f"https://raw.githubusercontent.com/vz-risk/VCDB/{VCDB_COMMIT}/vcdb-labels.json",
    filename="vcdb-labels.json",
    size=110_482,
    sha256="bfc97cd132c09bfdea007b4ce0bb3e5b84f252a98e3f8e53c364e3e33f0bcbd2",
    agreement=None,
)
"""The VERIS labels VCDB's repository holds at `VCDB_COMMIT`, which `bko.ontology.veris` reads.

Size and sha256 were measured from the bytes the host serves.
"""
