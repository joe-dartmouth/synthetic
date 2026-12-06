"""The CRC excerpts: each CRC dataset's member of SDNist's pinned bundle, and SDNist's data root.

`data_root` extracts the verified bundle's `diverse_communities_data_excerpts/` members into a
directory, leaving out the archive's `__MACOSX/` and `.DS_Store` entries, after checking each
2019 CSV against its pin. SDNist then reads the bytes the CRC frames are built from and fetches
nothing at run time.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final

from bko.datasets.archive import MEMBER_LIMIT
from bko.datasets.errors import ContractError
from bko.datasets.fetch import read_verified
from bko.datasets.sources import CRC_EXCERPTS_2_3_0


ROOT: Final = "diverse_communities_data_excerpts"
"""The bundle's root folder, which SDNist's `--data-root` names."""


@dataclass(frozen=True, slots=True)
class Excerpt:
    """One CRC excerpt.

    Attributes:
        member: Its 2019 CSV's path inside the bundle.
        target: The SDNist target name that scores against it.
        sha256: The CSV's lowercase hex sha256.
    """

    member: str
    target: str
    sha256: str


EXCERPTS: Final[Mapping[str, Excerpt]] = {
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
"""Each CRC dataset's excerpt; each sha256 is the CSV's Git LFS oid in the CRC archive."""


def data_root(data_dir: Path, directory: Path) -> Path:
    """Extract the verified bundle under `data_dir` into `directory` and return its data root.

    It never fetches; `bko.datasets.fetch.ensure` makes the snapshot present.

    Raises:
        UnavailableError: If the bundle's snapshot is absent.
        ContractError: If the bundle differs from its pin, or a member is unsafe, oversized or
            differs from its pin.
    """
    return extracted(read_verified(CRC_EXCERPTS_2_3_0, data_dir), directory)


def extracted(bundle: bytes, directory: Path, excerpts: Mapping[str, Excerpt] = EXCERPTS) -> Path:
    """Extract `bundle`'s data-root members into `directory` and return the data root.

    Every member is read and every pin checked before anything is written.

    Raises:
        ContractError: If a member has an absolute or parent path, lies outside the root folder,
            states or holds more than `MEMBER_LIMIT` bytes, or an excerpt is absent or differs
            from its pin.
    """
    where = CRC_EXCERPTS_2_3_0.name
    bodies: dict[str, bytes] = {}
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        for info in archive.infolist():
            name = info.filename
            parts = PurePosixPath(name).parts
            if name.startswith("/") or ".." in parts:
                msg = f"{where}: {name}: an absolute or parent path"
                raise ContractError(msg)
            if info.is_dir() or parts[0] == "__MACOSX" or parts[-1] == ".DS_Store":
                continue
            if parts[0] != ROOT:
                msg = f"{where}: {name}: outside {ROOT}/"
                raise ContractError(msg)
            if info.file_size > MEMBER_LIMIT:
                msg = f"{where}: {name}: {info.file_size} bytes, over the {MEMBER_LIMIT}-byte cap"
                raise ContractError(msg)
            with archive.open(info) as handle:
                body = handle.read(MEMBER_LIMIT + 1)
            if len(body) > MEMBER_LIMIT:
                msg = f"{where}: {name}: over the {MEMBER_LIMIT}-byte cap"
                raise ContractError(msg)
            bodies[name] = body
    for excerpt in excerpts.values():
        if excerpt.member not in bodies:
            msg = f"{where}: the bundle has no member {excerpt.member}"
            raise ContractError(msg)
        digest = hashlib.sha256(bodies[excerpt.member]).hexdigest()
        if digest != excerpt.sha256:
            msg = f"{where}: {excerpt.member} has sha256 {digest}; pinned {excerpt.sha256}"
            raise ContractError(msg)
    for name, body in bodies.items():
        path = directory.joinpath(*PurePosixPath(name).parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    return directory / ROOT
