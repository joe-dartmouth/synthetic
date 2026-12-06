"""The CRC excerpts: each one's bundle member, loader and writer, and SDNist's data root.

Each loader reads its 2019 CSV from the verified bundle without extracting it, after checking the
member against its pin, and returns its 24 fields as text, indexed by `record_id`, a record's row
position from 0; `bko.datasets.crc_frame` codes them. `excerpt_text` writes coded rows back in the
excerpt's own layout, deriving `DERIVED`'s fields through `derived_lookup`.

`data_root` extracts the verified bundle's `diverse_communities_data_excerpts/` members into a
directory, leaving out the archive's `__MACOSX/` and `.DS_Store` entries, after checking each
2019 CSV against its pin. SDNist then reads the bytes the CRC frames are built from and fetches
nothing at run time.
"""

from __future__ import annotations

import csv
import hashlib
import io
import zipfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final

import pandas as pd

from bko.datasets.archive import MEMBER_LIMIT, ZIP_ERRORS, is_regular, member_text
from bko.datasets.errors import ContractError, DatasetError
from bko.datasets.fetch import read_verified
from bko.datasets.frames import FrameSpec
from bko.datasets.sources import CRC_EXCERPTS_2_3_0, Source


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

CRC_FIELDS: Final = (
    "PUMA",
    "AGEP",
    "SEX",
    "MSP",
    "HISP",
    "RAC1P",
    "NOC",
    "NPF",
    "HOUSING_TYPE",
    "OWN_RENT",
    "DENSITY",
    "INDP",
    "INDP_CAT",
    "EDU",
    "PINCP",
    "PINCP_DECILE",
    "POVPIP",
    "DVET",
    "DREM",
    "DPHY",
    "DEYE",
    "DEAR",
    "PWGTP",
    "WGTP",
)
"""The excerpts' 24 fields in header order, which the loader reads and the writer writes."""

DERIVED: Final[Mapping[str, str]] = {"INDP_CAT": "INDP", "DENSITY": "PUMA"}
"""Each field that is no frame feature and the field it is a function of on every excerpt."""

SEX_CODES: Final[Mapping[str, int]] = {"1": 1, "2": 0}
"""Each `SEX` literal and its frame code (`bko.datasets.cells.SEXES`)."""

THRESHOLD: Final = 50_000
"""The label is 1 where `PINCP` is not `N` and is strictly above this."""

MISSING: Final = "N"
"""The literal the excerpts write for a value that does not apply."""


def check_fields(columns: Collection[str], name: str) -> None:
    """Refuse an excerpt whose columns lack a field of `CRC_FIELDS`.

    Raises:
        DatasetError: Naming the excerpt and each field it lacks, in header order.
    """
    missing = [field for field in CRC_FIELDS if field not in columns]
    if missing:
        msg = f"{name}: the excerpt lacks the fields {', '.join(missing)}"
        raise DatasetError(msg)


def excerpt_records(
    bundle: bytes, name: str, excerpts: Mapping[str, Excerpt] = EXCERPTS
) -> pd.DataFrame:
    """Excerpt `name`'s records of the bundle `bundle`, every field as text.

    Returns:
        `CRC_FIELDS` as strings, one row per data line in file order, indexed by `record_id`, its
        row position from 0.

    Raises:
        ContractError: If the member is absent, oversized, not UTF-8, differs from its pin, is
            empty or not readable CSV, its header repeats a name, or a row's width is not the
            header's.
        DatasetError: If the header lacks a field of `CRC_FIELDS`.
    """
    excerpt = excerpts[name]
    text = member_text(bundle, excerpt.member, CRC_EXCERPTS_2_3_0)
    digest = hashlib.sha256(text.encode()).hexdigest()
    if digest != excerpt.sha256:
        msg = f"{name}: {excerpt.member} has sha256 {digest}; pinned {excerpt.sha256}"
        raise ContractError(msg)
    try:
        rows = list(csv.reader(io.StringIO(text, newline="")))
    except csv.Error as exc:
        msg = f"{name}: {excerpt.member} is not readable CSV: {exc}"
        raise ContractError(msg) from exc
    if not rows:
        msg = f"{name}: {excerpt.member} is empty"
        raise ContractError(msg)
    header, body = rows[0], rows[1:]
    repeated = sorted({field for field in header if header.count(field) > 1})
    if repeated:
        msg = f"{name}: {excerpt.member}'s header repeats {', '.join(repeated)}"
        raise ContractError(msg)
    check_fields(header, name)
    for line, row in enumerate(body, start=2):
        if len(row) != len(header):
            msg = f"{name} line {line}: {len(row)} fields, expected {len(header)}"
            raise ContractError(msg)
    frame = pd.DataFrame(body, columns=header, dtype=str)[list(CRC_FIELDS)]
    frame.index = pd.RangeIndex(len(frame), name="record_id")
    return frame


def _load(name: str, data_dir: Path, sources: Sequence[Source]) -> pd.DataFrame:
    """`excerpt_records` of `name` from the verified snapshot of the one source in `sources`."""
    if len(sources) != 1:
        msg = f"{name} reads one bundle, not {len(sources)}"
        raise ValueError(msg)
    return excerpt_records(read_verified(sources[0], data_dir), name, EXCERPTS)


def load_crc_ma(data_dir: Path, *, sources: Sequence[Source]) -> pd.DataFrame:
    """The Massachusetts excerpt's text records; never fetches (`excerpt_records`).

    Raises:
        ValueError: If `sources` holds other than one source.
        UnavailableError: If the snapshot is absent.
        DatasetError: As `excerpt_records`.
    """
    return _load("crc-ma", data_dir, sources)


def load_crc_tx(data_dir: Path, *, sources: Sequence[Source]) -> pd.DataFrame:
    """The Texas excerpt's text records; never fetches (`excerpt_records`).

    Raises:
        ValueError: If `sources` holds other than one source.
        UnavailableError: If the snapshot is absent.
        DatasetError: As `excerpt_records`.
    """
    return _load("crc-tx", data_dir, sources)


def load_crc_national(data_dir: Path, *, sources: Sequence[Source]) -> pd.DataFrame:
    """The national excerpt's text records; never fetches (`excerpt_records`).

    Raises:
        ValueError: If `sources` holds other than one source.
        UnavailableError: If the snapshot is absent.
        DatasetError: As `excerpt_records`.
    """
    return _load("crc-national", data_dir, sources)


def derived_lookup(text: pd.DataFrame) -> dict[str, dict[str, str]]:
    """Each `DERIVED` field's map from its determinant's literal to its own, over `text`.

    Raises:
        ContractError: If a determinant's literal carries two literals of its derived field.
    """
    lookup: dict[str, dict[str, str]] = {}
    for field, determinant in DERIVED.items():
        pairs = text[[determinant, field]].drop_duplicates()
        twice = pairs[determinant].duplicated(keep=False)
        if twice.any():
            first = str(pairs.loc[twice, determinant].iloc[0])
            msg = f"{field} is no function of {determinant}: {determinant} {first} carries two"
            raise ContractError(msg)
        lookup[field] = dict(zip(pairs[determinant], pairs[field], strict=True))
    return lookup


def excerpt_text(
    rows: pd.DataFrame, frame: FrameSpec, *, lookup: Mapping[str, Mapping[str, str]]
) -> str:
    """Write coded `rows` of `frame` as an excerpt: `CRC_FIELDS` in order, CRLF line ends.

    Args:
        rows: Records holding `frame`'s features, coded as `bko.datasets.crc_frame` codes them.
        frame: Their CRC frame, whose codebook gives each code's literal.
        lookup: `derived_lookup` of the excerpt the frame was built from.

    Raises:
        KeyError: If a code is not in its codebook or a determinant's literal not in `lookup`.
    """
    sexes = {code: literal for literal, code in SEX_CODES.items()}
    literal: dict[str, list[str]] = {
        "AGEP": [str(int(age)) for age in rows["age"]],
        "SEX": [sexes[int(code)] for code in rows["sex"]],
    }
    for name in frame.categorical:
        if name != "sex":
            book = frame.codebook[name]
            literal[name] = [book[int(code)] for code in rows[name]]
    for field, determinant in DERIVED.items():
        literal[field] = [lookup[field][value] for value in literal[determinant]]
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(CRC_FIELDS)
    writer.writerows(zip(*(literal[field] for field in CRC_FIELDS), strict=True))
    return buffer.getvalue()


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
        ContractError: As `_members`, if the bundle or a member cannot be read, or if an excerpt
            is absent or differs from its pin.
    """
    where = CRC_EXCERPTS_2_3_0.name
    try:
        bodies = _members(bundle, where)
    except ZIP_ERRORS as exc:
        msg = f"{where}: cannot read the bundle: {type(exc).__name__}: {exc}"
        raise ContractError(msg) from exc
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


def _members(bundle: bytes, where: str) -> dict[str, bytes]:
    """Each data-root file member of the zip `bundle` and its bytes, by name, in archive order.

    Directory entries and the archive's `__MACOSX/` and `.DS_Store` entries are skipped.

    Raises:
        ContractError: If a member has an empty, absolute or parent path, lies outside the root
            folder, is a link or any other entry but a regular file, repeats a name, or states
            or holds more than `MEMBER_LIMIT` bytes.
    """
    bodies: dict[str, bytes] = {}
    seen: set[tuple[str, ...]] = set()
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        for info in archive.infolist():
            name = info.filename
            parts = PurePosixPath(name).parts
            if not parts:
                msg = f"{where}: {name!r}: an empty name"
                raise ContractError(msg)
            if name.startswith("/") or ".." in parts:
                msg = f"{where}: {name}: an absolute or parent path"
                raise ContractError(msg)
            if info.is_dir() or parts[0] == "__MACOSX" or parts[-1] == ".DS_Store":
                continue
            if parts[0] != ROOT:
                msg = f"{where}: {name}: outside {ROOT}/"
                raise ContractError(msg)
            if not is_regular(info):
                msg = f"{where}: {name}: not a regular file: a link or a device"
                raise ContractError(msg)
            if parts in seen:
                msg = f"{where}: {name}: a repeated name"
                raise ContractError(msg)
            seen.add(parts)
            if info.file_size > MEMBER_LIMIT:
                msg = f"{where}: {name}: {info.file_size} bytes, over the {MEMBER_LIMIT}-byte cap"
                raise ContractError(msg)
            with archive.open(info) as handle:
                body = handle.read(MEMBER_LIMIT + 1)
            if len(body) > MEMBER_LIMIT:
                msg = f"{where}: {name}: over the {MEMBER_LIMIT}-byte cap"
                raise ContractError(msg)
            bodies[name] = body
    return bodies
