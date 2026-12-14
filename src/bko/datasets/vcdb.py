"""VCDB's validated incidents: one frame record per security incident, labelled by breach.

`load_vcdb` reads the members of the verified VCDB archive (`bko.datasets.sources_security.VCDB`)
that `VALIDATED` matches, no other member handed on, and checks them against
`VALIDATED_SHA256`, so the records do not depend on how GitHub compresses the archive. Each member
is one incident's VERIS JSON. `record_id` is the member's position in sorted file-stem order, and a
member whose bytes repeat an earlier one's is dropped and counted. Every incident enters. The label
is 1 where `attribute.confidentiality.data_disclosure` is `Yes` (`BREACH`). A record holds the
victim's NAICS sector (`sector`), its size (`size`), and one 0/1 flag per action and asset variety
of `bko.datasets.vcdb_varieties`. The non-random incidents (`NON_RANDOM`), the `COVID19` sub-source
and the AI-encoded incidents (`AI_MARK`) stay in the records and are counted. ADR
`research/vcdb-frame` records the frame.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, cast

import numpy as np
import pandas as pd

from bko.datasets.archive import tar_selected
from bko.datasets.cells import LABEL
from bko.datasets.errors import ContractError
from bko.datasets.fetch import read_verified
from bko.datasets.sources import Source
from bko.datasets.sources_security import VCDB_COMMIT
from bko.datasets.vcdb_varieties import (
    ACTION_FLAGS,
    ACTION_VARIETIES,
    ASSET_FLAGS,
    action_column,
    asset_column,
)


logger = logging.getLogger(__name__)

VCDB_NAME: Final = "vcdb"
"""The frame's name, its `Dataset` value and its catalog name."""

VALIDATED: Final = re.compile(
    rf"VCDB-{VCDB_COMMIT}/data/json/validated/(?P<stem>[^/]+)\.(?:json|JSON)"
)
"""The archive members read: the validated incidents, whichever case their extension takes."""

VALIDATED_SHA256: Final = "d5209b297e5f73b12a0bbebcc2a050a8122ceb9ff23fb96bb7f9220faa49d064"
"""The sha256 of, per selected member in sorted path order, its path, a NUL byte, and the hex
sha256 of its bytes with a newline."""

SECTOR: Final = "sector"
"""The first cell axis: the victim's NAICS sector."""

SIZE: Final = "size"
"""The second cell axis: the victim's size."""

MULTIPLE: Final = "multiple"
"""The sector of an incident whose victim's codes span sectors."""

UNKNOWN: Final = "unknown"
"""The sector or size the incident does not settle."""

CENSUS_SECTORS: Final[Mapping[str, str]] = MappingProxyType(
    {
        **{code: code for code in ("11", "21", "22", "23", "42", "51", "52", "53", "54", "55")},
        **{code: code for code in ("56", "61", "62", "71", "72", "81", "92")},
        **dict.fromkeys(("31", "32", "33"), "31-33"),
        **dict.fromkeys(("44", "45"), "44-45"),
        **dict.fromkeys(("48", "49"), "48-49"),
    }
)
"""Each two-digit code of Census's twenty NAICS sectors and its sector, each range merged."""

SECTORS: Final = (*dict.fromkeys(CENSUS_SECTORS.values()), MULTIPLE, UNKNOWN)
"""`sector`'s values, coded by position."""

EMPLOYEE_COUNTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        **dict.fromkeys(("Small", "1 to 10", "11 to 100", "101 to 1000"), "small"),
        **dict.fromkeys(("Large", "1001 to 10000", "10001 to 25000", "25001 to 50000"), "large"),
        **dict.fromkeys(("50001 to 100000", "Over 100000"), "large"),
        "Unknown": UNKNOWN,
    }
)
"""Each `victim.employee_count` value and its size: VERIS's small organisations have 1,000
employees or fewer."""

SIZES: Final = ("small", "large", UNKNOWN)
"""`size`'s values, coded by position."""

BREACH: Final = "Yes"
"""The `data_disclosure` value VERIS names a breach."""

NON_RANDOM: Final = frozenset({"phidbr", "priority"})
"""The `plus.sub_source` values of incidents VCDB chose rather than drew."""

COVID19: Final = "covid19"
"""The `plus.sub_source` value of the COVID-19 incidents, counted apart from `NON_RANDOM`."""

AI_MARK: Final = "Encoded by AI"
"""The text whose presence in `plus.analyst_notes` marks an AI-encoded incident."""

INCIDENTS: Final = ("Confirmed", "Suspected", "Near miss", "False positive")
"""The `security_incident` values VERIS enumerates."""

FEATURES: Final = (SECTOR, SIZE, *ACTION_FLAGS, *ASSET_FLAGS)
"""The frame's features, in record order."""

_FEATURE_INDEX: Final[Mapping[str, int]] = MappingProxyType(
    {name: position for position, name in enumerate(FEATURES)}
)
_CENSUS_VALUES: Final = frozenset(CENSUS_SECTORS.values())
_DIGITS: Final = re.compile(r"[0-9]{2,6}")
_ASSETS: Final = "asset.assets.variety"


def _code_sector(code: str) -> str | None:
    """The sector of one NAICS code, a merged range as written, or None if it names none."""
    if code in _CENSUS_VALUES:
        return code
    if _DIGITS.fullmatch(code):
        return CENSUS_SECTORS.get(code[:2])
    return None


def sector(industry: str | None) -> str:
    """The sector of `victim.industry`: its codes' one sector, `MULTIPLE` or `UNKNOWN`.

    The value holds one NAICS code or several separated by `;`. A code's sector is its first two
    digits among `CENSUS_SECTORS`, or a merged range as written; `00`, a code outside the Census
    sectors and an unparseable code settle none. The codes' one sector is the value; codes
    settling two sectors or more give `MULTIPLE`, and none gives `UNKNOWN`.
    """
    if industry is None:
        return UNKNOWN
    found = {
        held for code in industry.split(";") if (held := _code_sector(code.strip())) is not None
    }
    if not found:
        return UNKNOWN
    if len(found) > 1:
        return MULTIPLE
    return found.pop()


def size(employee_count: str | None) -> str:
    """The size of `victim.employee_count`: `small`, `large`, or `UNKNOWN` for `Unknown` or none.

    Raises:
        ContractError: If the value is not one of `EMPLOYEE_COUNTS`.
    """
    if employee_count is None:
        return UNKNOWN
    if employee_count not in EMPLOYEE_COUNTS:
        msg = f"employee_count {employee_count!r} is not one of {', '.join(EMPLOYEE_COUNTS)}"
        raise ContractError(msg)
    return EMPLOYEE_COUNTS[employee_count]


def selected(data: bytes, source: Source) -> list[tuple[str, bytes]]:
    """The archive's `VALIDATED` members and their bytes, in sorted stem order, checked.

    Logs one `selection` line: the source, the members and their digest.

    Raises:
        ContractError: As `bko.datasets.archive.tar_selected`, or if two stems are one ignoring
            case, or the members' digest is not `VALIDATED_SHA256`.
    """
    # The digest runs over sorted paths, as `VALIDATED_SHA256` is defined; the records follow
    # sorted stems, so `record_id` does not depend on an extension's case.
    members = sorted(tar_selected(data, VALIDATED, source))
    digest = hashlib.sha256()
    for name, body in members:
        digest.update(f"{name}\0{hashlib.sha256(body).hexdigest()}\n".encode())
    found = digest.hexdigest()
    if found != VALIDATED_SHA256:
        msg = f"{source.name}: the validated members' sha256 is {found}, not {VALIDATED_SHA256}"
        raise ContractError(msg)
    stems = Counter(_stem(name).lower() for name, _ in members)
    repeated = sorted(stem for stem, count in stems.items() if count > 1)
    if repeated:
        msg = f"{source.name}: the stem {repeated[0]!r} is repeated ignoring case"
        raise ContractError(msg)
    logger.info(
        "selection dataset=%s source=%s members=%d sha256=%s",
        VCDB_NAME,
        source.name,
        len(members),
        found,
    )
    return sorted(members, key=lambda member: _stem(member[0]))


def _stem(name: str) -> str:
    # `tar_selected` yields only the names `VALIDATED` matches.
    return cast("re.Match[str]", VALIDATED.fullmatch(name))["stem"]


def _field(document: Mapping[str, Any], path: str, name: str) -> object:
    """The value at the dotted `path` of `document`, None where a step is absent."""
    value: object = document
    for step in path.split("."):
        if value is None:
            return None
        if not isinstance(value, dict):
            msg = f"{name}: {path} passes through {value!r}, not an object"
            raise ContractError(msg)
        value = value.get(step)
    return value


def _text(document: Mapping[str, Any], path: str, name: str) -> str | None:
    value = _field(document, path, name)
    if value is not None and not isinstance(value, str):
        msg = f"{name}: {path} is {value!r}, not text"
        raise ContractError(msg)
    return value


def _texts(value: object, path: str, name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        msg = f"{name}: {path} is {value!r}, not a list of text"
        raise ContractError(msg)
    return tuple(value)


def _varieties(document: Mapping[str, Any], name: str) -> Iterable[tuple[str, str, str | None]]:
    """Each `(path, value, flag field)` of the incident's varieties; no field for an unlisted one.

    Raises:
        ContractError: If an action category is not one `ACTION_VARIETIES` names, or a variety
            list, an action or an asset is malformed.
    """
    actions = _field(document, "action", name)
    if actions is None:
        actions = {}
    if not isinstance(actions, dict):
        msg = f"{name}: action is {actions!r}, not an object"
        raise ContractError(msg)
    for category in actions:
        if category not in ACTION_VARIETIES:
            msg = (
                f"{name}: action category {category!r} is not one of {', '.join(ACTION_VARIETIES)}"
            )
            raise ContractError(msg)
        path = f"action.{category}.variety"
        listed = ACTION_VARIETIES[category]
        for value in _texts(_field(document, path, name), path, name):
            yield path, value, action_column(category, value) if value in listed else None
    assets = _field(document, "asset.assets", name)
    if assets is None:
        assets = []
    if not isinstance(assets, list) or not all(isinstance(asset, dict) for asset in assets):
        msg = f"{name}: asset.assets is {assets!r}, not a list of objects"
        raise ContractError(msg)
    for asset in assets:
        value = asset.get("variety")
        if value is None:
            continue
        if not isinstance(value, str):
            msg = f"{name}: {_ASSETS} is {value!r}, not text"
            raise ContractError(msg)
        column = asset_column(value)
        yield _ASSETS, value, column if ASSET_FLAGS.get(column) == value else None


def frame_records(members: Sequence[tuple[str, bytes]]) -> pd.DataFrame:
    """Return the frame records of the incidents `members` hold, `record_id` each one's position.

    A member whose bytes repeat an earlier member's is dropped. A variety the pinned enumerations
    lack sets no flag. Logs one `duplicate` line per dropped member, naming the member it repeats;
    then one `cohort` line: the records, the breaches, the dropped duplicates, the non-random,
    `covid19` and AI-encoded incidents, the `security_incident` values, the unknown sectors, those
    of them whose industry is given but settles no sector (`sector_unmapped`), the multiple
    sectors, the unknown sizes, the incidents holding an unlisted variety and the incidents
    holding an asset with no variety (`asset_no_variety`); then one `unlisted` line per unlisted
    variety with the incidents holding it.

    Args:
        members: The selected members and their bytes, in sorted stem order.

    Returns:
        `FEATURES` and `LABEL`, all int64, indexed by `record_id`.

    Raises:
        ContractError: If a member is not UTF-8 JSON holding an object, its `security_incident` is
            not one of `INCIDENTS`, a field is of the wrong type, its size is not one of
            `EMPLOYEE_COUNTS`, or its action category is not one VERIS names.
    """
    seen: dict[str, str] = {}
    ids: list[int] = []
    rows: list[np.ndarray] = []
    counts: Counter[str] = Counter()
    unlisted: Counter[tuple[str, str]] = Counter()
    for position, (name, body) in enumerate(members):
        held = hashlib.sha256(body).hexdigest()
        if held in seen:
            counts["duplicates"] += 1
            logger.info("duplicate dataset=%s member=%s of=%s", VCDB_NAME, name, seen[held])
            continue
        seen[held] = name
        rows.append(_row(name, _document(name, body), counts, unlisted))
        ids.append(position)
    records = pd.DataFrame(
        np.vstack(rows) if rows else np.zeros((0, len(FEATURES) + 1), dtype="int64"),
        columns=[*FEATURES, LABEL],
        index=pd.Index(ids, dtype="int64", name="record_id"),
        dtype="int64",
    )
    _log(records, counts, unlisted)
    return records


def _row(
    name: str,
    document: Mapping[str, Any],
    counts: Counter[str],
    unlisted: Counter[tuple[str, str]],
) -> np.ndarray:
    """One incident's codes in `FEATURES` order, then its label, counting what `_log` reports."""
    row = np.zeros(len(FEATURES) + 1, dtype="int64")
    incident = _text(document, "security_incident", name)
    if incident not in INCIDENTS:
        msg = f"{name}: security_incident {incident!r} is not one of {', '.join(INCIDENTS)}"
        raise ContractError(msg)
    counts[incident] += 1
    industry = _text(document, "victim.industry", name)
    found_sector = sector(industry)
    counts["sector_unmapped"] += found_sector == UNKNOWN and bool((industry or "").strip())
    try:
        found_size = size(_text(document, "victim.employee_count", name))
    except ContractError as exc:
        msg = f"{name}: {exc}"
        raise ContractError(msg) from exc
    counts[f"sector {found_sector}"] += 1
    counts[f"size {found_size}"] += 1
    row[0] = SECTORS.index(found_sector)
    row[1] = SIZES.index(found_size)
    missing = set()
    for path, value, column in _varieties(document, name):
        if column is None:
            missing.add((path, value))
        else:
            row[_FEATURE_INDEX[column]] = 1
    unlisted.update(missing)
    counts["unlisted"] += bool(missing)
    # `_varieties` has checked that `asset.assets` is absent or a list of objects.
    assets = cast("list[dict[str, Any]]", _field(document, "asset.assets", name) or [])
    counts["asset_no_variety"] += any(asset.get("variety") is None for asset in assets)
    disclosure = _text(document, "attribute.confidentiality.data_disclosure", name)
    row[-1] = int(disclosure == BREACH)
    sub_source = _text(document, "plus.sub_source", name)
    counts["non_random"] += sub_source in NON_RANDOM
    counts[COVID19] += sub_source == COVID19
    counts["ai"] += AI_MARK in (_text(document, "plus.analyst_notes", name) or "")
    return row


def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """The object of a JSON object's `pairs`: an `object_pairs_hook` refusing a repeated key.

    Raises:
        ValueError: If a key repeats, naming the first repeat.
    """
    held: dict[str, Any] = {}
    for key, value in pairs:
        if key in held:
            msg = f"a JSON object repeats the key {key!r}"
            raise ValueError(msg)
        held[key] = value
    return held


def _document(name: str, body: bytes) -> Mapping[str, Any]:
    try:
        document = json.loads(body.decode("utf-8"), object_pairs_hook=unique_keys)
    except (ValueError, RecursionError) as exc:
        msg = f"{name}: not UTF-8 JSON: {type(exc).__name__}: {exc}"
        raise ContractError(msg) from exc
    if not isinstance(document, dict):
        msg = f"{name}: holds {type(document).__name__}, not an incident object"
        raise ContractError(msg)
    return document


def _log(records: pd.DataFrame, counts: Counter[str], unlisted: Counter[tuple[str, str]]) -> None:
    logger.info(
        "cohort dataset=%s records=%d breach=%d duplicates=%d non_random=%d covid19=%d ai=%d "
        "confirmed=%d suspected=%d near_miss=%d false_positive=%d sector_unknown=%d "
        "sector_unmapped=%d sector_multiple=%d size_unknown=%d unlisted=%d asset_no_variety=%d",
        VCDB_NAME,
        len(records),
        int(records[LABEL].sum()),
        counts["duplicates"],
        counts["non_random"],
        counts[COVID19],
        counts["ai"],
        *(counts[incident] for incident in INCIDENTS),
        counts[f"sector {UNKNOWN}"],
        counts["sector_unmapped"],
        counts[f"sector {MULTIPLE}"],
        counts[f"size {UNKNOWN}"],
        counts["unlisted"],
        counts["asset_no_variety"],
    )
    for (path, value), incidents in sorted(unlisted.items()):
        logger.info(
            "unlisted dataset=%s field=%s value=%r incidents=%d", VCDB_NAME, path, value, incidents
        )


def load_vcdb(data_dir: Path, *, sources: Sequence[Source]) -> pd.DataFrame:
    """Load the frame records from the verified snapshot of the one archive in `sources`.

    This never fetches; `bko.datasets.fetch.ensure` does. The archive's other members, its
    agent-instruction files among them, are never read.

    Raises:
        ValueError: If `sources` holds other than one archive.
        UnavailableError: If the snapshot is absent.
        ContractError: If the archive contradicts its pin, breaks `selected` or `frame_records`,
            or the records hold none or no breach.
    """
    if len(sources) != 1:
        msg = f"VCDB reads one archive, not {len(sources)}"
        raise ValueError(msg)
    [source] = sources
    records = frame_records(selected(read_verified(source, data_dir), source))
    if records.empty:
        msg = "the VCDB archive holds no validated incident"
        raise ContractError(msg)
    if not records[LABEL].any():
        msg = "the VCDB archive holds no breach"
        raise ContractError(msg)
    return records
