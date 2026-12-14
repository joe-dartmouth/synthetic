"""NVD CVE records, 2016 to 2023: one frame record per vulnerability, labelled by KEV membership.

`load_nvd` reads each verified yearly feed (`bko.datasets.sources_security.NVD`) as gzip bytes
capped at `JSON_LIMIT`, checks them against NVD's published sha256 (`FEED_JSON_SHA256`), and
parses their CVE JSON 2.0 records. `record_id` is the CVE year x 10^8 + its sequence. A record
enters unless NVD rejected it, and its CVSS metrics are its `Primary` `cvssMetricV31` entry, else
its `Primary` `cvssMetricV30` entry; a record with neither, a `Secondary` one only included, is
left out and counted. The label is 1 where `cisaExploitAdd` holds a value, the record's KEV
membership. A record holds the v3 base metrics coded in `METRICS`' order, `cvss_version`, and up
to `SLOTS` weaknesses: the NVD's own first, then other sources', each once, as the CWE id's number
or a `PLACEHOLDERS` code, `EMPTY` in an unused slot. The NVD's `NOTICE` is logged wherever the
data is loaded, and nothing generated from it is attributed to the NVD. ADR `research/nvd-frame`
records the frame.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import pandas as pd

from bko.datasets.archive import gzip_bytes
from bko.datasets.cells import LABEL
from bko.datasets.errors import ContractError
from bko.datasets.fetch import read_verified
from bko.datasets.sources import Source


logger = logging.getLogger(__name__)

NVD_NAME: Final = "nvd"
"""The frame's name, its `Dataset` value and its catalog name."""

YEARS: Final = tuple(range(2016, 2024))
"""The CVE years the frame holds; a feed holds the CVEs of its year."""

SLOTS: Final = 3
"""The weakness slots a record holds."""

JSON_LIMIT: Final = 512 * 2**20
"""The most bytes a feed may hold once decompressed; the largest pinned feed holds under 250 MiB."""

NOTICE: Final = (
    "This product uses data from the NVD API but is not endorsed or certified by the NVD."
)
"""The notice the NVD asks a service that displays its data to show."""

FEED_JSON_SHA256: Final[Mapping[str, str]] = MappingProxyType(
    {
        "nvd-2016": "681bc47fef4d92e202dbad5f3ddd21300005de0d5764214c0e34e47bd6f3a247",
        "nvd-2017": "62eacbd32d8aec6b6282124cceca645aa1152c5619c4edf0c42ddf505fb60d63",
        "nvd-2018": "a8be903d5a6e0c4b308a1a6a3715d7265322b22cd234a6abe90d7cd7154ae27e",
        "nvd-2019": "9df0b7f97668ba9c61421acf9be00e4458f09f9424333cd46e28b79dd126b86c",
        "nvd-2020": "0dffd0ee118c95d20937f7088bd56d6befeaa778c28444507b03a80be5a6f869",
        "nvd-2021": "5268a4531e76bd96df66a99c3b6a08f1f7e33cfed875bebcf19c8fce6f3f69df",
        "nvd-2022": "a5e69c72db3da4f8bdf93f61d2ee07035df671efd202fa20e24d709b0d35b7f4",
        "nvd-2023": "b27edb624f3081652d50b25dca030a39d80c9bd0f26e693ed1be7e6a33bdbfa9",
    }
)
"""Each feed's decompressed sha256 as NVD's `.meta` file publishes it, by its source's name."""

METRICS: Final[Mapping[str, tuple[str, tuple[str, ...]]]] = MappingProxyType(
    {
        "severity": ("baseSeverity", ("LOW", "MEDIUM", "HIGH", "CRITICAL")),
        "attack_vector": ("attackVector", ("NETWORK", "ADJACENT_NETWORK", "LOCAL", "PHYSICAL")),
        "attack_complexity": ("attackComplexity", ("LOW", "HIGH")),
        "privileges_required": ("privilegesRequired", ("NONE", "LOW", "HIGH")),
        "user_interaction": ("userInteraction", ("NONE", "REQUIRED")),
        "scope": ("scope", ("UNCHANGED", "CHANGED")),
        "confidentiality": ("confidentialityImpact", ("NONE", "LOW", "HIGH")),
        "integrity": ("integrityImpact", ("NONE", "LOW", "HIGH")),
        "availability": ("availabilityImpact", ("NONE", "LOW", "HIGH")),
    }
)
"""Each coded metric field, the `cvssData` key it reads and its values, each coded by position."""

VERSIONS: Final = (("cvssMetricV31", "3.1"), ("cvssMetricV30", "3.0"))
"""The metric lists tried, in order, and the `cvssData` version each holds."""

VERSION_CODES: Final[Mapping[str, int]] = MappingProxyType({"3.0": 0, "3.1": 1})
"""`cvss_version`'s codes."""

CWE_COLUMNS: Final = tuple(f"cwe_{slot}" for slot in range(1, SLOTS + 1))
"""The weakness slot fields, in fill order."""

PLACEHOLDERS: Final[Mapping[str, int]] = MappingProxyType(
    {"NVD-CWE-noinfo": -1, "NVD-CWE-Other": -2}
)
"""The NVD's two weakness placeholders and their codes."""

EMPTY: Final = 0
"""A weakness slot's code when the record names fewer weaknesses than `SLOTS`."""

NVD_SOURCE: Final = "nvd@nist.gov"
"""The `source` of a weakness entry the NVD itself assigned."""

FEATURES: Final = (*METRICS, "cvss_version", *CWE_COLUMNS)
"""The frame's features, in record order."""

ORDINALS: Final = ("first", "second", "third")
"""Each weakness slot's position, in `CWE_COLUMNS` order."""

ENTERING: Final[Mapping[str, str]] = MappingProxyType(
    {version: f"v{version.replace('.', '')}" for _, version in VERSIONS}
)
"""The cohort of a record whose `Primary` metric is of each `VERSIONS` version; it enters."""

_SECONDARY: Final = "secondary"
_NO_V3: Final = "none"
_REJECTED: Final = "rejected"

COHORTS: Final = (*ENTERING.values(), _SECONDARY, _NO_V3, _REJECTED)
"""Each raw record's standing: a `Primary` v3.1 or v3.0 metric enters; a `Secondary` v3 metric
only, no v3 metric, or NVD's rejection leaves the record out."""

if len(ORDINALS) != len(CWE_COLUMNS):
    msg = f"the slot ordinals {ORDINALS} do not match CWE_COLUMNS {CWE_COLUMNS}"
    raise RuntimeError(msg)

_CVE: Final = re.compile(r"CVE-(?P<year>[0-9]{4})-(?P<sequence>[0-9]{4,8})")
_CWE: Final = re.compile(r"CWE-(?P<number>[1-9][0-9]{0,5})")
_FEED_FILE: Final = re.compile(r"nvdcve-2\.0-(?P<year>[0-9]{4})\.json\.gz")
_RAW: Final = ("cve", "cohort", *METRICS, "version", "weaknesses", "kev")


def record_id(cve: str) -> int:
    """The record id of the CVE id `cve`: its year x 10^8 + its sequence.

    Raises:
        ContractError: If `cve` is not `CVE-<year>-<4 to 8 digits>`.
    """
    match = _CVE.fullmatch(cve)
    if match is None:
        msg = f"{cve!r} is not a CVE id"
        raise ContractError(msg)
    return int(match["year"]) * 10**8 + int(match["sequence"])


def parse_feed(text: str, *, year: int) -> pd.DataFrame:
    """Parse one year's CVE JSON 2.0 feed into one row of raw values per CVE, by `record_id`.

    Returns:
        Columns `cve`, `cohort` (one of `COHORTS`), each of `METRICS` as the chosen entry's
        string ("" when none was chosen), `version`, `weaknesses` (each weakness value with
        whether the NVD assigned it, in feed order) and `kev` (1 or 0), in feed order.

    Raises:
        ContractError: If `year` is outside `YEARS`, the text is not a CVE JSON 2.0 feed, its
            `totalResults` is not its record count, a CVE id is malformed, of another year or
            listed twice, or a record not rejected holds two `Primary` entries in one metric
            list or a metric entry missing its fields.
    """
    if year not in YEARS:
        msg = f"the frame holds CVE years {YEARS[0]} to {YEARS[-1]}, not {year}"
        raise ContractError(msg)
    where = f"nvd feed {year}"
    try:
        document = json.loads(text)
        items = document["vulnerabilities"]
        total = document["totalResults"]
        shape = (document["format"], document["version"])
    except (ValueError, KeyError, TypeError) as exc:
        msg = f"{where}: not a CVE JSON 2.0 feed: {type(exc).__name__}: {exc}"
        raise ContractError(msg) from exc
    if shape != ("NVD_CVE", "2.0") or not isinstance(items, list):
        msg = f"{where}: format {shape} is not NVD_CVE 2.0 with a list of vulnerabilities"
        raise ContractError(msg)
    if total != len(items):
        msg = f"{where}: totalResults is {total!r} but it holds {len(items)} records"
        raise ContractError(msg)
    ids: list[int] = []
    rows: list[tuple[object, ...]] = []
    for item in items:
        cve = _cve_id(item, where)
        number = record_id(cve)
        if number // 10**8 != year:
            msg = f"{where}: {cve} is not a CVE of {year}"
            raise ContractError(msg)
        ids.append(number)
        rows.append(_raw(item["cve"], cve))
    index = pd.Index(ids, dtype="int64", name="record_id")
    if index.has_duplicates:
        msg = f"{where}: {rows[int(index.duplicated().argmax())][0]} is listed more than once"
        raise ContractError(msg)
    return pd.DataFrame(rows, columns=list(_RAW), index=index)


def _cve_id(item: Any, where: str) -> str:
    try:
        cve = item["cve"]["id"]
    except (KeyError, TypeError) as exc:
        msg = f"{where}: a record has no cve id: {type(exc).__name__}: {exc}"
        raise ContractError(msg) from exc
    if not isinstance(cve, str):
        msg = f"{where}: a record's cve id is {cve!r}, not text"
        raise ContractError(msg)
    return cve


def _raw(cve: dict[str, Any], name: str) -> tuple[object, ...]:
    """One record's raw values, in `_RAW` order."""
    kev = int(cve.get("cisaExploitAdd") is not None)
    blank = ("",) * len(METRICS)
    if cve.get("vulnStatus") == "Rejected":
        return (name, _REJECTED, *blank, "", (), kev)
    try:
        chosen, version, secondary = _chosen(cve.get("metrics", {}), name)
        weaknesses = tuple(
            (weakness["source"] == NVD_SOURCE, str(entry["value"]))
            for weakness in cve.get("weaknesses", [])
            for entry in weakness["description"]
        )
        values = (
            tuple(str(chosen[key]) for key, _ in METRICS.values()) if chosen is not None else blank
        )
    except (KeyError, TypeError, AttributeError) as exc:
        msg = f"{name}: a metric or weakness entry lacks a field: {type(exc).__name__}: {exc}"
        raise ContractError(msg) from exc
    if chosen is None:
        return (name, _SECONDARY if secondary else _NO_V3, *blank, "", (), kev)
    return (name, ENTERING[version], *values, version, weaknesses, kev)


def _chosen(metrics: dict[str, Any], name: str) -> tuple[dict[str, Any] | None, str, bool]:
    """The record's first `Primary` v3 `cvssData` in `VERSIONS` order, with its version.

    The third value says whether a v3 list held an entry before one was found, or none was.

    Raises:
        ContractError: If a list holds two `Primary` entries, or the chosen entry states another
            version than its list's.
        KeyError: If an entry lacks `type` or `cvssData`.
    """
    secondary = False
    for key, version in VERSIONS:
        entries = metrics.get(key, [])
        primary = [entry for entry in entries if entry["type"] == "Primary"]
        if len(primary) > 1:
            msg = f"{name}: {len(primary)} Primary entries in {key}"
            raise ContractError(msg)
        if primary:
            chosen = primary[0]["cvssData"]
            if chosen.get("version") != version:
                msg = f"{name}: a {version} metric list holds version {chosen.get('version')!r}"
                raise ContractError(msg)
            return chosen, version, secondary
        secondary = secondary or bool(entries)
    return None, "", secondary


def weakness_code(value: str, cve: str) -> int:
    """The code of the weakness value `value` of record `cve`: a CWE id's number or a placeholder's.

    Raises:
        ContractError: If `value` is neither `CWE-<number>` nor one of `PLACEHOLDERS`.
    """
    if value in PLACEHOLDERS:
        return PLACEHOLDERS[value]
    match = _CWE.fullmatch(value)
    if match is None:
        msg = f"{cve}: weakness {value!r} is neither a CWE id nor one of {sorted(PLACEHOLDERS)}"
        raise ContractError(msg)
    return int(match["number"])


def _slots(cve: str, weaknesses: Sequence[tuple[bool, str]]) -> tuple[list[int], int]:
    """The record's slot codes, the NVD's weaknesses first, and how many it names past `SLOTS`."""
    ordered = [value for own, value in weaknesses if own] + [
        value for own, value in weaknesses if not own
    ]
    codes = list(dict.fromkeys(weakness_code(value, cve) for value in ordered))
    return (codes + [EMPTY] * SLOTS)[:SLOTS], max(len(codes) - SLOTS, 0)


def frame_records(raw: pd.DataFrame) -> pd.DataFrame:
    """Return the frame records of `raw`, in record order, coding each record that enters.

    Logs one `cohort` line: the records that enter, those in KEV, those that fall back to v3.0,
    the records left out as rejected, with a `Secondary` v3 metric only and with no v3 metric,
    the KEV members among those left out (`kev_excluded`), the records naming more weaknesses
    than `SLOTS` and the weaknesses those drop.

    Args:
        raw: `parse_feed`'s rows, one or more feeds' together.

    Returns:
        `FEATURES` and `LABEL`, all int64, indexed by `record_id`.

    Raises:
        ContractError: If a metric value is outside its `METRICS` values (`NONE` severity among
            them), or a weakness value is neither a CWE id nor a placeholder, naming the CVE of the
            first record that fails, in record order.
    """
    rows = raw.sort_index(kind="stable")
    counts = rows["cohort"].value_counts()
    kept = rows[rows["cohort"].isin(list(ENTERING.values()))]
    columns: dict[str, list[int]] = {name: [] for name in (*FEATURES, LABEL)}
    overflow = dropped = 0
    for values in kept.to_dict("records"):
        cve = values["cve"]
        for name, (key, allowed) in METRICS.items():
            if values[name] not in allowed:
                msg = f"{cve}: {key} is {values[name]!r}, not one of {', '.join(allowed)}"
                raise ContractError(msg)
            columns[name].append(allowed.index(values[name]))
        columns["cvss_version"].append(VERSION_CODES[values["version"]])
        slots, past = _slots(cve, values["weaknesses"])
        for name, code in zip(CWE_COLUMNS, slots, strict=True):
            columns[name].append(code)
        overflow += past > 0
        dropped += past
        columns[LABEL].append(int(values["kev"]))
    records = pd.DataFrame(columns, index=kept.index, dtype="int64")
    logger.info(
        "cohort dataset=%s records=%d kev=%d v30=%d rejected=%d secondary_only=%d no_v3=%d "
        "kev_excluded=%d overflow=%d dropped=%d",
        NVD_NAME,
        len(records),
        int(records[LABEL].sum()),
        int(counts.get(ENTERING["3.0"], 0)),
        int(counts.get(_REJECTED, 0)),
        int(counts.get(_SECONDARY, 0)),
        int(counts.get(_NO_V3, 0)),
        int(rows.loc[~rows.index.isin(kept.index), "kev"].sum()),
        overflow,
        dropped,
    )
    return records


def feed_year(source: Source) -> int:
    """The CVE year of `source`'s feed, read from its file name.

    Raises:
        ContractError: If its file name is not `nvdcve-2.0-<year>.json.gz`.
    """
    match = _FEED_FILE.fullmatch(source.filename)
    if match is None:
        msg = f"{source.name}: {source.filename} is not an NVD yearly feed's file name"
        raise ContractError(msg)
    return int(match["year"])


def load_nvd(data_dir: Path, *, sources: Sequence[Source]) -> pd.DataFrame:
    """Load the frame records from the verified snapshots of the feeds in `sources`.

    This never fetches; `bko.datasets.fetch.ensure` does. Logs the NVD's `NOTICE` first, then
    one `feed` line per feed: its source, year, raw record count and JSON sha256. The records do
    not depend on the order of `sources`.

    Raises:
        ValueError: If `sources` is empty.
        UnavailableError: If a snapshot is absent.
        ContractError: If a feed contradicts its pin, holds more than `JSON_LIMIT` bytes, has no
            published sha256 in `FEED_JSON_SHA256` or bytes whose sha256 differs from it, is not
            UTF-8 text, breaks `parse_feed` or `frame_records`, a CVE is listed in two feeds, or
            the records hold none or no KEV member.
    """
    if not sources:
        msg = "NVD reads one feed or more, not none"
        raise ValueError(msg)
    logger.info("notice dataset=%s %s", NVD_NAME, NOTICE)
    feeds: list[pd.DataFrame] = []
    for source in sources:
        year = feed_year(source)
        published = FEED_JSON_SHA256.get(source.name)
        if published is None:
            msg = f"{source.name}: FEED_JSON_SHA256 holds no published sha256 for its JSON"
            raise ContractError(msg)
        body = gzip_bytes(read_verified(source, data_dir), source, limit=JSON_LIMIT)
        found = hashlib.sha256(body).hexdigest()
        if found != published:
            msg = f"{source.name}: its JSON's sha256 is {found}, not NVD's published {published}"
            raise ContractError(msg)
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError as exc:
            msg = f"{source.name}: its JSON is not UTF-8 text: {exc}"
            raise ContractError(msg) from exc
        del body
        feed = parse_feed(text, year=year)
        logger.info(
            "feed dataset=%s source=%s year=%d records=%d json_sha256=%s",
            NVD_NAME,
            source.name,
            year,
            len(feed),
            found,
        )
        feeds.append(feed)
    raw = pd.concat(feeds)
    if raw.index.has_duplicates:
        msg = f"{raw['cve'].iloc[int(raw.index.duplicated().argmax())]} is listed in two feeds"
        raise ContractError(msg)
    records = frame_records(raw)
    if records.empty:
        msg = "the NVD feeds hold no record that enters the frame"
        raise ContractError(msg)
    if not records[LABEL].any():
        msg = "the NVD feeds hold no KEV member"
        raise ContractError(msg)
    return records
