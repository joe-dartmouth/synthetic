"""Offline NVD inputs: CVE JSON 2.0 records, yearly feeds and their gzip bytes, built in memory.

Every record is invented, shaped as the NVD's feeds shape theirs: a `cve` object with `id`,
`vulnStatus`, `metrics` and `weaknesses`, and `cisaExploitAdd` on a KEV member.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Final

from bko.datasets.sources import Source
from tests._datasets_fixtures import plant


METRIC: Final = {
    "baseSeverity": "HIGH",
    "attackVector": "NETWORK",
    "attackComplexity": "LOW",
    "privilegesRequired": "NONE",
    "userInteraction": "NONE",
    "scope": "UNCHANGED",
    "confidentialityImpact": "HIGH",
    "integrityImpact": "HIGH",
    "availabilityImpact": "HIGH",
}
"""A v3 metric's base values, which `entry` overrides by key."""


def entry(kind: str = "Primary", version: str = "3.1", **values: str) -> dict[str, Any]:
    """One `cvssMetricV3x` entry of `kind` with `METRIC`'s values, `values` replacing some."""
    return {
        "source": "nvd@nist.gov" if kind == "Primary" else "cna@example.org",
        "type": kind,
        "cvssData": {"version": version, "vectorString": "CVSS:x", **METRIC, **values},
    }


def weakness(*values: str, source: str = "nvd@nist.gov", kind: str = "Primary") -> dict[str, Any]:
    """One `weaknesses` entry from `source` listing `values`."""
    return {
        "source": source,
        "type": kind,
        "description": [{"lang": "en", "value": value} for value in values],
    }


def cve(
    number: str,
    *,
    v31: list[dict[str, Any]] | None = None,
    v30: list[dict[str, Any]] | None = None,
    weaknesses: list[dict[str, Any]] | None = None,
    status: str = "Analyzed",
    **extra: object,
) -> dict[str, Any]:
    """One feed item for `CVE-<number>`: a Primary v3.1 entry and CWE-79 unless given otherwise."""
    metrics: dict[str, Any] = {"cvssMetricV31": [entry()] if v31 is None else v31}
    if v30 is not None:
        metrics["cvssMetricV30"] = v30
    return {
        "cve": {
            "id": f"CVE-{number}",
            "vulnStatus": status,
            "metrics": {key: value for key, value in metrics.items() if value},
            "weaknesses": [weakness("CWE-79")] if weaknesses is None else weaknesses,
            **extra,
        }
    }


def feed_text(*items: dict[str, Any], total: int | None = None) -> str:
    """A CVE JSON 2.0 feed holding `items`, `totalResults` their count unless given."""
    return json.dumps(
        {
            "resultsPerPage": len(items),
            "startIndex": 0,
            "totalResults": len(items) if total is None else total,
            "format": "NVD_CVE",
            "version": "2.0",
            "timestamp": "2026-12-10T03:06:51.9117035",
            "vulnerabilities": list(items),
        }
    )


def gz(text: str) -> bytes:
    """`text` gzipped with a fixed timestamp, so its bytes repeat."""
    return gzip.compress(text.encode("utf-8"), mtime=0)


def feed_source(data: bytes, year: int, *, name: str | None = None) -> Source:
    """A pin for the gzip `data` as `year`'s feed."""
    name = f"nvd-{year}" if name is None else name
    return Source(
        name=name,
        url=f"https://example.invalid/{name}",
        filename=f"nvdcve-2.0-{year}.json.gz",
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        agreement=None,
    )


def planted_feeds(data_dir: Path, *feeds: tuple[int, str]) -> tuple[list[Source], dict[str, str]]:
    """Plant each `(year, text)` feed as a verified snapshot.

    Returns:
        The pins, in the order given, and each one's published JSON sha256 by name.
    """
    sources: list[Source] = []
    published: dict[str, str] = {}
    for n, (year, text) in enumerate(feeds):
        data = gz(text)
        source = feed_source(data, year, name=f"nvd-{year}-{n}")
        plant(data_dir, source, data)
        sources.append(source)
        published[source.name] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return sources, published


KEV: Final[dict[str, Any]] = {"cisaExploitAdd": "2021-12-10"}
"""What a KEV member's record carries beside its CVE fields."""


def mixed() -> list[dict[str, Any]]:
    """Ten 2016 records across both axes and both labels, each entering the frame."""
    severities = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
    vectors = ("NETWORK", "ADJACENT_NETWORK", "LOCAL", "PHYSICAL")
    return [
        cve(
            f"2016-{n + 1:04d}",
            v31=[entry(baseSeverity=severities[n % 4], attackVector=vectors[n % 4])],
            weaknesses=[weakness(f"CWE-{(79, 89, 20)[n % 3]}")],
            **(KEV if n % 3 == 0 else {}),
        )
        for n in range(10)
    ]


CWE_CATALOG: Final = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<Weakness_Catalog Name="CWE" Version="5.0" xmlns="http://cwe.mitre.org/cwe-8">'
    "<Weaknesses>"
    '<Weakness ID="707" Name="Improper Neutralization" Status="Draft"/>'
    '<Weakness ID="74" Name="Injection" Status="Draft"><Related_Weaknesses>'
    '<Related_Weakness Nature="ChildOf" CWE_ID="707" View_ID="1000"/>'
    "</Related_Weaknesses></Weakness>"
    '<Weakness ID="79" Name="Cross-site Scripting" Status="Draft"><Related_Weaknesses>'
    '<Related_Weakness Nature="ChildOf" CWE_ID="74" View_ID="1000"/>'
    "</Related_Weaknesses></Weakness>"
    '<Weakness ID="89" Name="SQL Injection" Status="Draft"><Related_Weaknesses>'
    '<Related_Weakness Nature="ChildOf" CWE_ID="74" View_ID="1000"/>'
    "</Related_Weaknesses></Weakness>"
    "</Weaknesses><Groupings/><Views/></Weakness_Catalog>"
)
"""A CWE catalog of four live weaknesses: cross-site scripting and SQL injection under
injection, under improper neutralization."""
