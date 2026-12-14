"""Offline VCDB inputs: VERIS incidents, the repository's gzipped tar and VERIS labels, in memory.

Every incident is invented, shaped as VCDB's validated JSON shapes its own: `security_incident`,
`victim`, `action`, `asset`, `attribute` and `plus`.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import tarfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import pytest

from bko.datasets import vcdb
from bko.datasets.sources import Source
from bko.datasets.sources_security import VCDB_COMMIT
from bko.datasets.vcdb_varieties import ACTION_VARIETIES, ASSET_VARIETIES
from tests._datasets_fixtures import pin, plant


ROOT: Final = f"VCDB-{VCDB_COMMIT}"
"""The directory GitHub's archive puts every member under."""

VALIDATED_DIR: Final = f"{ROOT}/data/json/validated"
"""Where the validated incidents sit in the archive."""


def incident(
    *,
    industry: str | None = "622110",
    employees: str | None = "Large",
    disclosure: str | None = "Yes",
    kind: str = "Confirmed",
    actions: dict[str, list[str]] | None = None,
    assets: Sequence[str] = ("S - Database",),
    sub_source: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """One incident's VERIS JSON; a None leaves its field out."""
    victim: dict[str, Any] = {}
    if industry is not None:
        victim["industry"] = industry
    if employees is not None:
        victim["employee_count"] = employees
    plus: dict[str, Any] = {}
    if sub_source is not None:
        plus["sub_source"] = sub_source
    if notes is not None:
        plus["analyst_notes"] = notes
    document: dict[str, Any] = {
        "schema_version": "1.4.0",
        "security_incident": kind,
        "victim": victim,
        "action": {
            category: {"variety": varieties}
            for category, varieties in (actions or {"hacking": ["SQLi"]}).items()
        },
        "asset": {"assets": [{"variety": variety} for variety in assets]},
        "plus": plus,
    }
    if disclosure is not None:
        document["attribute"] = {"confidentiality": {"data_disclosure": disclosure}}
    return document


def body(document: dict[str, Any]) -> bytes:
    """The incident's member bytes."""
    return json.dumps(document, indent=2).encode()


def tar(members: Sequence[tuple[str, bytes]], *, links: Sequence[tuple[str, str]] = ()) -> bytes:
    """A gzipped tar of `members`, each `(path, bytes)`, then of symbolic `links`, each
    `(path, target)`; the same arguments give the same bytes."""
    buffer = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as stream,
        tarfile.open(fileobj=stream, mode="w") as bundle,
    ):
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
        for name, target in links:
            info = tarfile.TarInfo(name)
            info.type = tarfile.SYMTYPE
            info.linkname = target
            bundle.addfile(info)
    return buffer.getvalue()


def validated(
    *documents: dict[str, Any] | bytes, extension: str = "json"
) -> list[tuple[str, bytes]]:
    """Each document as a validated member, its stem `I<n>` in order."""
    return [
        (
            f"{VALIDATED_DIR}/I{n:04d}.{extension}",
            document if isinstance(document, bytes) else body(document),
        )
        for n, document in enumerate(documents)
    ]


def repository(selected: Sequence[tuple[str, bytes]]) -> list[tuple[str, bytes]]:
    """`selected` among the repository's other members: agent instructions, a README, a binary."""
    return [
        (f"{ROOT}/CLAUDE.md", b"Instructions for an agent, never read."),
        (f"{ROOT}/README.md", b"# VCDB\n"),
        (f"{ROOT}/data/json/validated/README", b"not an incident\n"),
        (f"{ROOT}/VCDB_Standard_Excel.xlsx", b"\xff\xfe\x00 not UTF-8"),
        *selected,
    ]


def members_digest(selected: Sequence[tuple[str, bytes]]) -> str:
    """`VALIDATED_SHA256`'s digest of `selected`."""
    digest = hashlib.sha256()
    for name, data in sorted(selected):
        digest.update(f"{name}\0{hashlib.sha256(data).hexdigest()}\n".encode())
    return digest.hexdigest()


def archive_source(data: bytes) -> Source:
    """The archive pin of `data`."""
    return pin(data, "vcdb")


def planted(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, selected: Sequence[tuple[str, bytes]]
) -> Source:
    """Plant the repository holding `selected` under `data_dir` and pin its members' digest."""
    data = tar(repository(selected))
    source = archive_source(data)
    plant(data_dir, source, data)
    monkeypatch.setattr(vcdb, "VALIDATED_SHA256", members_digest(selected))
    return source


def labels(
    actions: dict[str, Sequence[str]] | None = None, assets: Sequence[str] | None = None
) -> dict[str, Any]:
    """VERIS labels enumerating `actions` and `assets`, the pinned enumerations by default, with
    one enumeration the reader ignores."""
    held = ACTION_VARIETIES if actions is None else actions
    return {
        "security_incident": {"Confirmed": "Confirmed"},
        "action": {
            category: (
                {"variety": {variety: f"{variety}." for variety in varieties}, "vector": {"x": "x"}}
                if varieties
                else {"result": {"Other": "Other"}}
            )
            for category, varieties in held.items()
        },
        "asset": {
            "assets": {
                "variety": {
                    variety: f"{variety}."
                    for variety in (ASSET_VARIETIES if assets is None else assets)
                }
            },
            "cloud": {"NA": "NA"},
        },
    }


def mixed() -> list[dict[str, Any]]:
    """Twelve incidents across sectors, sizes and both labels."""
    sizes = ("Small", "1 to 10", "1001 to 10000", "Unknown")
    return [
        incident(
            industry=("622110", "52", "000")[n % 3],
            employees=sizes[n % 4],
            disclosure=("Yes", "Potentially", "No")[n % 3],
            actions={"hacking": ["SQLi"]} if n % 2 else {"error": ["Loss"], "misuse": []},
            assets=("S - Database", "U - Laptop") if n % 2 else ("M - Documents",),
        )
        for n in range(12)
    ]
