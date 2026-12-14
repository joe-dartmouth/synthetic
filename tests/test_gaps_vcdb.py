"""`python -m bko.gaps vcdb` over a catalog entry whose archive and VERIS labels are built here."""

from __future__ import annotations

import dataclasses
import io
import json
import logging
from collections import Counter
from pathlib import Path

import pytest

from bko.datasets import vcdb
from bko.datasets.vcdb import SECTORS, SIZES
from bko.gaps.__main__ import Context, main
from bko.ontology.catalog import CATALOG
from tests._datasets_fixtures import pin
from tests._ontology_fixtures import RoutingOpener
from tests._vcdb_fixtures import (
    archive_source,
    incident,
    labels,
    members_digest,
    repository,
    tar,
    validated,
)


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

SQLI = {"hacking": ["SQLi"]}
XSS = {"hacking": ["XSS"], "social": ["Phishing"]}

CELLS = len(SECTORS) * len(SIZES) * 2
"""The grid: every sector, every size and both labels."""

INCIDENTS = validated(
    *(
        {
            **incident(
                industry=("62", "52", "000", "4411")[n % 4],
                employees=("Small", "Large", "Unknown")[n // 4 % 3],
                disclosure="Yes" if n % 5 else "No",
                actions=SQLI if n % 2 else XSS,
                assets=("S - Web application",),
            ),
            "incident_id": f"I{n}",
        }
        for n in range(48)
    )
)
"""Forty-eight incidents over four sectors and the three sizes, SQL injection in every other."""


def make_context(monkeypatch: pytest.MonkeyPatch, **change) -> Context:
    data = tar(repository(INCIDENTS))
    source = archive_source(data)
    monkeypatch.setattr(vcdb, "VALIDATED_SHA256", members_digest(INCIDENTS))
    text = json.dumps(labels()).encode()
    release = dataclasses.replace(pin(text, "veris-vcdb"), filename="vcdb-labels.json")
    entry = dataclasses.replace(CATALOG["vcdb"], sources=(source,), releases={"VERIS": release})
    context = Context(
        open_url=RoutingOpener({source.url: data, release.url: text}),
        catalog={"vcdb": entry},
    )
    return dataclasses.replace(context, **change)


def run(data_dir: Path, context: Context) -> tuple[int, str]:
    out = io.StringIO()
    code = main(["vcdb", "--data-dir", str(data_dir)], context=context, out=out)
    return code, out.getvalue()


def test_gaps_vcdb_lists_the_training_splits_gaps(tmp_path: Path, monkeypatch, caplog) -> None:
    with caplog.at_level(logging.INFO):
        code, out = run(tmp_path, make_context(monkeypatch))
    assert code == 0
    lines = out.splitlines()
    assert lines[0] == (
        "detector,source,antecedent,antecedent_label,consequent,consequent_label,"
        "sector,size,target,count"
    )
    detectors = Counter(row.split(",")[0] for row in lines[1:])
    assert detectors["count"] == CELLS
    assert (
        "veris-vcdb,VERIS:action.hacking.variety.SQLi,hacking variety SQLi,"
        "VERIS:action.hacking,hacking"
    ) in out
    assert any(m.startswith(f"gaps rows={len(lines) - 1} sha256=") for m in caplog.messages)


def test_gaps_vcdb_logs_its_records_and_its_split_once(tmp_path: Path, monkeypatch, caplog) -> None:
    caplog.set_level(logging.INFO)
    assert run(tmp_path, make_context(monkeypatch))[0] == 0
    found = [
        (record.name, record.getMessage().split(" digest=")[0].split(" fingerprint=")[0])
        for record in caplog.records
        if record.getMessage().startswith(("selection ", "cohort ", "data ", "split "))
    ]
    assert found == [
        (
            "bko.datasets.vcdb",
            f"selection dataset=vcdb source=vcdb members=48 sha256={members_digest(INCIDENTS)}",
        ),
        (
            "bko.datasets.vcdb",
            (
                "cohort dataset=vcdb records=48 breach=38 duplicates=0 non_random=0 covid19=0 "
                "ai=0 confirmed=48 suspected=0 near_miss=0 false_positive=0 sector_unknown=12 "
                "sector_multiple=0 size_unknown=16 unlisted=0"
            ),
        ),
        ("bko.gaps", "data dataset=vcdb frame=vcdb records=48"),
        ("bko.datasets", found[3][1]),
    ]
    assert found[3][1].startswith("split seed=0 train=")


def test_a_second_run_writes_the_same_bytes_and_fetches_nothing(
    tmp_path: Path, monkeypatch
) -> None:
    first = run(tmp_path, make_context(monkeypatch))
    again = make_context(monkeypatch)
    assert run(tmp_path, again) == first
    opener = again.open_url
    assert isinstance(opener, RoutingOpener)
    assert opener.calls == []


def test_a_pin_mismatch_exits_three(tmp_path: Path, monkeypatch) -> None:
    context = make_context(monkeypatch)
    [source] = context.catalog["vcdb"].sources
    opener = RoutingOpener({source.url: b"x" * source.size})
    assert run(tmp_path, dataclasses.replace(context, open_url=opener)) == (3, "")


def test_an_inner_digest_mismatch_exits_three(tmp_path: Path, monkeypatch) -> None:
    context = make_context(monkeypatch)
    monkeypatch.setattr(vcdb, "VALIDATED_SHA256", "0" * 64)
    assert run(tmp_path, context) == (3, "")
