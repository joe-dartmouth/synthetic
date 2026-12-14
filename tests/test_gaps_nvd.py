"""`python -m bko.gaps nvd` over a catalog entry whose feeds and CWE release are built here."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import logging
from collections import Counter
from pathlib import Path

import pytest

from bko.datasets import nvd
from bko.datasets.nvd import NOTICE
from bko.gaps.__main__ import Context, main
from bko.ontology.catalog import CATALOG
from bko.ontology.schema import Codes, FieldMapping
from tests._datasets_fixtures import archive, pin
from tests._nvd_fixtures import (
    CWE_CATALOG,
    KEV,
    cve,
    entry,
    feed_source,
    feed_text,
    gz,
    weakness,
)
from tests._ontology_fixtures import RoutingOpener


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

XSS = FieldMapping(
    when=(Codes("cwe_1", frozenset({79})),),
    concept="CWE:79",
    label="Cross-site Scripting",
    source="t",
    limits="t",
)
SQLI = FieldMapping(
    when=(Codes("cwe_1", frozenset({89})),),
    concept="CWE:89",
    label="SQL Injection",
    source="t",
    limits="t",
)
"""Rows on the first weakness slot that name the CWE catalog's weaknesses."""

CELLS = 4 * 4 * 2
"""The grid: four severities, four attack vectors and two labels."""

SEVERITIES = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
VECTORS = ("NETWORK", "ADJACENT_NETWORK", "LOCAL", "PHYSICAL")

FEED = feed_text(
    *(
        cve(
            f"2016-{n + 1:04d}",
            v31=[entry(baseSeverity=SEVERITIES[n % 4], attackVector=VECTORS[n // 4 % 4])],
            weaknesses=[weakness("CWE-79" if n % 2 else "CWE-89")],
            **(KEV if n % 5 == 0 else {}),
        )
        for n in range(48)
    )
)
"""Forty-eight 2016 records over every cell, cross-site scripting in every other one."""


def make_context(monkeypatch: pytest.MonkeyPatch, **change) -> Context:
    data = gz(FEED)
    source = feed_source(data, 2016)
    monkeypatch.setattr(
        nvd, "FEED_JSON_SHA256", {source.name: hashlib.sha256(FEED.encode()).hexdigest()}
    )
    release = archive(CWE_CATALOG, member="cwec_v5.0.xml")
    cwe = dataclasses.replace(pin(release, "cwe"), filename="cwec_v5.0.xml.zip")
    entry_ = dataclasses.replace(
        CATALOG["nvd"], sources=(source,), rows=(XSS, SQLI), releases={"CWE": cwe}
    )
    context = Context(
        open_url=RoutingOpener({source.url: data, cwe.url: release}),
        catalog={"nvd": entry_},
    )
    return dataclasses.replace(context, **change)


def run(data_dir: Path, context: Context) -> tuple[int, str]:
    out = io.StringIO()
    code = main(["nvd", "--data-dir", str(data_dir)], context=context, out=out)
    return code, out.getvalue()


def test_gaps_nvd_lists_the_training_splits_gaps(tmp_path: Path, monkeypatch, caplog) -> None:
    with caplog.at_level(logging.INFO):
        code, out = run(tmp_path, make_context(monkeypatch))
    assert code == 0
    lines = out.splitlines()
    assert lines[0] == (
        "detector,source,antecedent,antecedent_label,consequent,consequent_label,"
        "severity,attack_vector,target,count"
    )
    detectors = Counter(row.split(",")[0] for row in lines[1:])
    assert detectors["count"] == CELLS
    assert "cwe,CWE:79,Cross-site Scripting,CWE:74,Injection" in out
    assert f"notice dataset=nvd {NOTICE}" in caplog.messages
    assert any(m.startswith(f"gaps rows={len(lines) - 1} sha256=") for m in caplog.messages)


def test_gaps_nvd_logs_its_records_and_its_split_once(tmp_path: Path, monkeypatch, caplog) -> None:
    caplog.set_level(logging.INFO)
    assert run(tmp_path, make_context(monkeypatch))[0] == 0
    found = [
        (record.name, record.getMessage().split(" digest=")[0].split(" fingerprint=")[0])
        for record in caplog.records
        if record.getMessage().startswith(("cohort ", "data ", "split ", "notice "))
    ]
    assert found == [
        ("bko.datasets.nvd", f"notice dataset=nvd {NOTICE}"),
        (
            "bko.datasets.nvd",
            (
                "cohort dataset=nvd records=48 kev=10 v30=0 rejected=0 secondary_only=0 "
                "no_v3=0 kev_excluded=0 overflow=0 dropped=0"
            ),
        ),
        ("bko.gaps", "data dataset=nvd frame=nvd records=48"),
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
    [source] = context.catalog["nvd"].sources
    opener = RoutingOpener({source.url: b"x" * source.size})
    assert run(tmp_path, dataclasses.replace(context, open_url=opener)) == (3, "")
