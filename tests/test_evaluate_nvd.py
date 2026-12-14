"""The `nvd` dataset through `bko.evaluate.data` from a catalog entry with a fixture pin, and the
NVD frame's field rows.

No test reaches the API or reads `data/`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
from pathlib import Path
from typing import BinaryIO

import pandas as pd
import pytest

from bko.datasets import nvd
from bko.datasets.cells import LABEL
from bko.datasets.nvd import CWE_COLUMNS, FEATURES, ORDINALS, load_nvd
from bko.datasets.nvd_frame import nvd_frame
from bko.datasets.sources_security import CWE_5_0, NVD
from bko.evaluate.context import Context
from bko.evaluate.data import Dataset, dataset_releases, digest, field_rows, frame, load
from bko.evaluate.data_reach import RecordBuiltFrameError
from bko.gaps.observe import record_shows
from bko.ontology.catalog import CATALOG
from bko.ontology.mapping import CHECKED_ROWS
from bko.ontology.nvd_rows import CWE_CODES, NVD_FIELD_ROWS
from bko.ontology.schema import Codes
from tests._datasets_fixtures import plant
from tests._nvd_fixtures import feed_source, feed_text, gz, mixed
from tests._ontology_fixtures import RoutingOpener


FEED = feed_text(*mixed())
DATA = gz(FEED)
PIN = feed_source(DATA, 2016)
RECORDS = len(mixed())


def _refusing_opener(url: str, timeout: float) -> BinaryIO:
    msg = f"no download in this test: {url} ({timeout} s)"
    raise AssertionError(msg)


def _context(monkeypatch: pytest.MonkeyPatch | None = None, opener=None) -> Context:
    """The context of a catalog holding the fixture feed, its JSON sha256 published if given."""
    if monkeypatch is not None:
        published = {PIN.name: hashlib.sha256(FEED.encode()).hexdigest()}
        monkeypatch.setattr(nvd, "FEED_JSON_SHA256", published)
    catalogued = dataclasses.replace(CATALOG["nvd"], sources=(PIN,))
    return Context(
        open_url=RoutingOpener({PIN.url: DATA}) if opener is None else opener,
        catalog={"nvd": catalogued},
    )


def test_the_nvd_dataset_loads_and_logs_its_data_line(tmp_path: Path, monkeypatch, caplog) -> None:
    with caplog.at_level(logging.INFO, logger="bko.evaluate"):
        data = load(Dataset.NVD, tmp_path / "a", _context(monkeypatch))
    plant(tmp_path / "b", PIN, DATA)
    expected = load_nvd(tmp_path / "b", sources=[PIN])
    assert Dataset.NVD.value == "nvd"
    assert data.frame.name == "nvd"
    assert tuple(data.records.columns) == data.frame.columns == (*FEATURES, LABEL)
    assert len(data.records) == RECORDS
    assert digest(data.records) == digest(expected)
    assert (data.field_rows, data.name, data.agreement, data.held) == (
        NVD_FIELD_ROWS,
        "nvd",
        None,
        None,
    )
    line = f"data dataset=nvd frame=nvd records={RECORDS} digest={digest(expected)} agreement=none"
    assert line in caplog.messages


def test_a_catalog_with_a_fixture_pin_fetches_nothing_else(tmp_path: Path, monkeypatch) -> None:
    context = _context(monkeypatch)
    load(Dataset.NVD, tmp_path, context)
    opener = context.open_url
    assert isinstance(opener, RoutingOpener)
    assert [url for url, _ in opener.calls] == [PIN.url]
    load(Dataset.NVD, tmp_path, _context(opener=_refusing_opener))


def test_field_rows_and_releases_of_nvd_need_no_data() -> None:
    context = _context(opener=_refusing_opener)
    assert field_rows(Dataset.NVD, context) == NVD_FIELD_ROWS
    assert dict(dataset_releases(Dataset.NVD, context)) == {"CWE": CWE_5_0}
    entry = CATALOG["nvd"]
    assert entry.rows is NVD_FIELD_ROWS
    assert entry.sources == NVD
    assert entry.agreement is None


def test_the_frame_of_nvd_needs_its_records() -> None:
    with pytest.raises(RecordBuiltFrameError, match="the nvd frame is built from its records"):
        frame(Dataset.NVD)


def test_each_slot_holds_one_row_per_live_weakness_with_one_concept_per_id() -> None:
    weaknesses = {row.code: row for row in CWE_CODES}
    assert len(weaknesses) == len(CWE_CODES)
    assert len(NVD_FIELD_ROWS) == len(CWE_COLUMNS) * len(CWE_CODES)
    positions = dict(zip(CWE_COLUMNS, ORDINALS, strict=True))
    for column in CWE_COLUMNS:
        held: list[int] = []
        for row in NVD_FIELD_ROWS:
            [clause] = row.when
            assert isinstance(clause, Codes)
            if clause.field == column:
                [code] = clause.codes
                weakness = weaknesses[code]
                assert (row.concept, row.label) == (weakness.concept, weakness.label), row
                assert row.concept == f"CWE:{code}", row
                assert row.source == CWE_5_0.name, row
                assert row.limits.startswith(
                    f"CWE-{code} as the record's {positions[column]} weakness; "
                ), row
                held.append(code)
        assert sorted(held) == sorted(weaknesses), column
    assert set(NVD_FIELD_ROWS).isdisjoint(CHECKED_ROWS)


def test_a_retired_or_placeholder_weakness_shows_no_concept() -> None:
    """CWE 5.0 deprecates CWE-377, so a record naming it keeps the code and shows nothing."""
    codes = {row.code for row in CWE_CODES}
    assert 377 not in codes
    assert 79 in codes
    slots = [[79, 0, 0], [377, 0, 0], [-1, 377, 0], [-2, 0, 0]]
    records = pd.DataFrame(
        [[0] * len(FEATURES[: -len(CWE_COLUMNS)]) + slot + [0] for slot in slots],
        columns=[*FEATURES, LABEL],
        dtype="int64",
    )
    shows = record_shows(records, NVD_FIELD_ROWS, name="nvd")
    assert shows.sum(axis=1).tolist() == [1, 0, 0, 0]
    assert bool(shows.loc[0, "CWE:79"])
    assert "CWE:377" not in shows.columns
    assert nvd_frame(records).codebook["cwe_1"][377] == "CWE-377"
