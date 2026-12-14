"""The `vcdb` dataset through `bko.evaluate.data` from a catalog entry with a fixture pin, and the
VCDB frame's field rows.

No test reaches the API or reads `data/`.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import BinaryIO

import pandas as pd
import pytest

from bko.datasets import vcdb
from bko.datasets.cells import LABEL
from bko.datasets.sources_security import VCDB, VERIS_VCDB
from bko.datasets.vcdb import FEATURES, load_vcdb
from bko.datasets.vcdb_varieties import ACTION_FLAGS, ASSET_FLAGS, action_column, asset_column
from bko.evaluate.context import Context
from bko.evaluate.data import Dataset, dataset_releases, digest, field_rows, frame, load
from bko.evaluate.data_reach import RecordBuiltFrameError
from bko.gaps.observe import record_shows
from bko.ontology.catalog import CATALOG
from bko.ontology.schema import Codes
from bko.ontology.vcdb_rows import VCDB_FIELD_ROWS
from bko.ontology.veris import action_variety, asset_variety
from tests._datasets_fixtures import plant
from tests._ontology_fixtures import RoutingOpener
from tests._vcdb_fixtures import (
    archive_source,
    members_digest,
    mixed,
    repository,
    tar,
    validated,
)


MEMBERS = validated(*mixed())
DATA = tar(repository(MEMBERS))
PIN = archive_source(DATA)
RECORDS = len(mixed())


def _refusing_opener(url: str, timeout: float) -> BinaryIO:
    msg = f"no download in this test: {url} ({timeout} s)"
    raise AssertionError(msg)


def _context(monkeypatch: pytest.MonkeyPatch | None = None, opener=None) -> Context:
    """The context of a catalog holding the fixture archive, its members' digest pinned if given."""
    if monkeypatch is not None:
        monkeypatch.setattr(vcdb, "VALIDATED_SHA256", members_digest(MEMBERS))
    catalogued = dataclasses.replace(CATALOG["vcdb"], sources=(PIN,))
    return Context(
        open_url=RoutingOpener({PIN.url: DATA}) if opener is None else opener,
        catalog={"vcdb": catalogued},
    )


def test_the_vcdb_dataset_loads_and_logs_its_data_line(tmp_path: Path, monkeypatch, caplog) -> None:
    with caplog.at_level(logging.INFO, logger="bko.evaluate"):
        data = load(Dataset.VCDB, tmp_path / "a", _context(monkeypatch))
    plant(tmp_path / "b", PIN, DATA)
    expected = load_vcdb(tmp_path / "b", sources=[PIN])
    assert Dataset.VCDB.value == "vcdb"
    assert data.frame.name == "vcdb"
    assert tuple(data.records.columns) == data.frame.columns == (*FEATURES, LABEL)
    assert len(data.records) == RECORDS
    assert digest(data.records) == digest(expected)
    assert (data.field_rows, data.name, data.agreement, data.held) == (
        VCDB_FIELD_ROWS,
        "vcdb",
        None,
        None,
    )
    line = (
        f"data dataset=vcdb frame=vcdb records={RECORDS} digest={digest(expected)} agreement=none"
    )
    assert line in caplog.messages


def test_a_catalog_with_a_fixture_pin_fetches_nothing_else(tmp_path: Path, monkeypatch) -> None:
    context = _context(monkeypatch)
    load(Dataset.VCDB, tmp_path, context)
    opener = context.open_url
    assert isinstance(opener, RoutingOpener)
    assert [url for url, _ in opener.calls] == [PIN.url]
    load(Dataset.VCDB, tmp_path, _context(opener=_refusing_opener))


def test_field_rows_and_releases_of_vcdb_need_no_data() -> None:
    context = _context(opener=_refusing_opener)
    assert field_rows(Dataset.VCDB, context) == VCDB_FIELD_ROWS
    assert dict(dataset_releases(Dataset.VCDB, context)) == {"VERIS": VERIS_VCDB}
    entry = CATALOG["vcdb"]
    assert entry.rows is VCDB_FIELD_ROWS
    assert entry.sources == (VCDB,)
    assert entry.agreement is None


def test_the_frame_of_vcdb_needs_its_records() -> None:
    with pytest.raises(RecordBuiltFrameError, match="the vcdb frame is built from its records"):
        frame(Dataset.VCDB)


def test_each_variety_has_one_flag_row_with_one_concept() -> None:
    flags = {*ACTION_FLAGS, *ASSET_FLAGS}
    by_field: dict[str, list[str]] = {}
    for row in VCDB_FIELD_ROWS:
        [clause] = row.when
        assert isinstance(clause, Codes)
        assert clause.codes == frozenset({1}), row
        by_field.setdefault(clause.field, []).append(row.concept)
    assert set(by_field) == flags
    assert all(len(concepts) == 1 for concepts in by_field.values())
    assert len({concept for [concept] in by_field.values()}) == len(flags)


def test_a_set_flag_shows_its_variety_and_an_unset_one_nothing() -> None:
    records = pd.DataFrame(0, index=pd.RangeIndex(3), columns=[*FEATURES, LABEL], dtype="int64")
    records.loc[0, action_column("hacking", "SQLi")] = 1
    records.loc[0, asset_column("S - Web application")] = 1
    records.loc[1, action_column("error", "Loss")] = 1
    shows = record_shows(records, VCDB_FIELD_ROWS, name="vcdb")
    assert shows.sum(axis=1).tolist() == [2, 1, 0]
    assert bool(shows.loc[0, action_variety("hacking", "SQLi")])
    assert bool(shows.loc[0, asset_variety("S - Web application")])
    assert bool(shows.loc[1, action_variety("error", "Loss")])
