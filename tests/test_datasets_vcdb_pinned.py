"""VCDB's pinned archive under `data/`: its selection, cohort, records and training split.

It is skipped unless `--releases` is passed, since the gate reads no `data/`; an absent snapshot
fails it rather than skipping it. ADR `research/vcdb-frame` records the figures.
"""

from __future__ import annotations

import functools
import io
import logging

import pandas as pd
import pytest

from bko.datasets.fetch import default_data_dir
from bko.datasets.frames import FrameSpec, digest
from bko.datasets.sources_security import VCDB_COMMIT
from bko.datasets.split import split
from bko.datasets.vcdb import VALIDATED_SHA256
from bko.ontology.catalog import CATALOG


pytestmark = [pytest.mark.releases, pytest.mark.integration]


class _Lines(logging.Handler):
    """Keep each message logged while the records load."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@functools.cache
def _loaded() -> tuple[pd.DataFrame, FrameSpec, tuple[str, ...]]:
    lines = _Lines()
    logger = logging.getLogger("bko.datasets.vcdb")
    level = logger.level
    logger.addHandler(lines)
    logger.setLevel(logging.INFO)
    try:
        records, frame = CATALOG["vcdb"].read(default_data_dir(), open_url=_no_fetch)
    finally:
        logger.removeHandler(lines)
        logger.setLevel(level)
    return records, frame, tuple(lines.messages)


_MEMBER = f"VCDB-{VCDB_COMMIT}/data/json/validated"
"""Where the archive holds the validated incidents."""


def _no_fetch(url: str, timeout: float) -> io.BytesIO:
    msg = f"the pinned test fetches nothing: {url} ({timeout} s)"
    raise AssertionError(msg)


def test_the_selection_line_gives_the_members_and_their_digest() -> None:
    _, _, messages = _loaded()
    assert (
        messages[0] == f"selection dataset=vcdb source=vcdb members=11730 sha256={VALIDATED_SHA256}"
    )


def test_the_cohort_line_counts_each_share() -> None:
    _, _, messages = _loaded()
    assert messages[1:] == (
        (
            f"duplicate dataset=vcdb member={_MEMBER}/001A011B-8C28-46B9-BA86-186C18213E1A.json "
            f"of={_MEMBER}/00163384-B4D7-46D5-9E6F-543DFB00F598.json"
        ),
        (
            f"duplicate dataset=vcdb member={_MEMBER}/f100b661-46be-40f0-a2ea-d56a997cf0e1 2.json "
            f"of={_MEMBER}/f100b661-46be-40f0-a2ea-d56a997cf0e1.json"
        ),
        (
            "cohort dataset=vcdb records=11728 breach=8558 duplicates=2 non_random=2704 "
            "covid19=25 ai=693 confirmed=11617 suspected=102 near_miss=9 false_positive=0 "
            "sector_unknown=232 sector_unmapped=232 sector_multiple=0 size_unknown=3071 "
            "unlisted=14 asset_no_variety=0"
        ),
        "unlisted dataset=vcdb field=asset.assets.variety value='S - Remote access' incidents=14",
    )


def test_the_records_and_the_training_splits_breach_rate() -> None:
    records, frame, _ = _loaded()
    assert (len(records), int(records["target"].sum())) == (11728, 8558)
    assert digest(records) == "31b0e6e24f7e5c818b1b6e45ffc10aad21cde24ba4eb74fba94afae7e86d42a8"
    train = split(records, seed=0, axes=frame.cell_axes).train
    assert (len(train), int(train["target"].sum())) == (9380, 6848)
    assert f"{train['target'].mean():.4f}" == "0.7301"
    assert digest(train) == "bea7cff002f4c2e7b0c8ec4662cf475af26794028d98b0bb0847e81d54adffac"
