"""NVD's pinned feeds under `data/`: their sha256s, the cohort, the records and the training split.

It is skipped unless `--releases` is passed, since the gate reads no `data/`; an absent snapshot
fails it rather than skipping it. ADR `research/nvd-frame` records the figures.
"""

from __future__ import annotations

import functools
import hashlib
import io
import logging

import pandas as pd
import pytest

from bko.datasets.archive import gzip_text
from bko.datasets.fetch import default_data_dir, read_verified
from bko.datasets.frames import FrameSpec, digest
from bko.datasets.nvd import FEED_JSON_SHA256, JSON_LIMIT
from bko.datasets.sources_security import NVD
from bko.datasets.split import split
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
    logger = logging.getLogger("bko.datasets.nvd")
    level = logger.level
    logger.addHandler(lines)
    logger.setLevel(logging.INFO)
    try:
        records, frame = CATALOG["nvd"].read(default_data_dir(), open_url=_no_fetch)
    finally:
        logger.removeHandler(lines)
        logger.setLevel(level)
    return records, frame, tuple(lines.messages)


def _no_fetch(url: str, timeout: float) -> io.BytesIO:
    msg = f"the pinned test fetches nothing: {url} ({timeout} s)"
    raise AssertionError(msg)


@pytest.mark.parametrize("source", NVD, ids=[source.name for source in NVD])
def test_each_feed_is_the_pinned_bytes_and_nvds_json(source) -> None:
    data = read_verified(source, default_data_dir())
    assert hashlib.sha256(data).hexdigest() == source.sha256
    text = gzip_text(data, source, limit=JSON_LIMIT)
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == FEED_JSON_SHA256[source.name]


def test_the_cohort_line_counts_each_standing() -> None:
    _, _, messages = _loaded()
    assert [message for message in messages if message.startswith("cohort ")] == [
        (
            "cohort dataset=nvd records=142808 kev=895 v30=38607 rejected=11469 "
            "secondary_only=11914 no_v3=900 overflow=63 dropped=77"
        )
    ]


def test_the_records_and_the_training_splits_kev_rate() -> None:
    records, frame, _ = _loaded()
    assert (len(records), int(records["target"].sum())) == (142808, 895)
    assert digest(records) == "0c0e060d025ba8dd7da8b9b7b6b598ab3616d57a8b38098d824ee76f59fd3dd8"
    train = split(records, seed=0, axes=frame.cell_axes).train
    assert (len(train), int(train["target"].sum())) == (114247, 718)
    assert f"{train['target'].mean():.4f}" == "0.0063"
    assert digest(train) == "452a69fe856c7776e7adfd50624e0f6e673df3fbf5eebb0ba870a67631c6bc87"
