"""The confirmatory datasets' removed cells, as `python -m bko.evaluate cell` prints them.

Each test loads a dataset's pinned records, splits them and counts; none fits, draws or scores.
The file is skipped unless `--releases` is passed, since the gate reads no `data/`; an absent
snapshot fails it rather than skipping it.
"""

from __future__ import annotations

import io
import logging
from typing import BinaryIO, Final

import pytest

from bko.evaluate.__main__ import main
from bko.evaluate.context import Context


pytestmark = [pytest.mark.releases, pytest.mark.integration]


def _no_fetch(url: str, timeout: float) -> BinaryIO:
    msg = f"a release test fetched {url} ({timeout} s)"
    raise AssertionError(msg)


CONTEXT: Final = Context(open_url=_no_fetch)

HEADER: Final = "dataset,age_band,sex,target,count,thin_fraction,cutoff,train_sha256\n"

CELLS: Final = {
    "support2": "support2,65-79,male,1,420,0.953,0.2591,",
    "physionet2012": "physionet2012,65-79,male,1,256,0.922,0.1422,",
    "nhamcs": "nhamcs,>=65,female,1,408,0.951,0.1324,",
    "acs": "acs,30-44,male,1,3674,0.995,0.5852,",
}
"""Each dataset's row up to its sha256: cell, training count, thin fraction and cutoff."""

TRAIN_SHA256: Final = {
    "support2": "f82a8bc67f036f1580fdd99ce8dbbccdd63bfc633cd1ab4f52876e19ee8e2b6b",
    "physionet2012": "44566e0ef8113eaa9c230d5db93d0de0214a7ce995abb4541ed926253822a814",
    "nhamcs": "faecee0ac1a59afaeceaf4f1ce2e42bd9e06479f36f05935d3ea6f0ba2eb939b",
    "acs": "b5d8bd0639ab25c6e3ca45e8ec810f9cf7c4a3f418de7af9f1935d8beee862ba",
}
"""The sha256 of each dataset's training split at holdout seed 0, as its frame's ADR records it."""


def _cell(dataset: str) -> tuple[int, str]:
    out = io.StringIO()
    code = main(["cell", dataset], context=CONTEXT, out=out)
    return code, out.getvalue()


@pytest.mark.parametrize("dataset", list(CELLS))
def test_the_removed_cell(dataset: str):
    assert _cell(dataset) == (0, f"{HEADER}{CELLS[dataset]}{TRAIN_SHA256[dataset]}\n")


def test_nhanes_is_excluded_by_the_count_filter(caplog: pytest.LogCaptureFixture):
    """Two label-1 cells are below 20, so whichever cell is removed, another is too small."""
    assert _cell("nhanes") == (2, "")
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors == [
        (
            "dataset nhanes is excluded: no label-1 cell passes the count filter; training cells "
            "below 20 records: <40/female/1 count=10, <40/male/1 count=9"
        )
    ]
