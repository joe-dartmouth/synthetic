"""What the confirmatory datasets' training counts decide, read from the pinned records.

The removed cells are held as `python -m bko.evaluate cell` prints them, then that each main run
flags its removed cell alone, the rows the paid runs ask for, and which frames TabSyn can carve its
selection split from.
Each test loads a dataset's pinned records, splits them and counts; none fits, draws or scores.
The file is skipped unless `--releases` is passed, since the gate reads no `data/`; an absent
snapshot fails it rather than skipping it.
"""

from __future__ import annotations

import io
import logging
from typing import BinaryIO, Final

import numpy as np
import pytest

from bko.datasets.cells import counts_by_cell
from bko.datasets.fetch import default_data_dir
from bko.evaluate.__main__ import main
from bko.evaluate.context import Context
from bko.evaluate.data import held_split, load
from bko.evaluate.named_runs import RUNS
from bko.evaluate.prepare import prepared
from bko.gaps.quota import expected_size
from tests.test_bench_fit_scripts import script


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

REQUESTED_ROWS: Final = {
    "e26-support-bko-empty": 42_600,
    "e26-support-bko-thin": 40_700,
    "e26-physionet-bko-empty": 25_700,
    "e26-physionet-bko-thin": 23_800,
}
"""The rows each paid run asks for over its holdouts, which its spend ceiling is estimated from."""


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


@pytest.mark.parametrize(
    "name",
    [
        *("e26-support-empty", "e26-support-thin", "e26-physionet-empty", "e26-physionet-thin"),
        *("e26-nhamcs-empty", "e26-nhamcs-thin", "e27-acs-empty", "e27-acs-thin"),
    ],
)
def test_the_removed_cell_is_the_only_one_flagged_at_every_seed(name: str):
    """Whole or thinned, it alone is below the threshold, so each run fills one cell."""
    named = RUNS[name]
    experiment = named.experiment
    assert experiment.removal is not None
    data = load(named.dataset, default_data_dir(), CONTEXT)
    axes = data.frame.cell_axes
    assert len(experiment.holdout_seeds) == 100
    for holdout in experiment.holdout_seeds:
        train = prepared(held_split(data, holdout), experiment, axes=axes).ablated.train
        counts = counts_by_cell(train, axes=axes)
        flagged = [key for key, n in counts.items() if n < experiment.threshold]
        assert flagged == [experiment.removal.cell]


@pytest.mark.parametrize("name", list(REQUESTED_ROWS))
def test_the_rows_each_paid_run_asks_for(name: str):
    """`expected-size`'s rows of the removed cell, the only one below the threshold."""
    named = RUNS[name]
    experiment = named.experiment
    assert experiment.removal is not None
    cell, rows = experiment.removal.cell, 0
    data = load(named.dataset, default_data_dir(), CONTEXT)
    axes = data.frame.cell_axes
    for holdout in experiment.holdout_seeds:
        train = prepared(held_split(data, holdout), experiment, axes=axes).ablated.train
        counts = counts_by_cell(train, axes=axes)
        assert [key for key, n in counts.items() if n < experiment.threshold] == [cell]
        rows += max(0, expected_size(cell, counts) - counts[cell])
    assert rows == REQUESTED_ROWS[name]


@pytest.mark.parametrize(
    ("name", "splits"),
    [
        ("e26-support-tabsyn", True),
        ("e26-physionet-tabsyn", True),
        ("e27-acs-tabsyn", True),
        ("e26-nhamcs-cuts", False),
    ],
)
def test_tabsyn_can_carve_its_selection_split_where_it_is_registered(name: str, splits: bool):
    """TabSyn's own check of a holdout's training rows, before any fit; NHAMCS fails it.

    `e26-nhamcs-cuts` stands for the `tabsyn` run NHAMCS lacks, at the same removal and holdouts.
    """
    named, selection = RUNS[name], script("tabsyn")._selection
    data = load(named.dataset, default_data_dir(), CONTEXT)
    frame = data.frame
    coded = [column for column in frame.columns if column in frame.categorical] + [frame.label]
    for holdout in named.experiment.holdout_seeds:
        parts = held_split(data, holdout)
        train = prepared(parts, named.experiment, axes=frame.cell_axes).ablated.train
        if splits:
            chosen, kept = selection(train, coded, holdout, np)
            assert len(chosen) + len(kept) == len(train)
        else:
            with pytest.raises(SystemExit, match="no selection split of 1000 leaves every code"):
                selection(train, coded, holdout, np)
