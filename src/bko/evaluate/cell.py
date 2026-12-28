"""`python -m bko.evaluate cell`: a dataset's removed cell, read from training counts alone.

`cell DATASET` splits the dataset at `SPLIT_SEED`, a run's holdout 0, counts the training split's
cells and applies the count filter of ADR `research/confirmatory-dataset-selection`: some fraction
of the removed cell's training records, in thousandths from `FLOOR`, leaves `KEPT_LEAST` to
`KEPT_MOST` of them, and every other cell holds `UNDERREPRESENTED_BELOW` or more. The filter leaves
the removed cell the only one below that count, and at every seed: a cell's training count is a
function of its size where the split is drawn, and a published test split holds the same records at
every seed (`bko.datasets.split`). Of the label-1 cells that pass, the one with the most training
records is written, ties in grid order, with its thin fraction, the training prevalence as the
cutoff and the training split's sha256. It fetches the dataset's pinned archive into the data root
if absent and writes no output file. It fits, draws and scores nothing, and makes no API call.
"""

from __future__ import annotations

import argparse
import csv
import io
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Final, NamedTuple

from bko.datasets.ablation import removed_count
from bko.datasets.cells import LABEL, UNDERREPRESENTED_BELOW, counts_by_cell
from bko.datasets.frames import digest
from bko.datasets.split import SPLIT_SEED, log_split
from bko.evaluate.data import held_split, load
from bko.evaluate.dataset import Dataset
from bko.evaluate.errors import EvaluationError
from bko.evaluate.provenance import log_versions
from bko.evaluate.scoring import data_dir


if TYPE_CHECKING:
    from bko.evaluate.context import Context


logger = logging.getLogger("bko.evaluate")

FLOOR: Final = 900
"""The smallest fraction removed that the filter tries, in thousandths."""

KEPT_LEAST: Final = 5
"""The fewest training records a thinned cell keeps."""

KEPT_MOST: Final = UNDERREPRESENTED_BELOW - 1
"""The most training records a thinned cell keeps, so it is underrepresented."""


class Thinning(NamedTuple):
    """A fraction of a cell's training records to remove, and the count it leaves."""

    fraction: float
    kept: int


class RemovedCell(NamedTuple):
    """The cell chosen, its training count and its thin fraction."""

    cell: tuple[str | int, ...]
    count: int
    fraction: float


def thin_fraction(count: int) -> Thinning | None:
    """The smallest thousandth, from `FLOOR`, leaving `KEPT_LEAST` to `KEPT_MOST` of `count`.

    The count left is the one `bko.datasets.ablation.thinned` leaves. None when no fraction
    below 1 does.
    """
    for thousandths in range(FLOOR, 1000):
        fraction = thousandths / 1000
        kept = count - removed_count(fraction, count)
        if KEPT_LEAST <= kept <= KEPT_MOST:
            return Thinning(fraction, kept)
    return None


def removed_cell(counts: Mapping[tuple[str | int, ...], int]) -> RemovedCell | None:
    """The label-1 cell of `counts` with the most records among those the count filter passes.

    Args:
        counts: Each cell's training count, in grid order (`bko.datasets.cells.counts_by_cell`).

    Returns:
        The first in grid order of the largest, or None when no label-1 cell passes.
    """
    passing = [
        RemovedCell(cell, count, thinning.fraction)
        for cell, count in counts.items()
        if cell[-1] == 1
        and (thinning := thin_fraction(count)) is not None
        and all(n >= UNDERREPRESENTED_BELOW for other, n in counts.items() if other != cell)
    ]
    return max(passing, key=lambda each: each.count) if passing else None


def run_cell(args: argparse.Namespace, context: Context) -> str:
    """The `cell` command over the dataset `args.dataset`.

    Logs the `versions` line, the dataset loader's lines and the `split` line.

    Returns:
        The removed cell as a CSV of one row.

    Raises:
        EvaluationError: If no label-1 cell passes the count filter, naming the training cells
            below `UNDERREPRESENTED_BELOW`, or, when there is none, saying that no label-1 cell
            can be thinned to the count.
        DatasetError: As `load`.
        OSError: As `load`.
    """
    log_versions()
    data = load(args.dataset, data_dir(args), context)
    parts = held_split(data, SPLIT_SEED)
    log_split(parts)
    axes = data.frame.cell_axes
    counts = counts_by_cell(parts.train, axes=axes)
    chosen = removed_cell(counts)
    if chosen is None:
        short = [
            f"{'/'.join(map(str, cell))} count={count}"
            for cell, count in counts.items()
            if count < UNDERREPRESENTED_BELOW
        ]
        cause = (
            f"training cells below {UNDERREPRESENTED_BELOW} records: {', '.join(short)}"
            if short
            else f"none can be thinned to {KEPT_LEAST} to {KEPT_MOST} records"
        )
        msg = (
            f"dataset {args.dataset} is excluded: no label-1 cell passes the count filter; {cause}"
        )
        raise EvaluationError(msg)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(("dataset", *axes.columns, "count", "thin_fraction", "cutoff", "train_sha256"))
    writer.writerow(
        (
            args.dataset,
            *chosen.cell,
            chosen.count,
            f"{chosen.fraction:.3f}",
            f"{parts.train[LABEL].mean():.4f}",
            digest(parts.train),
        )
    )
    return out.getvalue()


def add_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the `cell` subcommand to `commands`."""
    choosing = commands.add_parser(
        "cell", help="print a dataset's removed cell from its training counts, scoring nothing"
    )
    choosing.add_argument(
        "dataset",
        type=Dataset,
        choices=tuple(Dataset),
        metavar="dataset",
        help=f"the dataset; one of {', '.join(Dataset)}",
    )
    choosing.add_argument(
        "--data-dir", type=Path, default=None, help="the data root; default: the repository's"
    )
