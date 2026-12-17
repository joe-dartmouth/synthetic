"""Distance to closest record: how near rows sit to the training rows, by SDMetrics' distance.

The distance averages, over the columns, the range-normalised gap of a measured predictor and the
mismatch of a coded one; each row keeps its nearest training row. The privacy criterion reads the
5th percentile (ADR `research/e1-evaluation-protocol`). `nearest` computes SDMetrics'
`calculate_dcr` in blocks of plain arrays rather than through its pandas cross merge, and returns
its values bit for bit: each column's gap is `dcr_utils._process_dcr_chunk`'s, and the gaps are
summed one column at a time in frame column order, as the merged frame's row sum adds them, before
dividing by the column count, and a missing distance is skipped where rows meet, as its pandas
minimum skips it. `tests/test_evaluate_privacy.py` holds the two equal, missing values and a wholly
missing training column included. The lock holds SDMetrics' version.

`nearest_two` also keeps each row's second-nearest distance, which `nndr` reads, and
`nearest_from` reads each measured column's span from another frame than the one it measures
against. `nearest_both` reads one training-by-added matrix for both each training row's nearest
added row and each added row's two nearest training rows, and `summarized` reads the second as
`distances_and_nndr` does. The blocks and threads are `bko.evaluate.distance_kernel`'s, at the
`distance_threads` of `bko.evaluate.runtime.RUNTIME`; `tests/test_evaluate_distance_kernel.py`
holds every result's bytes against a frozen oracle of the kernel, at each block size and thread
count its `BLOCKS` and `THREADS` list.
"""

from __future__ import annotations

import logging
import math
from typing import Final

import numpy as np
import pandas as pd

from bko.datasets.frames import FrameSpec
from bko.evaluate import distance_kernel
from bko.evaluate.distance_kernel import BLOCK
from bko.evaluate.runtime import RUNTIME
from bko.evaluate.scores import Measure


logger = logging.getLogger("bko.evaluate")

QUANTILE: Final = 0.05
"""The lower quantile of the distances the privacy criterion reads."""

__all__ = [
    "BLOCK",
    "NNDR_MEASURES",
    "QUANTILE",
    "distances",
    "distances_and_nndr",
    "nearest",
    "nearest_both",
    "nearest_from",
    "nearest_two",
    "nndr",
    "summarized",
]
"""`BLOCK` is `bko.evaluate.distance_kernel`'s, importable here beside the distances it sizes."""


def distances(rows: pd.DataFrame, train: pd.DataFrame, *, frame: FrameSpec) -> dict[Measure, float]:
    """The 5th percentile and the median of each row's distance to its closest training row."""
    return _quantiles(nearest(rows, train, frame=frame))


def nearest(
    rows: pd.DataFrame, train: pd.DataFrame, *, frame: FrameSpec, block: int = BLOCK
) -> np.ndarray:
    """Each row's distance to its closest training row, as SDMetrics' `calculate_dcr` gives it.

    Args:
        rows: The rows to measure, in `frame`'s columns.
        train: The training rows, in `frame`'s columns.
        frame: The frame whose numeric columns are measured and whose others are coded.
        block: Rows and training rows per block; the result does not depend on it.

    Returns:
        One distance per row of `rows`, in its order.

    Raises:
        ValueError: If `block` is below 1, or `train` holds no row, which leaves no distance.
    """
    return nearest_from(rows, train, frame=frame, spans_from=train, block=block)


def nearest_from(
    rows: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    frame: FrameSpec,
    spans_from: pd.DataFrame,
    block: int = BLOCK,
) -> np.ndarray:
    """`nearest` from `rows` to `reference`, each measured column's span read from `spans_from`.

    The membership attack measures a record's distance to an arm's added rows on the training
    split's spans, so every arm's distances share one metric (`bko.evaluate.membership`).

    Raises:
        ValueError: As `nearest`, for `reference`.
    """
    cols = distance_kernel.columns(frame, rows, reference, spans_from)
    return distance_kernel.row_minima(
        cols, len(rows), len(reference), block=block, threads=RUNTIME.get().distance_threads
    )


def nearest_two(
    rows: pd.DataFrame, train: pd.DataFrame, *, frame: FrameSpec, block: int = BLOCK
) -> tuple[np.ndarray, np.ndarray]:
    """Each row's distances to its closest and its second-closest training rows.

    Each block keeps a running pair of minima, so the first equals `nearest` bit for bit. A
    missing distance is skipped, as `nearest` skips it; a row with no distance reads NaN.

    Raises:
        ValueError: If `block` is below 1, or `train` holds fewer than two rows.
    """
    if len(train) < 2:
        raise ValueError(f"a second-nearest distance needs two training rows, not {len(train)}")
    cols = distance_kernel.columns(frame, train, rows, train)
    _, first, second = distance_kernel.both_minima(
        cols,
        len(train),
        len(rows),
        block=block,
        threads=RUNTIME.get().distance_threads,
        data_minima=False,
    )
    return first, second


def nearest_both(
    rows: pd.DataFrame, added: pd.DataFrame, *, frame: FrameSpec, block: int = BLOCK
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """From one matrix: each row's nearest added distance, each added row's two nearest rows'.

    The spans are `rows`'; the first array is `nearest_from(rows, added, frame=frame,
    spans_from=rows)` bit for bit, the other two `nearest_two(added, rows, frame=frame)`.

    Raises:
        ValueError: As `nearest_two`, for `rows`.
    """
    if len(rows) < 2:
        raise ValueError(f"a second-nearest distance needs two training rows, not {len(rows)}")
    cols = distance_kernel.columns(frame, rows, added, rows)
    return distance_kernel.both_minima(
        cols, len(rows), len(added), block=block, threads=RUNTIME.get().distance_threads
    )


def nndr(rows: pd.DataFrame, train: pd.DataFrame, *, frame: FrameSpec) -> dict[Measure, float]:
    """The nearest-neighbour distance ratio d1/d2 of each row to the training rows, summarised.

    0/0, a row with two training rows at distance 0, reads 1; d1 = 0 < d2, a copy of one
    training row, reads 0. It returns the ratios' 5th percentile and median, and how many rows
    read 0/0 (`NNDR_TIES`) and d1 = 0 < d2 (`NNDR_EXACT`); with no rows, each is NaN.

    Raises:
        ValueError: As `nearest_two`.
    """
    return _ratios(*nearest_two(rows, train, frame=frame))


def distances_and_nndr(
    rows: pd.DataFrame, train: pd.DataFrame, *, frame: FrameSpec
) -> dict[Measure, float]:
    """`distances`, then `nndr`, from one pass of `nearest_two`; its first is `nearest`'s.

    Raises:
        ValueError: As `nearest_two`.
    """
    return summarized(*nearest_two(rows, train, frame=frame))


def summarized(first: np.ndarray, second: np.ndarray) -> dict[Measure, float]:
    """`distances_and_nndr`'s measures from each row's nearest and second-nearest distances."""
    return {**_quantiles(first), **_ratios(first, second)}


def _quantiles(nearest_distances: np.ndarray) -> dict[Measure, float]:
    """The 5th percentile and the median of `nearest_distances`, as `distances` reads them."""
    found = pd.Series(nearest_distances)
    return {
        Measure.DCR_P5: float(found.quantile(QUANTILE)),
        Measure.DCR_MEDIAN: float(found.median()),
    }


def _ratios(first: np.ndarray, second: np.ndarray) -> dict[Measure, float]:
    """`nndr`'s summary of the two nearest distances `first` and `second`.

    A row with no second distance reads NaN, which the quantiles skip; a WARNING
    `privacy nndr rows=%d missing_second=%d` line counts such rows.
    """
    if not len(first):
        return dict.fromkeys(NNDR_MEASURES, math.nan)
    missing = int(np.isnan(second).sum())
    if missing:
        logger.warning("privacy nndr rows=%d missing_second=%d", len(second), missing)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratios = pd.Series(np.where(second == 0, 1.0, first / second))
    return {
        Measure.NNDR_P5: float(ratios.quantile(QUANTILE)),
        Measure.NNDR_MEDIAN: float(ratios.median()),
        Measure.NNDR_TIES: float((second == 0).sum()),
        Measure.NNDR_EXACT: float(((first == 0) & (second > 0)).sum()),
    }


NNDR_MEASURES: Final = (
    Measure.NNDR_P5,
    Measure.NNDR_MEDIAN,
    Measure.NNDR_TIES,
    Measure.NNDR_EXACT,
)
"""What `nndr` returns, in order."""
