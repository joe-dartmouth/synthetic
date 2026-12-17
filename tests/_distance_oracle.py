"""The distance and match kernels as commit cf26f5c2f holds them, frozen as a test reference.

`nearest_from`, `nearest_two`, `_blocks`, `_Numeric`, `_Coded` and `_column` are copied verbatim
from `src/bko/evaluate/privacy.py`, and `CHUNK`, `match_scores` and `_unit_codes` from
`src/bko/evaluate/donor_attacks.py`, at that commit; only `frame`'s annotation changes, to the
two attributes the kernel reads. It imports nothing from `bko`, so a change to the live kernels
is checked against these bytes rather than against itself
(`tests/test_evaluate_distance_kernel.py`, `tests/test_evaluate_membership_kernel.py`). Never
edit it to follow the live code: a deliberate change to the kernels' bytes is a change to the
golden files, not to this reference.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from typing import Final, Protocol

import numpy as np
import pandas as pd


class Frame(Protocol):
    """What the kernel reads of a frame: its columns in order and its measured ones."""

    @property
    def columns(self) -> tuple[str, ...]: ...

    @property
    def numeric(self) -> tuple[str, ...]: ...


BLOCK: Final = 2048
"""Rows and training rows per block; a block's gaps take `BLOCK` squared floats per array."""

CHUNK: Final = 1024
"""Records per chunk of `match_scores`; a chunk's equalities take `CHUNK` times the added rows."""


def nearest_from(
    rows: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    frame: Frame,
    spans_from: pd.DataFrame,
    block: int = BLOCK,
) -> np.ndarray:
    """`nearest` from `rows` to `reference`, each measured column's span read from `spans_from`.

    The membership attack measures a record's distance to an arm's added rows on the training
    split's spans, so every arm's distances share one metric (`bko.evaluate.membership`).

    Raises:
        ValueError: As `nearest`, for `reference`.
    """
    result = np.empty(len(rows))
    for start, stop, block_distances in _blocks(rows, reference, frame, spans_from, block):
        best = np.full(stop - start, np.nan)
        for found in block_distances:
            np.fmin(best, np.fmin.reduce(found, axis=1), out=best)
        result[start:stop] = best
    return result


def nearest_two(
    rows: pd.DataFrame, train: pd.DataFrame, *, frame: Frame, block: int = BLOCK
) -> tuple[np.ndarray, np.ndarray]:
    """Each row's distances to its closest and its second-closest training rows.

    Each block keeps a running pair of minima, so the first equals `nearest` bit for bit. A
    missing distance is skipped, as `nearest` skips it; a row with no distance reads NaN.

    Raises:
        ValueError: If `block` is below 1, or `train` holds fewer than two rows.
    """
    if len(train) < 2:
        raise ValueError(f"a second-nearest distance needs two training rows, not {len(train)}")
    first, second = np.empty(len(rows)), np.empty(len(rows))
    for start, stop, block_distances in _blocks(rows, train, frame, train, block):
        low, next_low = np.full(stop - start, np.inf), np.full(stop - start, np.inf)
        for found in block_distances:
            gaps = np.where(np.isnan(found), np.inf, found)
            if gaps.shape[1] > 1:
                pair = np.partition(gaps, 1, axis=1)
                least, runner_up = pair[:, 0], pair[:, 1]
            else:
                least, runner_up = gaps[:, 0], np.full(stop - start, np.inf)
            next_low = np.minimum(np.maximum(low, least), np.minimum(next_low, runner_up))
            low = np.minimum(low, least)
        first[start:stop], second[start:stop] = low, next_low
    first[np.isinf(first)], second[np.isinf(second)] = np.nan, np.nan
    return first, second


def _blocks(
    rows: pd.DataFrame,
    reference: pd.DataFrame,
    frame: Frame,
    spans_from: pd.DataFrame,
    block: int,
) -> Iterator[tuple[int, int, Iterator[np.ndarray]]]:
    """Each block of rows' start and stop, with its distances to each block of `reference`.

    Each column's gaps are summed one column at a time in frame column order before dividing by
    the column count, as SDMetrics' merged frame's row sum adds them.

    Raises:
        ValueError: If `block` is below 1, or `reference` holds no row.
    """
    if block < 1:
        raise ValueError(f"block must be at least 1, not {block}")
    if not len(reference):
        raise ValueError("no training rows to measure against, so no row has a distance")
    columns = [
        _column(
            rows[name], reference[name], numeric=name in frame.numeric, span_from=spans_from[name]
        )
        for name in frame.columns
    ]

    def distances_of(start: int, stop: int) -> Iterator[np.ndarray]:
        for at in range(0, len(reference), block):
            end = min(at + block, len(reference))
            total = columns[0].gap(start, stop, at, end)
            for column in columns[1:]:
                total += column.gap(start, stop, at, end)
            yield total / len(columns)

    for start in range(0, len(rows), block):
        stop = min(start + block, len(rows))
        yield start, stop, distances_of(start, stop)


class _Numeric:
    """A measured column: the absolute gap over the training range, capped at 1.

    The range is `span_from`'s: the reference's own for `nearest`, the training split's for
    `nearest_from`.
    """

    def __init__(self, data: pd.Series, reference: pd.Series, span_from: pd.Series) -> None:
        self.data: np.ndarray = data.to_numpy(dtype=float, na_value=np.nan)
        self.reference: np.ndarray = reference.to_numpy(dtype=float, na_value=np.nan)
        spanned = span_from.to_numpy(dtype=float, na_value=np.nan)
        present = spanned[~np.isnan(spanned)]
        self.span: float = float(present.max() - present.min()) if present.size else math.nan

    def gap(self, start: int, stop: int, reference: int, end: int) -> np.ndarray:
        data = self.data[start:stop, None]
        ref = self.reference[None, reference:end]
        diff = np.abs(ref - data)
        gap = (diff > 0).astype(float) if self.span == 0 else np.minimum(diff / self.span, 1.0)
        data_missing, ref_missing = np.isnan(data), np.isnan(ref)
        gap[data_missing ^ ref_missing] = 1.0
        gap[data_missing & ref_missing] = 0.0
        return gap


class _Coded:
    """A coded column: 1 where the codes differ, 0 where they match or both are missing."""

    def __init__(self, data: pd.Series, reference: pd.Series) -> None:
        codes, _ = pd.factorize(pd.concat([data, reference], ignore_index=True))
        self.data: np.ndarray = codes[: len(data)]
        self.reference: np.ndarray = codes[len(data) :]

    def gap(self, start: int, stop: int, reference: int, end: int) -> np.ndarray:
        data = self.data[start:stop, None]
        ref = self.reference[None, reference:end]
        return (data != ref).astype(float)


def _column(
    data: pd.Series, reference: pd.Series, *, numeric: bool, span_from: pd.Series
) -> _Numeric | _Coded:
    """A column's gaps; a measured column's span is `span_from`'s."""
    if not numeric:
        return _Coded(data, reference)
    return _Numeric(data, reference, span_from)


def match_scores(
    records: pd.DataFrame, added: pd.DataFrame, groups: Sequence[tuple[str, ...]]
) -> np.ndarray:
    """Each record's score: the most units of `groups` one row of `added` holds as it does.

    Each unit is coded once over records and rows together, and the equalities are summed a
    chunk of `CHUNK` records at a time, so no records by rows by units array is built.
    """
    found = np.zeros(len(records), dtype=np.int64)
    if not len(added) or not len(records):
        return found
    codes = [_unit_codes(records, added, unit) for unit in groups]
    for start in range(0, len(records), CHUNK):
        stop = min(start + CHUNK, len(records))
        held = np.zeros((stop - start, len(added)), dtype=np.int64)
        for ours, theirs in codes:
            held += ours[start:stop, None] == theirs[None, :]
        found[start:stop] = held.max(axis=1)
    return found


def _unit_codes(
    records: pd.DataFrame, added: pd.DataFrame, unit: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """One code per record and per row for `unit`'s values; equal values share a code."""
    joint = np.zeros(len(records) + len(added), dtype=np.int64)
    for name in unit:
        values = pd.concat([records[name], added[name]], ignore_index=True)
        column, uniques = pd.factorize(values, use_na_sentinel=False)
        joint, _ = pd.factorize(joint * len(uniques) + column)
    return joint[: len(records)], joint[len(records) :]
