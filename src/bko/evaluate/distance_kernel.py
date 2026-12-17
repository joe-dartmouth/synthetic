"""The record-distance kernel: SDMetrics' DCR distance in blocks, its row blocks on threads.

`columns` reads each column of a frame once, its missing values marked up front; `block_distances`
builds one block of the data-by-reference distance matrix; `row_minima` keeps each data row's
nearest distance and `both_minima` reads the matrix once for both each data row's nearest
distance and each reference row's two nearest (`bko.evaluate.privacy` holds the distance's
definition). Each block's gaps are added in frame column order as a left fold in float64, then
divided by the column count; a numeric gap is the absolute difference over the span, capped at
1, and a block skips the missing-value mask only when neither of its sides holds a missing value,
where the mask would change nothing.

The row blocks are the thread tasks: `ThreadPoolExecutor(threads).map` runs them, each building
its own arrays, and their results are folded in submission order, so the bytes do not depend on
`threads` or on `block`. Nothing here logs, so every log line comes from the calling thread.
`tests/test_evaluate_distance_kernel.py` holds the bytes against a frozen oracle.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Final

import numpy as np
import pandas as pd

from bko.datasets.frames import FrameSpec


BLOCK: Final = 2048
"""Rows and reference rows per block; a block's gaps take `BLOCK` squared floats per array."""


def _read_only(values: np.ndarray) -> np.ndarray:
    """`values` marked read-only, so no block writes into a column a thread shares.

    The array may be a view of the caller's frame, whose buffer the flag does not guard: a caller
    must not change its frames while a call over their columns runs.
    """
    values.setflags(write=False)
    return values


class Numeric:
    """A measured column: the absolute gap over `span_from`'s range, capped at 1."""

    __slots__ = ("data", "data_missing", "reference", "reference_missing", "span")

    def __init__(self, data: pd.Series, reference: pd.Series, span_from: pd.Series) -> None:
        self.data: np.ndarray = _read_only(data.to_numpy(dtype=float, na_value=np.nan))
        self.reference: np.ndarray = _read_only(reference.to_numpy(dtype=float, na_value=np.nan))
        self.data_missing: np.ndarray = _read_only(np.isnan(self.data))
        self.reference_missing: np.ndarray = _read_only(np.isnan(self.reference))
        spanned = span_from.to_numpy(dtype=float, na_value=np.nan)
        present = spanned[~np.isnan(spanned)]
        self.span: float = float(present.max() - present.min()) if present.size else math.nan

    def gap(self, a: int, b: int, c: int, e: int, out: np.ndarray) -> None:
        """Write the gaps of data rows `a:b` to reference rows `c:e` into `out`."""
        np.subtract(self.reference[None, c:e], self.data[a:b, None], out=out)
        np.abs(out, out=out)
        if self.span == 0:
            np.greater(out, 0, out=out)
        else:
            np.divide(out, self.span, out=out)
            np.minimum(out, 1.0, out=out)
        data_missing, ref_missing = self.data_missing[a:b], self.reference_missing[c:e]
        if data_missing.any() or ref_missing.any():
            data_missing, ref_missing = data_missing[:, None], ref_missing[None, :]
            out[data_missing ^ ref_missing] = 1.0
            out[data_missing & ref_missing] = 0.0


class Coded:
    """A coded column: 1 where the codes differ, 0 where they match or both are missing."""

    __slots__ = ("data", "reference")

    def __init__(self, data: pd.Series, reference: pd.Series) -> None:
        codes, _ = pd.factorize(pd.concat([data, reference], ignore_index=True))
        self.data: np.ndarray = _read_only(codes[: len(data)])
        self.reference: np.ndarray = _read_only(codes[len(data) :])

    def gap(self, a: int, b: int, c: int, e: int, out: np.ndarray) -> None:
        """Write the gaps of data rows `a:b` to reference rows `c:e` into `out`."""
        np.not_equal(self.data[a:b, None], self.reference[None, c:e], out=out)


Column = Numeric | Coded
"""One column of a frame, read for the kernel."""


def columns(
    frame: FrameSpec, data: pd.DataFrame, reference: pd.DataFrame, spans_from: pd.DataFrame
) -> list[Column]:
    """`frame`'s columns in order, `data` against `reference`, each span read from `spans_from`.

    A column's arrays may share the buffers of `data` and `reference`, so the frames must not
    change while a call reads the columns.
    """
    return [
        Numeric(data[name], reference[name], spans_from[name])
        if name in frame.numeric
        else Coded(data[name], reference[name])
        for name in frame.columns
    ]


def block_distances(cols: Sequence[Column], a: int, b: int, c: int, e: int) -> np.ndarray:
    """The distances of data rows `a:b` to reference rows `c:e`, in arrays of this call's own."""
    total = np.empty((b - a, e - c))
    cols[0].gap(a, b, c, e, total)
    if len(cols) > 1:
        scratch = np.empty_like(total)
        for column in cols[1:]:
            column.gap(a, b, c, e, scratch)
            np.add(total, scratch, out=total)
    np.divide(total, len(cols), out=total)
    return total


def row_minima(cols: Sequence[Column], n: int, m: int, *, block: int, threads: int) -> np.ndarray:
    """Each of the `n` data rows' nearest distance to the `m` reference rows; NaN with none.

    Raises:
        ValueError: If `block` or `threads` is below 1, or `m` is 0, which leaves no distance.
    """
    _check(block, threads)
    if not m:
        raise ValueError("no training rows to measure against, so no row has a distance")

    def task(start: int) -> np.ndarray:
        stop = min(start + block, n)
        best = np.full(stop - start, np.nan)
        for at in range(0, m, block):
            found = block_distances(cols, start, stop, at, min(at + block, m))
            np.fmin(best, np.fmin.reduce(found, axis=1), out=best)
        return best

    found = list(_mapped(task, range(0, n, block), threads))
    return np.concatenate(found) if found else np.empty(0)


def both_minima(
    cols: Sequence[Column], n: int, m: int, *, block: int, threads: int, data_minima: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each data row's nearest distance, and each reference row's nearest and second nearest.

    A missing distance is skipped; a data row with no distance reads NaN, and so does a
    reference row's first or second with none. The second is the second smallest distance,
    equal to the first when two data rows tie. Without `data_minima`, the data rows' nearest
    distances are not reduced and the first array is empty. Each row block's pair of minima is
    folded in as it arrives, in block order.

    Raises:
        ValueError: If `block` or `threads` is below 1.
    """
    _check(block, threads)

    def task(start: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        stop = min(start + block, n)
        best = np.full(stop - start if data_minima else 0, np.nan)
        low, next_low = np.full(m, np.inf), np.full(m, np.inf)
        for at in range(0, m, block):
            end = min(at + block, m)
            found = block_distances(cols, start, stop, at, end)
            if data_minima:
                np.fmin(best, np.fmin.reduce(found, axis=1), out=best)
            np.copyto(found, np.inf, where=np.isnan(found))
            nearest, across = found.argmin(axis=0), np.arange(end - at)
            least = found[nearest, across]
            found[nearest, across] = np.inf
            _merged(low[at:end], next_low[at:end], least, found.min(axis=0))
        return best, low, next_low

    low, next_low = np.full(m, np.inf), np.full(m, np.inf)
    bests: list[np.ndarray] = []
    for best, least, runner_up in _mapped(task, range(0, n, block), threads):
        _merged(low, next_low, least, runner_up)
        bests.append(best)
    low[np.isinf(low)], next_low[np.isinf(next_low)] = np.nan, np.nan
    rows = np.concatenate(bests) if bests else np.empty(0)
    return rows, low, next_low


def _merged(
    low: np.ndarray, next_low: np.ndarray, least: np.ndarray, runner_up: np.ndarray
) -> None:
    """Fold a pair of minima `least`, `runner_up` into the running pair `low`, `next_low`."""
    next_low[:] = np.minimum(np.maximum(low, least), np.minimum(next_low, runner_up))
    np.minimum(low, least, out=low)


def _mapped[T](task: Callable[[int], T], starts: Iterable[int], threads: int) -> Iterator[T]:
    """`task` of each start, yielded in order; on `threads` threads when above 1.

    The pool runs at most `threads` tasks ahead of the one the caller reads, so a caller that
    folds each result as it arrives holds `threads` results at once, not one per start.
    """
    if threads == 1:
        yield from map(task, starts)
        return
    with ThreadPoolExecutor(threads) as pool:
        yield from pool.map(task, starts, buffersize=threads)


def _check(block: int, threads: int) -> None:
    if block < 1:
        raise ValueError(f"block must be at least 1, not {block}")
    if threads < 1:
        raise ValueError(f"threads must be at least 1, not {threads}")
