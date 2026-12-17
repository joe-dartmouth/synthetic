"""The distance kernel returns the frozen oracle's bytes on every edge case and every block size.

`tests/_distance_oracle.py` holds the kernel as commit cf26f5c2f does; each case's `nearest_from`
and both `nearest_two` arrays must equal it through `tobytes()`, NaN payloads included, so a
faster kernel moves no distance by one bit.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

import tests._distance_oracle as oracle
from bko.datasets.frames import FrameSpec
from bko.datasets.uci import UCI_FRAME
from bko.evaluate import distance_kernel, privacy
from bko.evaluate.membership import arm_measures, exposure
from bko.evaluate.privacy import distances_and_nndr, nearest_both, nearest_from, nearest_two
from bko.evaluate.runtime import Runtime, running
from tests._membership_fixtures import CELL, split
from tests.test_evaluate_privacy import random_records


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

N = 30
"""Rows on each side of most cases; the blocks straddle it."""

BLOCKS = (1, N - 1, N, N + 1, 2085)


@dataclasses.dataclass(frozen=True)
class _Frame:
    """A frame as the kernel reads it: its columns in order and its measured ones."""

    columns: tuple[str, ...]
    numeric: tuple[str, ...]


Case = tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, _Frame | FrameSpec]
"""Rows, reference rows, the frame `nearest_from` reads spans from, and the frame."""


def _uci(seed: int, *, rows: int = N, train: int = N) -> tuple[pd.DataFrame, pd.DataFrame]:
    return random_records(UCI_FRAME, rows, seed=seed), random_records(
        UCI_FRAME, train, seed=seed + 1
    )


def _blank(records: pd.DataFrame, names: tuple[str, ...], at: slice) -> pd.DataFrame:
    """`records` with `names` turned float and blanked on the rows `at` selects."""
    records = records.astype(dict.fromkeys(names, "float64"))
    records.loc[records.index[at], list(names)] = np.nan
    return records


NUMERIC, CODED = UCI_FRAME.numeric[0], "cp"


def _missing(*, on_rows: bool, on_train: bool) -> Case:
    rows, train = _uci(1)
    names = (NUMERIC, CODED)
    rows = _blank(rows, names, slice(None, None, 3)) if on_rows else rows
    train = _blank(train, names, slice(1, None, 4)) if on_train else train
    return rows, train, train, UCI_FRAME


def _all_missing_row() -> Case:
    rows, train = _uci(3)
    rows = _blank(rows, UCI_FRAME.columns, slice(4, 5))
    return rows, train, train, UCI_FRAME


def _all_missing_both_sides() -> Case:
    rows, train = _uci(5)
    rows = _blank(rows, UCI_FRAME.columns, slice(0, 2))
    train = _blank(train, UCI_FRAME.columns, slice(7, 9))
    return rows, train, train, UCI_FRAME


def _column_missing_everywhere() -> Case:
    rows, train = _uci(7)
    rows, train = _blank(rows, (NUMERIC,), slice(None)), _blank(train, (NUMERIC,), slice(None))
    return rows, train, train, UCI_FRAME


def _zero_span() -> Case:
    rows, train = _uci(9)
    constant = UCI_FRAME.numeric[-1]
    train[constant] = train[constant].iloc[0]
    rows.loc[rows.index[:10], constant] = train[constant].iloc[0]
    return rows, train, train, UCI_FRAME


def _one_missing_value() -> Case:
    rows, train = _uci(11)
    return _blank(rows, (NUMERIC,), slice(6, 7)), train, train, UCI_FRAME


def _missing_codes() -> Case:
    rows, train = _uci(13)
    coded = tuple(c for c in UCI_FRAME.columns if c not in UCI_FRAME.numeric)[:3]
    rows, train = (
        _blank(rows, coded, slice(None, None, 2)),
        _blank(train, coded, slice(None, None, 5)),
    )
    return rows, train, train, UCI_FRAME


def _one_column() -> Case:
    rng = np.random.default_rng(15)
    rows, train = (pd.DataFrame({"x": rng.integers(0, 9, N).astype(float)}) for _ in range(2))
    return rows, train, train, _Frame(columns=("x",), numeric=("x",))


def _one_row() -> Case:
    rows, train = _uci(17, rows=1)
    return rows, train, train, UCI_FRAME


def _duplicate_rows() -> Case:
    rows, train = _uci(19)
    train = pd.concat([train.iloc[:10], train.iloc[:10], train.iloc[:10]], ignore_index=True)
    rows = pd.concat([rows.iloc[:15], train.iloc[:15]], ignore_index=True)
    return rows, train, train, UCI_FRAME


def _three_magnitudes() -> Case:
    rng = np.random.default_rng(21)

    def drawn() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "small": rng.uniform(0, 1e-3, N),
                "unit": rng.uniform(0, 1, N),
                "large": rng.uniform(0, 1e6, N),
            }
        )

    rows, train = drawn(), drawn()
    names = ("small", "unit", "large")
    return rows, train, train, _Frame(columns=names, numeric=names)


def _at_and_over_the_cap() -> Case:
    rows, train = _uci(23)
    # Spans read from five training rows; rows reach the far end of the range and beyond it.
    spans = train.iloc[:5]
    for name in UCI_FRAME.numeric:
        low, high = spans[name].min(), spans[name].max()
        rows[name] = rows[name].astype(float)
        rows.loc[rows.index[:5], name] = low - (high - low)
        rows.loc[rows.index[5:10], name] = high + 10 * (high - low)
    return rows, train, spans, UCI_FRAME


def _wide_codes() -> Case:
    rng = np.random.default_rng(25)
    names = tuple(f"c{i}" for i in range(12))

    def drawn() -> pd.DataFrame:
        return pd.DataFrame({name: rng.integers(0, 40, N) for name in names})

    rows, train = drawn(), drawn()
    return rows, train, train, _Frame(columns=names, numeric=())


def _object_with_none() -> Case:
    rng = np.random.default_rng(27)

    def drawn() -> pd.DataFrame:
        labels = rng.choice(np.array(["a", "b", "c", None], dtype=object), N)
        return pd.DataFrame({"label": pd.Series(labels, dtype=object), "x": rng.integers(0, 5, N)})

    rows, train = drawn(), drawn()
    return rows, train, train, _Frame(columns=("label", "x"), numeric=("x",))


CASES: dict[str, Callable[[], Case]] = {
    "missing-rows": functools.partial(_missing, on_rows=True, on_train=False),
    "missing-train": functools.partial(_missing, on_rows=False, on_train=True),
    "missing-both": functools.partial(_missing, on_rows=True, on_train=True),
    "all-missing-row": _all_missing_row,
    "all-missing-both-sides": _all_missing_both_sides,
    "column-missing-everywhere": _column_missing_everywhere,
    "zero-span": _zero_span,
    "one-missing-value": _one_missing_value,
    "missing-codes": _missing_codes,
    "one-column": _one_column,
    "one-row": _one_row,
    "duplicate-rows": _duplicate_rows,
    "three-magnitudes": _three_magnitudes,
    "at-and-over-the-cap": _at_and_over_the_cap,
    "wide-codes": _wide_codes,
    "object-with-none": _object_with_none,
}


def test_the_oracle_imports_nothing_from_bko():
    tree = ast.parse(Path(oracle.__file__).read_text(encoding="utf-8"))
    imported = [
        name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for name in (
            [alias.name for alias in node.names]
            if isinstance(node, ast.Import)
            else [node.module or ""]
        )
    ]
    assert imported
    assert not [name for name in imported if name.split(".")[0] in {"bko", "tests"}]


THREADS = (1, 2, 3, N + 2)
"""Thread counts; the last is more than any case's row blocks."""


def _same(found: np.ndarray, expected: np.ndarray) -> None:
    assert found.dtype == expected.dtype
    assert found.tobytes() == expected.tobytes()


@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize("block", BLOCKS)
@pytest.mark.parametrize("name", list(CASES))
def test_kernel_matches_frozen_oracle(name: str, block: int, threads: int):
    rows, train, spans, frame = CASES[name]()
    spec = cast(FrameSpec, frame)
    with running(Runtime(distance_threads=threads)):
        found = nearest_from(rows, train, frame=spec, spans_from=spans, block=block)
        pair = nearest_two(rows, train, frame=spec, block=block)
    _same(found, oracle.nearest_from(rows, train, frame=frame, spans_from=spans, block=block))
    for ours, theirs in zip(
        pair, oracle.nearest_two(rows, train, frame=frame, block=block), strict=True
    ):
        _same(ours, theirs)


def test_distances_and_nndr_through_a_small_block(monkeypatch):
    # Missing values, ties and copies, over more rows than one block of 7 holds.
    rows, train = _uci(31, rows=40, train=40)
    rows = pd.concat(
        [_blank(rows, (NUMERIC,), slice(None, None, 6)), train.iloc[:5]], ignore_index=True
    )
    train = pd.concat([train, train.iloc[:3]], ignore_index=True)
    called: list[int] = []

    def kernel(block: int, use: Callable[..., tuple[np.ndarray, np.ndarray]]) -> Callable:
        def run(rows: pd.DataFrame, train: pd.DataFrame, *, frame: FrameSpec) -> tuple:
            called.append(block)
            return use(rows, train, frame=frame, block=block)

        return run

    monkeypatch.setattr(privacy, "nearest_two", kernel(oracle.BLOCK, oracle.nearest_two))
    expected = distances_and_nndr(rows, train, frame=UCI_FRAME)
    monkeypatch.setattr(privacy, "nearest_two", kernel(7, nearest_two))
    found = distances_and_nndr(rows, train, frame=UCI_FRAME)
    assert called == [oracle.BLOCK, 7]
    assert list(found) == list(expected)
    assert {m: float(v).hex() for m, v in found.items()} == {
        m: float(v).hex() for m, v in expected.items()
    }


@pytest.mark.parametrize(("block", "threads"), [(oracle.BLOCK, 1), (1, 3), (7, 2), (N, N + 2)])
@pytest.mark.parametrize("name", list(CASES))
def test_nearest_both_equals_the_two_oracle_calls_bitwise(name: str, block: int, threads: int):
    # The training rows are the case's reference; the added rows are its rows.
    added, train, _, frame = CASES[name]()
    with running(Runtime(distance_threads=threads)):
        found = nearest_both(train, added, frame=cast(FrameSpec, frame), block=block)
    expected = (
        oracle.nearest_from(train, added, frame=frame, spans_from=train, block=oracle.BLOCK),
        *oracle.nearest_two(added, train, frame=frame, block=oracle.BLOCK),
    )
    for ours, theirs in zip(found, expected, strict=True):
        _same(ours, theirs)


def test_nearest_both_needs_two_training_rows():
    rows, train = _uci(41)
    with pytest.raises(ValueError, match="two training rows"):
        nearest_both(train.iloc[:1], rows, frame=UCI_FRAME)


@pytest.mark.parametrize("reading", [distance_kernel.row_minima, distance_kernel.both_minima])
@pytest.mark.parametrize(
    ("block", "threads", "match"),
    [(0, 1, "block must be at least 1, not 0"), (1, 0, "threads must be at least 1, not 0")],
)
def test_a_block_or_thread_count_below_1_is_refused(
    reading: Callable[..., Any], block: int, threads: int, match: str
):
    rows, train = _uci(49)
    cols = distance_kernel.columns(UCI_FRAME, rows, train, train)
    with pytest.raises(ValueError, match=match):
        reading(cols, len(rows), len(train), block=block, threads=threads)


def test_no_data_rows_on_threads_read_empty_and_nan():
    rows, train = _uci(51)
    cols = distance_kernel.columns(UCI_FRAME, rows.iloc[:0], train, train)
    found = distance_kernel.row_minima(cols, 0, len(train), block=7, threads=3)
    assert found.shape == (0,)
    nearest, low, next_low = distance_kernel.both_minima(cols, 0, len(train), block=7, threads=3)
    assert nearest.shape == (0,)
    assert low.shape == next_low.shape == (len(train),)
    assert np.isnan(low).all()
    assert np.isnan(next_low).all()


def _counted(monkeypatch) -> dict[str, int]:
    """Count each call of the kernel's two readings of a whole matrix."""
    calls = {"both_minima": 0, "row_minima": 0}
    for name in calls:
        real = getattr(distance_kernel, name)

        def spy(*args, _name: str = name, _real: Callable = real, **kwargs):
            calls[_name] += 1
            return _real(*args, **kwargs)

        monkeypatch.setattr(distance_kernel, name, spy)
    return calls


def test_arm_measures_reads_the_training_matrix_once(monkeypatch):
    # Training rows by added rows once, for both attack and distances; test rows by added once.
    train, test = split(43)
    calls = _counted(monkeypatch)

    def measured(added: pd.DataFrame) -> dict:
        return arm_measures(
            added, train=train, test=test, cell=CELL, frame=UCI_FRAME, holdout=0, arm="smote"
        )

    measured(test.iloc[:20])
    assert calls == {"both_minima": 1, "row_minima": 1}
    measured(test.iloc[:0])
    assert calls == {"both_minima": 1, "row_minima": 1}


@pytest.mark.parametrize("repeat", range(20))
def test_threads_share_no_scratch(monkeypatch, repeat: int):
    # Six row blocks of 7 on 4 threads. The first 4 kernel calls, one per thread, meet on a
    # barrier before computing and after each column's gap, so every task writes each column
    # into its arrays while the others write theirs: a buffer two tasks share holds the last
    # writer's gaps when the others add it.
    rows, train = _uci(45 + repeat, rows=40, train=40)
    threads, block = 4, 7
    real = distance_kernel.block_distances
    lock, local = threading.Lock(), threading.local()
    meeting: dict[str, Any] = {}
    seen: list[int] = []

    def meet(data_rows: int) -> int:
        # The row blocks come from the side the call blocks over: `nearest_from`'s rows,
        # `nearest_two`'s training rows.
        parties = min(threads, -(-data_rows // block))
        meeting.update(parties=parties, barrier=threading.Barrier(parties, timeout=10))
        seen.clear()
        return parties

    def met(cols, a: int, b: int, c: int, e: int) -> np.ndarray:
        with lock:
            seen.append(threading.get_ident())
            local.meeting = len(seen) <= meeting["parties"]
        if local.meeting:
            meeting["barrier"].wait()
        try:
            return real(cols, a, b, c, e)
        finally:
            local.meeting = False

    for kind in (distance_kernel.Numeric, distance_kernel.Coded):

        def gap(self, *args, _real: Callable = kind.gap) -> None:
            _real(self, *args)
            if getattr(local, "meeting", False):
                meeting["barrier"].wait()

        monkeypatch.setattr(kind, "gap", gap)
    monkeypatch.setattr(distance_kernel, "block_distances", met)
    with running(Runtime(distance_threads=threads)):
        parties = meet(len(rows))
        found = nearest_from(rows, train, frame=UCI_FRAME, spans_from=train, block=block)
        assert len(set(seen)) == parties
        parties = meet(len(train))
        pair = nearest_two(rows, train, frame=UCI_FRAME, block=block)
    assert len(set(seen)) == parties
    _same(found, oracle.nearest_from(rows, train, frame=UCI_FRAME, spans_from=train))
    for ours, theirs in zip(pair, oracle.nearest_two(rows, train, frame=UCI_FRAME), strict=True):
        _same(ours, theirs)


def test_distances_nndr_arm_measures_and_exposure_through_a_small_block_and_threads(monkeypatch):
    # Missing values, ties and copies, over more rows than one block of 7 holds, on 3 threads.
    train, test = split(47)
    # The cell's axes read age, so a later measured column holds the missing values.
    train = _blank(train, (UCI_FRAME.numeric[1],), slice(None, None, 9))
    added = pd.concat([test.iloc[:30], train.iloc[:5], train.iloc[:2]], ignore_index=True)

    def read() -> tuple[dict, dict, np.ndarray]:
        return (
            distances_and_nndr(added, train, frame=UCI_FRAME),
            arm_measures(
                added, train=train, test=test, cell=CELL, frame=UCI_FRAME, holdout=0, arm="smote"
            ),
            exposure(test, added, train=train, frame=UCI_FRAME),
        )

    expected = read()
    for name in ("both_minima", "row_minima"):
        real = getattr(distance_kernel, name)

        def small(*args, _real: Callable = real, **kwargs):
            return _real(*args, **{**kwargs, "block": 7})

        monkeypatch.setattr(distance_kernel, name, small)
    with running(Runtime(distance_threads=3)):
        found = read()
    for ours, theirs in zip(found[:2], expected[:2], strict=True):
        assert list(ours) == list(theirs)
        assert {m: float(v).hex() for m, v in ours.items()} == {
            m: float(v).hex() for m, v in theirs.items()
        }
    _same(found[2], expected[2])
