"""The distance kernel returns the frozen oracle's bytes on every edge case and every block size.

`tests/_distance_oracle.py` holds the kernel as commit cf26f5c2f does; each case's `nearest_from`
and both `nearest_two` arrays must equal it through `tobytes()`, NaN payloads included, so a
faster kernel moves no distance by one bit.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest

import tests._distance_oracle as oracle
from bko.datasets.frames import FrameSpec
from bko.datasets.uci import UCI_FRAME
from bko.evaluate import privacy
from bko.evaluate.privacy import distances_and_nndr, nearest_from, nearest_two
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


@pytest.mark.parametrize("block", BLOCKS)
@pytest.mark.parametrize("name", list(CASES))
def test_kernel_matches_frozen_oracle(name: str, block: int):
    rows, train, spans, frame = CASES[name]()
    spec = cast(FrameSpec, frame)
    found = nearest_from(rows, train, frame=spec, spans_from=spans, block=block)
    expected = oracle.nearest_from(rows, train, frame=frame, spans_from=spans, block=block)
    assert found.dtype == expected.dtype
    assert found.tobytes() == expected.tobytes()
    for ours, theirs in zip(
        nearest_two(rows, train, frame=spec, block=block),
        oracle.nearest_two(rows, train, frame=frame, block=block),
        strict=True,
    ):
        assert ours.dtype == theirs.dtype
        assert ours.tobytes() == theirs.tobytes()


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
