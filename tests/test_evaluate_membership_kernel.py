"""The match attack's scores return the frozen oracle's bytes, chunk boundaries included.

`tests/_distance_oracle.py` holds `match_scores` as commit cf26f5c2f does; each case's scores
must equal it through `tobytes()` as int64, with the chunk cut to 3 records on both sides so
small cases cross it.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

import tests._distance_oracle as oracle
from bko.evaluate import donor_attacks
from bko.evaluate.donor_attacks import match_scores


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

FIELDS = ("a", "b", "c", "d", "e", "f", "g")

Case = tuple[pd.DataFrame, pd.DataFrame, tuple[tuple[str, ...], ...]]
"""Records, added rows and the units."""

UNITS: tuple[tuple[str, ...], ...] = (("a",), ("b", "c"), ("d", "e", "f", "g"))
"""A singleton, a pair and a wide joint-code group."""


def _drawn(count: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({name: rng.integers(0, 3, count) for name in FIELDS})


def _sized(records: int, added: int) -> Callable[[], Case]:
    def case() -> Case:
        theirs = _drawn(added, seed=records * 10 + added)
        ours = pd.concat([theirs.iloc[:2], _drawn(records, seed=records)], ignore_index=True)
        return ours.iloc[:records], theirs, UNITS

    return case


def _nan_codes() -> Case:
    records, added = _drawn(8, 1).astype(float), _drawn(5, 2).astype(float)
    records.loc[::2, ["a", "c", "e"]] = np.nan
    added.loc[::3, ["a", "c", "e"]] = np.nan
    return records, added, UNITS


def _none_codes() -> Case:
    rng = np.random.default_rng(3)

    def drawn(count: int) -> pd.DataFrame:
        values = np.array(["x", "y", None], dtype=object)
        return pd.DataFrame({name: rng.choice(values, count) for name in FIELDS}, dtype=object)

    return drawn(9), drawn(6), UNITS


def _multi_field_unit() -> Case:
    records, added = _drawn(7, 4), _drawn(4, 5)
    added.loc[0] = records.loc[3]
    return records, added, (FIELDS,)


CASES: dict[str, Callable[[], Case]] = {
    "nan-codes": _nan_codes,
    "none-codes": _none_codes,
    "multi-field-unit": _multi_field_unit,
    **{f"records-{n}": _sized(n, 4) for n in (1, 2, 3, 4, 6, 7)},
    "no-added": _sized(5, 0),
    "no-records": _sized(0, 4),
}


@pytest.mark.parametrize("name", list(CASES))
def test_match_scores_equal_oracle(name: str, monkeypatch):
    monkeypatch.setattr(donor_attacks, "CHUNK", 3)
    monkeypatch.setattr(oracle, "CHUNK", 3)
    records, added, units = CASES[name]()
    found = match_scores(records, added, units)
    expected = oracle.match_scores(records, added, units)
    assert found.dtype == np.int64
    assert expected.dtype == np.int64
    assert found.tobytes() == expected.tobytes()
