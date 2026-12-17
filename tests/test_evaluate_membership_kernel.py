"""The match attack's scores return the frozen oracle's bytes, chunk boundaries included.

`tests/_distance_oracle.py` holds `match_scores` as commit cf26f5c2f does; each case's scores
must equal it through `tobytes()` as int64, with the chunk cut to 3 records on both sides so
small cases cross it, through the one-hot product, the equality path and both at once.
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

ONE_HOT_CODES = donor_attacks.ONE_HOT_CODES
"""Read once, so a case's size holds while a test moves the module's value."""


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


def _shared_codes(count: int) -> Case:
    # Column "h" shares `count` codes; the records add 3 values the rows lack, the rows 2 others.
    records, added = _drawn(count + 3, 6), _drawn(count + 2, 7)
    records["h"] = np.r_[np.arange(count), -1, -2, -3][::-1]
    added["h"] = np.r_[np.arange(count), count, count + 1]
    added.loc[[0, 5], "a"] = records.loc[[count + 2, 9], "a"].to_numpy()
    return records, added, (*UNITS, ("h",), ("a", "h"))


def _many_units() -> Case:
    # 2049 matching singletons: a float16 count rounds 2049 to 2048.
    names = [f"u{k}" for k in range(2049)]
    records = pd.DataFrame(np.zeros((2, len(names)), dtype=np.int64), columns=names)
    return records, records.iloc[:1], tuple((name,) for name in names)


CASES: dict[str, Callable[[], Case]] = {
    "nan-codes": _nan_codes,
    "none-codes": _none_codes,
    "multi-field-unit": _multi_field_unit,
    **{f"records-{n}": _sized(n, 4) for n in (1, 2, 3, 4, 6, 7)},
    "no-added": _sized(5, 0),
    "no-records": _sized(0, 4),
    "at-one-hot-codes": lambda: _shared_codes(ONE_HOT_CODES),
    "above-one-hot-codes": lambda: _shared_codes(ONE_HOT_CODES + 1),
    "many-units": _many_units,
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


@pytest.mark.parametrize("codes", [0, 10**9])
@pytest.mark.parametrize("name", list(CASES))
def test_one_hot_and_compare_paths_agree(name: str, codes: int, monkeypatch):
    monkeypatch.setattr(donor_attacks, "ONE_HOT_CODES", codes)
    monkeypatch.setattr(donor_attacks, "CHUNK", 3)
    monkeypatch.setattr(oracle, "CHUNK", 3)
    records, added, units = CASES[name]()
    found = match_scores(records, added, units)
    assert found.dtype == np.int64
    assert found.tobytes() == oracle.match_scores(records, added, units).tobytes()


def test_a_chunks_product_and_one_hot_block_stay_within_the_equalities_bytes():
    # Today's chunk takes CHUNK x added x 9 bytes: int64 sums and a boolean comparison.
    added, codes = 10, 1000
    rows = donor_attacks.chunk_rows(added, codes, compared=False)
    assert rows * (added + codes) * 4 <= donor_attacks.CHUNK * added * 9
    assert (rows + 1) * (added + codes) * 4 > donor_attacks.CHUNK * added * 9
    both = donor_attacks.chunk_rows(added, codes, compared=True)
    assert both * ((added + codes) * 4 + added * 9) <= donor_attacks.CHUNK * added * 9
    assert donor_attacks.chunk_rows(added, 0, compared=True) == donor_attacks.CHUNK
    assert donor_attacks.chunk_rows(1, 10**6, compared=False) == 1
