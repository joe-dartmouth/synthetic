"""The coherent redraw under `bko-draw`'s donor floor: a thinned cell's rows are redrawn apart.

The draws read `tests/test_evaluate_draw_floor.py`'s planted split: `THIN` holds records 1 to 8,
`FULL` 40 and `EMPTY` none. No test scores, calls the API or reads `data/`.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np
import pandas as pd
import pytest

from bko.baselines.request import Request, Strata
from bko.datasets.uci import UCI_FRAME
from bko.evaluate import coherent
from bko.evaluate.coherent import coherent_draws, coherent_records, redraw_floor
from bko.evaluate.direct_arms import (
    CAPPED_ARM,
    COHERENT_ARM,
    COHERENT_ARMS,
    DIRECT_2_ARM,
    DIRECT_ARMS,
    DRAW_ARM,
    DRAW_FLOOR,
    DRAW_NOFLOOR_ARM,
)
from bko.gaps.observe import Cell
from bko.generate.direct import Draw
from bko.generate.draw_spec import DrawSpec
from tests.test_evaluate_draw_floor import (
    EMPTY,
    FLOORED,
    FREE_FIELDS,
    FULL,
    THIN,
    TRAIN,
    _added,
    _draws,
    _train,
)


THIN_IDS: Final = set(range(1, 9))
"""`THIN`'s records in `TRAIN`."""

ROWS: Final = 60


def _request(quota: dict[Cell, int]) -> Request:
    return Request(quota=quota, strata=Strata.CELL, seed=0, frame=UCI_FRAME)


def _changed(
    cell: Cell, floor: int, train: pd.DataFrame = TRAIN, name: str = DRAW_ARM
) -> tuple[tuple[Draw, ...], list[Draw]]:
    """`name`'s `ROWS` draws of `cell`, and them as the coherent redraw changes them at `floor`."""
    draws = _draws(train, ROWS, name, cell)
    return draws, coherent_draws(
        train, _request({cell: ROWS}), draws, fields=FREE_FIELDS, floor=floor
    )


def _free_donors(draws: list[Draw]) -> set[int]:
    return {draw.sources[name] for draw in draws for name in FREE_FIELDS}


class _Calls:
    """`conditional_cart`, keeping each call's training ids, row count and generator seed."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.trains: list[set[int]] = []
        self.rows: list[int] = []
        self.seeds: list[Any] = []
        real_cart, real_rng = coherent.conditional_cart, np.random.default_rng

        def cart(train: pd.DataFrame, drawn: pd.DataFrame, **kwargs: Any) -> Any:
            self.trains.append(set(train.index))
            self.rows.append(len(drawn))
            return real_cart(train, drawn, **kwargs)

        def rng(seed: Any = None) -> np.random.Generator:
            self.seeds.append(seed)
            return real_rng(seed)

        monkeypatch.setattr(coherent, "conditional_cart", cart)
        monkeypatch.setattr(coherent.np.random, "default_rng", rng)


def test_the_redraw_floor_is_the_floor_of_a_spec_with_no_cap():
    floored = {name for name in COHERENT_ARMS if redraw_floor(DIRECT_ARMS[name]) > 1}
    assert floored == set(FLOORED) & set(COHERENT_ARMS)
    assert all(redraw_floor(DIRECT_ARMS[name]) == DRAW_FLOOR for name in floored)
    for name in (COHERENT_ARM, DIRECT_2_ARM, DRAW_NOFLOOR_ARM, CAPPED_ARM):
        assert redraw_floor(DIRECT_ARMS[name]) == 1
    assert redraw_floor(DrawSpec(min_donors=DRAW_FLOOR, reuse_cap=3)) == 1


def test_a_thinned_cells_redraw_names_no_cell_record_as_a_leaf_donor():
    """`THIN` keeps 8 records: under the floor no free value is one of theirs."""
    draws, floored = _changed(THIN, DRAW_FLOOR)
    _, unfloored = _changed(THIN, 1)
    assert _free_donors(unfloored) & THIN_IDS, "with no floor the cell's records are leaf donors"
    assert not _free_donors(floored) & THIN_IDS
    for old, new in zip(draws, floored, strict=True):
        for name in FREE_FIELDS:
            assert new.record[name] == TRAIN.loc[new.sources[name], name]
        kept = [name for name in old.record if name not in FREE_FIELDS]
        assert [new.record[name] for name in kept] == [old.record[name] for name in kept]
        assert {k: v for k, v in new.sources.items() if k not in FREE_FIELDS} == {
            k: v for k, v in old.sources.items() if k not in FREE_FIELDS
        }
    assert {draw.sources["age"] for draw in floored} & THIN_IDS, "the draw's union still reads it"


@pytest.mark.parametrize("name", sorted(set(FLOORED) & set(COHERENT_ARMS)))
def test_each_floored_arm_redraws_its_thinned_cell_apart(name):
    """The arm's rows are its draws changed at its spec's floor, not at a floor of 1."""
    draws = _draws(TRAIN, ROWS, name, THIN)
    request = _request({THIN: ROWS})
    added = _added(name, THIN, rows=ROWS)[list(FREE_FIELDS)].to_dict("records")
    for floor, same in ((DRAW_FLOOR, True), (1, False)):
        changed = coherent_draws(TRAIN, request, draws, fields=FREE_FIELDS, floor=floor)
        ours = [{field: draw.record[field] for field in FREE_FIELDS} for draw in changed]
        assert (ours == added) == same


def test_an_arm_at_floor_1_redraws_no_cell_apart(monkeypatch):
    calls = _Calls(monkeypatch)
    for name in (DRAW_NOFLOOR_ARM, COHERENT_ARM):
        _added(name, THIN)
    assert calls.trains == [set(TRAIN.index)] * 2
    assert calls.seeds.count([0, 2]) == 2
    assert not any(isinstance(seed, list) and len(seed) == 3 for seed in calls.seeds)


def test_the_thinned_cells_trees_fit_without_it_at_its_place_in_the_quota(monkeypatch):
    """`EMPTY`, `THIN`, `FULL` in grid order: all 15 rows redrawn, then `THIN`'s 7 at place 1."""
    request = _request({FULL: 4, THIN: 7, EMPTY: 4})
    assert list(request.quota) == [EMPTY, THIN, FULL]
    draws = [
        draw for cell, rows in request.quota.items() for draw in _draws(TRAIN, rows, DRAW_ARM, cell)
    ]
    whole = coherent_draws(TRAIN, request, draws, fields=FREE_FIELDS)
    calls = _Calls(monkeypatch)
    apart = coherent_draws(TRAIN, request, draws, fields=FREE_FIELDS, floor=DRAW_FLOOR)
    assert calls.trains == [set(TRAIN.index), set(TRAIN.index) - THIN_IDS]
    assert calls.rows == [15, 7]
    assert calls.seeds == [[0, 2], [0, 2, 1]]
    assert apart[:4] == whole[:4], "an emptied cell keeps its bytes"
    assert apart[11:] == whole[11:], "a cell at or above the floor keeps its bytes"
    assert apart[4:11] != whole[4:11]
    assert not _free_donors(apart[4:11]) & THIN_IDS


@pytest.mark.parametrize(("held", "apart"), [(19, True), (20, False)])
def test_the_floor_is_the_count_of_the_cells_records(held, apart, monkeypatch):
    train = _train([(1, 0, 0)] * 5 + [(4, 0, 0)] * (held - 5))
    _, unfloored = _changed(THIN, 1, train)
    calls = _Calls(monkeypatch)
    _, floored = _changed(THIN, DRAW_FLOOR, train)
    assert len(calls.trains) == 1 + apart
    assert (floored != unfloored) == apart
    assert bool(_free_donors(floored) & set(range(1, held + 1))) == (not apart)


@pytest.mark.parametrize("cell", [EMPTY, FULL])
def test_an_emptied_cell_and_a_cell_above_the_floor_keep_their_bytes(cell, monkeypatch):
    _, unfloored = _changed(cell, 1)
    calls = _Calls(monkeypatch)
    _, floored = _changed(cell, DRAW_FLOOR)
    assert floored == unfloored
    assert calls.trains == [set(TRAIN.index)]


def test_a_cell_holding_every_training_record_is_not_redrawn_apart(monkeypatch):
    alone = TRAIN.loc[sorted(THIN_IDS)]
    _, unfloored = _changed(THIN, 1, alone)
    calls = _Calls(monkeypatch)
    _, floored = _changed(THIN, DRAW_FLOOR, alone)
    assert floored == unfloored
    assert calls.trains == [THIN_IDS]


def test_a_frame_with_no_free_field_or_no_record_redraws_nothing_apart(monkeypatch):
    draws = _draws(TRAIN, 5)
    request = _request({THIN: 5})
    calls = _Calls(monkeypatch)
    assert coherent_draws(TRAIN, request, draws, fields=(), floor=DRAW_FLOOR) == list(draws)
    assert coherent_records(TRAIN, request, [], fields=FREE_FIELDS, floor=DRAW_FLOOR) == ([], [])
    assert len(calls.trains) == 2


def test_a_floored_redraw_refuses_records_with_no_cell_each():
    records = [dict(draw.record) for draw in _draws(TRAIN, 5)]
    with pytest.raises(ValueError, match=r"^4 cells for 5 records under a floor of 20$"):
        coherent_records(
            TRAIN,
            _request({THIN: 5}),
            records,
            fields=FREE_FIELDS,
            cells=[THIN] * 4,
            floor=DRAW_FLOOR,
        )
    plain = coherent_records(TRAIN, _request({THIN: 5}), records, fields=FREE_FIELDS)
    assert len(plain[0]) == 5
