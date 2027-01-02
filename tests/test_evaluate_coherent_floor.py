"""The coherent redraw under `bko-draw`'s donor floor: a thinned cell's rows are redrawn apart.

The draws read `tests/test_evaluate_draw_floor.py`'s planted split: `THIN` holds records 1 to 8,
`FULL` 40 and `EMPTY` none. No test scores, calls the API or reads `data/`.
"""

from __future__ import annotations

import logging
from typing import Any, Final

import numpy as np
import pandas as pd
import pytest

from bko.baselines.request import Request, Strata
from bko.datasets.uci import UCI_FRAME
from bko.evaluate import coherent
from bko.evaluate.coherent import coherent_draws, coherent_records, redraw_floor
from bko.evaluate.direct import WRAPPERS, DirectArm
from bko.evaluate.direct_arms import (
    CAPPED_ARM,
    COHERENT_ARM,
    COHERENT_ARMS,
    DIRECT_2_ARM,
    DIRECT_ARMS,
    DRAW_ARM,
    DRAW_FLOOR,
    DRAW_NOEXCLUSIVE_ARM,
    DRAW_NOFLOOR_ARM,
)
from bko.gaps.observe import Cell
from bko.generate.direct import Draw, sample
from bko.generate.draw_spec import DrawSpec
from tests._contradiction_fixtures import NAME, ontologies
from tests.test_evaluate_composite import ROWS
from tests.test_evaluate_draw_floor import (
    EMPTY,
    FLOORED,
    FREE_FIELDS,
    FULL,
    ROWS_ASKED,
    THIN,
    THIN_PATTERNS,
    TRAIN,
    _added,
    _cell,
    _draws,
    _train,
)
from tests.test_generate_direct import frame


THIN_IDS: Final = set(range(1, 9))
"""`THIN`'s records in `TRAIN`."""

DRAWN: Final = 60
"""The rows `_changed` draws of its cell."""

ALONE: Final = TRAIN.loc[sorted(THIN_IDS)]
"""`THIN`'s 8 records and no other."""

SOLE_LABEL: Final = TRAIN.drop(index=range(9, 49))
"""`TRAIN` less `FULL`: `THIN`'s 8 records are every record of label 1, beside 40 of label 0."""

SPARSE_IDS: Final = set(range(89, 95))
"""`EMPTY`'s records in `TWO_THIN`."""

TWO_THIN: Final = pd.concat(
    [
        TRAIN,
        frame(_cell(EMPTY, THIN_PATTERNS[:6], 88)).set_axis(
            pd.RangeIndex(89, 95, name="record_id")
        ),
    ]
)
"""`TRAIN` and 6 records of `EMPTY`: two cells under the floor, each label held outside them."""


def _request(quota: dict[Cell, int], seed: int = 0) -> Request:
    return Request(quota=quota, strata=Strata.CELL, seed=seed, frame=UCI_FRAME)


def _changed(
    cell: Cell, floor: int, train: pd.DataFrame = TRAIN, name: str = DRAW_ARM
) -> tuple[tuple[Draw, ...], list[Draw]]:
    """`name`'s `DRAWN` draws of `cell`, and them as the coherent redraw changes them at `floor`."""
    draws = _draws(train, DRAWN, name, cell)
    return draws, coherent_draws(
        train, _request({cell: DRAWN}), draws, fields=FREE_FIELDS, floor=floor
    )


def _free_donors(draws: list[Draw]) -> set[int]:
    return {draw.sources[name] for draw in draws for name in FREE_FIELDS}


def _free(draws: list[Draw]) -> list[dict[str, Any]]:
    return [{field: draw.record[field] for field in FREE_FIELDS} for draw in draws]


def _sampled(name: str, request: Request) -> list[Draw]:
    """The arm `name`'s draws of every cell of `request` from `TRAIN`, as its `DirectArm` draws."""
    drawn = sample(
        TRAIN,
        request.quota,
        rows=ROWS,
        ontologies=ontologies(),
        name=NAME,
        seed=request.seed,
        frame=UCI_FRAME,
        spec=DIRECT_ARMS[name],
        arm=name,
    )
    return [draw for draws in drawn.values() for draw in draws]


def _filled(name: str, request: Request, train: pd.DataFrame = TRAIN) -> pd.DataFrame:
    """The rows the arm `name` adds to `train` for `request`, wrapped as `run_direct` wraps it."""
    inner = DirectArm(
        ROWS, ontologies(), name=name, budget=3, sink=None, dataset=NAME, spec=DIRECT_ARMS[name]
    )
    return WRAPPERS[name](inner, FREE_FIELDS)(train, request).added


def _coherent_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [message for message in caplog.messages if message.startswith("perturb coherent ")]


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


def test_the_redraw_floor_is_the_floor_of_a_spec_with_no_cap() -> None:
    floored = {name for name in COHERENT_ARMS if redraw_floor(DIRECT_ARMS[name]) > 1}
    assert floored == {*FLOORED, DRAW_NOEXCLUSIVE_ARM} & set(COHERENT_ARMS)
    assert all(redraw_floor(DIRECT_ARMS[name]) == DRAW_FLOOR for name in floored)
    for name in (COHERENT_ARM, DIRECT_2_ARM, DRAW_NOFLOOR_ARM, CAPPED_ARM):
        assert redraw_floor(DIRECT_ARMS[name]) == 1
    assert redraw_floor(DrawSpec(min_donors=DRAW_FLOOR, reuse_cap=3)) == 1


def test_a_thinned_cells_redraw_names_no_cell_record_as_a_leaf_donor() -> None:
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
def test_each_floored_arm_redraws_its_thinned_cell_apart(name: str) -> None:
    """The arm's rows are its draws changed at its spec's floor, not at a floor of 1."""
    draws = _draws(TRAIN, DRAWN, name, THIN)
    request = _request({THIN: DRAWN})
    added = _added(name, THIN, rows=DRAWN)[list(FREE_FIELDS)].to_dict("records")
    for floor, same in ((DRAW_FLOOR, True), (1, False)):
        changed = coherent_draws(TRAIN, request, draws, fields=FREE_FIELDS, floor=floor)
        assert (_free(changed) == added) == same


def test_the_arm_redraws_each_row_at_its_own_cell() -> None:
    """`THIN` then `FULL` in one fill: `THIN`'s 7 rows are redrawn apart and `FULL`'s 8 are not."""
    request = _request({FULL: 8, THIN: 7})
    assert list(request.quota) == [THIN, FULL]
    draws = _sampled(DRAW_ARM, request)
    assert [draw.cell for draw in draws] == [THIN] * 7 + [FULL] * 8
    apart = coherent_draws(TRAIN, request, draws, fields=FREE_FIELDS, floor=DRAW_FLOOR)
    whole = coherent_draws(TRAIN, request, draws, fields=FREE_FIELDS)
    assert _filled(DRAW_ARM, request)[list(FREE_FIELDS)].to_dict("records") == _free(apart)
    assert apart[7:] == whole[7:]
    assert apart[:7] != whole[:7]
    assert not _free_donors(apart[:7]) & THIN_IDS


def test_two_cells_under_the_floor_are_each_redrawn_without_their_own_records_alone(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """`EMPTY` at 6 records and `THIN` at 8 in one fill: `apart_rows` is the sum of their rows."""
    caplog.set_level(logging.INFO)
    request = _request({FULL: 4, THIN: 7, EMPTY: 5}, seed=7)
    assert list(request.quota) == [EMPTY, THIN, FULL]
    everyone = set(TWO_THIN.index)
    assert (TWO_THIN.loc[sorted(SPARSE_IDS), "target"] == 0).all()
    assert len(everyone) == len(TRAIN) + len(SPARSE_IDS)
    calls = _Calls(monkeypatch)
    added = _filled(DRAW_ARM, request, TWO_THIN)
    assert len(added) == 16
    assert calls.trains == [everyone, everyone - SPARSE_IDS, everyone - THIN_IDS]
    assert calls.rows == [16, 5, 7]
    redraws = [seed for seed in calls.seeds if isinstance(seed, list) and seed[:2] == [7, 2]]
    assert redraws == [[7, 2], [7, 2, 1], [7, 2, 2]]
    assert _coherent_lines(caplog) == [
        "perturb coherent holdout=-1 arm=bko-draw rows=16 redraw_floor=20 apart_rows=12"
    ]


def test_an_arm_at_floor_1_redraws_no_cell_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _Calls(monkeypatch)
    for name in (DRAW_NOFLOOR_ARM, COHERENT_ARM):
        _added(name, THIN)
    assert calls.trains == [set(TRAIN.index)] * 2
    assert calls.seeds.count([0, 2]) == 2
    assert not any(isinstance(seed, list) and len(seed) == 3 for seed in calls.seeds)


def test_the_thinned_cells_trees_fit_without_it_at_its_place_in_the_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`EMPTY`, `THIN`, `FULL` in grid order at seed 7: all 15 rows, then `THIN`'s 7 at place 1.

    The third seed word is the place plus 1, and the first is the request's seed.
    """
    request = _request({FULL: 4, THIN: 7, EMPTY: 4}, seed=7)
    assert list(request.quota) == [EMPTY, THIN, FULL]
    draws = [
        draw for cell, rows in request.quota.items() for draw in _draws(TRAIN, rows, DRAW_ARM, cell)
    ]
    whole = coherent_draws(TRAIN, request, draws, fields=FREE_FIELDS)
    calls = _Calls(monkeypatch)
    apart = coherent_draws(TRAIN, request, draws, fields=FREE_FIELDS, floor=DRAW_FLOOR)
    assert calls.trains == [set(TRAIN.index), set(TRAIN.index) - THIN_IDS]
    assert calls.rows == [15, 7]
    assert calls.seeds == [[7, 2], [7, 2, 2]]
    assert apart[:4] == whole[:4], "an emptied cell keeps its bytes"
    assert apart[11:] == whole[11:], "a cell at or above the floor keeps its bytes"
    assert apart[4:11] != whole[4:11]
    assert not _free_donors(apart[4:11]) & THIN_IDS


@pytest.mark.parametrize("seed", [0, 7])
def test_the_first_cells_redraw_apart_reads_a_stream_of_its_own(
    seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A seed whose third word is 0 is the first redraw's generator, so place 0 reads word 1."""
    draws = _draws(TRAIN, DRAWN)
    calls = _Calls(monkeypatch)
    coherent_draws(
        TRAIN, _request({THIN: DRAWN}, seed), draws, fields=FREE_FIELDS, floor=DRAW_FLOOR
    )
    first, apart = calls.seeds
    assert (first, apart) == ([seed, 2], [seed, 2, 1])
    ours, theirs = (np.random.default_rng(words).random(8) for words in (apart, first))
    assert not (ours == theirs).any()


@pytest.mark.parametrize(("held", "apart"), [(19, True), (20, False)])
def test_the_floor_is_the_count_of_the_cells_records(
    held: int, apart: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    train = _train([(1, 0, 0)] * 5 + [(4, 0, 0)] * (held - 5))
    _, unfloored = _changed(THIN, 1, train)
    calls = _Calls(monkeypatch)
    _, floored = _changed(THIN, DRAW_FLOOR, train)
    assert len(calls.trains) == 1 + apart
    assert (floored != unfloored) == apart
    assert bool(_free_donors(floored) & set(range(1, held + 1))) == (not apart)


@pytest.mark.parametrize("cell", [EMPTY, FULL])
def test_an_emptied_cell_and_a_cell_above_the_floor_keep_their_bytes(
    cell: Cell, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, unfloored = _changed(cell, 1)
    calls = _Calls(monkeypatch)
    _, floored = _changed(cell, DRAW_FLOOR)
    assert floored == unfloored
    assert calls.trains == [set(TRAIN.index)]


@pytest.mark.parametrize("train", [ALONE, SOLE_LABEL], ids=["alone", "sole-label"])
def test_a_cell_no_other_record_shares_its_label_with_is_not_redrawn_apart(
    train: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The split less the cell would hold no record, or the other label's alone."""
    assert set(train.index[train["target"] == 1]) == THIN_IDS
    _, unfloored = _changed(THIN, 1, train)
    calls = _Calls(monkeypatch)
    _, floored = _changed(THIN, DRAW_FLOOR, train)
    assert floored == unfloored
    assert calls.trains == [set(train.index)]
    assert _free_donors(floored) & THIN_IDS


def test_a_thinned_cell_with_no_drawn_record_is_not_redrawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request({THIN: 5, FULL: 5})
    draws = _draws(TRAIN, 5, DRAW_ARM, FULL)
    whole = coherent_draws(TRAIN, request, draws, fields=FREE_FIELDS)
    calls = _Calls(monkeypatch)
    assert coherent_draws(TRAIN, request, draws, fields=FREE_FIELDS, floor=DRAW_FLOOR) == whole
    assert calls.rows == [5]


def test_a_frame_with_no_free_field_or_no_record_redraws_nothing_apart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    draws = _draws(TRAIN, 5)
    request = _request({THIN: 5})
    calls = _Calls(monkeypatch)
    assert coherent_draws(TRAIN, request, draws, fields=(), floor=DRAW_FLOOR) == list(draws)
    assert coherent_records(TRAIN, request, [], fields=FREE_FIELDS, floor=DRAW_FLOOR) == ([], [])
    assert len(calls.trains) == 2


def test_a_floored_redraw_refuses_records_with_no_cell_each() -> None:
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


def test_a_floored_arms_line_names_its_floor_and_the_rows_redrawn_apart(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Only an arm whose redraw floor is above 1 adds the tokens; `trace`'s re-run logs no line."""
    caplog.set_level(logging.INFO)
    for cell, apart in ((THIN, ROWS_ASKED), (EMPTY, 0), (FULL, 0)):
        caplog.clear()
        _added(DRAW_ARM, cell)
        assert _coherent_lines(caplog) == [
            f"perturb coherent holdout=-1 arm=bko-draw rows=24 redraw_floor=20 apart_rows={apart}"
        ]
    caplog.clear()
    _filled(DRAW_ARM, _request({FULL: 8, THIN: 7}))
    assert _coherent_lines(caplog) == [
        "perturb coherent holdout=-1 arm=bko-draw rows=15 redraw_floor=20 apart_rows=7"
    ]
    for name in (DRAW_NOFLOOR_ARM, COHERENT_ARM, DIRECT_2_ARM):
        caplog.clear()
        _added(name, THIN)
        assert _coherent_lines(caplog) == [f"perturb coherent holdout=-1 arm={name} rows=24"]
    caplog.clear()
    _changed(THIN, DRAW_FLOOR)
    assert _coherent_lines(caplog) == []
