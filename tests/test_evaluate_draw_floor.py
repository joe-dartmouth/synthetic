"""`bko-draw`'s donor floor: the bytes it moves, the cells it leaves alone and the pool it reads.

The draws read a planted split of four cells: `THIN` holds 8 records, so every pattern of it is
shown by fewer than `DRAW_FLOOR`; `FULL` holds 40, each pattern of each field group shown by 20;
`EMPTY` holds none, and its label group is the fourth cell's 40. No test scores, calls the API or
reads `data/`.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np
import pandas as pd
import pytest

from bko.baselines.errors import BaselineError
from bko.baselines.request import Request, Strata
from bko.datasets.cells import UNDERREPRESENTED_BELOW
from bko.datasets.uci import UCI_FRAME
from bko.evaluate.data import digest
from bko.evaluate.direct import WRAPPERS, DirectArm
from bko.evaluate.direct_arms import (
    CAPPED_ARM,
    DIRECT_ARMS,
    DRAW_ARM,
    DRAW_BASE_ARM,
    DRAW_FLOOR,
    DRAW_LOGIC_ARM,
    DRAW_NOCOHERENT_ARM,
    DRAW_NOFLOOR_ARM,
    DRAW_NOHIER_ARM,
    DRAW_NOMAP_ARM,
    MICRO_ARM,
)
from bko.evaluate.named_runs import RUNS
from bko.evaluate.perturb import unmapped
from bko.gaps.observe import Cell
from bko.generate import donors
from bko.generate.direct import Draw, sample
from bko.generate.donors import _pick_limited, _Source, _Tally
from bko.generate.draw_spec import DEFAULT_SPEC, DrawSpec
from bko.generate.errors import SamplingError
from bko.generate.tree import column_trees
from bko.ontology.schema import FieldMapping
from tests._contradiction_fixtures import NAME, NARROW, YM1, YW0, YW1, ontologies
from tests._validate_fixtures import planted
from tests.test_evaluate_composite import ROWS
from tests.test_generate_direct import FIELD_MAPPINGS, LABEL_1_TWO_PATTERNS, ONTOLOGIES, frame
from tests.test_generate_tree import CP_ROWS


THIN: Final[Cell] = YW1
FULL: Final[Cell] = YM1
EMPTY: Final[Cell] = YW0
YM0: Final[Cell] = ("<55", "male", 0)

CELLS: Final[Mapping[str, Cell]] = {"thin": THIN, "empty": EMPTY, "full": FULL}

ROWS_ASKED: Final = 24
"""The rows each fill asks of its one cell: few enough that `bko-capped`'s cap of 1 refuses none."""


def _cell(cell: Cell, patterns: list[tuple[int, int, int]], start: int) -> list[dict[str, object]]:
    """One record per `(cp, exang, restecg)` of `patterns` in `cell`, its other values by index.

    `start` numbers the records across cells, so no two cells hold the same free values.
    """
    records = []
    for index, (cp, exang, restecg) in enumerate(patterns, start=start):
        records.append(
            planted(
                age=30 + index % 25,
                sex=int(cell[1] == "male"),
                target=int(cell[2]),
                cp=cp,
                exang=exang,
                restecg=restecg,
                trestbps=100 + index,
                chol=180 + 2 * index,
                fbs=index % 2,
                thalach=110 + index,
                oldpeak=(index % 40) / 10,
                slope=1 + index % 3,
                ca=index % 4,
                thal=(3, 6, 7)[index % 3],
            )
        )
    return records


HALVES: Final = [(1 if i % 2 == 0 else 4, (i // 2) % 2, (i // 4) % 2) for i in range(40)]
"""Forty patterns: `cp` 1, `exang` 1 and `restecg` 1 each on exactly 20 of them."""

THIN_PATTERNS: Final = [
    *((1, 1, 1), (1, 1, 0), (1, 0, 1), (1, 0, 0), (1, 0, 1)),
    *((4, 1, 0), (4, 0, 1), (4, 0, 0)),
]
"""Eight patterns: `cp` 1 on 5 of them."""


type Patterns = list[tuple[int, int, int]]


def _train(thin: Patterns = THIN_PATTERNS, full: Patterns = HALVES) -> pd.DataFrame:
    """`THIN`'s records first, ids from 1, then `FULL`'s 40 and `YM0`'s 40."""
    records = _cell(THIN, thin, 0)
    records += _cell(FULL, full, len(records))
    records += _cell(YM0, HALVES, len(records))
    return frame(records)


TRAIN: Final = _train()

WIDE: Final = _train([(1, 0, 0)] * 5 + [(4, 0, 0)] * 20)
"""`THIN` at 25 records, above the floor: 5 show `NARROW` and 20 do not."""

SOLE: Final = _train([(1, 0, 0)] + [(4, 0, 0)] * 4, [(4, exang, ecg) for _, exang, ecg in HALVES])
"""`THIN` at 5 records, one of them the only record of its label group that shows `NARROW`."""

NINETEEN: Final = [(source, {"x": float(source)}) for source in range(1, 20)]
"""A cell's 19 records showing a pattern: one fewer than `DRAW_FLOOR`."""

OUTSIDER: Final = (99, {"x": 99.0})
"""The one record of the label group outside the cell that shows the pattern."""

FLOORED: Final = (DRAW_ARM, DRAW_NOHIER_ARM, DRAW_NOCOHERENT_ARM, DRAW_NOMAP_ARM, DRAW_LOGIC_ARM)
"""The arms that draw under `DRAW_FLOOR`."""

FREE_FIELDS: Final = unmapped(ROWS, frame=UCI_FRAME)
"""The fields no row of `ROWS` reads, each its own unit."""


def _added(
    name: str,
    cell: Cell,
    train: pd.DataFrame = TRAIN,
    rows: int = ROWS_ASKED,
    *,
    mapped: Sequence[FieldMapping] = ROWS,
) -> pd.DataFrame:
    """The rows the arm `name` adds to `cell` under `mapped`, wrapped as `run_direct` wraps it."""
    arm: Any = DirectArm(
        mapped, ontologies(), name=name, budget=3, sink=None, dataset=NAME, spec=DIRECT_ARMS[name]
    )
    if name in WRAPPERS:
        arm = WRAPPERS[name](arm, unmapped(mapped, frame=UCI_FRAME))
    request = Request(quota={cell: rows}, strata=Strata.CELL, seed=0, frame=UCI_FRAME)
    return arm(train, request).added


def _digests(name: str) -> dict[str, str]:
    return {kind: digest(_added(name, cell)) for kind, cell in CELLS.items()}


PRE_FLOOR: Final[Mapping[str, Mapping[str, str]]] = {
    "bko-draw": {
        "thin": "dfe6e840afbf4372a1d169020ea5b51d4db9d786a38bcd0d7c67b5cd4eafc2c5",
        "empty": "097980191a4375b691cce719409c48c0b9cccb12a8aedc67e896f0cc68d230be",
        "full": "6c928e8bd8c0ef2eb40b6842504f1eff513256b81b51b9842969907183eb4ae3",
    },
    "bko-draw-nohier": {
        "thin": "f54b2e64411607b6692ae45b0551250def12d1445d3110513e576e142500a537",
        "empty": "1764e5c9b31b6af3a77b987b9025d30270560ff7a05c545dcfa07b6e6169f027",
        "full": "ab3f5f63062727ab98a8247bd099d3b6b4ecbd222e998774ad1283f22f4e34ce",
    },
    "bko-draw-nocoherent": {
        "thin": "eeea9168cdaa92f18d5b7942b1b7e5c9eacc7bc33870c8b8fc4c3363e1fe92f5",
        "empty": "9f22971c76ec0907e4a0d0a28712ef6236073b14e2da870af8daf23ca27c32f2",
        "full": "75e1e81055c285233b1f7aea07e6643ccb626ede34b3e4ac9964955ad1c30eb3",
    },
    "bko-draw-nomap": {
        "thin": "4fa266c50168b5772829a396f14497bd2a7eff9f36b3c31dc8f22ac3c7d41413",
        "empty": "0aff482169d46edce8ec97c9bed9dc54edbd1655d367a5870c36d5a2f6923be9",
        "full": "b13caf538dcc7ad0dd3e7f84708788aa0fd79dde1faa4ed88ffbb4bb06e61a31",
    },
    "bko-draw-logic": {
        "thin": "45abbb775d834b20c582ea3f6a6c2d8bab79dddc7f46008319d45c7b10d04587",
        "empty": "ca5c5d1d3fc84f8c758d75f1923d54c8869c04941778e32be8d532e3db2e3960",
        "full": "95e00ad2757e293f8ee65c56facb0bc7c29b58da8fc0d89bc1c226ab85610c37",
    },
    "bko-capped": {
        "thin": "9685a7259593e9e482762d1b9d1b4e2babd69f4e8af0715aa011dfed44aea41c",
        "empty": "c4ac309420c19757483c35d52c2f040f326078645a24ee84b7da2e2b3b371b52",
        "full": "179d76469ab6c0641a8ac1e2fc2eaabc06ae1c5a3c1493467a2b78bd653ee2fd",
    },
    "bko-micro": {
        "thin": "6fa1e9cae1a9fd14e5c92345227d1a1854c5ce8e35d35af71259a2a87d8f4375",
        "empty": "5c41545dbdfd5ef366669eefa26aacd61c5f19bf2c8315c8c9ef661b13eb0031",
        "full": "6ae10dfbe0ae6cdb46ee9910b34c16fe190c9b4895a4890f330bc78fcc225944",
    },
}
"""Each arm's `digest` of its added rows per cell of `CELLS`, at seed 0, with its spec's
`min_donors` at 1; the capped arms' are their own specs'."""

FLOORED_THIN: Final[Mapping[str, str]] = {
    "bko-draw": "293876544ef6132cff0aca4b87d4b874ed09c5777e74ad441c1346272ffcad03",
    "bko-draw-nohier": "c8aba7810e5fa3920876ab85f0d274f7609c201fdff35cf1d8d4fad7b3cb2139",
    "bko-draw-nocoherent": "485354756ca6ff9b72a01faaf14ff7ce45c44e7408dd5a876da0971421ecd096",
    "bko-draw-nomap": "5b70c01305c3de36505be34038d74dfd4a437d7f34608ce818de850e21b6fca3",
    "bko-draw-logic": "e4c860b8f1ddb100f1479d2fed7a713052c10115f5008a66fafe70f69ffc6ad8",
}
"""Each floored arm's `digest` of its added rows in `THIN`, at seed 0, under `DRAW_FLOOR`: the
union pick, and for the arms that redraw their free fields the redraw apart."""


def _draws(
    train: pd.DataFrame, rows: int, name: str = DRAW_ARM, cell: Cell = THIN
) -> tuple[Draw, ...]:
    """The arm `name`'s `rows` draws of `cell` at seed 0, before any change to its free fields."""
    return sample(
        train,
        {cell: rows},
        rows=ROWS,
        ontologies=ontologies(),
        name=NAME,
        seed=0,
        frame=UCI_FRAME,
        tag=(0, "gap"),
        spec=DIRECT_ARMS[name],
        arm=name,
    )[cell]


def _mapped(train: pd.DataFrame, spec: DrawSpec) -> tuple[Draw, ...]:
    """200 draws of `THIN` at `spec` under UCI's own mapping rows, whose `cp` and `exang` group."""
    return sample(
        train,
        {THIN: 200},
        rows=FIELD_MAPPINGS,
        ontologies=ONTOLOGIES,
        name=NAME,
        seed=0,
        frame=UCI_FRAME,
        tag=(0, "gap"),
        spec=spec,
    )[THIN]


def _limits(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [message for message in caplog.messages if message.startswith("limits ")]


def test_pre_floor_bytes_are_pinned() -> None:
    """The capped arms keep their bytes, and `bko-draw-nofloor` holds `bko-draw`'s."""
    assert set(PRE_FLOOR) == {*FLOORED, CAPPED_ARM, MICRO_ARM}
    assert _digests(CAPPED_ARM) == PRE_FLOOR[CAPPED_ARM]
    assert _digests(MICRO_ARM) == PRE_FLOOR[MICRO_ARM]
    assert _digests(DRAW_NOFLOOR_ARM) == PRE_FLOOR[DRAW_ARM]


def test_floored_thin_bytes_are_pinned() -> None:
    assert set(FLOORED_THIN) == set(FLOORED)
    for name in FLOORED:
        assert digest(_added(name, THIN)) == FLOORED_THIN[name]
        assert FLOORED_THIN[name] != PRE_FLOOR[name]["thin"]


def test_draw_floor_is_the_gap_threshold() -> None:
    assert DRAW_FLOOR is UNDERREPRESENTED_BELOW
    assert DRAW_FLOOR == 20
    assert RUNS["e25-thin"].experiment.threshold == DRAW_FLOOR
    floored = {name for name, spec in DIRECT_ARMS.items() if spec.min_donors == DRAW_FLOOR}
    assert floored == set(FLOORED)
    assert all(DIRECT_ARMS[name].reuse_cap is None for name in FLOORED)
    assert DIRECT_ARMS[DRAW_NOFLOOR_ARM].min_donors == 1


def test_floor_reads_the_label_group_below_it() -> None:
    """The count showing the drawn pattern decides, not the cell's 25 records."""
    cell = set(range(1, 26))
    shows = set(range(1, 6))
    outside = {26 + i for i, (cp, _, _) in enumerate(HALVES) if cp == 1}
    draws = _draws(WIDE, 400)
    narrow = [draw for draw in draws if NARROW in draw.concepts]
    rest = [draw for draw in draws if NARROW not in draw.concepts]
    assert narrow
    assert rest
    read = Counter(draw.sources["cp"] for draw in narrow)
    assert set(read) == shows | outside, "5 cell records and 20 outside show `NARROW`"
    for draw in narrow:
        assert ("cp" in draw.fallback) == (draw.sources["cp"] not in cell)
    assert {draw.sources["cp"] for draw in rest} <= cell - shows
    assert {draw.sources["age"] for draw in draws} <= cell
    unfloored = [draw for draw in _draws(WIDE, 400, DRAW_NOFLOOR_ARM) if NARROW in draw.concepts]
    assert unfloored
    assert {draw.sources["cp"] for draw in unfloored} <= shows


@pytest.mark.parametrize("name", FLOORED)
def test_floor_reads_the_cell_and_its_label_group_under_it(name: str) -> None:
    """`THIN` holds 8 records, so each floored arm's `age` comes from all 48 of its band."""
    draws = _draws(TRAIN, 400, name)
    ages = {draw.sources["age"] for draw in draws}
    assert ages & set(range(1, 9))
    assert ages - set(range(1, 9))
    assert ages <= set(range(1, 49))
    for draw in draws:
        assert ("age" in draw.fallback) == (draw.sources["age"] > 8)
    unfloored = _draws(TRAIN, 400, DRAW_NOFLOOR_ARM)
    assert {draw.sources["age"] for draw in unfloored} <= set(range(1, 9))


class _Bounds:
    """A generator stand-in that keeps each `integers` bound and answers the last place."""

    def __init__(self) -> None:
        self.bounds: list[int] = []

    def integers(self, high: int) -> int:
        self.bounds.append(high)
        return high - 1


def _floored(
    own: Sequence[_Source], other: Sequence[_Source], rng: Any, tally: _Tally | None = None
) -> tuple[_Source, bool]:
    """`_pick_limited` at `DRAW_FLOOR` with no cap."""
    return _pick_limited(
        THIN, ("x",), own, other, rng, floor=DRAW_FLOOR, cap=None, used=Counter(), tally=tally
    )


def test_one_outside_donor_joins_the_cells_nineteen() -> None:
    """The floor never narrows a pick to fewer donors than the cell holds."""
    label_group = [*NINETEEN, OUTSIDER]
    rng = np.random.default_rng(0)
    tally = _Tally()
    picks = [_floored(NINETEEN, label_group, rng, tally) for _ in range(2000)]
    read = Counter(source for (source, _), _ in picks)
    assert set(read) == set(range(1, 20)) | {99}
    assert 60 <= read[99] <= 140, "one donor of 20, not every pick"
    assert all(fell == (source == 99) for (source, _), fell in picks)
    assert (tally.redirects, tally.cells, tally.skips) == (2000, 2000 - read[99], 0)
    bounds = _Bounds()
    assert _floored(NINETEEN, label_group, bounds) == (OUTSIDER, True)
    assert bounds.bounds == [20], "each cell record weighs once"


def test_the_union_is_not_taken_at_or_above_the_floor() -> None:
    twenty = [*NINETEEN, (20, {"x": 20.0})]
    label_group = [*twenty, OUTSIDER]
    bounds, tally = _Bounds(), _Tally()
    assert _floored(twenty, label_group, bounds, tally) == (twenty[-1], False)
    assert bounds.bounds == [20]
    assert (tally.redirects, tally.cells) == (0, 0)
    rng = np.random.default_rng(0)
    assert {_floored(twenty, label_group, rng)[0][0] for _ in range(500)} == set(range(1, 21))


def test_an_emptied_cell_reads_its_label_group_and_two_empty_pools_refuse() -> None:
    tally = _Tally()
    assert _floored([], [OUTSIDER], _Bounds(), tally) == (OUTSIDER, True)
    assert (tally.redirects, tally.cells) == (0, 0)
    says = "<55/female/1 cannot draw x: no matching donor is left at min_donors=20 reuse_cap=None"
    with pytest.raises(SamplingError, match=f"^{says}$"):
        _floored([], [], np.random.default_rng(0))


def test_every_units_label_group_pool_holds_each_cell_record_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The union's premise: `age`, each field group, each free field, a widened and a tree pick."""
    seen: list[tuple[tuple[str, ...], list[int], list[int]]] = []

    def spy(
        cell: Cell,
        fields: tuple[str, ...],
        own: Sequence[_Source],
        other: Sequence[_Source],
        rng: np.random.Generator,
        **limits: Any,
    ) -> tuple[_Source, bool]:
        seen.append((fields, [source for source, _ in own], [source for source, _ in other]))
        return _pick_limited(cell, fields, own, other, rng, **limits)

    monkeypatch.setattr(donors, "_pick_limited", spy)
    _draws(TRAIN, 60)
    _draws(TRAIN, 60, DRAW_NOMAP_ARM)
    _mapped(frame(LABEL_1_TWO_PATTERNS), DrawSpec(min_donors=DRAW_FLOOR))
    before = len(seen)
    assert set(column_trees(CP_ROWS, UCI_FRAME, ONTOLOGIES)) == {"cp"}
    sample(
        TRAIN,
        {THIN: 60},
        rows=CP_ROWS,
        ontologies=ONTOLOGIES,
        name=NAME,
        seed=0,
        frame=UCI_FRAME,
        spec=DrawSpec(tree=True, min_donors=DRAW_FLOOR),
    )
    leaves = [(own, other) for fields, own, other in seen[before:] if fields == ("cp",)]
    assert len(leaves) == 60, "one tree pick per draw"
    assert any(own and set(other) - set(own) for own, other in leaves)
    units = {fields for fields, _, _ in seen}
    assert {("age",), ("cp",), ("exang",), ("restecg",), ("chol",), ("cp", "exang")} <= units
    assert any(not own and other for _, own, other in seen), "a widened pick has no cell pool"
    for fields, own, other in seen:
        assert len(set(other)) == len(other), fields
        assert len(set(own)) == len(own), fields
        assert set(own) <= set(other), fields


def test_floor_keeps_the_cell_at_or_above_it() -> None:
    """Each pattern of `FULL` is shown by exactly `DRAW_FLOOR` records."""
    assert digest(_added(DRAW_ARM, FULL)) == digest(_added(DRAW_NOFLOOR_ARM, FULL))
    assert digest(_added(DRAW_ARM, FULL)) == PRE_FLOOR[DRAW_ARM]["full"]
    assert digest(_added(DRAW_ARM, THIN)) != PRE_FLOOR[DRAW_ARM]["thin"]
    for name in (DRAW_NOHIER_ARM, DRAW_NOCOHERENT_ARM):
        found = _digests(name)
        assert found["full"] == PRE_FLOOR[name]["full"]
        assert found["thin"] != PRE_FLOOR[name]["thin"]


@pytest.mark.parametrize("name", FLOORED)
def test_emptied_cell_is_nofloors_bytes(name: str) -> None:
    ours = digest(_added(name, EMPTY))
    assert ours == PRE_FLOOR[name]["empty"]
    if name == DRAW_ARM:
        assert ours == digest(_added(DRAW_NOFLOOR_ARM, EMPTY))


def test_nocoherent_is_the_base_draw_where_no_pair_is_kept_and_the_cell_is_emptied() -> None:
    """The premise of `bko.evaluate.runs_confirmatory._NO_PAIR`.

    With no kept pair the floor is all `bko-draw-nocoherent` adds to `bko-draw-base`, and it
    changes no pick of an emptied cell. A kept pair, or a thinned cell, parts the two.
    """
    unpaired = (ROWS[0], ROWS[2])
    ours, base = (
        {
            (pairs, kind): digest(_added(name, CELLS[kind], mapped=mapped))
            for pairs, mapped in (("none", unpaired), ("kept", ROWS))
            for kind in ("empty", "thin")
        }
        for name in (DRAW_NOCOHERENT_ARM, DRAW_BASE_ARM)
    )
    assert {key for key in ours if ours[key] == base[key]} == {("none", "empty")}


def test_floor_draws_a_pattern_only_the_cell_shows(caplog: pytest.LogCaptureFixture) -> None:
    """Record 1 alone shows `NARROW`: a draw holding it reads record 1, as with no floor."""
    caplog.set_level(logging.INFO)
    draws = _draws(SOLE, 200)
    narrow = [draw for draw in draws if NARROW in draw.concepts]
    assert narrow
    assert {draw.sources["cp"] for draw in narrow} == {1}
    assert not any("cp" in draw.fallback for draw in narrow)
    (record,) = [record for record in caplog.records if record.message.startswith("limits ")]
    assert record.name == "bko.generate.direct"
    found = re.fullmatch(
        r"limits holdout=0 fill=gap key=<55/female/1 floor_redirects=(\d+) cap_skips=0"
        r" cell_picks=(\d+)",
        record.message,
    )
    assert found
    redirects, cell_picks = int(found[1]), int(found[2])
    assert not any(draw.widened for draw in draws)
    units = [("age",), ("cp",), ("exang",), ("restecg",), *((name,) for name in FREE_FIELDS)]
    assert {name for unit in units for name in unit} == set(draws[0].sources)
    shown = sum((draw.record["exang"] == 0) + (draw.record["restecg"] == 0) for draw in draws)
    assert redirects == len(draws) * (len(units) - 2) + shown, "`THIN` shows no other pattern"
    assert cell_picks == sum(draw.sources[unit[0]] <= 5 for draw in draws for unit in units)
    assert len(narrow) < cell_picks < redirects
    assert len(_added(DRAW_ARM, THIN, SOLE, 200)) == 200


def test_a_floor_of_1_writes_no_cell_picks(caplog: pytest.LogCaptureFixture) -> None:
    """Only a floor above 1 with no cap adds the token: a spec that averages alone has no such."""
    caplog.set_level(logging.INFO)
    sample(
        TRAIN,
        {FULL: ROWS_ASKED},
        rows=ROWS,
        ontologies=ontologies(),
        name=NAME,
        seed=0,
        frame=UCI_FRAME,
        tag=(0, "gap"),
        spec=DrawSpec(microaggregate=3),
    )
    (line,) = _limits(caplog)
    assert re.fullmatch(
        r"limits holdout=0 fill=gap key=<55/male/1 floor_redirects=\d+ cap_skips=0", line
    )


def test_a_widened_pick_under_the_floor_reads_the_nearest_pool(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The label group is the cell's 10 records, so the floored draw is the unlimited draw."""
    caplog.set_level(logging.INFO)
    train = frame(LABEL_1_TWO_PATTERNS)
    floored = _mapped(train, DrawSpec(min_donors=DRAW_FLOOR))
    (line,) = _limits(caplog)
    near = [draw for draw in floored if draw.widened]
    assert near
    assert all(draw.widened == {"cp": "nearest", "exang": "nearest"} for draw in near)
    assert {draw.sources["cp"] for draw in near} <= set(range(1, 11))
    assert all({"cp", "exang"} <= draw.fallback for draw in near)
    found = re.fullmatch(r".* floor_redirects=(\d+) cap_skips=0 cell_picks=(\d+)", line)
    assert found
    assert found[1] == found[2], "every redirect reads a cell record: no other record exists"
    assert int(found[1]) > 0
    assert floored == _mapped(train, DEFAULT_SPEC)


def test_capped_arms_still_refuse_there(caplog: pytest.LogCaptureFixture) -> None:
    """A cap keeps the refusal, and its `limits` line."""
    says = "<55/female/1 cannot draw cp: no matching donor is left at min_donors=2 reuse_cap=1"
    with pytest.raises(BaselineError, match=f"^{says}$"):
        _added(CAPPED_ARM, THIN, SOLE, 40)
    one = [(1, {"x": 1.0})]
    capped, floored = _Tally(), _Tally()
    rng = np.random.default_rng(0)
    with pytest.raises(SamplingError, match="no matching donor is left at min_donors=2"):
        _pick_limited(THIN, ("x",), one, one, rng, floor=2, cap=1, used=Counter(), tally=capped)
    assert capped.cells == 0
    picked = _pick_limited(
        THIN, ("x",), one, one, rng, floor=2, cap=None, used=Counter(), tally=floored
    )
    assert picked == (one[0], False)
    assert (floored.redirects, floored.cells) == (1, 1)
    barred = [*NINETEEN, OUTSIDER]
    for _ in range(50):
        chosen, fell = _pick_limited(
            THIN, ("x",), NINETEEN, barred, rng, floor=DRAW_FLOOR, cap=3, used=Counter()
        )
        assert (chosen, fell) == (OUTSIDER, True), "a cap keeps the cell's records out"
    caplog.set_level(logging.INFO)
    for name in (CAPPED_ARM, MICRO_ARM):
        caplog.clear()
        _draws(TRAIN, ROWS_ASKED, name)
        (line,) = _limits(caplog)
        assert re.fullmatch(
            r"limits holdout=0 fill=gap key=<55/female/1 floor_redirects=\d+ cap_skips=\d+", line
        )


@pytest.mark.parametrize("name", [DRAW_NOMAP_ARM, DRAW_LOGIC_ARM])
def test_floor_applies_to_nomap_and_logic(name: str) -> None:
    found = _digests(name)
    assert found["thin"] != PRE_FLOOR[name]["thin"]
    assert found["empty"] == PRE_FLOOR[name]["empty"]
    assert found["full"] == PRE_FLOOR[name]["full"]
