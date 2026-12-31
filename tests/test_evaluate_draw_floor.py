"""`bko-draw`'s donor floor: the bytes it moves, the cells it leaves alone and its fallback.

The draws read a planted split of four cells: `THIN` holds 8 records, so every pattern of it is
shown by fewer than `DRAW_FLOOR`; `FULL` holds 40, each pattern of each field group shown by 20;
`EMPTY` holds none, and its label group is the fourth cell's 40. No test scores, calls the API or
reads `data/`.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Mapping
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
from bko.generate.direct import Draw, sample
from bko.generate.donors import _pick_limited, _Tally
from bko.generate.errors import SamplingError
from tests._contradiction_fixtures import NAME, NARROW, YM1, YW0, YW1, ontologies
from tests._validate_fixtures import planted
from tests.test_evaluate_composite import ROWS
from tests.test_generate_direct import frame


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

FLOORED: Final = (DRAW_ARM, DRAW_NOHIER_ARM, DRAW_NOCOHERENT_ARM, DRAW_NOMAP_ARM, DRAW_LOGIC_ARM)
"""The arms that draw under `DRAW_FLOOR`."""


def _added(name: str, cell: Cell, train: pd.DataFrame = TRAIN, rows: int = ROWS_ASKED) -> Any:
    """The rows the arm `name` adds to `cell`, wrapped as `run_direct` wraps it."""
    arm: Any = DirectArm(
        ROWS, ontologies(), name=name, budget=3, sink=None, dataset=NAME, spec=DIRECT_ARMS[name]
    )
    if name in WRAPPERS:
        arm = WRAPPERS[name](arm, unmapped(ROWS, frame=UCI_FRAME))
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
"""Each arm's `digest` of its added rows per cell of `CELLS`, at seed 0, before `bko-draw` and its
ablations took the donor floor."""


def _draws(train: pd.DataFrame, rows: int, name: str = DRAW_ARM) -> tuple[Draw, ...]:
    """The arm `name`'s `rows` draws of `THIN` at seed 0, before any change to its free fields."""
    return sample(
        train,
        {THIN: rows},
        rows=ROWS,
        ontologies=ontologies(),
        name=NAME,
        seed=0,
        frame=UCI_FRAME,
        tag=(0, "gap"),
        spec=DIRECT_ARMS[name],
        arm=name,
    )[THIN]


def _limits(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [message for message in caplog.messages if message.startswith("limits ")]


def test_pre_floor_bytes_are_pinned():
    """The capped arms keep their bytes, and `bko-draw-nofloor` holds `bko-draw`'s."""
    assert set(PRE_FLOOR) == {*FLOORED, CAPPED_ARM, MICRO_ARM}
    assert _digests(CAPPED_ARM) == PRE_FLOOR[CAPPED_ARM]
    assert _digests(MICRO_ARM) == PRE_FLOOR[MICRO_ARM]
    assert _digests(DRAW_NOFLOOR_ARM) == PRE_FLOOR[DRAW_ARM]


def test_draw_floor_is_the_gap_threshold():
    assert DRAW_FLOOR is UNDERREPRESENTED_BELOW
    assert DRAW_FLOOR == 20
    assert RUNS["e25-thin"].experiment.threshold == DRAW_FLOOR
    floored = {name for name, spec in DIRECT_ARMS.items() if spec.min_donors == DRAW_FLOOR}
    assert floored == set(FLOORED)
    assert all(DIRECT_ARMS[name].reuse_cap is None for name in FLOORED)
    assert DIRECT_ARMS[DRAW_NOFLOOR_ARM].min_donors == 1


def test_floor_reads_no_cell_record_below_it():
    """The count showing the drawn pattern decides, not the cell's 25 records."""
    cell = set(range(1, 26))
    draws = _draws(WIDE, 200)
    narrow = [draw for draw in draws if NARROW in draw.concepts]
    rest = [draw for draw in draws if NARROW not in draw.concepts]
    assert narrow
    assert rest
    for draw in narrow:
        assert draw.sources["cp"] not in cell
        assert "cp" in draw.fallback
    assert {draw.sources["cp"] for draw in rest} <= cell - set(range(1, 6))
    assert {draw.sources["age"] for draw in draws} <= cell
    unfloored = [draw for draw in _draws(WIDE, 200, DRAW_NOFLOOR_ARM) if NARROW in draw.concepts]
    assert unfloored
    assert {draw.sources["cp"] for draw in unfloored} <= set(range(1, 6))


@pytest.mark.parametrize("name", FLOORED)
def test_floor_reads_no_record_of_a_cell_under_it(name):
    """`THIN` holds 8 records, so no unit of any floored arm is copied from one of them."""
    draws = _draws(TRAIN, ROWS_ASKED, name)
    assert all(source > 8 for draw in draws for source in draw.sources.values())
    unfloored = _draws(TRAIN, ROWS_ASKED, DRAW_NOFLOOR_ARM)
    assert any(source <= 8 for draw in unfloored for source in draw.sources.values())


def test_floor_keeps_the_cell_at_or_above_it():
    """Each pattern of `FULL` is shown by exactly `DRAW_FLOOR` records."""
    assert digest(_added(DRAW_ARM, FULL)) == digest(_added(DRAW_NOFLOOR_ARM, FULL))
    assert digest(_added(DRAW_ARM, FULL)) == PRE_FLOOR[DRAW_ARM]["full"]
    assert digest(_added(DRAW_ARM, THIN)) != PRE_FLOOR[DRAW_ARM]["thin"]
    for name in (DRAW_NOHIER_ARM, DRAW_NOCOHERENT_ARM):
        found = _digests(name)
        assert found["full"] == PRE_FLOOR[name]["full"]
        assert found["thin"] != PRE_FLOOR[name]["thin"]


@pytest.mark.parametrize("name", FLOORED)
def test_emptied_cell_is_nofloors_bytes(name):
    ours = digest(_added(name, EMPTY))
    assert ours == PRE_FLOOR[name]["empty"]
    if name == DRAW_ARM:
        assert ours == digest(_added(DRAW_NOFLOOR_ARM, EMPTY))


def test_floor_without_cap_falls_back_to_the_cell(caplog):
    """Record 1 alone shows `NARROW`, so a draw holding it reads the cell, and is counted."""
    caplog.set_level(logging.INFO)
    draws = _draws(SOLE, 200)
    narrow = [draw for draw in draws if NARROW in draw.concepts]
    assert narrow
    assert {draw.sources["cp"] for draw in narrow} == {1}
    assert not any("cp" in draw.fallback for draw in narrow)
    (line,) = _limits(caplog)
    assert re.fullmatch(
        r"limits holdout=0 fill=gap key=<55/female/1 floor_redirects=\d+ cap_skips=0"
        rf" cell_fallbacks={len(narrow)}",
        line,
    )
    redirects = int(line.partition("floor_redirects=")[2].split()[0])
    assert redirects > len(narrow)
    assert len(_added(DRAW_ARM, THIN, SOLE, 200)) == 200
    caplog.clear()
    _draws(TRAIN, ROWS_ASKED)
    (line,) = _limits(caplog)
    assert line.endswith(" cell_fallbacks=0")


def test_capped_arms_still_refuse_there(caplog):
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
    caplog.set_level(logging.INFO)
    for name in (CAPPED_ARM, MICRO_ARM):
        caplog.clear()
        _draws(TRAIN, ROWS_ASKED, name)
        (line,) = _limits(caplog)
        assert re.fullmatch(
            r"limits holdout=0 fill=gap key=<55/female/1 floor_redirects=\d+ cap_skips=\d+", line
        )


@pytest.mark.parametrize("name", [DRAW_NOMAP_ARM, DRAW_LOGIC_ARM])
def test_floor_applies_to_nomap_and_logic(name):
    found = _digests(name)
    assert found["thin"] != PRE_FLOOR[name]["thin"]
    assert found["empty"] == PRE_FLOOR[name]["empty"]
    assert found["full"] == PRE_FLOOR[name]["full"]
