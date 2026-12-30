"""`bko-draw`'s donor floor: the bytes it moves, the cells it leaves alone and its fallback.

The draws read a planted split of four cells: `THIN` holds 8 records, so every pattern of it is
shown by fewer than `DIRECT_FLOOR`; `FULL` holds 40, each pattern of each field group shown by 20;
`EMPTY` holds none, and its label group is the fourth cell's 40. No test scores, calls the API or
reads `data/`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

import pandas as pd

from bko.baselines.request import Request, Strata
from bko.datasets.uci import UCI_FRAME
from bko.evaluate.data import digest
from bko.evaluate.direct import WRAPPERS, DirectArm
from bko.evaluate.direct_arms import DIRECT_ARMS
from bko.evaluate.perturb import unmapped
from bko.gaps.observe import Cell
from tests._contradiction_fixtures import NAME, YM1, YW0, YW1, ontologies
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


def _train(thin: list[tuple[int, int, int]] = THIN_PATTERNS) -> pd.DataFrame:
    """`THIN`'s records first, ids from 1, then `FULL`'s 40 and `YM0`'s 40."""
    records = _cell(THIN, thin, 0)
    records += _cell(FULL, HALVES, len(records))
    records += _cell(YM0, HALVES, len(records))
    return frame(records)


TRAIN: Final = _train()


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


def test_pre_floor_bytes_are_pinned():
    arms = (
        *("bko-draw", "bko-draw-nohier", "bko-draw-nocoherent", "bko-draw-nomap"),
        *("bko-draw-logic", "bko-capped", "bko-micro"),
    )
    assert {name: _digests(name) for name in arms} == PRE_FLOOR
