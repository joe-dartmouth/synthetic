"""`bko-draw`'s core ablations: each arm's name and wrapper, the arm whose bytes it draws, and its
refusals.

Each arm is `bko-draw` with the part its name says switched off. The draws read
`tests/test_evaluate_composite.py`'s planted rows, whose frame has free fields, but `bko-draw-kb`'s,
which read `tests/_kb_fixtures.py`'s frame, which has none. The planted split's cells of 6 records
lie under the donor floor, and `TENFOLD`'s lie at or above it. No test scores, calls the API or
reads `data/`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any, Final

import pandas as pd
import pytest

from bko.baselines.request import Request, Strata
from bko.datasets.frames import FrameSpec
from bko.datasets.uci import UCI_FRAME
from bko.evaluate import direct
from bko.evaluate.data import digest
from bko.evaluate.direct import WRAPPERS, DirectArm, run_direct
from bko.evaluate.direct_arms import (
    COHERENT_ARMS,
    DIRECT_ARM,
    DIRECT_ARMS,
    DRAW_ARM,
    DRAW_BASE_ARM,
    DRAW_KB_ARM,
    DRAW_LOGIC_ARM,
    DRAW_NOCOHERENT_ARM,
    DRAW_NOEXCLUSIVE_ARM,
    DRAW_NOFLOOR_ARM,
    DRAW_NOHIER_ARM,
    DRAW_NOMAP_ARM,
)
from bko.evaluate.guided import Knowledge
from bko.evaluate.holdout_candidates import CandidateFile, Origin
from bko.evaluate.perturb import unmapped
from bko.gaps.observe import Cell
from bko.ontology.schema import FieldMapping
from bko.ontology.terms import Ontology
from tests import _kb_fixtures as kb
from tests._contradiction_fixtures import NAME, OM1, YM1, YW0, YW1, ontologies, plant
from tests._evaluate_fixtures import GRADED_DATA
from tests.test_evaluate_composite import ROWS, TENFOLD
from tests.test_evaluate_direct import SMALL_G2
from tests.test_generate_any_narrow import BROAD, HAND, HAND_ROWS, SEVERAL


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

PLANTED: Final = plant("narrow-without-broad").frame

UNCLAMPED: Final[Mapping[Cell, int]] = {YM1: 300, OM1: 300, YW0: 300}
"""The planted cells whose conditional `bko-hier-w` does not clamp and `bko-draw` does not cap."""

FREE: Final = ("trestbps", "chol", "fbs", "thalach", "oldpeak", "slope", "ca", "thal")
"""The UCI columns `ROWS` leave free, in frame order."""


def _added(
    name: str,
    rows: Sequence[FieldMapping] = ROWS,
    releases: Mapping[str, Ontology] | None = None,
    train: pd.DataFrame = PLANTED,
    quota: Mapping[Cell, int] = UNCLAMPED,
    frame: FrameSpec = UCI_FRAME,
    wrapped: bool = True,
) -> pd.DataFrame:
    """The rows the arm `name` adds, wrapped as `run_direct` wraps it unless `wrapped` is false."""
    arm: Any = DirectArm(
        rows,
        ontologies() if releases is None else releases,
        name=name,
        budget=3,
        sink=None,
        dataset=NAME,
        spec=DIRECT_ARMS[name],
    )
    if wrapped and name in WRAPPERS:
        arm = WRAPPERS[name](arm, unmapped(rows, frame=frame))
    request = Request(quota=dict(quota), strata=Strata.CELL, seed=0, frame=frame)
    return arm(train, request).added


KB_TRAIN: Final = kb.kb_train([25, *range(30, 80, 3), 80], shift=1)
"""The no-free-field frame's toy split, whose cells lie under the donor floor."""


def _twentyfold() -> pd.DataFrame:
    data = pd.concat([KB_TRAIN] * 20, ignore_index=True)
    data.index = pd.RangeIndex(1, len(data) + 1, name=KB_TRAIN.index.name)
    return data


KB_TWENTYFOLD: Final = _twentyfold()
"""`KB_TRAIN` twenty times over, ids from 1: each pattern a cell shows, 20 or more records show."""


def _kb_added(name: str, wrapped: bool = True, train: pd.DataFrame = KB_TRAIN) -> pd.DataFrame:
    return _added(name, kb.ROWS, kb.ONTOLOGIES, train, kb.QUOTA, kb.FRAME, wrapped)


@pytest.mark.parametrize(
    ("name", "arm", "coherent"),
    [
        ("bko-draw-base", DRAW_BASE_ARM, False),
        ("bko-draw-nohier", DRAW_NOHIER_ARM, True),
        ("bko-draw-nocoherent", DRAW_NOCOHERENT_ARM, False),
        ("bko-draw-nofloor", DRAW_NOFLOOR_ARM, True),
        ("bko-draw-noexclusive", DRAW_NOEXCLUSIVE_ARM, True),
        ("bko-draw-nomap", DRAW_NOMAP_ARM, True),
        ("bko-draw-logic", DRAW_LOGIC_ARM, True),
        ("bko-draw-kb", DRAW_KB_ARM, False),
    ],
)
def test_each_core_arm_holds_its_name_and_wrapper(name, arm, coherent):
    """`tests/test_evaluate_logic_only.py` holds each arm's spec."""
    assert arm == name
    assert (name in COHERENT_ARMS) == (name in WRAPPERS) == coherent


@pytest.mark.parametrize(
    ("arm", "twin"),
    [
        ("bko-draw-base", "bko-direct"),
        ("bko-draw-nohier", "bko-coherent"),
        ("bko-draw-nocoherent", "bko-hier-w"),
        ("bko-draw-kb", "bko-kb"),
    ],
)
def test_twin_bytes(arm, twin, caplog):
    """Each arm draws its twin's rows where the floor redirects no pick, and not `bko-draw`'s.

    `bko-kb`'s pair reads the frame with no free field, since `kb_check` refuses one.
    """
    caplog.set_level(logging.INFO)
    if arm == DRAW_KB_ARM:
        ours = digest(_kb_added(arm))
        assert ours == digest(_kb_added(twin))
        assert ours != digest(_kb_added(DRAW_ARM))
        return
    ours = digest(_added(arm, train=TENFOLD))
    assert ours == digest(_added(twin, train=TENFOLD))
    assert ours != digest(_added(DRAW_ARM, train=TENFOLD))
    if arm == DRAW_NOCOHERENT_ARM:
        hier = [m for m in caplog.messages if m.startswith("hier ")]
        assert [m.rpartition(" ")[2] for m in hier] == ["clamped=0"] * len(UNCLAMPED)


@pytest.mark.parametrize(
    ("arm", "twin", "floored"),
    [
        ("bko-draw-base", "bko-direct", False),
        ("bko-draw-nohier", "bko-coherent", True),
        ("bko-draw-nocoherent", "bko-hier-w", True),
    ],
)
def test_twin_bytes_under_the_floor(arm: str, twin: str, floored: bool) -> None:
    """On the planted split's cells of 6 records, a floored arm leaves its twin's rows."""
    assert (digest(_added(arm)) != digest(_added(twin))) == floored
    assert (DIRECT_ARMS[arm].min_donors > 1) == floored


def test_nofloor_is_bko_draw_where_the_floor_redirects_no_pick() -> None:
    assert digest(_added(DRAW_NOFLOOR_ARM, train=TENFOLD)) == digest(
        _added(DRAW_ARM, train=TENFOLD)
    )
    assert digest(_added(DRAW_NOFLOOR_ARM)) != digest(_added(DRAW_ARM))


def test_noexclusive_is_bko_draw_on_rows_with_no_exclusive_field() -> None:
    """`tests/test_generate_exclusive.py` holds the rows on which the two differ."""
    for train in (PLANTED, TENFOLD):
        assert digest(_added(DRAW_NOEXCLUSIVE_ARM, train=train)) == digest(
            _added(DRAW_ARM, train=train)
        )


def test_the_coherent_change_moves_nothing_on_a_frame_with_no_free_field():
    """So E25 leaves `bko-draw-nocoherent`'s contrast out on Synthea and `diabetes-supported`."""
    assert unmapped(kb.ROWS, frame=kb.FRAME) == ()
    draw, direct = digest(_kb_added(DRAW_ARM)), digest(_kb_added(DIRECT_ARM))
    assert digest(_kb_added(DRAW_NOCOHERENT_ARM)) == draw
    assert digest(_kb_added(DRAW_NOHIER_ARM)) == digest(_kb_added(DRAW_NOHIER_ARM, wrapped=False))
    assert digest(_kb_added(DRAW_NOHIER_ARM)) != direct, "the toy cells lie under the floor"
    assert draw != direct


def test_nohier_is_bko_directs_bytes_with_no_free_field_and_no_pick_under_the_floor() -> None:
    """With nothing to redraw and no pick redirected, only the hierarchy draw is left to differ."""
    direct = digest(_kb_added(DIRECT_ARM, train=KB_TWENTYFOLD))
    assert digest(_kb_added(DRAW_NOHIER_ARM, train=KB_TWENTYFOLD)) == direct
    assert digest(_kb_added("bko-coherent", train=KB_TWENTYFOLD)) == direct
    assert digest(_kb_added(DRAW_ARM, train=KB_TWENTYFOLD)) != direct
    assert digest(_kb_added(DRAW_NOFLOOR_ARM, train=KB_TWENTYFOLD)) == digest(
        _kb_added(DRAW_ARM, train=KB_TWENTYFOLD)
    )


def test_nocoherent_draws_where_hier_w_refuses():
    """`HAND_ROWS`' broad concept is over two narrow ones."""
    with pytest.raises(ValueError, match=f"{BROAD} each hold more than one narrow concept"):
        _added("bko-hier-w", HAND_ROWS, SEVERAL, HAND, {YW1: 50})
    assert len(_added(DRAW_NOCOHERENT_ARM, HAND_ROWS, SEVERAL, HAND, {YW1: 50})) == 50


def test_nomap_and_logic_differ_from_draw():
    """In the mapped fields, not only in the free fields redrawn over them."""
    mapped = ["restecg", "cp", "exang"]
    draw, nomap, logic = (
        digest(_added(name)[mapped]) for name in (DRAW_ARM, DRAW_NOMAP_ARM, DRAW_LOGIC_ARM)
    )
    assert len({draw, nomap, logic}) == 3


def test_nomap_redraws_the_same_fields_as_draw(tmp_path, monkeypatch):
    """As `run_direct` builds each arm: over the frame's mapping rows, which its spec ignores."""
    built: dict[str, Any] = {}

    def capture(_records: object, _experiment: object, arms: Mapping[str, Any], **_: Any) -> list:
        built.update(arms)
        return []

    monkeypatch.setattr(direct, "run", capture)
    names = (DRAW_ARM, DRAW_NOMAP_ARM)
    path = tmp_path / "candidates.jsonl"
    with CandidateFile(path, Origin("toy", GRADED_DATA, {}), None) as sink:
        run_direct(
            PLANTED,
            SMALL_G2,
            {},
            Knowledge(NAME, ontologies(), (), ROWS),
            names=names,
            sink=sink,
            models={},
            frame=UCI_FRAME,
        )
    assert {name: built[name].fields for name in names} == dict.fromkeys(names, FREE)


def test_nomaps_change_moves_the_unmapped_fields_alone():
    """Its other columns are `bko-nomap`'s, the arm that draws at its spec less the floor with no
    change, where the floor redirects no pick."""
    ours, unchanged = _added(DRAW_NOMAP_ARM, train=TENFOLD), _added("bko-nomap", train=TENFOLD)
    kept = [column for column in unchanged.columns if column not in FREE]
    pd.testing.assert_frame_equal(ours[kept], unchanged[kept])
    assert (ours[list(FREE)] != unchanged[list(FREE)]).to_numpy().any()


def test_under_the_floor_nomaps_other_columns_are_its_own_draws() -> None:
    """On the planted split's cells of 6 records they leave `bko-nomap`'s."""
    ours, unchanged = _added(DRAW_NOMAP_ARM), _added(DRAW_NOMAP_ARM, wrapped=False)
    kept = [column for column in unchanged.columns if column not in FREE]
    pd.testing.assert_frame_equal(ours[kept], unchanged[kept])
    assert (ours[list(FREE)] != unchanged[list(FREE)]).to_numpy().any()
    assert digest(unchanged[kept]) != digest(_added("bko-nomap")[kept])


def test_kb_refuses_a_free_field():
    with pytest.raises(ValueError, match="trestbps is a free field, which K gives no value"):
        _added(DRAW_KB_ARM)
