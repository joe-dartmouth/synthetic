"""`bko-draw`'s core ablations: each arm's name and wrapper, the arm whose bytes it draws, and its
refusals.

Each arm is `bko-draw` with the part its name says switched off. The draws read
`tests/test_evaluate_composite.py`'s planted rows, whose frame has free fields, but `bko-draw-kb`'s,
which read `tests/_kb_fixtures.py`'s frame, which has none. No test scores, calls the API or reads
`data/`.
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
from tests.test_evaluate_composite import ROWS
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
) -> pd.DataFrame:
    """The rows the arm `name` adds, wrapped as `run_direct` wraps it."""
    arm: Any = DirectArm(
        rows,
        ontologies() if releases is None else releases,
        name=name,
        budget=3,
        sink=None,
        dataset=NAME,
        spec=DIRECT_ARMS[name],
    )
    if name in WRAPPERS:
        arm = WRAPPERS[name](arm, unmapped(rows, frame=frame))
    request = Request(quota=dict(quota), strata=Strata.CELL, seed=0, frame=frame)
    return arm(train, request).added


def _kb_added(name: str) -> pd.DataFrame:
    train = kb.kb_train([25, *range(30, 80, 3), 80], shift=1)
    return _added(name, kb.ROWS, kb.ONTOLOGIES, train, kb.QUOTA, kb.FRAME)


@pytest.mark.parametrize(
    ("name", "arm", "coherent"),
    [
        ("bko-draw-base", DRAW_BASE_ARM, False),
        ("bko-draw-nohier", DRAW_NOHIER_ARM, True),
        ("bko-draw-nocoherent", DRAW_NOCOHERENT_ARM, False),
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
    """Each arm draws its twin's rows, and not `bko-draw`'s.

    `bko-kb`'s pair reads the frame with no free field, since `kb_check` refuses one.
    """
    caplog.set_level(logging.INFO)
    added = _kb_added if arm == DRAW_KB_ARM else _added
    ours = digest(added(arm))
    assert ours == digest(added(twin))
    assert ours != digest(added(DRAW_ARM))
    if arm == DRAW_NOCOHERENT_ARM:
        hier = [m for m in caplog.messages if m.startswith("hier ")]
        assert [m.rpartition(" ")[2] for m in hier] == ["clamped=0"] * len(UNCLAMPED)


def test_the_coherent_change_moves_nothing_on_a_frame_with_no_free_field():
    """So E25 leaves `bko-draw-nocoherent`'s contrast out on Synthea and `diabetes-supported`."""
    assert unmapped(kb.ROWS, frame=kb.FRAME) == ()
    draw, direct = digest(_kb_added(DRAW_ARM)), digest(_kb_added(DIRECT_ARM))
    assert digest(_kb_added(DRAW_NOCOHERENT_ARM)) == draw
    assert digest(_kb_added(DRAW_NOHIER_ARM)) == direct
    assert draw != direct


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
    """Its other columns are `bko-nomap`'s, the arm that draws at its spec with no change."""
    ours, unchanged = _added(DRAW_NOMAP_ARM), _added("bko-nomap")
    kept = [column for column in unchanged.columns if column not in FREE]
    pd.testing.assert_frame_equal(ours[kept], unchanged[kept])
    assert (ours[list(FREE)] != unchanged[list(FREE)]).to_numpy().any()


def test_kb_refuses_a_free_field():
    with pytest.raises(ValueError, match="trestbps is a free field, which K gives no value"):
        _added(DRAW_KB_ARM)
