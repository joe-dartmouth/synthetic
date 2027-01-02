"""`bko-draw`: its fallback, its bytes beside `bko-direct-2`'s, its log line and every reader.

The fixture draws read `tests/_contradiction_fixtures.py`'s planted `is_a` pair, whose cells of 6
records lie under the donor floor, `tests/test_evaluate_composite.py`'s `TENFOLD`, whose cells
lie at or above it, and the hand cell of `tests/test_generate_any_narrow.py`; the reader tests score
one toy run per world and read every arm of `DIRECT_ARMS` back from it, with no API call and no
read of `data/`.
"""

from __future__ import annotations

import dataclasses
import inspect
import io
import json
import logging
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from functools import cache
from pathlib import Path
from typing import Any, Final

import pandas as pd
import pytest

from bko.baselines.request import Request, Strata
from bko.datasets.cells import cell_keys
from bko.datasets.split import split
from bko.datasets.uci import UCI_FRAME
from bko.evaluate.__main__ import main
from bko.evaluate.attribution import CHANGED_CLASS, PERTURBATION_ARMS, Attribution
from bko.evaluate.coherent import CoherentArm
from bko.evaluate.context import Context
from bko.evaluate.data import Data, Dataset, digest, load
from bko.evaluate.direct import WRAPPERS, DirectArm
from bko.evaluate.direct_arms import (
    COHERENT_ARM,
    COHERENT_ARMS,
    DIRECT_2_ARM,
    DIRECT_ARM,
    DIRECT_ARMS,
    DRAW_ARM,
    DRAW_FLOOR,
    DRAW_KB_ARM,
    DRAW_LOGIC_ARM,
    DRAW_NOCOHERENT_ARM,
    DRAW_NOEXCLUSIVE_ARM,
    DRAW_NOFLOOR_ARM,
    DRAW_NOHIER_ARM,
    DRAW_NOMAP_ARM,
    HIER_0_ARM,
    HIER_CLOSED_ARM,
    HIER_W_ARM,
    KB_ARM,
    LOGIC_ARM,
    NOMAP_ARM,
)
from bko.evaluate.donor_attacks import donor_counts, match_groups
from bko.evaluate.experiment import Experiment, gap_request
from bko.evaluate.named_runs import NamedRun
from bko.evaluate.perturb import unmapped
from bko.evaluate.prepare import prepared
from bko.evaluate.redraw import redraw
from bko.evaluate.run_context import named as named_run
from bko.evaluate.run_folder import read_folder
from bko.evaluate.shared import rebuilt
from bko.evaluate.trace_lines import select
from bko.gaps.observe import Cell, cell_key
from bko.gaps.scope import load_scope
from bko.generate import absent_sets
from bko.generate.direct import plan_hierarchy, sample
from bko.generate.draw_spec import DEFAULT_SPEC, DrawSpec
from bko.generate.draws import Draw
from bko.generate.messages import SETTINGS
from bko.generate.presence import Presence
from bko.ontology.schema import AtLeast, FieldMapping
from bko.ontology.terms import Ontology, Term
from tests import test_evaluate_synthea as synthea
from tests import test_evaluate_tree as tree
from tests._contradiction_fixtures import (
    BASE_ROWS,
    BROAD,
    NAME,
    NARROW,
    OM1,
    OUTER,
    YM1,
    YW0,
    YW1,
    ontologies,
    plant,
    row,
)
from tests._diabetes_fixtures import pin
from tests._gaps_fixtures import ANGINA, STENOSIS
from tests._ontology_fixtures import RoutingOpener
from tests._synthea_frame_fixtures import write_population
from tests.test_evaluate_coherent import _every_unit
from tests.test_evaluate_composite import ROWS, TENFOLD
from tests.test_evaluate_direct import SMALL_G2, g2_context, refused_before_any_arm_fits
from tests.test_evaluate_hierarchy import HIER_RUN, MONDO, PAIRS, _context
from tests.test_evaluate_trace import _scored
from tests.test_generate_any_narrow import BROAD as HAND_BROAD
from tests.test_generate_any_narrow import (
    HAND,
    HAND_ROWS,
    N1,
    N2,
    SEVERAL,
    train_of,
)


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

PLANTED: Final = plant("narrow-without-broad").frame

FOURTH: Final = "HP:9200003"

QUOTA: Final[dict[Cell, int]] = {YW1: 300, YM1: 300, OM1: 300, YW0: 300}


def _arm(name: str, rows: Sequence[FieldMapping], releases: Mapping[str, Ontology]) -> Any:
    """The arm `name` over `rows`, wrapped as `run_direct` wraps it."""
    direct = DirectArm(
        rows, releases, name=name, budget=3, sink=None, dataset=NAME, spec=DIRECT_ARMS[name]
    )
    return WRAPPERS[name](direct, unmapped(rows, frame=UCI_FRAME))


def _added(
    name: str,
    rows: Sequence[FieldMapping],
    train: pd.DataFrame = PLANTED,
    quota: Mapping[Cell, int] = QUOTA,
) -> pd.DataFrame:
    request = Request(quota=dict(quota), strata=Strata.CELL, seed=0, frame=UCI_FRAME)
    return _arm(name, rows, ontologies())(train, request).added


def _lines(caplog: pytest.LogCaptureFixture, head: str) -> list[str]:
    return [message for message in caplog.messages if message.startswith(f"{head} ")]


# The arm, its spec and its fallback.


def test_the_draw_arms_spec_and_wrapper():
    assert DIRECT_ARMS[DRAW_ARM] == DrawSpec(
        hierarchy=20.0, reduced=True, min_donors=20, exclusive=True
    )
    assert DIRECT_ARMS[DRAW_ARM].params() == {
        "min_donors": 20,
        "hierarchy": 20.0,
        "reduced": True,
        "exclusive": True,
    }
    tokens = " min_donors=20 hierarchy=20.0 reduced=true"
    assert DIRECT_ARMS[DRAW_ARM].tokens() == f"{tokens} exclusive=true"
    assert DIRECT_ARMS[DRAW_NOEXCLUSIVE_ARM].tokens() == tokens
    assert DIRECT_ARMS[DRAW_NOFLOOR_ARM] == DrawSpec(hierarchy=20.0, reduced=True, exclusive=True)
    assert DRAW_NOFLOOR_ARM in COHERENT_ARMS
    assert DRAW_ARM in COHERENT_ARMS
    assert DRAW_ARM in PERTURBATION_ARMS
    assert CHANGED_CLASS[DRAW_ARM] is Attribution.DONOR
    assert isinstance(_arm(DRAW_ARM, ROWS, ontologies()), CoherentArm)


def test_reduced_needs_a_hierarchy():
    for closed in (False, True):
        with pytest.raises(ValueError, match="so it needs hierarchy"):
            DrawSpec(reduced=True, closed=closed)
    with pytest.raises(ValueError, match="reduced needs the mapping table and presence shares"):
        DrawSpec(hierarchy=20.0, reduced=True, presence=Presence.LOGIC)
    assert "reduced" not in DrawSpec(hierarchy=20.0).params()
    assert DEFAULT_SPEC.values()["reduced"] is False


DROPPED_ROWS: Final = (
    row(OUTER, "restecg", 1, 2),
    row(NARROW, "cp", 1),
    row(BROAD, "cp", 2, 3, 4),
)
"""The planted `is_a` pair on disjoint codes of `cp`: no record shows both."""


@pytest.mark.parametrize(
    ("rows", "dropped"),
    [(DROPPED_ROWS, 1), ((ROWS[0], ROWS[2]), 0)],
    ids=["only-pair-dropped", "no-pair"],
)
def test_no_pair_draw_is_bko_coherents_bytes(rows, dropped, caplog):
    """Where the floor redirects no pick; on the planted cells of 6 records it leaves them.

    The dropped pair's two concepts exclude each other on `cp`, so there only the arms that draw
    them apart hold `bko-coherent`'s bytes.
    """
    caplog.set_level(logging.INFO)
    found = _added(DRAW_ARM, rows, TENFOLD)
    lines = _lines(caplog, "pairs")
    assert len(lines) == len(QUOTA)
    assert all(
        line.endswith(
            f" kept=0 dropped={dropped} implied=0 several=0 nested=0 shared=0 no_pair=true capped=0"
            f" exclusive={dropped}"
        )
        for line in lines
    )
    theirs = digest(_added(COHERENT_ARM, rows, TENFOLD))
    assert digest(_added(DRAW_NOEXCLUSIVE_ARM, rows, TENFOLD)) == theirs
    assert (digest(found) == theirs) == (dropped == 0)
    assert digest(_added(DRAW_ARM, rows)) != digest(_added(COHERENT_ARM, rows))
    unfloored = digest(_added(DRAW_NOFLOOR_ARM, rows)) == digest(_added(COHERENT_ARM, rows))
    assert unfloored == (dropped == 0)
    # With no pair to draw, the hierarchy draw is all `bko-draw-nohier` lacks: the two are one
    # draw, under the floor on the planted cells and where it redirects no pick.
    assert digest(_added(DRAW_ARM, rows)) == digest(_added(DRAW_NOHIER_ARM, rows))
    assert digest(found) == digest(_added(DRAW_NOHIER_ARM, rows, TENFOLD))


def test_unclamped_draw_is_bko_direct_2s_bytes(caplog):
    """Where the floor redirects no pick; on the planted cells of 6 records it leaves them."""
    caplog.set_level(logging.INFO)
    quota = {cell: QUOTA[cell] for cell in (YM1, OM1, YW0)}
    theirs = _added(DIRECT_2_ARM, ROWS, TENFOLD, quota)
    assert [line.rpartition(" ")[2] for line in _lines(caplog, "hier")] == ["clamped=0"] * 3
    assert digest(_added(DRAW_ARM, ROWS, TENFOLD, quota)) == digest(theirs)
    pairs = [line.split()[-2:] for line in _lines(caplog, "pairs")]
    assert pairs == [["capped=0", "exclusive=0"]] * 3
    caplog.clear()
    theirs = _added(DIRECT_2_ARM, ROWS, quota=quota)
    assert [line.rpartition(" ")[2] for line in _lines(caplog, "hier")] == ["clamped=0"] * 3
    assert digest(_added(DRAW_ARM, ROWS, quota=quota)) != digest(theirs)
    assert digest(_added(DRAW_NOFLOOR_ARM, ROWS, quota=quota)) == digest(theirs)


@pytest.mark.parametrize(
    ("rows", "kept"), [(BASE_ROWS, 1), (BASE_ROWS[:2], 0)], ids=["beside-a-pair", "alone"]
)
def test_nested_frame_draws_and_logs_nested(rows, kept, caplog):
    """The outer concept is drawn through the part, and no plain loop reads a nested frame."""
    caplog.set_level(logging.INFO)
    found = _added(DRAW_ARM, rows)
    lines = _lines(caplog, "pairs")
    assert len(lines) == len(QUOTA)
    counts = f" kept={kept} dropped=0 implied=0 several=0 nested=1 shared=0 no_pair=false capped="
    assert all(counts in line for line in lines)
    assert len(found) == sum(QUOTA.values())
    assert digest(found) != digest(_added(COHERENT_ARM, rows))


def test_shared_frame_draws_and_logs_shared(caplog):
    """`FOURTH` in `HAND_ROWS`' two narrow concepts, so the broad one's are dependent."""
    caplog.set_level(logging.INFO)
    parents = {FOURTH: (N1, N2), N1: (HAND_BROAD,), N2: (HAND_BROAD,), HAND_BROAD: ()}
    terms = {one: Term(one, one, up, (), (), False, ()) for one, up in parents.items()}
    drawn = sample(
        HAND,
        {YW1: 50},
        rows=(*HAND_ROWS, row(FOURTH, "fbs", 1)),
        ontologies={"HP": Ontology("hpo", "test", terms)},
        name=NAME,
        seed=0,
        frame=UCI_FRAME,
        spec=DIRECT_ARMS[DRAW_ARM],
        arm=DRAW_ARM,
    )
    assert len(drawn[YW1]) == 50
    (line,) = _lines(caplog, "pairs")
    assert " kept=4 dropped=0 implied=1 several=1 nested=0 shared=1 no_pair=false " in line


@pytest.mark.parametrize(
    ("codes", "says"),
    [
        (((1,), (1, 2), (1, 2, 3)), "HP:9300001 lies inside 2 concepts"),
        (((1,), (2,), (1, 2)), "HP:9300003 holds 2 concepts"),
    ],
    ids=["chain", "two-inner"],
)
def test_deeper_or_wider_nesting_is_refused(codes, says):
    """As `bko-direct` refuses it, before any hierarchy is built."""
    rows = [row(f"HP:930000{n}", "cp", *held) for n, held in enumerate(codes, start=1)]
    for name in (DIRECT_ARM, DRAW_ARM):
        with pytest.raises(ValueError, match=f"{says}; only one level of nesting is drawn"):
            plan_hierarchy(rows, SEVERAL, UCI_FRAME, DIRECT_ARMS[name])


def _hand_draws(
    rows: Sequence[FieldMapping], releases: Mapping[str, Ontology], count: int
) -> tuple[Draw, ...]:
    """`bko-draw`'s draws at the hand cell."""
    return sample(
        HAND,
        {YW1: count},
        rows=rows,
        ontologies=releases,
        name=NAME,
        seed=0,
        frame=UCI_FRAME,
        spec=DIRECT_ARMS[DRAW_ARM],
        arm=DRAW_ARM,
    )[YW1]


def test_a_broad_concept_over_several_is_drawn_through_its_union(caplog):
    """The part is capped at complement 0, so no record shows the broad concept alone."""
    caplog.set_level(logging.INFO)
    drawn = _hand_draws(HAND_ROWS, SEVERAL, 400)
    (line,) = _lines(caplog, "pairs")
    assert line.endswith(f" capped_concepts={HAND_BROAD}")
    broad = [draw.concepts for draw in drawn if HAND_BROAD in draw.concepts]
    assert broad
    assert not [concepts for concepts in broad if concepts.isdisjoint({N1, N2})]


def test_a_label_only_concept_stays_present_through_the_union_draw():
    follows = "HP:9300001"
    terms = {**SEVERAL["HP"].terms, follows: Term(follows, follows, (), (), (), False, ())}
    releases = {"HP": Ontology("hpo", "test", terms)}
    drawn = _hand_draws((*HAND_ROWS, row(follows, "target", 1)), releases, 50)
    assert len(drawn) == 50
    assert all(follows in draw.concepts for draw in drawn)


NARROW_ALONE: Final = train_of(
    {
        **dict.fromkeys((YW1, YM1), ({"cp": 1, "exang": 0},) * 8 + ({"cp": 4, "exang": 0},) * 2),
        YW0: ({"cp": 4, "exang": 1},) * 10,
    }
)
"""Ten records per cell of the label, eight showing the narrow concept alone and two neither, so the
broad share is 0 and the shrunk conditional overshoots it. The other label's records show the broad
one, so a draw that holds it can be written."""


def test_capped_draw_differs_from_bko_direct_2(caplog):
    caplog.set_level(logging.INFO)
    theirs = _added(DIRECT_2_ARM, ROWS, NARROW_ALONE, {YW1: 200})
    (hier,) = _lines(caplog, "hier")
    assert " clamped=1 " in hier
    ours = _added(DRAW_ARM, ROWS, NARROW_ALONE, {YW1: 200})
    (pairs,) = _lines(caplog, "pairs")
    assert pairs.endswith(f" capped=1 exclusive=0 capped_concepts={BROAD}")
    assert digest(ours) != digest(theirs)


def test_direct_2_still_refuses_several_narrow():
    says = f"{HAND_BROAD} each hold more than one narrow concept"
    request = Request(quota={YW1: 5}, strata=Strata.CELL, seed=0, frame=UCI_FRAME)
    with pytest.raises(ValueError, match=says):
        _arm(DIRECT_2_ARM, HAND_ROWS, SEVERAL)(HAND, request)


def test_a_draw_naming_no_arm_logs_a_dash(caplog):
    """`none` is an arm of its own."""
    caplog.set_level(logging.INFO)
    sample(
        HAND,
        {YW1: 1},
        rows=HAND_ROWS,
        ontologies=SEVERAL,
        name=NAME,
        seed=0,
        frame=UCI_FRAME,
        spec=DIRECT_ARMS[DRAW_ARM],
    )
    (line,) = _lines(caplog, "pairs")
    assert line.startswith("pairs arm=- holdout=-1 fill=none ")
    assert inspect.signature(redraw).parameters["arm"].default == "-"


def test_draw_log_line(caplog):
    caplog.set_level(logging.INFO)
    sample(
        HAND,
        {YW1: 5},
        rows=HAND_ROWS,
        ontologies=SEVERAL,
        name=NAME,
        seed=0,
        frame=UCI_FRAME,
        tag=(3, "gap"),
        spec=DIRECT_ARMS[DRAW_ARM],
        arm=DRAW_ARM,
    )
    assert [
        (record.name, record.levelname, record.getMessage())
        for record in caplog.records
        if record.getMessage().startswith("pairs ")
    ] == [
        (
            "bko.generate.hierarchy",
            "INFO",
            (
                "pairs arm=bko-draw holdout=3 fill=gap key=<55/female/1 kept=2 dropped=0 implied=0"
                " several=1 nested=0 shared=0 no_pair=false capped=1 exclusive=0"
                " several_concepts=HP:9200009 capped_concepts=HP:9200009"
            ),
        )
    ]
    assert not _lines(caplog, "hier")


def test_the_arms_own_line_names_it(caplog):
    caplog.set_level(logging.INFO)
    _added(DRAW_ARM, ROWS, quota={YM1: 5})
    (line,) = _lines(caplog, "pairs")
    assert line.startswith("pairs arm=bko-draw holdout=-1 fill=none key=<55/male/1 kept=1 ")


@pytest.mark.parametrize("name", [HIER_0_ARM, HIER_W_ARM, HIER_CLOSED_ARM, DIRECT_2_ARM])
def test_existing_arms_log_no_pairs_line(name, caplog):
    caplog.set_level(logging.INFO)
    sample(
        PLANTED,
        {YM1: 5},
        rows=ROWS,
        ontologies=ontologies(),
        name=NAME,
        seed=0,
        frame=UCI_FRAME,
        spec=DIRECT_ARMS[name],
        arm=name,
    )
    assert not _lines(caplog, "pairs")
    assert len(_lines(caplog, "hier")) == 1


# Every reader over every direct arm.

HOLDOUT: Final = 0
SECOND: Final = "MONDO:0001134"
"""A second narrow concept the `several` world's release puts under `MONDO:0005300`."""

SEVERAL_MONDO: Final = re.sub(
    rf"(id: {SECOND}\nname: [^\n]+\nis_a: )\S+", r"\g<1>MONDO:0005300", MONDO
)

WORLD: Final[Mapping[str, str]] = {
    "bko-direct": "pairs",
    "bko-logic": "pairs",
    "bko-direct-pram": "pairs",
    "bko-nomap": "pairs",
    "bko-capped": "pairs",
    "bko-micro": "pairs",
    "bko-tree": "codes",
    "bko-hier-0": "pairs",
    "bko-hier-w": "pairs",
    "bko-hier-closed": "pairs",
    "bko-coherent": "pairs",
    "bko-direct-2": "pairs",
    "bko-draw": "several",
    "bko-donor": "pairs",
    "bko-pool-random": "pairs",
    "bko-pool-all": "pairs",
    "bko-kb": "synthea",
    "bko-draw-base": "pairs",
    "bko-draw-nohier": "pairs",
    "bko-draw-nocoherent": "several",
    "bko-draw-nomap": "pairs",
    "bko-draw-logic": "pairs",
    "bko-draw-kb": "synthea",
    "bko-draw-nofloor": "several",
    "bko-draw-noexclusive": "several",
}
"""The toy world each direct arm is read back in: the `reduced` arms' holds a broad concept over two
narrow ones, which `bko-direct-2` refuses; `bko-tree` needs a tree field and the arms with no donors
a frame with no free field. A new arm goes in one by hand, for the test below holds the keys to
`DIRECT_ARMS`'."""


def _several_context(experiment: Experiment) -> Context:
    ctx = _context(experiment)
    mondo = SEVERAL_MONDO.encode()
    source = pin(mondo, name="mondo")
    assert isinstance(ctx.open_url, RoutingOpener)
    served = {**ctx.open_url.bodies, source.url: mondo}
    return dataclasses.replace(
        ctx,
        releases={**ctx.releases, "MONDO": source},
        open_url=RoutingOpener(served),
    )


def _synthea_context(experiment: Experiment) -> Context:
    return dataclasses.replace(
        synthea._context(), runs={"toy": NamedRun(experiment, SETTINGS, Dataset.SYNTHEA)}
    )


CONTEXTS: Final[Mapping[str, Callable[[Experiment], Context]]] = {
    "pairs": _context,
    "several": _several_context,
    "codes": tree._context,
    "synthea": _synthea_context,
}


def _world_context(world: str) -> Context:
    """`world`'s context, its run `toy` scoring `none` and each arm of the world on two holdouts."""
    arms = sorted(arm for arm, held in WORLD.items() if held == world)
    base = synthea.TWO if world == "synthea" else HIER_RUN
    experiment = dataclasses.replace(
        base,
        arms=("none", *arms),
        candidate=arms[0],
        comparators=("none",),
        replica_arms=(),
        criteria=(),
    )
    return CONTEXTS[world](experiment)


@pytest.fixture(scope="module")
def folder_of(tmp_path_factory) -> Callable[[str], Path]:
    """Each world's finished `toy` folder, its `rows` store beside it, scored once when asked."""

    @cache
    def scored(world: str) -> Path:
        base = tmp_path_factory.mktemp(world)
        folder, data = base / "run", base / "data"
        if world == "synthea":
            write_population(data)
        argv = ["score", "toy", "--candidates", str(folder / "holdout-candidates.jsonl")]
        _scored(folder, _world_context(world), [*argv, "--data-dir", str(data)])
        argv = ["rows", "toy", "--folder", str(folder), "--rows", str(base / "rows.jsonl")]
        argv += ["--data-dir", str(data)]
        assert main(argv, context=_world_context(world), out=io.StringIO()) == 0
        return folder

    return scored


def _run(world: str, folder: Path, *argv: str) -> str:
    out = io.StringIO()
    data = str(folder.parent / "data")
    ctx = dataclasses.replace(_world_context(world), runs_dir=folder.parent)
    assert main([*argv, "--data-dir", data], context=ctx, out=out) == 0
    return out.getvalue()


def _traced(name: str, folder: Path) -> str:
    argv = ["trace", "toy", "--folder", str(folder), "--holdout", str(HOLDOUT), "--arm", name]
    return _run(WORLD[name], folder, *argv)


def test_every_direct_arm_has_a_world():
    assert set(WORLD) == set(DIRECT_ARMS)
    for name, spec in DIRECT_ARMS.items():
        assert (WORLD[name] == "several") == spec.reduced, name
        assert (WORLD[name] == "synthea") == (not spec.donors), name
        assert (WORLD[name] == "codes") == spec.tree, name
    assert SEVERAL_MONDO != MONDO


@pytest.mark.parametrize("name", sorted(DIRECT_ARMS))
def test_every_direct_arm_traces(name, folder_of, caplog):
    folder = folder_of(WORLD[name])
    caplog.set_level(logging.INFO)
    caplog.clear()
    assert _traced(name, folder)
    (line,) = [m for m in caplog.messages if m.startswith(f"trace arm holdout=0 arm={name} ")]
    assert line.endswith(" matches=true")
    pairs = _lines(caplog, "pairs")
    assert all(f"pairs arm={name} holdout=0 fill=gap " in one for one in pairs)
    assert bool(pairs) == (
        name in {DRAW_ARM, DRAW_NOCOHERENT_ARM, DRAW_NOFLOOR_ARM, DRAW_NOEXCLUSIVE_ARM}
    )


@pytest.mark.parametrize(
    ("name", "unchanged"), [(DRAW_NOMAP_ARM, NOMAP_ARM), (DRAW_LOGIC_ARM, LOGIC_ARM)]
)
def test_nomap_and_logic_draw_as_their_arms_less_the_floor_where_it_redirects_no_pick(
    name, unchanged
):
    """The draws `trace` re-draws and reads each record's concept facts from, draw for draw.

    `TENFOLD`'s cells hold 20 or more records of each pattern they show, which no toy run folder's
    flagged cell does, so the exact reading is of the draws and not of a traced folder.
    """
    ours, theirs = (
        sample(
            TENFOLD,
            QUOTA,
            rows=ROWS,
            ontologies=ontologies(),
            name=NAME,
            seed=0,
            frame=UCI_FRAME,
            spec=DIRECT_ARMS[arm],
            arm=arm,
        )
        for arm in (name, unchanged)
    )
    assert ours == theirs
    drawn = {concept for draws in ours.values() for draw in draws for concept in draw.concepts}
    assert bool(drawn) == (name == DRAW_LOGIC_ARM)
    assert dataclasses.replace(DIRECT_ARMS[name], min_donors=1) == DIRECT_ARMS[unchanged]


def test_trace_of_nomap_and_logic(folder_of, caplog):
    """Each record's facts are of the kind of the arm that draws at its spec less the floor.

    `bko-draw-logic`'s facts are its closed draw's, as `bko-logic`'s are, and `bko-draw-nomap`
    names no concept, as `bko-nomap`. The removed cell keeps 4 records, under the floor, so
    `bko-draw-logic`'s draws leave `bko-logic`'s at the seed they share.
    """
    folder = folder_of("pairs")
    caplog.set_level(logging.INFO)
    found = {}
    for name, unchanged in ((DRAW_NOMAP_ARM, NOMAP_ARM), (DRAW_LOGIC_ARM, LOGIC_ARM)):
        caplog.clear()
        ours, theirs = (
            [json.loads(line) for line in _traced(arm, folder).splitlines()]
            for arm in (name, unchanged)
        )
        (line,) = [m for m in caplog.messages if m.startswith(f"trace arm holdout=0 arm={name} ")]
        assert line.endswith(" coherent=true matches=true")
        assert ours
        assert len(ours) == len(theirs)
        kinds = [
            {frozenset(fact) for one in read for fact in one["concepts"]} for read in (ours, theirs)
        ]
        assert kinds[0] == kinds[1]
        if name == DRAW_LOGIC_ARM:
            assert [one["concepts"] for one in ours] != [one["concepts"] for one in theirs]
        else:
            assert [one["concepts"] for one in ours] == [[]] * len(ours)
            assert [one["concepts"] for one in theirs] == [[]] * len(ours)
        assert any(one["perturb"]["result"] == "changed" for one in ours)
        found[name] = [fact for one in ours for fact in one["concepts"]]
    assert found[DRAW_NOMAP_ARM] == []
    assert {frozenset(fact) for fact in found[DRAW_LOGIC_ARM]} == {
        frozenset({"concept", "label", "drawn"})
    }
    assert {fact["drawn"] for fact in found[DRAW_LOGIC_ARM]} == {True, False}


@pytest.mark.parametrize("name", sorted(DIRECT_ARMS))
def test_every_direct_arm_is_in_the_rows_store(name, folder_of):
    store = folder_of(WORLD[name]).parent / "rows.jsonl"
    lines = [json.loads(line) for line in store.read_text(encoding="utf-8").splitlines()[1:]]
    (line,) = [one for one in lines if (one["holdout"], one["arm"]) == (HOLDOUT, name)]
    assert line["added"] > 0


@pytest.mark.parametrize("name", sorted(DIRECT_ARMS))
def test_every_direct_arm_is_attributed(name, folder_of, tmp_path):
    folder = folder_of(WORLD[name])
    path = tmp_path / "trace.jsonl"
    path.write_text(_traced(name, folder), encoding="utf-8")
    out = _run(WORLD[name], folder, "attribution", "toy", "--trace", str(path))
    counts = [line.split(",") for line in out.splitlines()[1:]]
    assert {line[1] for line in counts} == {name}
    assert sum(int(line[-1]) for line in counts) > 0


@pytest.mark.parametrize("name", sorted(DIRECT_ARMS))
def test_every_direct_arms_store_counts_contradictions(name, folder_of):
    folder = folder_of(WORLD[name])
    store = str(folder.parent / "rows.jsonl")
    out = _run(WORLD[name], folder, "contradictions", "toy", "--rows", store)
    kinds = [line.split(",")[3] for line in out.splitlines() if line.startswith(f"0,{name},")]
    assert "narrow-without-broad" in kinds


def _donors(name: str, folder: Path) -> tuple[Counter[int], Data, pd.DataFrame, Request]:
    """`donor_counts` of `name`'s gap fill of `HOLDOUT`, its data, training split and request."""
    named = named_run("toy", _world_context(WORLD[name]))
    root = folder.parent / "data"
    data = load(named.dataset, root, named)
    concepts = {mapping.concept for mapping in data.field_rows}
    releases, _ = load_scope(concepts, root, releases=named.releases, open_url=named.open_url)
    frame, experiment = data.frame, named.experiment
    parts = split(data.records, seed=HOLDOUT, axes=frame.cell_axes)
    train = prepared(parts, experiment, axes=frame.cell_axes).ablated.train
    request = gap_request(
        train, experiment, seed=HOLDOUT, frame=frame, rows=data.field_rows, source_name=data.name
    )
    read = read_folder(folder)
    fill = select(read, holdout=HOLDOUT, arm=name)
    lines = list(read.lines[HOLDOUT, name, "gap"])
    found = donor_counts(
        fill,
        rebuilt(lines, dataclasses.replace(request, seed=fill.seed), where="the fill"),
        train,
        request,
        lines=lines,
        data=data,
        ontologies=releases,
        budget=experiment.budget,
        groups=match_groups(data.field_rows, frame=frame),
    )
    return found, data, train, request


@pytest.mark.parametrize("name", sorted(DIRECT_ARMS))
def test_every_direct_arms_donors_are_counted(name, folder_of):
    """An arm with no donors copies no training value, so it alone names none."""
    found, _, _, _ = _donors(name, folder_of(WORLD[name]))
    assert bool(found) == (name not in {KB_ARM, DRAW_KB_ARM})


@pytest.mark.parametrize(
    ("name", "unfloored"), [(DRAW_ARM, DRAW_NOFLOOR_ARM), (DRAW_NOHIER_ARM, COHERENT_ARM)]
)
def test_a_floored_arms_trace_names_no_leaf_donor_of_its_thinned_cell(
    name: str, unfloored: str, folder_of: Callable[[str], Path], caplog: pytest.LogCaptureFixture
) -> None:
    """The removed cell keeps 4 records, under the floor, so its rows are redrawn apart.

    `trace` and donor reuse re-run that redraw: each free value's source is a record outside the
    cell, where the arm with no floor names the cell's own.
    """
    folder = folder_of(WORLD[name])
    found, data, train, request = _donors(name, folder)
    keys = cell_keys(train, axes=data.frame.cell_axes)
    held = {
        cell_key(cell): set(train.index[keys.eq(pd.Series(cell, index=keys.columns)).all(axis=1)])
        for cell in request.quota
    }
    assert all(0 < len(ids) < DRAW_FLOOR for ids in held.values())
    free = unmapped(data.field_rows, frame=data.frame)
    caplog.set_level(logging.INFO)
    caplog.clear()
    ours, theirs = (
        [json.loads(line) for line in _traced(arm, folder).splitlines()]
        for arm in (name, unfloored)
    )
    (line,) = [m for m in caplog.messages if m.startswith(f"trace arm holdout=0 arm={name} ")]
    assert line.endswith(" coherent=true matches=true")
    assert ours
    for one in ours:
        assert not {one["sources"][field] for field in free} & held[one["cell"]]
        for field in free:
            assert train.loc[one["sources"][field], field] == one["record"][field]
    assert any({one["sources"][field] for field in free} & held[one["cell"]] for one in theirs)
    assert found == _every_unit(ours, match_groups(data.field_rows, frame=data.frame))


def test_the_draw_arms_trace_records_each_part(folder_of):
    """The cell keeps 4 records and its label group 158, which weigh 20.

    No cell record shows `MONDO:0005300` or either of its narrow concepts. In the group 39 show a
    narrow one, 39 the first and 10 the second, 12 the broad one and none both, so 0 weigh both
    and `39 * 20 / 158` any. One cell record shows `MONDO:0005607` and one `MONDO:0005002`, none
    both; in the group 10 and 71 show them and none both, so `1 + 10 * 20 / 158` weigh the narrow
    one, the conditional is 20 over that plus 20, and the complement keeps the broad share.
    """
    records = [json.loads(line) for line in _traced(DRAW_ARM, folder_of("several")).splitlines()]
    first, second, share = (Fraction(20 * held, 158 * 24) for held in (39, 10, 12))
    any_share = 1 - (1 - first) * (1 - second)
    held = 1 + Fraction(20 * 10, 158)
    narrow, broad, given = held / 24, (1 + Fraction(20 * 71, 158)) / 24, 20 / (held + 20)
    complement = (broad - narrow * given) / (1 - narrow)
    assert records
    for record in records:
        parts = {f["concept"]: f["hierarchy"] for f in record["concepts"] if "hierarchy" in f}
        assert set(parts) == set(PAIRS.values())
        union = parts["MONDO:0005300"]
        assert (union["any_share"], union["conditional"]) == (
            pytest.approx(float(any_share), rel=1e-12),
            pytest.approx(float(share / any_share), rel=1e-12),
        )
        assert union == {
            "given": [SECOND, "MONDO:0005016"],
            "both": 0.0,
            "narrow": 4.936708860759493,
            "any_share": 0.2475898627356727,
            "pseudo": 20.0,
            "conditional": 0.25562896049615746,
            "complement": 0.0,
            "capped": True,
            "inner": None,
            "inner_share": None,
            "shared": False,
        }
        pair = parts["MONDO:0005002"]
        assert (pair["narrow"], pair["conditional"], pair["complement"]) == (
            pytest.approx(float(held), rel=1e-12),
            pytest.approx(float(given), rel=1e-12),
            pytest.approx(float(complement), rel=1e-12),
        )
        assert pair == {
            "given": "MONDO:0005607",
            "both": 0.0,
            "narrow": 2.2658227848101267,
            "pseudo": 20.0,
            "conditional": 0.8982376350198976,
            "complement": 0.3658797107346758,
            "clamped": False,
        }


SECOND_CP: Final = row("MONDO:9000002", "cp", 2)
THIRD_CP: Final = row("MONDO:9000003", "cp", 3)
CP_ROWS: Final = (ANGINA, STENOSIS, SECOND_CP, THIRD_CP)
"""Three concepts on disjoint codes of `cp` alone, so `bko-draw` draws `cp` as one category."""


def _toy_trace(
    name: str, rows: Sequence[FieldMapping], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> list[dict[str, Any]]:
    """Every traced record of arm `name`'s gap fill over `rows`, whose re-draw matches the run's."""
    experiment = dataclasses.replace(SMALL_G2, arms=("none", name), candidate=name, replica_arms=())
    ctx = dataclasses.replace(g2_context()[0], runs={"toy": NamedRun(experiment)}, field_rows=rows)
    folder, data = tmp_path / "run", ["--data-dir", str(tmp_path / "data")]
    argv = ["score", "toy", "--candidates", str(folder / "holdout-candidates.jsonl"), *data]
    _scored(folder, ctx, argv)
    caplog.set_level(logging.INFO)
    out = io.StringIO()
    argv = ["trace", "toy", "--folder", str(folder), "--holdout", "0", "--arm", name, *data]
    assert main(argv, context=ctx, out=out) == 0
    (line,) = _lines(caplog, "trace arm")
    assert line.endswith(" matches=true")
    records = [json.loads(line) for line in out.getvalue().splitlines()]
    assert records
    return records


@pytest.mark.parametrize("name", [DRAW_ARM, DRAW_NOCOHERENT_ARM, DRAW_NOHIER_ARM])
def test_a_category_traces(name, tmp_path, caplog):
    """Each concept of `cp` says the draw placed it in one category, at its share."""
    records = _toy_trace(name, CP_ROWS, tmp_path, caplog)
    placed = {one.concept for one in (ANGINA, SECOND_CP, THIRD_CP)}
    for record in records:
        facts = {fact["concept"]: fact for fact in record["concepts"]}
        assert {one for one, fact in facts.items() if "exclusive" in fact} == placed
        assert sum(facts[one]["present"] for one in placed) <= 1
        for one in placed:
            assert facts[one]["exclusive"] == {
                "field": "cp",
                "placed_by": ANGINA.concept,
                "chance": facts[one]["share"],
            }


HEART: Final = "MONDO:9000002"
ISCHEMIA: Final = "MONDO:9000003"
NESTED_IN: Final = ANGINA.concept

NESTED_UCI_ROWS: Final = (
    ANGINA,
    STENOSIS,
    row(HEART, "cp", 1, 2),
    FieldMapping((AtLeast("chol", 230.0),), ISCHEMIA, "myocardial ischemia", "test", "test"),
)
"""`HEART` on `cp` 1 or 2 holds `ANGINA`'s `cp` 1, and its release puts `ISCHEMIA` under it."""


def test_a_plan_the_draw_refuses_stops_the_run_before_any_arm_fits(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(absent_sets, "MAX_SETS", 0)
    refused_before_any_arm_fits(tmp_path, caplog, DRAW_ARM, NESTED_UCI_ROWS)
    assert f"any concept under {HEART} is present reads more than 0 sets" in caplog.text


def test_a_nested_part_traces(tmp_path, caplog):
    """The cell keeps 4 records and its label group 64: 15 show `NESTED_IN`, 47 `ISCHEMIA` and 21
    of those `HEART`. The inner concept's absence scales `HEART`'s share, and the cap binds.
    """
    records = _toy_trace(DRAW_ARM, NESTED_UCI_ROWS, tmp_path, caplog)
    facts = {
        fact["concept"]: fact
        for record in records
        if record["cell"] == "<55/female/1"
        for fact in record["concepts"]
    }
    inner, narrow, broad = (Fraction(facts[one]["share"]) for one in (NESTED_IN, ISCHEMIA, HEART))
    chance = (1 - (1 - broad) / (1 - inner)) / narrow
    assert (inner, float(chance)) == (Fraction(25, 128), pytest.approx(0.37017145217930186))
    assert facts[HEART]["hierarchy"] == {
        "given": [ISCHEMIA],
        "both": 6.5625,
        "narrow": 14.6875,
        "any_share": 0.6119791666666666,
        "pseudo": 20.0,
        "conditional": 0.37017145217930186,
        "complement": 0.0,
        "capped": True,
        "inner": NESTED_IN,
        "inner_share": 0.1953125,
        "shared": False,
    }


PAIRED_CP_ROWS: Final = (
    ANGINA,
    row(ISCHEMIA, "cp", 2),
    row(STENOSIS.concept, "cp", 3),
    row(HEART, "exang", 1),
)
"""Three concepts on `cp` alone, two of them under `HEART`, which reads another field: the shape of
SUPPORT2's pairs."""


def test_kept_pairs_over_a_category_trace(tmp_path, caplog):
    """`HEART` is drawn given any of the two, which `cp`'s one draw decides, so `P` is their sum."""
    under = sorted((ISCHEMIA, STENOSIS.concept))
    for record in _toy_trace(DRAW_ARM, PAIRED_CP_ROWS, tmp_path, caplog):
        facts = {fact["concept"]: fact for fact in record["concepts"]}
        for one in (ANGINA.concept, *under):
            assert facts[one]["exclusive"] == {
                "field": "cp",
                "placed_by": ANGINA.concept,
                "chance": facts[one]["share"],
            }
        assert "exclusive" not in facts[HEART]
        assert {one for one, fact in facts.items() if "hierarchy" in fact} == {HEART}
        part = facts[HEART]["hierarchy"]
        assert part["given"] == under
        chance = sum(facts[one]["share"] for one in under)
        assert part["any_share"] == pytest.approx(chance, rel=1e-12)
        kept = chance * part["conditional"] + (1 - chance) * part["complement"]
        assert kept == pytest.approx(facts[HEART]["share"], rel=1e-12)


LEFT_CP_ROWS: Final = (
    ANGINA,
    STENOSIS,
    row(HEART, "cp", 2),
    FieldMapping((AtLeast("chol", 230.0),), ISCHEMIA, "myocardial ischemia", "test", "test"),
)
"""Two concepts on `cp` alone, `HEART` the broad one of a kept pair, so each is drawn on its own."""


def test_a_group_left_out_traces_no_category(tmp_path, caplog):
    records = _toy_trace(DRAW_ARM, LEFT_CP_ROWS, tmp_path, caplog)
    lines = _lines(caplog, "exclusive")
    assert lines
    assert all(line.endswith(" drawn_fields=- left_fields=cp overlap_fields=-") for line in lines)
    for record in records:
        facts = {fact["concept"]: fact for fact in record["concepts"]}
        assert {ANGINA.concept, HEART} <= facts.keys()
        assert not [one for one, fact in facts.items() if "exclusive" in fact]
