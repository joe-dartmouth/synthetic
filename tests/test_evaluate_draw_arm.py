"""`bko-draw`: its fallback, its bytes beside `bko-direct-2`'s, its log line and every reader.

The fixture draws read `tests/_contradiction_fixtures.py`'s planted `is_a` pair and the hand cell
of `tests/test_generate_any_narrow.py`; the reader tests score one toy run per world and read every
arm of `DIRECT_ARMS` back from it, with no API call and no read of `data/`.
"""

from __future__ import annotations

import dataclasses
import io
import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from functools import cache
from pathlib import Path
from typing import Any, Final

import pandas as pd
import pytest

from bko.baselines.request import Request, Strata
from bko.datasets.split import split
from bko.datasets.uci import UCI_FRAME
from bko.evaluate.__main__ import main
from bko.evaluate.attribution import CHANGED_CLASS, PERTURBATION_ARMS, Attribution
from bko.evaluate.coherent import CoherentArm
from bko.evaluate.context import Context
from bko.evaluate.data import Dataset, digest, load
from bko.evaluate.direct import WRAPPERS, DirectArm
from bko.evaluate.direct_arms import (
    COHERENT_ARM,
    COHERENT_ARMS,
    DIRECT_2_ARM,
    DIRECT_ARMS,
    DRAW_ARM,
    HIER_0_ARM,
    HIER_CLOSED_ARM,
    HIER_W_ARM,
    KB_ARM,
    TREE_ARM,
)
from bko.evaluate.donor_attacks import donor_counts, match_groups
from bko.evaluate.experiment import Experiment, gap_request
from bko.evaluate.named_runs import NamedRun
from bko.evaluate.perturb import unmapped
from bko.evaluate.prepare import prepared
from bko.evaluate.run_context import named as named_run
from bko.evaluate.run_folder import read_folder
from bko.evaluate.shared import rebuilt
from bko.evaluate.trace_lines import select
from bko.gaps.observe import Cell
from bko.gaps.scope import load_scope
from bko.generate.direct import sample
from bko.generate.draw_spec import DEFAULT_SPEC, DrawSpec
from bko.generate.messages import SETTINGS
from bko.generate.presence import Presence
from bko.ontology.schema import FieldMapping
from bko.ontology.terms import Ontology
from tests import test_evaluate_synthea as synthea
from tests import test_evaluate_tree as tree
from tests._contradiction_fixtures import (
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
from tests._ontology_fixtures import RoutingOpener
from tests._synthea_frame_fixtures import write_population
from tests.test_evaluate_composite import ROWS
from tests.test_evaluate_hierarchy import HIER_RUN, MONDO, PAIRS, _context
from tests.test_evaluate_trace import _scored
from tests.test_generate_any_narrow import BROAD as HAND_BROAD
from tests.test_generate_any_narrow import (
    HAND,
    HAND_ROWS,
    SEVERAL,
    train_of,
)


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

PLANTED: Final = plant("narrow-without-broad").frame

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
    assert DIRECT_ARMS[DRAW_ARM] == DrawSpec(hierarchy=20.0, reduced=True)
    assert DIRECT_ARMS[DRAW_ARM].params() == {"hierarchy": 20.0, "reduced": True}
    assert DIRECT_ARMS[DRAW_ARM].tokens() == " hierarchy=20.0 reduced=true"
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
    caplog.set_level(logging.INFO)
    found = _added(DRAW_ARM, rows)
    lines = _lines(caplog, "pairs")
    assert len(lines) == len(QUOTA)
    assert all(
        line.endswith(
            f" kept=0 dropped={dropped} implied=0 several=0 nested=0 shared=0 no_pair=True capped=0"
        )
        for line in lines
    )
    assert digest(found) == digest(_added(COHERENT_ARM, rows))


def test_unclamped_draw_is_bko_direct_2s_bytes(caplog):
    caplog.set_level(logging.INFO)
    quota = {cell: QUOTA[cell] for cell in (YM1, OM1, YW0)}
    theirs = _added(DIRECT_2_ARM, ROWS, quota=quota)
    assert [line.rpartition(" ")[2] for line in _lines(caplog, "hier")] == ["clamped=0"] * 3
    assert digest(_added(DRAW_ARM, ROWS, quota=quota)) == digest(theirs)
    assert [line.rpartition(" ")[2] for line in _lines(caplog, "pairs")] == ["capped=0"] * 3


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
    assert pairs.endswith(f" capped=1 capped_concepts={BROAD}")
    assert digest(ours) != digest(theirs)


def test_direct_2_still_refuses_several_narrow():
    says = f"{HAND_BROAD} each hold more than one narrow concept"
    request = Request(quota={YW1: 5}, strata=Strata.CELL, seed=0, frame=UCI_FRAME)
    with pytest.raises(ValueError, match=says):
        _arm(DIRECT_2_ARM, HAND_ROWS, SEVERAL)(HAND, request)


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
                " several=1 nested=0 shared=0 no_pair=False capped=1"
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
    **dict.fromkeys(DIRECT_ARMS.keys() - {DRAW_ARM, KB_ARM, TREE_ARM}, "pairs"),
    DRAW_ARM: "several",
    TREE_ARM: "codes",
    KB_ARM: "synthea",
}
"""The toy world each direct arm is read back in: `bko-draw`'s holds a broad concept over two narrow
ones, which `bko-direct-2` refuses; `bko-tree` needs a tree field and `bko-kb` a frame with no free
field. A new arm goes in one by hand, for the test below holds the keys to `DIRECT_ARMS`'."""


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
    assert bool(pairs) == (name == DRAW_ARM)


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


@pytest.mark.parametrize("name", sorted(DIRECT_ARMS))
def test_every_direct_arms_donors_are_counted(name, folder_of):
    """`bko-kb` copies no training value, so it alone names no donor."""
    folder = folder_of(WORLD[name])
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
    assert bool(found) == (name != KB_ARM)


def test_the_draw_arms_trace_records_each_part(folder_of):
    """The cell keeps 4 records, none showing any of the five concepts. Its label group holds 158:
    39 show a narrow concept of `MONDO:0005300`, 39 the first and 10 the second, 12 the broad one
    and none both; 0 weigh both and `39 * 20 / 158` any."""
    records = [json.loads(line) for line in _traced(DRAW_ARM, folder_of("several")).splitlines()]
    first, second, share = (Fraction(20 * held, 158 * 24) for held in (39, 10, 12))
    any_share = 1 - (1 - first) * (1 - second)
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
        }
        assert parts["MONDO:0005002"] == {
            "given": "MONDO:0005607",
            "both": 0.0,
            "narrow": 2.2658227848101267,
            "pseudo": 20.0,
            "conditional": 0.8982376350198976,
            "complement": 0.3658797107346758,
            "clamped": False,
        }
