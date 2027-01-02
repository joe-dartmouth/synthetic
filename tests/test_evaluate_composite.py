"""`bko-direct-2`: `bko-hier-w`'s draw under `bko-coherent`'s change, and its development runs.

The fixture draws read `tests/_contradiction_fixtures.py`'s planted `is_a` pair on `cp` and
`exang`; the scored run reads `tests/test_evaluate_hierarchy.py`'s toy Diabetes cohort, whose
release holds two `is_a` pairs among the frame's concepts.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import logging
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import pandas as pd
import pytest

from bko.baselines.request import Request, Strata
from bko.datasets.split import split
from bko.datasets.uci import UCI_FRAME
from bko.evaluate import donor_attacks, trace_direct, trace_perturb
from bko.evaluate.__main__ import main
from bko.evaluate.added_contradictions import added_counts
from bko.evaluate.attribution import CHANGED_CLASS, PERTURBATION_ARMS, Attribution
from bko.evaluate.coherent import CoherentArm, coherent_draws
from bko.evaluate.data import digest, load
from bko.evaluate.direct import WRAPPERS, DirectArm
from bko.evaluate.direct_arms import (
    COHERENT_ARM,
    DIRECT_2_ARM,
    DRAW_ARM,
    DRAW_LOGIC_ARM,
    DRAW_NOEXCLUSIVE_ARM,
    DRAW_NOFLOOR_ARM,
    DRAW_NOHIER_ARM,
    DRAW_NOMAP_ARM,
    HIER_0_ARM,
    HIER_CLOSED_ARM,
    HIER_W_ARM,
)
from bko.evaluate.donor_attacks import donor_counts, match_groups
from bko.evaluate.errors import EvaluationError
from bko.evaluate.experiment import (
    COHERENT_ARMS,
    DIRECT_ARM,
    DIRECT_ARMS,
    PERTURBED_ARM,
    PRAM_ARM,
    REAL_ARM,
    gap_request,
)
from bko.evaluate.holdout_candidates import CHANGED, KEPT, PERTURBS, UNCHANGED, read
from bko.evaluate.named_runs import RUNS
from bko.evaluate.perturb import unmapped
from bko.evaluate.prepare import prepared
from bko.evaluate.reference import REFERENCE
from bko.evaluate.run_context import named as named_run
from bko.evaluate.run_folder import BKO, read_folder
from bko.evaluate.runs_direct import (
    E12_EMPTY,
    E12_THIN,
    E13_CONTROLS,
    E23_EMPTY,
    E23_SYNTHEA,
    E23_THIN,
)
from bko.evaluate.shared import rebuilt
from bko.evaluate.trace_direct import redraw_spec
from bko.evaluate.trace_lines import Fill, select
from bko.gaps.observe import Cell
from bko.gaps.quota import QuotaRule
from bko.gaps.scope import load_scope
from bko.generate.direct import Draw, sample
from bko.generate.draw_spec import DEFAULT_SPEC, DrawSpec
from bko.generate.presence import Presence
from bko.ontology.frames import SYNTHEA_FIELD_ROWS, SYNTHEA_FRAME
from tests._contradiction_fixtures import BROAD, NAME, NARROW, OM1, OUTER, YM1, YW0, YW1, plant, row
from tests.test_evaluate_direct import ADDED_DIGEST, varied_arm
from tests.test_evaluate_hierarchy import HIER_RUN, PAIRS, _context
from tests.test_evaluate_trace import _scored
from tests.test_generate_direct import DRAW_DIGEST, YOUNG_WOMEN_0, YOUNG_WOMEN_1, draw, varied


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

ROWS: Final = (row(OUTER, "restecg", 1, 2), row(NARROW, "cp", 1), row(BROAD, "exang", 1))
"""The planted `is_a` pair on `cp` and `exang`, beside one concept outside every pair."""

QUOTA: Final[dict[Cell, int]] = {YW1: 300, YM1: 300, OM1: 300, YW0: 300}


def _tenfold() -> pd.DataFrame:
    once = plant("narrow-without-broad").frame
    data = pd.concat([once] * 10, ignore_index=True)
    data.index = pd.RangeIndex(1, len(data) + 1, name=once.index.name)
    return data


TENFOLD: Final = _tenfold()
"""The planted split ten times over, ids from 1: each cell holds 60 records and each pattern a cell
shows 20 or more, so `bko-draw`'s donor floor redirects no pick, where the planted split's cells of
6 records lie under it."""

FREE: Final = unmapped(ROWS, frame=UCI_FRAME)
"""The UCI columns `ROWS` leave free: the fields `bko-coherent`'s change redraws."""

COMPOSITE_RUN: Final = dataclasses.replace(
    HIER_RUN,
    arms=("none", REAL_ARM, DIRECT_ARM, HIER_W_ARM, DIRECT_2_ARM),
    candidate=DIRECT_2_ARM,
    comparators=(DIRECT_ARM, "none"),
)
"""E16's toy run with `bko-direct-2` beside `bko-direct` and `bko-hier-w`, the composite the
candidate."""


def _direct(name: str, spec: DrawSpec) -> DirectArm:
    planted = plant("narrow-without-broad")
    return DirectArm(
        ROWS, planted.ontologies, name=name, budget=3, sink=None, dataset=NAME, spec=spec
    )


def _composite(fields: tuple[str, ...] = FREE) -> CoherentArm:
    """`bko-direct-2` over the planted rows, as `run_direct` builds it, changing `fields`."""
    arm = WRAPPERS[DIRECT_2_ARM](_direct(DIRECT_2_ARM, DIRECT_ARMS[DIRECT_2_ARM]), fields)
    assert isinstance(arm, CoherentArm)
    return arm


def _request(seed: int = 0) -> tuple[pd.DataFrame, Request]:
    train = plant("narrow-without-broad").frame
    return train, Request(quota=QUOTA, strata=Strata.CELL, seed=seed, frame=UCI_FRAME)


def _narrow_without_broad(added: pd.DataFrame) -> int:
    planted = plant("narrow-without-broad")
    found = added_counts(
        added, ROWS, planted.ontologies, frame=UCI_FRAME, asked=None, name="added"
    )["narrow-without-broad"]
    assert found is not None
    return found


def test_the_composite_spec_is_hier_w_at_20_with_the_coherent_change():
    assert DIRECT_ARMS[DIRECT_2_ARM] == DrawSpec(hierarchy=20.0)
    assert DIRECT_ARMS[HIER_W_ARM] == DrawSpec(hierarchy=20.0)
    assert DIRECT_ARMS[DIRECT_2_ARM].params() == {"hierarchy": 20.0}
    assert COHERENT_ARMS == (
        COHERENT_ARM,
        DIRECT_2_ARM,
        DRAW_ARM,
        DRAW_NOHIER_ARM,
        DRAW_NOMAP_ARM,
        DRAW_LOGIC_ARM,
        DRAW_NOFLOOR_ARM,
        DRAW_NOEXCLUSIVE_ARM,
    )
    assert isinstance(_composite(), CoherentArm)
    assert _composite().inner.name == DIRECT_2_ARM


def test_a_fixture_draw_keeps_e16s_property():
    train, request = _request()
    composite = _composite()(train, request).added
    hier = _direct(HIER_W_ARM, DIRECT_ARMS[HIER_W_ARM])(train, request).added
    direct = _direct(DIRECT_ARM, DEFAULT_SPEC)(train, request).added
    assert _narrow_without_broad(composite) == _narrow_without_broad(hier)
    assert _narrow_without_broad(composite) < _narrow_without_broad(direct)


def _flat(drawn: dict[Cell, tuple[Draw, ...]]) -> list[Draw]:
    return [d for draws in drawn.values() for d in draws]


def test_a_fixture_draw_keeps_e17s_property():
    """Each free field holds a training value, read whole from the leaf donor its change names."""
    train, request = _request()
    added = _composite()(train, request).added
    for name in FREE:
        assert set(added[name].dropna()) <= set(train[name].dropna())
    planted = plant("narrow-without-broad")
    drawn = sample(
        train,
        request.quota,
        rows=ROWS,
        ontologies=planted.ontologies,
        name=NAME,
        seed=0,
        frame=UCI_FRAME,
        spec=DIRECT_ARMS[DIRECT_2_ARM],
    )
    changed = coherent_draws(train, request, _flat(drawn), fields=FREE)
    columns = list(added.columns)
    records = sorted(tuple(float(d.record[name]) for name in columns) for d in changed)
    assert records == sorted(tuple(map(float, values)) for values in added[columns].to_numpy())
    for d in changed:
        assert not set(FREE) & d.fallback
        for name in FREE:
            assert train.loc[d.sources[name], name] == d.record[name]


def test_mapped_fields_and_label_equal_hier_ws_at_the_same_seed():
    train, request = _request()
    ours = _composite()(train, request)
    theirs = _direct(HIER_W_ARM, DIRECT_ARMS[HIER_W_ARM])(train, request).added
    assert list(ours.added.index) == list(theirs.index)
    kept = [column for column in theirs.columns if column not in FREE]
    pd.testing.assert_frame_equal(ours.added[kept], theirs[kept])
    assert (ours.added[list(FREE)] != theirs[list(FREE)]).to_numpy().any()
    assert ours.params == {
        "generator": "direct",
        "seed": 0,
        "hierarchy": 20.0,
        "perturb": "coherent",
    }


def test_on_a_frame_with_no_free_field_the_composite_equals_hier_w():
    assert unmapped(SYNTHEA_FIELD_ROWS, frame=SYNTHEA_FRAME) == ()
    train, request = _request()
    ours = _composite(())(train, request).added
    theirs = _direct(HIER_W_ARM, DIRECT_ARMS[HIER_W_ARM])(train, request).added
    assert digest(ours) == digest(theirs)


def test_with_no_free_field_the_reading_logs_fields_0(caplog):
    """A frame with no free field reads no quality report over zero columns."""
    train, request = _request()
    caplog.set_level(logging.INFO)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _composite(())(train, request)
    shapes = [m for m in caplog.messages if m.startswith(("perturb shapes", "perturb columns"))]
    assert shapes == [f"perturb shapes holdout=-1 arm={DIRECT_2_ARM} fields=0"]


HIER_0_DIGEST: Final = "35201ec4664ba9305ea65535fbaa0ce2284633c5c3e39f3208fd4f0f3f28cc8c"
HIER_W_DIGEST: Final = "f64e0966c5255b98f36686e206b2b748fb91634e613f974eb51e683e219527a3"
HIER_CLOSED_DIGEST: Final = "e2490c54eb8b8a4ad08dd8d7ff6331ca6ea740758a0c195d91454536e402ac01"
DIRECT_2_DIGEST: Final = "eaf4079fc03deaf55d613db5c756d1875f02ef956cffa373ccff5a926cd79b3a"
"""The `digest` of each arm's added rows on `ROWS` and the planted split at seed 0."""


def test_hier_and_composite_bytes_are_pinned():
    """A change to the hierarchy draw, or to the composite's change, moves one of these."""
    train, request = _request()
    found = {
        arm: digest(_direct(arm, DIRECT_ARMS[arm])(train, request).added)
        for arm in (HIER_0_ARM, HIER_W_ARM, HIER_CLOSED_ARM)
    }
    found[DIRECT_2_ARM] = digest(_composite()(train, request).added)
    assert found == {
        HIER_0_ARM: HIER_0_DIGEST,
        HIER_W_ARM: HIER_W_DIGEST,
        HIER_CLOSED_ARM: HIER_CLOSED_DIGEST,
        DIRECT_2_ARM: DIRECT_2_DIGEST,
    }


def test_bko_directs_digests_are_unchanged():
    assert DIRECT_ARMS[DIRECT_ARM] == DEFAULT_SPEC
    train, request, arm = varied_arm()
    assert digest(arm(train, request).added) == ADDED_DIGEST
    records = varied()
    draws = [
        [
            [dict(d.record), sorted(d.concepts), sorted(d.closed), sorted(d.fallback)]
            for cell in draw(records, {YOUNG_WOMEN_1: 30, YOUNG_WOMEN_0: 30}, seed=seed).values()
            for d in cell
        ]
        for seed in range(5)
    ]
    found = hashlib.sha256(json.dumps(draws, sort_keys=True).encode()).hexdigest()
    assert found == DRAW_DIGEST


@pytest.fixture(scope="module")
def scored(tmp_path_factory) -> Path:
    """A finished `toy` folder of `COMPOSITE_RUN`, its data root beside it."""
    base = tmp_path_factory.mktemp("composite")
    folder = base / "run"
    argv = ["score", "toy", "--candidates", str(folder / "holdout-candidates.jsonl")]
    return _scored(folder, _context(COMPOSITE_RUN), [*argv, "--data-dir", str(base / "data")])


def _trace(folder: Path, arm: str) -> tuple[int, list[dict]]:
    out = io.StringIO()
    argv = ["trace", "toy", "--folder", str(folder), "--holdout", "0", "--arm", arm]
    argv += ["--data-dir", str(folder.parent / "data")]
    code = main(argv, context=_context(COMPOSITE_RUN), out=out)
    return code, [json.loads(line) for line in out.getvalue().splitlines()]


def _fill(folder: Path, arm: str) -> tuple[Fill, Any, Any, pd.DataFrame, Request]:
    """Holdout 0's `arm` fill of `folder`, its data, releases, training split and gap request."""
    named = named_run("toy", _context(COMPOSITE_RUN))
    root = folder.parent / "data"
    data = load(named.dataset, root, named)
    concepts = {row.concept for row in data.field_rows}
    ontologies, _ = load_scope(concepts, root, releases=named.releases, open_url=named.open_url)
    fill = select(read_folder(folder), holdout=0, arm=arm)
    frame = data.frame
    parts = split(data.records, seed=0, axes=frame.cell_axes)
    train = prepared(parts, named.experiment, axes=frame.cell_axes).ablated.train
    request = gap_request(train, named.experiment, seed=0, frame=frame, rows=(), source_name="")
    return fill, data, ontologies, train, request


def test_the_composite_redraws_at_its_own_spec(scored):
    fill, data, ontologies, _, _ = _fill(scored, DIRECT_2_ARM)
    assert redraw_spec(fill, data, ontologies) == DIRECT_ARMS[DIRECT_2_ARM]


@pytest.mark.parametrize("arm", [COHERENT_ARM, PRAM_ARM, PERTURBED_ARM])
def test_the_other_perturbation_arms_redraw_at_bko_directs_spec(scored, arm):
    """Each changes a `bko-direct` draw, so `bko-direct`'s `arm` line passes its spec's check."""
    direct, data, ontologies, _, _ = _fill(scored, DIRECT_ARM)
    assert redraw_spec(Fill(0, arm, direct.line), data, ontologies) == DEFAULT_SPEC


def _spied(module: Any, monkeypatch: pytest.MonkeyPatch) -> list[DrawSpec]:
    """The specs `module.redraw` is called at from now on."""
    real: Callable[..., Any] = module.redraw
    specs: list[DrawSpec] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        specs.append(kwargs.get("spec", DEFAULT_SPEC))
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "redraw", spy)
    return specs


def test_the_composite_is_a_perturbation_arm_and_traces(scored, caplog, monkeypatch):
    assert DIRECT_2_ARM in BKO
    assert PERTURBS[DIRECT_2_ARM] == frozenset({CHANGED, UNCHANGED})
    assert DIRECT_2_ARM in PERTURBATION_ARMS
    assert CHANGED_CLASS[DIRECT_2_ARM] is Attribution.DONOR
    lines = read((scored / "holdout-candidates.jsonl").read_bytes()).candidates
    mine = [line for line in lines if line.arm == DIRECT_2_ARM]
    assert {line.outcome for line in mine} == {KEPT}
    results = {line.perturb for line in mine}
    assert CHANGED in results
    assert results <= {CHANGED, UNCHANGED}
    caplog.set_level(logging.INFO)
    specs = _spied(trace_perturb, monkeypatch)
    code, found = _trace(scored, DIRECT_2_ARM)
    assert code == 0
    assert specs == [DIRECT_ARMS[DIRECT_2_ARM]]
    kept = sum((line.holdout, line.outcome) == (0, KEPT) for line in mine)
    assert kept > 0
    assert len(found) == kept
    (arm_line,) = [
        m for m in caplog.messages if m.startswith(f"trace arm holdout=0 arm={DIRECT_2_ARM} ")
    ]
    assert arm_line.endswith(" coherent=true matches=true")
    broad = {f["concept"] for line in found for f in line["concepts"] if "hierarchy" in f}
    assert broad == set(PAIRS.values())
    _, hier = _trace(scored, HIER_W_ARM)
    for ours, theirs in zip(found, hier, strict=True):
        assert ours["concepts"] == theirs["concepts"]


@pytest.mark.parametrize("spec", [DrawSpec(presence=Presence.POOLED), DrawSpec(tree=True)])
def test_a_perturbation_trace_refuses_a_tree_or_pooled_spec(scored, monkeypatch, spec):
    """No perturbation arm draws at one, so it is refused before any re-draw."""
    fill, data, ontologies, train, request = _fill(scored, DIRECT_2_ARM)
    lines = list(read_folder(scored).lines[0, DIRECT_2_ARM, "gap"])
    monkeypatch.setattr(trace_perturb, "redraw_spec", lambda *_: spec)
    specs = _spied(trace_perturb, monkeypatch)
    with pytest.raises(EvaluationError, match="reads no tree or pooled draw"):
        trace_perturb.trace_perturbation(
            fill,
            lines,
            train,
            request,
            data=data,
            ontologies=ontologies,
            budget=named_run("toy", _context(COMPOSITE_RUN)).experiment.budget,
        )
    assert specs == []


def test_the_composites_donor_counts_read_its_own_re_draw(scored, monkeypatch):
    fill, data, ontologies, train, request = _fill(scored, DIRECT_2_ARM)
    named = named_run("toy", _context(COMPOSITE_RUN))
    lines = list(read_folder(scored).lines[0, DIRECT_2_ARM, "gap"])
    stored = rebuilt(lines, dataclasses.replace(request, seed=fill.seed), where="the fill")
    specs = _spied(trace_direct, monkeypatch)
    found = donor_counts(
        fill,
        stored,
        train,
        request,
        lines=lines,
        data=data,
        ontologies=ontologies,
        budget=named.experiment.budget,
        groups=match_groups(data.field_rows, frame=data.frame),
    )
    assert specs == [DIRECT_ARMS[DIRECT_2_ARM]]
    assert sum(found.values()) > 0
    monkeypatch.setattr(donor_attacks, "COHERENT_ARMS", ())
    unchanged = donor_counts(
        fill,
        stored,
        train,
        request,
        lines=lines,
        data=data,
        ontologies=ontologies,
        budget=named.experiment.budget,
        groups=match_groups(data.field_rows, frame=data.frame),
    )
    assert found != unchanged, "the free fields donate from their leaf donors, not the draw's"


@pytest.mark.parametrize(
    ("name", "whole", "composite"),
    [("e23-thin", E12_THIN, E23_THIN), ("e23-empty", E12_EMPTY, E23_EMPTY)],
)
def test_the_dev_runs_are_registered_at_expected_size_beside_bko_direct(name, whole, composite):
    assert composite == dataclasses.replace(
        whole,
        arms=("none", REAL_ARM, DIRECT_ARM, DIRECT_2_ARM),
        candidate=DIRECT_2_ARM,
        comparators=(DIRECT_ARM, "none"),
        replica_arms=(),
        quota_rule=QuotaRule.EXPECTED,
    )
    assert RUNS[name].experiment == composite
    assert (RUNS[name].settings, RUNS[name].dataset) == (
        RUNS[name.replace("e23", "e12")].settings,
        RUNS[name.replace("e23", "e12")].dataset,
    )
    assert REFERENCE[name] == DIRECT_ARM


def test_the_synthea_dev_run_is_e13s_controls_at_expected_size_beside_bko_direct():
    assert (
        dataclasses.replace(
            E13_CONTROLS,
            arms=("none", REAL_ARM, DIRECT_ARM, DIRECT_2_ARM),
            candidate=DIRECT_2_ARM,
            comparators=(DIRECT_ARM, "none"),
            replica_arms=(),
            quota_rule=QuotaRule.EXPECTED,
        )
        == E23_SYNTHEA
    )
    assert RUNS["e23-synthea"].experiment == E23_SYNTHEA
    base = RUNS["e13-controls"]
    for letter in "abcdefghij":
        part = RUNS[f"e23-synthea{letter}"]
        assert (part.settings, part.dataset) == (base.settings, base.dataset)
    assert (RUNS["e23-synthea"].settings, RUNS["e23-synthea"].dataset) == (
        base.settings,
        base.dataset,
    )
    assert REFERENCE["e23-synthea"] == DIRECT_ARM
