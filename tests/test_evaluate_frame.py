"""The baselines and the harness follow the frame they are given: a toy frame runs end to end."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import Any

import pandas as pd
import pytest

from bko.baselines.errors import OutputContractError
from bko.baselines.methods import augment
from bko.baselines.records import (
    Baseline,
    Drop,
    check,
    drops,
    no_rows,
    training_set,
    within_split,
)
from bko.baselines.request import Method, Request, Strata, plan, stratum_keys
from bko.baselines.synthesizers import metadata
from bko.datasets.cells import cell_counts
from bko.datasets.errors import ContractError
from bko.datasets.frames import SAMPLE_WEIGHT
from bko.datasets.split import split
from bko.datasets.uci import UCI_FRAME
from bko.evaluate import fidelity as fidelity_module
from bko.evaluate import requests as requests_module
from bko.evaluate.classifier import build, probabilities
from bko.evaluate.copies import copies, decontaminated
from bko.evaluate.data import Data
from bko.evaluate.experiment import Experiment, flagged, gap_request, replica_request
from bko.evaluate.fidelity import fidelity
from bko.evaluate.prepare import held_out_ratio
from bko.evaluate.privacy import distances
from bko.evaluate.rehearse import CannedSend
from bko.evaluate.run import ARMS, run, score_holdout
from bko.evaluate.scores import Measure, Scope, Source
from bko.evaluate.utility import in_scope, utility
from bko.generate.errors import GenerationError
from bko.generate.guidance import Guidance, intervals
from bko.generate.messages import SETTINGS, Call
from bko.generate.prompt import render
from bko.validate.checks import validate
from tests._evaluate_fixtures import FAST_METHODS, GRADED_DATA, SMALL
from tests._frame_fixtures import (
    NONPERSON,
    SHORT,
    TOY,
    TOY_PARTS,
    TOY_TRAIN,
    nonperson_records,
    toy_records,
)


TOY_EXPERIMENT = Experiment(
    holdout_seeds=(0, 1),
    arms=("none", "class-weight", "smote"),
    candidate="smote",
    comparators=("none", "class-weight"),
    replica_arms=("smote",),
)


def toy_added(rows: list[dict[str, int | float]]) -> pd.DataFrame:
    added = pd.DataFrame(rows).astype(dict(TOY.dtypes))
    added.index = pd.Index(range(-1, -len(added) - 1, -1), name="record_id", dtype="int64")
    return added


def test_the_split_and_the_counts_read_the_toy_edges():
    counts = cell_counts(TOY_TRAIN, axes=TOY.cell_axes)
    assert counts["age_band"].unique().tolist() == ["<45", "45-69", ">=70"]
    short = counts.loc[counts["underrepresented"]]
    assert list(zip(short["age_band"], short["sex"], short["target"], strict=True)) == list(SHORT)


def test_a_request_keys_its_quota_by_the_toy_cells():
    request = Request(quota={SHORT[0]: 2}, frame=TOY)
    assert request.frame is TOY
    with pytest.raises(ValueError, match="not a positive row count"):
        Request(quota={("<55", "female", 1): 2}, frame=TOY)
    assert plan(TOY_TRAIN, 3, frame=TOY).frame is TOY
    with pytest.raises(TypeError, match="frame"):
        Request()  # ty: ignore[missing-argument]


def test_drops_read_the_toy_ranges_and_cells():
    request = Request(quota={SHORT[0]: 1}, frame=TOY)
    rows = toy_added(
        [
            {"age": 50, "sex": 0, "level": 1.25, "target": 1},
            {"age": 50, "sex": 0, "level": 9.0, "target": 1},
            {"age": 36, "sex": 0, "level": 1.25, "target": 1},
            {"age": 51, "sex": 0, "level": 1.5, "target": 1},
        ]
    )
    assert drops(rows, TOY_TRAIN, request) == (None, Drop.RANGE, Drop.CELL, Drop.QUOTA)


def test_check_holds_a_toy_baseline_to_the_toy_contract():
    request = Request(quota={SHORT[0]: 1}, frame=TOY)
    added = toy_added([{"age": 50, "sex": 0, "level": 1.25, "target": 1}])
    weights = pd.Series(1.0, index=TOY_TRAIN.index, name=SAMPLE_WEIGHT)
    check(Baseline(added, weights, {}), TOY_TRAIN, request)
    with pytest.raises(OutputContractError, match="level has extra decimals"):
        check(Baseline(added.assign(level=1.255), weights, {}), TOY_TRAIN, request)
    other_frame = UCI_FRAME
    with pytest.raises(OutputContractError, match="columns are"):
        check(Baseline(no_rows(other_frame), weights, {}), TOY_TRAIN, Request(frame=TOY))
    assert no_rows(TOY).columns.tolist() == ["age", "sex", "level", "target"]


def test_smote_fills_a_toy_request():
    request = Request(quota={SHORT[0]: 3, SHORT[1]: 2}, frame=TOY, seed=0)
    baseline = augment(TOY_TRAIN, Method.SMOTE, request)
    assert baseline.added.columns.tolist() == ["age", "sex", "level", "target"]
    assert len(baseline.added) == 5
    real = training_set(TOY_TRAIN, baseline, frame=TOY)
    assert real.columns.tolist() == ["age", "sex", "level", "target", SAMPLE_WEIGHT]
    hundredths = (baseline.added["level"] * 100).round().astype(int)
    assert (hundredths % 10 != 0).any(), "SMOTE kept one decimal, not the toy frame's two"


def test_adasyn_fills_a_toy_request():
    request = Request(quota={SHORT[0]: 3, SHORT[1]: 2}, frame=TOY, seed=0)
    baseline = augment(TOY_TRAIN, Method.ADASYN, request)
    assert baseline.added.columns.tolist() == ["age", "sex", "level", "target"]
    assert len(baseline.added) == 5


@pytest.mark.parametrize("method", [Method.NONE, Method.CLASS_WEIGHT])
def test_a_control_adds_no_rows_in_the_toy_columns(method):
    request = plan(TOY_TRAIN, 0, frame=TOY)
    assert request.frame is TOY
    baseline = augment(TOY_TRAIN, method, request)
    assert baseline.added.empty
    assert baseline.added.columns.tolist() == ["age", "sex", "level", "target"]
    assert dict(baseline.added.dtypes) == dict(TOY.dtypes)
    assert len(baseline.weights) == len(TOY_TRAIN)


def test_within_split_reads_the_toy_numeric_columns():
    rows = toy_added(
        [
            {"age": 50, "sex": 0, "level": 1.25, "target": 1},
            {"age": 50, "sex": 0, "level": 9.0, "target": 1},
        ]
    )
    inside = within_split(rows, TOY_TRAIN, TOY)
    assert inside.columns.tolist() == ["age", "level"]
    assert inside.all(axis="columns").tolist() == [True, False]


@pytest.mark.parametrize("method", [Method.CTGAN, Method.TVAE])
def test_a_synthesizer_fills_a_toy_request(method):
    request = Request(quota={SHORT[0]: 2}, frame=TOY, seed=0)
    baseline = augment(TOY_TRAIN, method, request, methods=FAST_METHODS)
    assert baseline.added.columns.tolist() == ["age", "sex", "level", "target"]
    assert baseline.added["age"].between(45, 69).all()
    assert baseline.added["target"].eq(1).all()


def test_the_sdv_metadata_reads_the_frame():
    assert metadata(TOY) == {
        "tables": {
            "toy": {
                "columns": {
                    "age": {"sdtype": "numerical", "computer_representation": "Int64"},
                    "sex": {"sdtype": "categorical"},
                    "level": {"sdtype": "numerical", "computer_representation": "Float"},
                    "target": {"sdtype": "categorical"},
                }
            }
        }
    }
    tables: Any = fidelity_module.metadata(TOY)["tables"]
    assert list(tables) == ["toy"]


def test_the_sdv_metadata_of_uci_names_its_table_and_columns():
    tables: Any = metadata(UCI_FRAME)["tables"]
    assert list(tables) == [UCI_FRAME.name]
    columns = tables[UCI_FRAME.name]["columns"]
    assert list(columns) == list(UCI_FRAME.columns)
    assert columns["age"] == {"sdtype": "numerical", "computer_representation": "Int64"}
    assert columns["oldpeak"] == {"sdtype": "numerical", "computer_representation": "Float"}
    assert columns["cp"] == {"sdtype": "categorical"}
    assert columns["target"] == {"sdtype": "categorical"}


def test_the_classifier_reads_the_frame():
    transformers = build(TOY).named_steps["features"].transformers
    assert [(name, columns) for name, _, columns in transformers] == [
        ("measured", ["age", "level"]),
        ("coded", ["sex"]),
    ]
    probability = probabilities(TOY_TRAIN.assign(**{SAMPLE_WEIGHT: 1.0}), TOY_PARTS.test, frame=TOY)
    assert probability.between(0, 1).all()
    assert probability.index.equals(TOY_PARTS.test.index)


HEAVY = replace(
    TOY,
    name="heavy",
    features=(*TOY.features, "weight"),
    categorical=(*TOY.categorical, "weight"),
    codebook={**TOY.codebook, "weight": {0: "light", 1: "heavy"}},
    descriptions={**TOY.descriptions, "weight": "toy weight bracket"},
)
"""The toy frame with a coded feature named `weight`, as TableShift's Diabetes frame holds."""

HEAVY_TRAIN = TOY_TRAIN.assign(weight=TOY_TRAIN.index % 2).loc[:, list(HEAVY.columns)]
HEAVY_TEST = TOY_PARTS.test.assign(weight=TOY_PARTS.test.index % 2).loc[:, list(HEAVY.columns)]


def test_the_training_set_keeps_a_weight_feature_beside_the_sample_weights():
    baseline = augment(HEAVY_TRAIN, Method.CLASS_WEIGHT, Request(frame=HEAVY))
    training = training_set(HEAVY_TRAIN, baseline, frame=HEAVY)
    assert training.columns.tolist() == [*HEAVY.columns, SAMPLE_WEIGHT]
    assert training["weight"].tolist() == HEAVY_TRAIN["weight"].tolist()
    assert training[SAMPLE_WEIGHT].tolist() == baseline.weights.tolist()


def test_class_weights_fit_a_frame_with_a_coded_weight_feature():
    baseline = augment(HEAVY_TRAIN, Method.CLASS_WEIGHT, Request(frame=HEAVY))
    training = training_set(HEAVY_TRAIN, baseline, frame=HEAVY)
    probability = probabilities(training, HEAVY_TEST, frame=HEAVY)
    assert probability.between(0, 1).all()


def test_fidelity_reads_the_toy_table():
    scores = fidelity(TOY_TRAIN, TOY_PARTS.test, frame=TOY)
    assert set(scores) == {Measure.QUALITY, Measure.COLUMN_SHAPES, Measure.COLUMN_PAIR_TRENDS}
    assert all(0 <= value <= 1 for value in scores.values())


def test_copies_and_distances_read_the_toy_columns():
    test = TOY_PARTS.test
    rows = test.head(2).assign(extra=1)
    assert copies(rows, test, frame=TOY) == 2
    assert decontaminated(test, [rows], frame=TOY).index.equals(test.index[2:])


def test_distances_read_the_toy_metadata():
    train = toy_added(
        [
            {"age": 30, "sex": 0, "level": 0.5, "target": 0},
            {"age": 90, "sex": 1, "level": 4.5, "target": 1},
        ]
    )
    rows = toy_added(
        [
            {"age": 30, "sex": 0, "level": 4.5, "target": 0},
            {"age": 60, "sex": 1, "level": 4.5, "target": 1},
        ]
    )
    # Nearest rows: a level gap of 4 over a range of 4, then an age gap of 30 over 60, each
    # averaged over the 4 columns, so 0.25 and 0.125.
    near = distances(rows, train, frame=TOY)
    assert near == pytest.approx({Measure.DCR_P5: 0.13125, Measure.DCR_MEDIAN: 0.1875})


def test_scopes_and_the_held_out_ratio_read_the_toy_edges():
    test = TOY_PARTS.test
    covered = in_scope(test, Scope.FLAGGED, SHORT, edges=TOY.edges)
    assert covered.tolist() == test["age"].between(45, 69).tolist()
    probability = pd.Series(0.6, index=test.index)
    scores = utility(test, probability, SHORT, edges=TOY.edges)
    assert not math.isnan(scores[Measure.RECALL, Scope.FLAGGED])
    # Toy cells of 25 hold out 5 of them, 20 kept; under UCI's edge the ratio would be 9/26.
    assert held_out_ratio(TOY_PARTS, axes=TOY.cell_axes) == pytest.approx(0.25)


def test_the_experiment_requests_read_the_toy_frame():
    assert flagged(TOY_TRAIN, TOY_EXPERIMENT, axes=TOY.cell_axes) == SHORT
    gap = gap_request(TOY_TRAIN, TOY_EXPERIMENT, seed=0, frame=TOY, rows=(), source_name="")
    assert gap.frame is TOY
    assert list(gap.quota) == list(SHORT)
    replica = replica_request(TOY_TRAIN, TOY_EXPERIMENT, seed=0, frame=TOY)
    assert replica.frame is TOY
    assert replica.rows == len(TOY_TRAIN)


def test_a_toy_experiment_runs_end_to_end():
    arms = {name: ARMS[name] for name in TOY_EXPERIMENT.arms}
    scores = run(toy_records(), TOY_EXPERIMENT, arms, frame=TOY, rows=(), source_name="")
    added = [
        s for s in scores if (s.arm, s.source, s.measure) == ("smote", Source.ADDED, Measure.ROWS)
    ]
    assert [s.value for s in added] == [30.0, 30.0]
    assert {s.holdout for s in scores} == {0, 1}
    ratios = [s.value for s in scores if s.measure is Measure.HELD_OUT_RATIO]
    assert ratios == pytest.approx([0.25, 0.25])
    flagged_recall = [
        s for s in scores if (s.arm, s.measure, s.scope) == ("smote", Measure.RECALL, Scope.FLAGGED)
    ]
    assert {s.source for s in flagged_recall} == {Source.AUGMENTED, Source.REPLICA}
    assert not any(math.isnan(s.value) for s in flagged_recall)


def test_a_rehearsal_answers_in_its_own_frame():
    records = toy_records()
    send = CannedSend(Data(records, TOY, (), "toy", None), TOY_EXPERIMENT, SETTINGS)
    cell = SHORT[0]
    interval = intervals(cell, TOY_TRAIN, frame=TOY)
    guidance = Guidance(cell=cell, sex=0, label=1, records=3, interval=interval)
    answer = send(
        Call(SETTINGS, 0, 1, *render(guidance, 5, SETTINGS.guidance, frame=TOY), frame=TOY)
    )
    canned = json.loads(answer.text or "")["records"]
    assert len(canned) == 5
    assert all(set(record) == set(TOY.columns) for record in canned)
    assert validate(canned, frame=TOY).passed == 5


def test_a_rehearsal_refuses_a_call_for_another_frame():
    send = CannedSend(GRADED_DATA, SMALL, SETTINGS)
    with pytest.raises(GenerationError, match="toy"):
        send(Call(SETTINGS, 0, 1, "system", "user", frame=TOY))


@pytest.mark.parametrize(
    ("helper", "args"),
    [
        pytest.param(flagged, (TOY_TRAIN, TOY_EXPERIMENT), id="flagged"),
        pytest.param(requests_module._cells, (TOY_TRAIN,), id="_cells"),
        pytest.param(held_out_ratio, (TOY_PARTS,), id="held_out_ratio"),
        pytest.param(Strata.CELL.grid, (), id="grid"),
        pytest.param(stratum_keys, (TOY_TRAIN, Strata.CELL), id="stratum_keys"),
    ],
)
def test_named_helpers_require_axes(helper, args):
    with pytest.raises(TypeError, match="axes"):
        helper(*args)


@pytest.mark.parametrize(
    ("helper", "args"),
    [
        pytest.param(in_scope, (TOY_PARTS.test, Scope.ALL, SHORT), id="in_scope"),
        pytest.param(
            utility,
            (TOY_PARTS.test, pd.Series(0.5, index=TOY_PARTS.test.index), SHORT),
            id="utility",
        ),
    ],
)
def test_named_helpers_require_edges(helper, args):
    with pytest.raises(TypeError, match="edges"):
        helper(*args)


@pytest.mark.parametrize(
    ("helper", "args"),
    [
        pytest.param(Strata.CELL.grid, (), id="grid"),
        pytest.param(requests_module._short, (TOY_TRAIN, TOY_EXPERIMENT), id="_short"),
    ],
)
def test_axes_are_keyword_only(helper, args):
    with pytest.raises(TypeError, match="positional"):
        helper(*args, TOY.cell_axes)
    assert helper(*args, axes=TOY.cell_axes)


def test_score_refuses_a_frame_with_its_own_axes():
    arms = {name: ARMS[name] for name in TOY_EXPERIMENT.arms}
    with pytest.raises(ContractError, match=r"^score reads person cells .* route by complexity$"):
        run(nonperson_records(), TOY_EXPERIMENT, arms, frame=NONPERSON, rows=(), source_name="")


def test_score_holdout_refuses_a_frame_with_its_own_axes():
    arms = {name: ARMS[name] for name in TOY_EXPERIMENT.arms}
    parts = split(nonperson_records(), seed=0, axes=NONPERSON.cell_axes)
    with pytest.raises(ContractError, match=r"^score reads person cells .* route by complexity$"):
        score_holdout(parts, TOY_EXPERIMENT, arms, frame=NONPERSON, rows=(), source_name="")
