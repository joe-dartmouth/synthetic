"""`augment` and the controls: refusals, the contract check, and the methods that add no rows."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from functools import partial

import pandas as pd
import pytest

from bko.baselines import bench as bench_module
from bko.baselines.bench import BENCH, BenchSpec, bench_method
from bko.baselines.bench_weights import GPT2_MEDIUM
from bko.baselines.bootstrap import label_bootstrap
from bko.baselines.controls import no_augmentation
from bko.baselines.cuts_constraints import DIABETES_PAIRS, constraints
from bko.baselines.diffusion import tabddpm
from bko.baselines.errors import BaselineError, OutputContractError
from bko.baselines.methods import CUTS_SPEC, METHODS, augment
from bko.baselines.multilevel import hb_marginals
from bko.baselines.oversample import adasyn, smote
from bko.baselines.pooling import eb_marginals, marginals, row_resample
from bko.baselines.records import unit_weights
from bko.baselines.request import Method, Request, Strata
from bko.baselines.synthesizers import MAX_DRAWN_ROWS, ctgan, tvae
from bko.datasets.uci import UCI_FRAME
from bko.ontology.frames import DIABETES_FIELD_ROWS, DIABETES_FRAME
from tests._baselines_fixtures import (
    EVALUATION_COLUMNS,
    EVALUATION_DTYPES,
    QUOTA,
    TINY_CTGAN,
    TINY_TVAE,
    cells_of,
    common_split,
    fake_bench,
    fake_spawn,
    full_records,
)
from tests._bench_fixtures import fits
from tests.test_bench_contract import shared_script, tool_root


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

TRAIN = full_records()


def test_no_augmentation_adds_nothing_and_weights_one():
    result = augment(TRAIN, Method.NONE, Request(frame=UCI_FRAME))
    assert result.added.empty
    assert list(result.added.columns) == EVALUATION_COLUMNS
    assert result.added.dtypes.astype(str).to_dict() == EVALUATION_DTYPES
    pd.testing.assert_series_equal(result.weights, unit_weights(TRAIN))


def test_class_weights_follow_n_over_k_n_c():
    small = pd.concat([TRAIN[TRAIN["target"] == 0].head(6), TRAIN[TRAIN["target"] == 1].head(2)])
    result = augment(small, Method.CLASS_WEIGHT, Request(frame=UCI_FRAME))
    weights = result.weights
    assert weights[small["target"] == 0].tolist() == pytest.approx([8 / 12] * 6)
    assert weights[small["target"] == 1].tolist() == pytest.approx([2.0] * 2)
    assert weights.sum() == pytest.approx(8)
    assert result.params["weights"] == {0: pytest.approx(8 / 12), 1: pytest.approx(2.0)}


@pytest.mark.parametrize("control", [Method.NONE, Method.CLASS_WEIGHT])
def test_a_control_refuses_rows(control):
    with pytest.raises(BaselineError, match="needs no rows"):
        augment(TRAIN, control, Request(quota={(1,): 1}, strata=Strata.LABEL, frame=UCI_FRAME))


def test_a_row_adding_method_refuses_an_empty_request():
    with pytest.raises(BaselineError, match="needs at least one row"):
        augment(
            TRAIN, Method.SMOTE, Request(frame=UCI_FRAME), methods={Method.SMOTE: no_augmentation}
        )


def test_augment_refuses_a_broken_output():
    with pytest.raises(OutputContractError, match="rows per stratum"):
        augment(
            TRAIN,
            Method.SMOTE,
            Request(quota=QUOTA, frame=UCI_FRAME),
            methods={Method.SMOTE: no_augmentation},
        )


def test_every_method_has_a_runner():
    assert set(METHODS) == set(Method)


def test_one_request_gives_every_method_the_same_rows_per_cell():
    runners = [
        smote,
        adasyn,
        partial(ctgan, parameters=TINY_CTGAN),
        partial(tvae, parameters=TINY_TVAE),
    ]
    request = Request(quota=QUOTA, frame=UCI_FRAME)
    cells = [cells_of(runner(TRAIN, request).added) for runner in runners]
    assert all(cell == cells[0] for cell in cells)


def test_each_name_runs_its_own_method():
    assert METHODS[Method.NONE] is no_augmentation
    assert METHODS[Method.SMOTE] is smote
    assert METHODS[Method.ADASYN] is adasyn
    assert METHODS[Method.CTGAN] is ctgan
    assert METHODS[Method.TVAE] is tvae
    assert METHODS[Method.TABDDPM] is tabddpm
    assert METHODS[Method.LABEL_BOOTSTRAP] is label_bootstrap
    assert METHODS[Method.ROW_RESAMPLE] is row_resample
    assert METHODS[Method.MARGINALS] is marginals
    assert METHODS[Method.EB_MARGINALS] is eb_marginals
    assert METHODS[Method.HB_MARGINALS] is hb_marginals


TREE_SPECS = {
    Method.ARF: BenchSpec(
        "arf", "cpu", fit_timeout=604800, draw_timeout=600, batch=10_000, limit=MAX_DRAWN_ROWS
    ),
    Method.FOREST_DIFFUSION: BenchSpec(
        "forest-diffusion",
        "cpu",
        fit_timeout=604800,
        draw_timeout=3600,
        batch=10_000,
        limit=MAX_DRAWN_ROWS,
        threads=8,
        parameters=(
            ("n_t", 50),
            ("duplicate_K", 100),
            ("max_depth", 7),
            ("n_estimators", 100),
            ("eta", 0.3),
        ),
    ),
}
"""The tree-ensemble comparators' specs (ADR `research/tree-ensemble-comparators`, Decision)."""


MODERN_SPECS = {
    Method.TABSYN: BenchSpec(
        "tabsyn",
        "cuda",
        fit_timeout=604800,
        draw_timeout=3600,
        batch=10_000,
        limit=MAX_DRAWN_ROWS,
        parameters=(("vae_epochs", 4000), ("diffusion_epochs", 10001), ("steps", 50)),
    ),
    Method.CUTS: BenchSpec(
        "cuts",
        "cuda",
        fit_timeout=604800,
        draw_timeout=3600,
        batch=10_000,
        limit=MAX_DRAWN_ROWS,
        conditional=True,
        parameters=(("base_model_epochs", 2000), ("finetuning_epochs", 200)),
    ),
}
"""TabSyn's and CuTS's specs (ADR `research/modern-comparators`, Decision)."""


LLM_SPECS = {
    Method.GREAT: BenchSpec(
        "great",
        "cuda",
        fit_timeout=604800,
        draw_timeout=14400,
        batch=10_000,
        limit=200_000,
        conditional=True,
        parameters=(
            ("epochs", 85),
            ("batch_size", 32),
            ("learning_rate", 5e-5),
            ("temperature", 0.7),
        ),
        weights=GPT2_MEDIUM,
    ),
    Method.REALTABFORMER: BenchSpec(
        "realtabformer",
        "cuda",
        fit_timeout=604800,
        draw_timeout=7200,
        batch=10_000,
        limit=MAX_DRAWN_ROWS,
        conditional=True,
        parameters=(("epochs", 1000), ("batch_size", 8), ("n_critic", 5), ("n_critic_stop", 2)),
    ),
}
"""GReaT's and REaLTabFormer's specs (ADR `research/language-model-comparators`, Decision)."""


@pytest.mark.parametrize("method", list(LLM_SPECS), ids=str)
def test_each_language_model_comparator_runs_its_own_bench_spec(method):
    assert BENCH[method] == LLM_SPECS[method]
    assert BENCH[method].tool == method.value


def test_great_loads_gpt2_medium_and_is_the_only_tool_with_weights():
    assert BENCH[Method.GREAT].weights == GPT2_MEDIUM
    assert [method for method, spec in BENCH.items() if spec.weights] == [Method.GREAT]


@pytest.mark.parametrize("method", list(MODERN_SPECS), ids=str)
def test_each_modern_comparator_runs_its_own_bench_spec(method):
    assert BENCH[method] == MODERN_SPECS[method]
    assert BENCH[method].tool == method.value


def test_cuts_runs_with_ks_constraints_on_the_diabetes_frame():
    knowledge = constraints(DIABETES_FIELD_ROWS, DIABETES_PAIRS, DIABETES_FRAME)
    expected = replace(BENCH[Method.CUTS], parameters=(*BENCH[Method.CUTS].parameters, *knowledge))
    assert expected == CUTS_SPEC
    assert dict(CUTS_SPEC.parameters)["frame"] == DIABETES_FRAME.name
    train, request = common_split()
    result = bench_method(CUTS_SPEC, spawn=fake_spawn)(train, request)
    assert result.params["implications"] == dict(knowledge)["implications"]


@pytest.mark.parametrize("method", list(TREE_SPECS), ids=str)
def test_each_tree_comparator_runs_its_own_bench_spec(method):
    assert BENCH[method] == TREE_SPECS[method]
    assert BENCH[method].tool == method.value


@pytest.mark.parametrize("method", list(TREE_SPECS), ids=str)
def test_each_tree_comparators_method_fits_with_its_spec(method, tmp_path, monkeypatch):
    """The method's runner starts its own tool's script with its spec's threads and parameters."""
    root = tool_root(tmp_path, shared_script(), method.value)
    monkeypatch.setattr(bench_module, "bench_root", lambda: root)
    train, request = common_split()
    with fits() as found:
        METHODS[method](train, request)
    [record] = found
    spec = BENCH[method]
    parameters = json.dumps(dict(spec.parameters), sort_keys=True)
    assert record["implementation"] == f"fake threads={spec.threads} parameters={parameters}"
    assert (record["tool"], record["threads"], record["device"]) == (
        spec.tool,
        spec.threads,
        spec.device,
    )


@pytest.mark.parametrize("method", list(BENCH), ids=str)
def test_each_bench_runner_fills_the_common_splits_quota(method):
    train, request = common_split()
    result = augment(train, method, request, methods={method: fake_bench(method)})
    assert cells_of(result.added) == Counter(QUOTA)
    assert list(result.added.columns) == EVALUATION_COLUMNS
    assert result.params["device"] == BENCH[method].device
