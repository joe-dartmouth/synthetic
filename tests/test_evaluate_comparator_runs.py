"""The comparators' runs: each tool beside `bko-direct` and `bko-direct-2` on E23's frames."""

from __future__ import annotations

import hashlib
from dataclasses import fields

import pytest

from bko.baselines.request import Method
from bko.evaluate.classifier import Model
from bko.evaluate.data import Dataset
from bko.evaluate.experiment import DIRECT_2_ARM, DIRECT_ARM
from bko.evaluate.named_runs import RUNS, wholes_of
from bko.evaluate.panel import EXTRA
from bko.evaluate.reference import REFERENCE
from bko.evaluate.runs_comparators import (
    COMPARATOR_RUNS,
    FAMILIES,
    classifier_runs,
    comparator_runs,
)
from bko.evaluate.runs_confirmatory import CONFIRMATORY_CLASSIFIERS
from bko.gaps.quota import QuotaRule
from tests.test_base_unchanged import LATER


BASES = [("thin", "e23-thin"), ("empty", "e23-empty"), ("synthea", "e23-synthea")]

TIERS = [
    ("b6", str(Method.ARF), 100, "abcdefghij", BASES),
    ("b6", str(Method.FOREST_DIFFUSION), 10, "abcde", BASES),
    ("b4", str(Method.TABSYN), 10, "abcde", BASES),
    ("b4", str(Method.CUTS), 10, "abcde", BASES[:2]),
    ("b5", str(Method.GREAT), 10, "ab", BASES),
    ("b5", str(Method.REALTABFORMER), 10, "ab", BASES),
]
"""Each generator with its entry, holdout count, slice letters and frames, from its pilot on E6
thin holdout 0, B5's in two slices rather than the tier rule's five (ADRs
`research/tree-ensemble-comparators`, `research/modern-comparators` and
`research/language-model-comparators`, Pilot measurements and Decision 6)."""

GENERATOR_RUNS = [
    (entry, tool, holdouts, letters, family, base)
    for entry, tool, holdouts, letters, bases in TIERS
    for family, base in bases
]

CLASSIFIER_RUNS = [("b4", Model.TABPFN, 100, "abcdefghij", family, base) for family, base in BASES]
"""Each classifier run with its entry, holdout count, slice letters, frame and base run."""

DATASETS = {"thin": Dataset.DIABETES, "empty": Dataset.DIABETES, "synthea": Dataset.SYNTHEA}
"""Each comparator family's dataset."""
"""Each comparator family with the run whose frame, removal, settings and dataset it keeps."""

MAIN_DIGEST = "8c184ff67c540022c4db022a1f3c864b9c6b62bdf1fb89ecfbf32e937115c369"
"""The sha256 of `<key>\\t<repr(NamedRun)>\\n` over every key of `RUNS` at `origin/main` before
the comparators' runs, in `RUNS`' order; the runs later units add (`LATER`) are left out."""


@pytest.mark.parametrize(("entry", "tool", "holdouts", "letters", "family", "base"), GENERATOR_RUNS)
def test_every_comparator_run_scores_e23s_arms_and_one_tool_at_one_attempt(
    entry, tool, holdouts, letters, family, base
):
    name = f"{entry}-{tool}-{family}"
    experiment = RUNS[name].experiment
    assert experiment.arms == ("none", "real", "bko-direct", "bko-direct-2", tool)
    assert experiment.comparators == (tool, "none")
    _check_family(name, base, holdouts, letters, family)


@pytest.mark.parametrize(
    ("entry", "model", "holdouts", "letters", "family", "base"), CLASSIFIER_RUNS
)
def test_every_classifier_run_scores_e23s_arms_at_one_attempt(
    entry, model, holdouts, letters, family, base
):
    name = f"{entry}-{model}-{family}"
    experiment = RUNS[name].experiment
    assert experiment.arms == ("none", "real", "bko-direct", "bko-direct-2")
    assert experiment.comparators == ("none",)
    assert EXTRA[name] == (model,)
    _check_family(name, base, holdouts, letters, family)


def _check_family(name: str, base: str, holdouts: int, letters: str, family: str) -> None:
    """`name` keeps `base`'s frame and settings at one attempt; its slices cover its holdouts."""
    run, whole = RUNS[name], RUNS[base]
    experiment = run.experiment
    assert experiment.candidate == DIRECT_2_ARM
    assert experiment.quota_rule is QuotaRule.EXPECTED
    assert experiment.replica_arms == ()
    assert experiment.attempts == 1
    assert experiment.holdout_seeds == tuple(range(holdouts))
    for kept in ("removal", "fill_to", "quota_rule", "cutoff", "decontaminate", "threshold"):
        assert getattr(experiment, kept) == getattr(whole.experiment, kept), kept
    assert run.settings == whole.settings
    assert run.dataset is DATASETS[family]
    assert REFERENCE[name] == DIRECT_ARM
    slices = [key for key in COMPARATOR_RUNS if key.startswith(name) and key != name]
    assert slices == [f"{name}{letter}" for letter in letters]
    seeds = [seed for key in slices for seed in RUNS[key].experiment.holdout_seeds]
    assert seeds == list(range(holdouts))
    for key in slices:
        assert wholes_of(key) == {name}


ALL_RUNS = [
    *((f"{entry}-{tool}-{family}", tool, base) for entry, tool, *_, family, base in GENERATOR_RUNS),
    *(
        (f"{entry}-{model}-{family}", None, base)
        for entry, model, *_, family, base in CLASSIFIER_RUNS
    ),
]
"""Each comparator family with its tool arm, none for a classifier's, and its E23 run."""

VARIED = {"arms", "comparators", "holdout_seeds", "attempts"}
"""The experiment fields a comparator family sets apart from its E23 run."""


@pytest.mark.parametrize(("name", "tool", "base"), ALL_RUNS)
def test_every_family_shares_its_e23_run_but_for_tool_comparators_holdouts_and_attempts(
    name, tool, base
):
    experiment, e23 = RUNS[name].experiment, RUNS[base].experiment
    for field in fields(experiment):
        if field.name not in VARIED:
            assert getattr(experiment, field.name) == getattr(e23, field.name), field.name
    assert tuple(arm for arm in experiment.arms if arm != tool) == e23.arms
    assert experiment.comparators == ((tool,) if tool else ()) + ("none",)
    assert RUNS[name].settings == RUNS[base].settings
    assert RUNS[name].dataset is RUNS[base].dataset


def test_comparator_runs_cut_each_frame_into_its_slices():
    runs = comparator_runs("b6", "arf", holdouts=10, slices=5, frames=("synthea",))
    assert list(runs) == ["b6-arf-synthea", *(f"b6-arf-synthea{letter}" for letter in "abcde")]
    assert runs["b6-arf-synthea"].experiment.holdout_seeds == tuple(range(10))
    assert runs["b6-arf-syntheaa"].experiment.holdout_seeds == (0, 1)


def test_classifier_runs_cut_each_frame_into_its_slices():
    runs = classifier_runs("b4", Model.TABPFN, holdouts=10, slices=5, frames=("thin",))
    assert list(runs) == ["b4-tabpfn-thin", *(f"b4-tabpfn-thin{letter}" for letter in "abcde")]
    assert runs["b4-tabpfn-thina"].experiment.holdout_seeds == (0, 1)


def test_every_classifier_family_and_only_they_add_a_model_to_the_panel():
    """`tests/test_evaluate_confirmatory_runs.py` holds the confirmatory families' names."""
    development = {f"b4-{model}-{family}" for _, model, *_, family, _ in CLASSIFIER_RUNS}
    assert set(EXTRA) == development | set(CONFIRMATORY_CLASSIFIERS)


def test_comparator_runs_refuse_an_unknown_frame():
    with pytest.raises(KeyError):
        comparator_runs("b6", "arf", holdouts=10, slices=5, frames=("crc",))


def test_run_names_precede_p1_id():
    keys = list(RUNS)
    block = list(COMPARATOR_RUNS)
    start = keys.index("p1-id") - len(block)
    assert keys[start : keys.index("p1-id")] == block
    assert all(key.startswith(("b6-", "b4-", "b5-")) for key in block)


def test_no_existing_run_changed():
    later = COMPARATOR_RUNS.keys() | LATER
    lines = "".join(f"{key}\t{run!r}\n" for key, run in RUNS.items() if key not in later)
    assert hashlib.sha256(lines.encode()).hexdigest() == MAIN_DIGEST


def test_every_comparator_family_and_only_they_read_against_bko_direct():
    expected = (
        *(f"{entry}-{tool}-{family}" for entry, tool, *_, family, _ in GENERATOR_RUNS),
        *(f"{entry}-{model}-{family}" for entry, model, *_, family, _ in CLASSIFIER_RUNS),
    )
    assert expected == FAMILIES
    assert {name for name in REFERENCE if name.startswith(("b6-", "b4-", "b5-"))} == set(FAMILIES)
    assert {REFERENCE[name] for name in FAMILIES} == {DIRECT_ARM}


def test_b5_slice_a_holds_holdouts_0_to_4_and_slice_b_5_to_9():
    for tool in ("great", "realtabformer"):
        for frame, _ in BASES:
            name = f"b5-{tool}-{frame}"
            assert RUNS[f"{name}a"].experiment.holdout_seeds == (0, 1, 2, 3, 4)
            assert RUNS[f"{name}b"].experiment.holdout_seeds == (5, 6, 7, 8, 9)
