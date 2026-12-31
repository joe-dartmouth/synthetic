"""E25: `bko-draw`'s core ablations on four development frames, each run in ten slices."""

from __future__ import annotations

import dataclasses
from typing import Final

import pytest

from bko.evaluate.data import Dataset
from bko.evaluate.direct_arms import DIRECT_ARMS
from bko.evaluate.experiment import PAID_ARMS, REAL_ARM, Removal
from bko.evaluate.named_runs import RUNS
from bko.evaluate.reference import REFERENCE, reference_of
from bko.evaluate.run import ARMS
from bko.evaluate.runs_confirmatory import CONFIRMATORY_RUNS
from bko.evaluate.runs_diabetes import E6_SETTINGS
from bko.evaluate.runs_draw import DRAW_RUNS, E25
from bko.gaps.quota import QuotaRule
from bko.generate.messages import SETTINGS
from tests._named_run_keys import LETTERS


CORE: Final = (
    *("none", "real", "bko-direct", "bko-draw", "bko-draw-base", "bko-draw-nohier"),
    *("bko-draw-nocoherent", "bko-draw-nomap", "bko-draw-logic"),
)
THINNED: Final = (
    *("none", "real", "bko-direct", "bko-draw", "bko-draw-base", "bko-draw-nohier"),
    *("bko-draw-nocoherent", "bko-draw-nofloor", "bko-draw-nomap", "bko-draw-logic"),
)
"""The thinned runs hold `bko-draw-nofloor` too, whose cell keeps records under the floor."""
SUPPORTED: Final = ("none", "real", "bko-direct", "bko-draw", "bko-draw-kb")
"""Only the `diabetes-supported` runs hold `bko-draw-kb`, which refuses a free field."""
SUPPORTED_THINNED: Final = (
    *("none", "real", "bko-direct", "bko-draw", "bko-draw-nofloor", "bko-draw-kb"),
)
"""The thinned `diabetes-supported` run holds `bko-draw-nofloor` too, after `bko-draw`."""

MEN_60S: Final = ("6-7", "male", 1)

RUN_LITERALS: Final = [
    ("groups-thin", Dataset.DIABETES_GROUPS, MEN_60S, 0.985, THINNED, 1269, 0.0902),
    ("groups-empty", Dataset.DIABETES_GROUPS, MEN_60S, 1.0, CORE, 1269, 0.0902),
    ("thin", Dataset.DIABETES, MEN_60S, 0.985, THINNED, 1269, 0.0902),
    ("empty", Dataset.DIABETES, MEN_60S, 1.0, CORE, 1269, 0.0902),
    ("synthea", Dataset.SYNTHEA, (">=65", "female", 1), 0.9, THINNED, 20, 0.5),
    (
        *("supported-thin", Dataset.DIABETES_SUPPORTED, MEN_60S, 0.985),
        *(SUPPORTED_THINNED, 1269, 0.0902),
    ),
    ("supported-empty", Dataset.DIABETES_SUPPORTED, MEN_60S, 1.0, SUPPORTED, 1269, 0.0902),
]
"""Each E25 run: its dataset, removed cell and fraction, arms, fill target and cutoff."""

NAMES: Final = [name for name, *_ in RUN_LITERALS]


BASES: Final = {
    "groups-thin": "e24-groups-thin",
    "groups-empty": "e24-groups-empty",
    "thin": "e23-thin",
    "empty": "e23-empty",
    "synthea": "e23-synthea",
    "supported-thin": "e23-thin",
    "supported-empty": "e23-empty",
}
"""Each E25 run with the run whose experiment it takes."""


@pytest.mark.parametrize(
    ("name", "dataset", "cell", "fraction", "arms", "fill_to", "cutoff"), RUN_LITERALS
)
def test_ablation_runs_hold_their_literals(name, dataset, cell, fraction, arms, fill_to, cutoff):
    run = RUNS[f"e25-{name}"]
    experiment = run.experiment
    assert run.dataset is dataset
    assert run.settings == (SETTINGS if name == "synthea" else E6_SETTINGS)
    assert experiment.removal == Removal(cell, fraction)
    assert (experiment.threshold, experiment.fill_to, experiment.cutoff) == (20, fill_to, cutoff)
    assert not experiment.decontaminate
    assert experiment.arms == arms
    assert experiment.candidate == "bko-draw"
    assert experiment.comparators == ("bko-direct", "none")
    assert experiment.holdout_seeds == tuple(range(100))
    assert experiment.quota_rule is QuotaRule.EXPECTED
    assert (experiment.replica_arms, experiment.replica_rows) == ((), None)
    assert experiment.criteria == ()


def test_only_the_four_thinned_runs_hold_nofloor():
    """An emptied cell holds no record for the floor to redirect; every thinned E25 run does.

    `tests/test_evaluate_confirmatory_runs.py` holds the confirmatory runs that hold the arm.
    """
    after = {
        "groups-thin": "bko-draw-nocoherent",
        "thin": "bko-draw-nocoherent",
        "synthea": "bko-draw-nocoherent",
        "supported-thin": "bko-draw",
    }
    thinned = {
        f"e25-{name}{letter}": arm for name, arm in after.items() for letter in ("", *LETTERS)
    }
    holding = {key for key, run in RUNS.items() if "bko-draw-nofloor" in run.experiment.arms}
    assert holding - set(CONFIRMATORY_RUNS) == set(thinned)
    leaving = {name for name, _, _, fraction, *_ in RUN_LITERALS if fraction < 1}
    assert leaving == set(after), "each E25 run whose removal leaves records"
    for key, arm in thinned.items():
        arms = RUNS[key].experiment.arms
        assert arms[arms.index(arm) + 1] == "bko-draw-nofloor"
    supported = RUNS["e25-supported-thin"].experiment.arms
    assert supported[supported.index("bko-draw-nofloor") + 1] == "bko-draw-kb"


@pytest.mark.parametrize(("name", "base"), list(BASES.items()))
def test_each_run_keeps_its_base_experiment_but_for_its_arms(name, base):
    experiment, theirs = RUNS[f"e25-{name}"].experiment, RUNS[base].experiment
    for field in dataclasses.fields(experiment):
        if field.name not in {"arms", "comparators", "candidate"}:
            assert getattr(experiment, field.name) == getattr(theirs, field.name), field.name


def test_the_e25_names_are_the_wholes_and_their_slices():
    names = [f"e25-{name}{letter}" for name in NAMES for letter in ("", *LETTERS)]
    assert [name for name in DRAW_RUNS if name.startswith("e25-")] == names
    assert names == [name for name in RUNS if name.startswith("e25-")]
    assert list(E25) == NAMES


@pytest.mark.parametrize("name", NAMES)
def test_each_run_holds_runnable_free_arms_in_ten_slices(name):
    whole = RUNS[f"e25-{name}"]
    assert set(whole.experiment.arms) <= {REAL_ARM, *ARMS, *DIRECT_ARMS}
    assert not set(whole.experiment.arms) & PAID_ARMS
    for index, letter in enumerate(LETTERS):
        part = RUNS[f"e25-{name}{letter}"]
        assert part.experiment.holdout_seeds == tuple(range(10 * index, 10 * index + 10))
        assert (part.settings, part.dataset) == (whole.settings, whole.dataset)
        assert part.experiment.arms == whole.experiment.arms


@pytest.mark.parametrize("name", NAMES)
def test_the_reference_of_an_e25_run_is_bko_direct(name):
    assert REFERENCE[f"e25-{name}"] == "bko-direct"
    removal = RUNS[f"e25-{name}"].experiment.removal
    assert removal is not None
    for run in (f"e25-{name}", f"e25-{name}c"):
        assert reference_of(run, RUNS[run].experiment, RUNS) == ("bko-direct", removal.cell)
