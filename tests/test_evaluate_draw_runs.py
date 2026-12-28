"""E24: `bko-draw` on the grouped, automatic-codes and UCI frames, each run in ten slices."""

from __future__ import annotations

import dataclasses
from typing import Final

import pytest

from bko.evaluate.data import Dataset
from bko.evaluate.experiment import PAID_ARMS, Removal
from bko.evaluate.named_runs import RUNS
from bko.evaluate.reference import REFERENCE, reference_of
from bko.evaluate.runs_diabetes import E6_SETTINGS
from bko.evaluate.runs_draw import DRAW_RUNS, E24
from bko.gaps.quota import QuotaRule
from bko.generate.messages import SETTINGS
from tests._named_run_keys import LETTERS


GROUPS_ARMS: Final = ("none", "real", "bko-direct", "bko-coherent", "bko-draw")
ARMS: Final = ("none", "real", "bko-direct", "bko-draw")
MEN_60S: Final = ("6-7", "male", 1)

RUN_LITERALS: Final = [
    ("groups-thin", Dataset.DIABETES_GROUPS, MEN_60S, 0.985, GROUPS_ARMS, 1269, 0.0902),
    ("groups-empty", Dataset.DIABETES_GROUPS, MEN_60S, 1.0, GROUPS_ARMS, 1269, 0.0902),
    ("auto-thin", Dataset.DIABETES_CODES_AUTO_LOCAL, MEN_60S, 0.985, ARMS, 1269, 0.0902),
    ("auto-empty", Dataset.DIABETES_CODES_AUTO_LOCAL, MEN_60S, 1.0, ARMS, 1269, 0.0902),
    ("uci", Dataset.UCI, ("<55", "male", 1), 1.0, ARMS, 32, 0.4622),
]
"""Each E24 run: its dataset, removed cell and fraction, arms, fill target and cutoff."""

NAMES: Final = [name for name, *_ in RUN_LITERALS]


@pytest.mark.parametrize(
    ("name", "dataset", "cell", "fraction", "arms", "fill_to", "cutoff"), RUN_LITERALS
)
def test_draw_runs_hold_their_literals(name, dataset, cell, fraction, arms, fill_to, cutoff):
    run = RUNS[f"e24-{name}"]
    experiment = run.experiment
    assert run.dataset is dataset
    assert run.settings == (SETTINGS if name == "uci" else E6_SETTINGS)
    assert experiment.removal == Removal(cell, fraction)
    assert experiment.arms == arms
    assert experiment.candidate == "bko-draw"
    assert experiment.comparators == ("bko-direct", "none")
    assert experiment.holdout_seeds == tuple(range(100))
    assert experiment.quota_rule is QuotaRule.EXPECTED
    assert (experiment.threshold, experiment.fill_to, experiment.cutoff) == (20, fill_to, cutoff)
    assert not experiment.decontaminate
    assert (experiment.replica_arms, experiment.replica_rows) == ((), None)
    assert experiment.criteria == ()
    assert not set(experiment.arms) & PAID_ARMS


@pytest.mark.parametrize("name", NAMES)
def test_each_e24_run_keeps_e23s_other_settings(name):
    base = RUNS["e23-thin" if name.endswith("thin") else "e23-empty"].experiment
    changed = {"arms", "candidate"} | ({"removal", "fill_to", "cutoff"} if name == "uci" else set())
    experiment = RUNS[f"e24-{name}"].experiment
    differing = {
        field.name
        for field in dataclasses.fields(experiment)
        if getattr(experiment, field.name) != getattr(base, field.name)
    }
    assert differing == changed


def test_the_e24_names_are_the_wholes_and_their_slices():
    names = [f"e24-{name}{letter}" for name in NAMES for letter in ("", *LETTERS)]
    for runs in (DRAW_RUNS, RUNS):
        assert [name for name in runs if name.startswith("e24-")] == names
    assert list(E24) == NAMES


@pytest.mark.parametrize("name", NAMES)
def test_each_e24_runs_slices_take_ten_holdouts_in_order(name):
    whole = RUNS[f"e24-{name}"]
    for index, letter in enumerate(LETTERS):
        part = RUNS[f"e24-{name}{letter}"]
        assert part.experiment.holdout_seeds == tuple(range(10 * index, 10 * index + 10))
        assert (part.settings, part.dataset) == (whole.settings, whole.dataset)


@pytest.mark.parametrize("name", NAMES)
def test_the_reference_of_an_e24_run_is_bko_direct(name):
    assert REFERENCE[f"e24-{name}"] == "bko-direct"
    removal = RUNS[f"e24-{name}"].experiment.removal
    assert removal is not None
    for run in (f"e24-{name}", f"e24-{name}c"):
        assert reference_of(run, RUNS[run].experiment, RUNS) == ("bko-direct", removal.cell)
