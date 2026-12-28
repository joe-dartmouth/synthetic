"""`wholes_of`: each registered holdout slice maps to the runs it slices, and no other run does."""

from __future__ import annotations

import dataclasses

import pytest

from bko.evaluate.data import Dataset
from bko.evaluate.named_run import holdout_slices
from bko.evaluate.named_runs import RUNS, NamedRun, sliced, wholes_of
from bko.evaluate.runs_diabetes import E6_SETTINGS
from bko.evaluate.runs_published import P1, P1_PARTIAL
from bko.generate.messages import SETTINGS
from tests._named_run_keys import KEYS, LETTERS, P1_LETTERS


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")


def test_the_runs_keys_are_the_literal_list():
    assert tuple(RUNS) == KEYS


@pytest.mark.parametrize(
    ("name", "dataset", "rows", "fill_to"),
    [
        ("p4-ma", Dataset.CRC_MA, 7_634, 203),
        ("p4-tx", Dataset.CRC_TX, 9_276, 151),
        ("p4-national", Dataset.CRC_NATIONAL, 27_253, 543),
    ],
)
def test_the_p4_runs_ask_a_replica_at_the_excerpts_row_count(name, dataset, rows, fill_to):
    run = RUNS[name]
    assert (run.dataset, run.settings) == (dataset, E6_SETTINGS)
    experiment = run.experiment
    assert experiment.replica_rows == rows
    assert experiment.fill_to == fill_to
    assert experiment.removal is None
    assert experiment.holdout_seeds == (0, 1)
    assert experiment.arms == ("none", "bko-direct")
    assert (experiment.candidate, experiment.comparators) == ("bko-direct", ("none",))
    assert experiment.replica_arms == ("bko-direct",)
    assert experiment.flagged_cell == (">=65", "female", 1)
    assert experiment.criteria == ()


@pytest.mark.parametrize(
    "entry",
    [
        "e6",
        "e9",
        "e10-pram",
        "e12",
        "e14",
        "e15",
        "e16",
        "e17",
        "e19",
        "e19-supported",
        "e20",
        "e23",
        "e24-groups",
        "e24-auto",
        "e25",
        "e25-groups",
        "e25-supported",
        *(
            f"{dataset}{family}"
            for dataset in ("e26-support", "e26-physionet", "e26-nhamcs", "e27-acs")
            for family in ("", "-core", "-appendix")
        ),
        *(
            f"e21-{rule}"
            for rule in (
                "coverage",
                "coverage-two",
                "coverage-four",
                "coverage-eight",
                "expected-size",
                "recommended",
            )
        ),
        *(
            f"e22-{family}"
            for family in (
                "hand",
                "auto-lexical",
                "auto-local",
                "permuted",
                "codes-hand",
                "codes-auto-lexical",
                "codes-auto-local",
                "codes-permuted",
            )
        ),
    ],
)
@pytest.mark.parametrize("fraction", ["thin", "empty"])
@pytest.mark.parametrize("letter", list(LETTERS))
def test_each_slice_maps_to_its_fractions_run(entry, fraction, letter):
    assert wholes_of(f"{entry}-{fraction}{letter}") == {f"{entry}-{fraction}"}


@pytest.mark.parametrize("fraction", ["thin", "empty"])
def test_an_e9_run_is_its_e6_run_with_the_two_direct_arms_and_no_paid_arm(fraction):
    e6, e9 = RUNS[f"e6-{fraction}"], RUNS[f"e9-{fraction}"]
    assert (e9.settings, e9.dataset) == (e6.settings, e6.dataset)
    assert e9.experiment == dataclasses.replace(
        e6.experiment,
        arms=("none", "real", "bko-direct", "bko-logic"),
        replica_arms=(),
        replica_rows=None,
        candidate="bko-logic",
        comparators=("none", "bko-direct"),
    )


@pytest.mark.parametrize("name", ["e3-a", "e3-b"])
def test_each_e3_slice_maps_to_e3(name):
    assert wholes_of(name) == {"e3"}


@pytest.mark.parametrize("whole", ["e23-synthea", "e24-uci", "e25-synthea"])
@pytest.mark.parametrize("letter", list(LETTERS))
def test_each_slice_of_a_run_with_one_fraction_maps_to_it(whole, letter):
    assert wholes_of(f"{whole}{letter}") == {whole}


@pytest.mark.parametrize(
    "name",
    [
        "e1",
        "e6-thin",
        "e6-empty",
        "e9-thin",
        "e9-empty",
        "e6-curated",
        "e10-pilot-thin",
        "e10-pram-thin",
        "e10-pram-empty",
        "e12-thin",
        "e12-empty",
        "e3",
        "e13",
        "e13-controls",
        *(f"p3-{name}" for name in ("fifteen", "thirty", "fifty", "eighty", "ninetyfive")),
        *(f"e18-{name}" for name in ("two", "ten", "quarter", "half", "all")),
        "unregistered",
    ],
)
def test_a_run_that_slices_no_other_maps_to_nothing(name):
    assert wholes_of(name) == frozenset()


def test_a_slice_with_another_setting_than_its_whole_is_no_slice():
    whole, part = RUNS["e6-thin"], RUNS["e6-thina"]
    assert sliced(part, whole)
    other = dataclasses.replace(part.experiment, fill_to=whole.experiment.fill_to + 1)
    assert not sliced(NamedRun(other, part.settings, part.dataset), whole)
    assert not sliced(whole, part)


def test_a_slice_with_other_settings_or_another_dataset_is_no_slice():
    whole, part = RUNS["e6-thin"], RUNS["e6-thina"]
    settings = dataclasses.replace(part.settings, max_tokens=part.settings.max_tokens + 1)
    assert not sliced(NamedRun(part.experiment, settings, part.dataset), whole)
    dataset = next(d for d in Dataset if d is not part.dataset)
    assert not sliced(NamedRun(part.experiment, part.settings, dataset), whole)


@pytest.mark.parametrize("domain", ["id", "ood"])
@pytest.mark.parametrize("letter", list(P1_LETTERS))
def test_each_p1_slice_maps_to_its_partial_run(domain, letter):
    assert wholes_of(f"p1-{domain}-partial{letter}") == {f"p1-{domain}-partial"}


@pytest.mark.parametrize("domain", ["id", "ood"])
def test_p1s_slices_partition_its_holdouts_in_pairs(domain):
    whole = RUNS[f"p1-{domain}-partial"]
    parts = [RUNS[f"p1-{domain}-partial{letter}"] for letter in P1_LETTERS]
    seeds = tuple(seed for part in parts for seed in part.experiment.holdout_seeds)
    assert seeds == tuple(range(10)) == whole.experiment.holdout_seeds
    assert all(len(part.experiment.holdout_seeds) == 2 for part in parts)
    ceilings = sum(part.experiment.spend_ceiling for part in parts)
    assert ceilings == pytest.approx(whole.experiment.spend_ceiling)
    assert all((p.settings, p.dataset) == (whole.settings, whole.dataset) for p in parts)


def test_slices_refuse_holdouts_that_do_not_divide():
    with pytest.raises(ValueError, match="10 holdouts do not divide into 3 slices"):
        holdout_slices(P1_PARTIAL, 3, SETTINGS, Dataset.TABLESHIFT_ID, "p1-id-partial")


def test_slices_refuse_more_slices_than_letters():
    many = dataclasses.replace(P1_PARTIAL, holdout_seeds=tuple(range(54)))
    with pytest.raises(ValueError, match="27 slices need more than 26 letters"):
        holdout_slices(many, 27, SETTINGS, Dataset.TABLESHIFT_ID, "p1-id-partial")


def test_ten_slices_of_twenty_holdouts_are_ten_runs():
    whole = dataclasses.replace(P1_PARTIAL, holdout_seeds=tuple(range(20)))
    found = holdout_slices(whole, 10, SETTINGS, Dataset.TABLESHIFT_OOD, "p1-ood-partial")
    assert list(found) == [f"p1-ood-partial{letter}" for letter in "abcdefghij"]
    assert [run.experiment.holdout_seeds for run in found.values()] == [
        (2 * index, 2 * index + 1) for index in range(10)
    ]
    assert all(run.experiment.spend_ceiling == whole.spend_ceiling / 10 for run in found.values())
    assert all(run.dataset is Dataset.TABLESHIFT_OOD for run in found.values())


def test_slices_cut_the_whole_they_are_given():
    found = holdout_slices(P1, 5, SETTINGS, Dataset.TABLESHIFT_ID, "p1-id")
    assert all(not run.experiment.partial_replica for run in found.values())
    assert found["p1-ida"].experiment == dataclasses.replace(
        P1, holdout_seeds=(0, 1), spend_ceiling=P1.spend_ceiling / 5
    )


def test_a_slice_of_two_wholes_maps_to_both():
    twin = {**RUNS, "e6-twin": RUNS["e6-thin"]}
    assert wholes_of("e6-thina", twin) == {"e6-thin", "e6-twin"}
