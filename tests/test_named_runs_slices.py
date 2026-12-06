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


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

LETTERS = "abcdefghij"
P1_LETTERS = "abcde"


KEYS = [
    "e1",
    "g3-cell",
    "g3-coherent",
    "g3-findings",
    "g3-ontology",
    "g3-profile",
    "g3-summary",
    "g4-low",
    "g4-medium",
    "e3",
    "e3-a",
    "e3-b",
    "e4-thirty",
    "e4-forty",
    "e4-eighty",
    "e5-quarter",
    "e5-half",
    "e5-threequarters",
    "g2",
    "b1-uci",
    "b1-synthea",
    "b2-uci",
    "b2-synthea",
    "b3-uci",
    "b3-synthea",
    "g6-sonnet",
    "g6-gemma",
    "g6-nemotron",
    "g6-olmo",
    "g6-gemmathink",
    "g6-nemotronthink",
    "e6-thin",
    "e6-thina",
    "e6-thinb",
    "e6-thinc",
    "e6-thind",
    "e6-thine",
    "e6-thinf",
    "e6-thing",
    "e6-thinh",
    "e6-thini",
    "e6-thinj",
    "e6-empty",
    "e6-emptya",
    "e6-emptyb",
    "e6-emptyc",
    "e6-emptyd",
    "e6-emptye",
    "e6-emptyf",
    "e6-emptyg",
    "e6-emptyh",
    "e6-emptyi",
    "e6-emptyj",
    "e9-thin",
    "e9-thina",
    "e9-thinb",
    "e9-thinc",
    "e9-thind",
    "e9-thine",
    "e9-thinf",
    "e9-thing",
    "e9-thinh",
    "e9-thini",
    "e9-thinj",
    "e9-empty",
    "e9-emptya",
    "e9-emptyb",
    "e9-emptyc",
    "e9-emptyd",
    "e9-emptye",
    "e9-emptyf",
    "e9-emptyg",
    "e9-emptyh",
    "e9-emptyi",
    "e9-emptyj",
    "e6-curated",
    "e10-pilot-thin",
    "e10-pilot-empty",
    "e10-pram-thin",
    "e10-pram-thina",
    "e10-pram-thinb",
    "e10-pram-thinc",
    "e10-pram-thind",
    "e10-pram-thine",
    "e10-pram-thinf",
    "e10-pram-thing",
    "e10-pram-thinh",
    "e10-pram-thini",
    "e10-pram-thinj",
    "e10-pram-empty",
    "e10-pram-emptya",
    "e10-pram-emptyb",
    "e10-pram-emptyc",
    "e10-pram-emptyd",
    "e10-pram-emptye",
    "e10-pram-emptyf",
    "e10-pram-emptyg",
    "e10-pram-emptyh",
    "e10-pram-emptyi",
    "e10-pram-emptyj",
    "g5",
    "e12-thin",
    "e12-thina",
    "e12-thinb",
    "e12-thinc",
    "e12-thind",
    "e12-thine",
    "e12-thinf",
    "e12-thing",
    "e12-thinh",
    "e12-thini",
    "e12-thinj",
    "e12-empty",
    "e12-emptya",
    "e12-emptyb",
    "e12-emptyc",
    "e12-emptyd",
    "e12-emptye",
    "e12-emptyf",
    "e12-emptyg",
    "e12-emptyh",
    "e12-emptyi",
    "e12-emptyj",
    "e13",
    "e14-thin",
    "e14-thina",
    "e14-thinb",
    "e14-thinc",
    "e14-thind",
    "e14-thine",
    "e14-thinf",
    "e14-thing",
    "e14-thinh",
    "e14-thini",
    "e14-thinj",
    "e14-empty",
    "e14-emptya",
    "e14-emptyb",
    "e14-emptyc",
    "e14-emptyd",
    "e14-emptye",
    "e14-emptyf",
    "e14-emptyg",
    "e14-emptyh",
    "e14-emptyi",
    "e14-emptyj",
    "e15-thin",
    "e15-thina",
    "e15-thinb",
    "e15-thinc",
    "e15-thind",
    "e15-thine",
    "e15-thinf",
    "e15-thing",
    "e15-thinh",
    "e15-thini",
    "e15-thinj",
    "e15-empty",
    "e15-emptya",
    "e15-emptyb",
    "e15-emptyc",
    "e15-emptyd",
    "e15-emptye",
    "e15-emptyf",
    "e15-emptyg",
    "e15-emptyh",
    "e15-emptyi",
    "e15-emptyj",
    "e16-thin",
    "e16-thina",
    "e16-thinb",
    "e16-thinc",
    "e16-thind",
    "e16-thine",
    "e16-thinf",
    "e16-thing",
    "e16-thinh",
    "e16-thini",
    "e16-thinj",
    "e16-empty",
    "e16-emptya",
    "e16-emptyb",
    "e16-emptyc",
    "e16-emptyd",
    "e16-emptye",
    "e16-emptyf",
    "e16-emptyg",
    "e16-emptyh",
    "e16-emptyi",
    "e16-emptyj",
    "e17-thin",
    "e17-thina",
    "e17-thinb",
    "e17-thinc",
    "e17-thind",
    "e17-thine",
    "e17-thinf",
    "e17-thing",
    "e17-thinh",
    "e17-thini",
    "e17-thinj",
    "e17-empty",
    "e17-emptya",
    "e17-emptyb",
    "e17-emptyc",
    "e17-emptyd",
    "e17-emptye",
    "e17-emptyf",
    "e17-emptyg",
    "e17-emptyh",
    "e17-emptyi",
    "e17-emptyj",
    "p3-fifteen",
    "p3-fifteena",
    "p3-fifteenb",
    "p3-fifteenc",
    "p3-fifteend",
    "p3-fifteene",
    "p3-fifteenf",
    "p3-fifteeng",
    "p3-fifteenh",
    "p3-fifteeni",
    "p3-fifteenj",
    "p3-thirty",
    "p3-thirtya",
    "p3-thirtyb",
    "p3-thirtyc",
    "p3-thirtyd",
    "p3-thirtye",
    "p3-thirtyf",
    "p3-thirtyg",
    "p3-thirtyh",
    "p3-thirtyi",
    "p3-thirtyj",
    "p3-fifty",
    "p3-fiftya",
    "p3-fiftyb",
    "p3-fiftyc",
    "p3-fiftyd",
    "p3-fiftye",
    "p3-fiftyf",
    "p3-fiftyg",
    "p3-fiftyh",
    "p3-fiftyi",
    "p3-fiftyj",
    "p3-eighty",
    "p3-eightya",
    "p3-eightyb",
    "p3-eightyc",
    "p3-eightyd",
    "p3-eightye",
    "p3-eightyf",
    "p3-eightyg",
    "p3-eightyh",
    "p3-eightyi",
    "p3-eightyj",
    "p3-ninetyfive",
    "p3-ninetyfivea",
    "p3-ninetyfiveb",
    "p3-ninetyfivec",
    "p3-ninetyfived",
    "p3-ninetyfivee",
    "p3-ninetyfivef",
    "p3-ninetyfiveg",
    "p3-ninetyfiveh",
    "p3-ninetyfivei",
    "p3-ninetyfivej",
    "e18-two",
    "e18-twoa",
    "e18-twob",
    "e18-twoc",
    "e18-twod",
    "e18-twoe",
    "e18-twof",
    "e18-twog",
    "e18-twoh",
    "e18-twoi",
    "e18-twoj",
    "e18-ten",
    "e18-tena",
    "e18-tenb",
    "e18-tenc",
    "e18-tend",
    "e18-tene",
    "e18-tenf",
    "e18-teng",
    "e18-tenh",
    "e18-teni",
    "e18-tenj",
    "e18-quarter",
    "e18-quartera",
    "e18-quarterb",
    "e18-quarterc",
    "e18-quarterd",
    "e18-quartere",
    "e18-quarterf",
    "e18-quarterg",
    "e18-quarterh",
    "e18-quarteri",
    "e18-quarterj",
    "e18-half",
    "e18-halfa",
    "e18-halfb",
    "e18-halfc",
    "e18-halfd",
    "e18-halfe",
    "e18-halff",
    "e18-halfg",
    "e18-halfh",
    "e18-halfi",
    "e18-halfj",
    "e18-all",
    "e18-alla",
    "e18-allb",
    "e18-allc",
    "e18-alld",
    "e18-alle",
    "e18-allf",
    "e18-allg",
    "e18-allh",
    "e18-alli",
    "e18-allj",
    "e19-thin",
    "e19-thina",
    "e19-thinb",
    "e19-thinc",
    "e19-thind",
    "e19-thine",
    "e19-thinf",
    "e19-thing",
    "e19-thinh",
    "e19-thini",
    "e19-thinj",
    "e19-empty",
    "e19-emptya",
    "e19-emptyb",
    "e19-emptyc",
    "e19-emptyd",
    "e19-emptye",
    "e19-emptyf",
    "e19-emptyg",
    "e19-emptyh",
    "e19-emptyi",
    "e19-emptyj",
    "e19-supported-thin",
    "e19-supported-thina",
    "e19-supported-thinb",
    "e19-supported-thinc",
    "e19-supported-thind",
    "e19-supported-thine",
    "e19-supported-thinf",
    "e19-supported-thing",
    "e19-supported-thinh",
    "e19-supported-thini",
    "e19-supported-thinj",
    "e19-supported-empty",
    "e19-supported-emptya",
    "e19-supported-emptyb",
    "e19-supported-emptyc",
    "e19-supported-emptyd",
    "e19-supported-emptye",
    "e19-supported-emptyf",
    "e19-supported-emptyg",
    "e19-supported-emptyh",
    "e19-supported-emptyi",
    "e19-supported-emptyj",
    "e20-thin",
    "e20-thina",
    "e20-thinb",
    "e20-thinc",
    "e20-thind",
    "e20-thine",
    "e20-thinf",
    "e20-thing",
    "e20-thinh",
    "e20-thini",
    "e20-thinj",
    "e20-empty",
    "e20-emptya",
    "e20-emptyb",
    "e20-emptyc",
    "e20-emptyd",
    "e20-emptye",
    "e20-emptyf",
    "e20-emptyg",
    "e20-emptyh",
    "e20-emptyi",
    "e20-emptyj",
    *(
        f"e21-{rule}-{fraction}{letter}"
        for rule in (
            "coverage",
            "coverage-two",
            "coverage-four",
            "coverage-eight",
            "expected-size",
            "recommended",
        )
        for fraction in ("thin", "empty")
        for letter in ("", *LETTERS)
    ),
    *(
        f"e22-{family}-{fraction}{letter}"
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
        for fraction in ("thin", "empty")
        for letter in ("", *LETTERS)
    ),
    *(f"p1-{domain}-partial{letter}" for domain in ("id", "ood") for letter in P1_LETTERS),
    "e13-controls",
    "p4-ma",
    "p4-tx",
    "p4-national",
    "p1-id",
    "p1-ood",
    "p1-id-partial",
    "p1-ood-partial",
    "p2",
]
"""Every run's name in `RUNS`' order: the names before `_slices` replaced `_e6_runs`, with E9's,
E10's pilots, E10's PRAM-only runs, the control runs E12 and E13, the donor-limit runs E14, the
tree-share runs E15, the conditional `is_a` runs E16, the coherent free-field runs E17, P3's
removal fractions, the synthetic-share runs E18, the matched knowledge controls E19, the
microaggregation runs E20, the quota sweep E21, the automatic-mapping runs E22, P1's partial
runs' two-holdout slices, P4's CRC runs, P1's runs, P1's partial-replica runs and
P2's."""


def test_the_runs_keys_are_the_literal_list():
    assert list(RUNS) == KEYS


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
