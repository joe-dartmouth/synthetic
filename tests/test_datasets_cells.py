"""The cell grid, the underrepresentation rule and the cell-stratified split."""

from __future__ import annotations

import collections
import hashlib
import logging
import warnings

import numpy as np
import pandas as pd
import pytest

from bko.datasets.cells import (
    AGE_BAND_EDGES,
    CELL_COLUMNS,
    COUNT_COLUMNS,
    LABEL_CODES,
    LABEL_MEANINGS,
    UNDERREPRESENTED_BELOW,
    BandedAxis,
    CellAxes,
    CodedAxis,
    age_band_labels,
    cell_counts,
    cell_keys,
    counts_by_cell,
    person_axes,
)
from bko.datasets.errors import ContractError
from bko.datasets.split import SPLIT_SEED, held_out_count, split, uci_split
from bko.datasets.uci import UCI_FRAME
from tests._datasets_fixtures import pin, records
from tests._frame_fixtures import NONPERSON, nonperson_records
from tests._generate_fixtures import SIZES, uci
from tests._ontology_fixtures import RoutingOpener


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

EDGE = AGE_BAND_EDGES[0]
YOUNG = EDGE - 1
OLD = EDGE
GRID = [
    (band, sex, t)
    for band in age_band_labels(AGE_BAND_EDGES)
    for sex in ("female", "male")
    for t in (0, 1)
]


def test_the_edge_age_starts_the_older_band():
    keys = cell_keys(records({(EDGE - 1, 0, 0): 1, (EDGE, 0, 0): 1}), axes=UCI_FRAME.cell_axes)
    assert list(keys["age_band"]) == list(age_band_labels(AGE_BAND_EDGES))


def test_band_labels_for_several_edges():
    assert age_band_labels((40, 50, 60)) == ("<40", "40-49", "50-59", ">=60")


@pytest.mark.parametrize("edges", [(), (60, 40), (40, 40)])
def test_empty_or_unsorted_edges_are_refused(edges):
    with pytest.raises(ValueError, match="strictly increasing"):
        age_band_labels(edges)


def test_the_grid_lists_every_cell_including_empty_ones():
    counts = cell_counts(records({(YOUNG, 1, 0): 3}), axes=UCI_FRAME.cell_axes)
    assert list(counts.columns) == list(COUNT_COLUMNS)
    assert list(zip(counts["age_band"], counts["sex"], counts["target"], strict=True)) == GRID
    assert counts["count"].sum() == 3
    empty = counts.loc[counts["count"] == 0]
    assert len(empty) == len(GRID) - 1
    assert empty["underrepresented"].all()


def test_counts_by_cell_keys_each_grid_cell_by_band_sex_and_label():
    counts = counts_by_cell(records({(YOUNG, 1, 0): 3, (OLD, 0, 1): 2}), axes=UCI_FRAME.cell_axes)
    assert list(counts) == GRID
    assert counts[f"<{EDGE}", "male", 0] == 3
    assert counts[f">={EDGE}", "female", 1] == 2
    assert sum(counts.values()) == 5


def test_the_rule_is_fewer_than_twenty():
    """The 2-pager's figure, pinned once; every other case derives from the constant."""
    counts = cell_counts(records({(YOUNG, 0, 0): 19, (YOUNG, 0, 1): 20}), axes=UCI_FRAME.cell_axes)
    assert list(counts["underrepresented"][:2]) == [True, False]


def test_a_cell_at_the_threshold_is_not_underrepresented_and_one_below_is():
    below = UNDERREPRESENTED_BELOW
    counts = cell_counts(
        records({(OLD, 1, 0): below - 1, (OLD, 1, 1): below}), axes=UCI_FRAME.cell_axes
    )
    assert bool(counts.loc[counts["count"] == below - 1, "underrepresented"].item())
    assert not bool(counts.loc[counts["count"] == below, "underrepresented"].item())


def test_a_given_threshold_replaces_the_default():
    counts = cell_counts(
        records({(OLD, 1, 0): 4, (OLD, 1, 1): 5}), below=5, axes=UCI_FRAME.cell_axes
    )
    assert counts.loc[counts["count"] > 0, "underrepresented"].tolist() == [True, False]


def test_given_edges_band_the_ages_and_the_grid():
    """An independent answer for edges (40, 60): each boundary age starts the older band."""
    frame = records({(39, 0, 0): 1, (40, 0, 0): 2, (59, 0, 0): 3, (60, 0, 0): 4})
    counts = cell_counts(frame, axes=person_axes((40, 60)))
    female_healthy = counts.loc[(counts["sex"] == "female") & (counts["target"] == 0)]
    assert female_healthy[["age_band", "count"]].values.tolist() == [
        ["<40", 1],
        ["40-59", 5],
        [">=60", 4],
    ]
    assert len(counts) == 12


@pytest.mark.parametrize("age", [float("nan"), float("inf")])
def test_a_missing_or_infinite_age_is_refused(age):
    frame = records({(YOUNG, 0, 0): 2}).astype({"age": "float64"})
    frame.loc[2, "age"] = age
    with pytest.raises(ContractError, match="age of record 2 is"):
        cell_keys(frame, axes=UCI_FRAME.cell_axes)


def test_a_refusal_names_one_value_even_with_a_duplicate_index():
    frame = records({(YOUNG, 0, 0): 2})
    frame.index = pd.Index([1, 1], name="record_id")
    frame["sex"] = [5, 0]
    with pytest.raises(ContractError, match=r"^sex of record 1 is 5, not in \[0, 1\]$"):
        cell_keys(frame, axes=UCI_FRAME.cell_axes)


def test_counts_do_not_depend_on_row_order():
    frame = records({(YOUNG, 0, 0): 4, (OLD, 1, 1): 7, (OLD, 0, 1): 2})
    shuffled = frame.sample(frac=1, random_state=1)
    pd.testing.assert_frame_equal(
        cell_counts(frame, axes=UCI_FRAME.cell_axes),
        cell_counts(shuffled, axes=UCI_FRAME.cell_axes),
    )


@pytest.mark.parametrize("seed", range(25))
def test_counts_match_a_counter_oracle(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 60))
    frame = pd.DataFrame(
        {
            "age": rng.integers(29, 78, n),
            "sex": rng.integers(0, 2, n),
            "target": rng.integers(0, 2, n),
        }
    )
    oracle = collections.Counter(
        (f"<{EDGE}" if age < EDGE else f">={EDGE}", ("female", "male")[sex], target)
        for age, sex, target in zip(frame["age"], frame["sex"], frame["target"], strict=True)
    )
    counts = cell_counts(frame, axes=UCI_FRAME.cell_axes)
    got = dict(
        zip(
            zip(counts["age_band"], counts["sex"], counts["target"], strict=True),
            counts["count"],
            strict=True,
        )
    )
    assert got == {cell: oracle.get(cell, 0) for cell in GRID}


@pytest.mark.parametrize(("column", "value"), [("sex", 2), ("target", 2)])
def test_a_sex_or_label_outside_its_codes_is_refused(column, value):
    frame = records({(YOUNG, 0, 0): 2})
    frame.loc[2, column] = value
    with pytest.raises(ContractError, match=f"{column} of record 2"):
        cell_keys(frame, axes=UCI_FRAME.cell_axes)


@pytest.mark.parametrize(
    ("size", "held"),
    [(1, 0), (2, 0), (3, 1), (5, 1), (7, 1), (8, 2), (23, 5), (24, 5), (25, 5), (72, 14)],
)
def test_held_out_count_is_one_fifth_rounded_half_up(size, held):
    assert held_out_count(size) == held


SPEC = {
    (YOUNG, 0, 0): 1,
    (YOUNG, 0, 1): 2,
    (YOUNG, 1, 0): 3,
    (OLD, 0, 0): 24,
    (OLD, 0, 1): 25,
    (OLD, 1, 1): 7,
}


def test_split_partitions_the_records():
    frame = records(SPEC)
    parts = split(frame, axes=UCI_FRAME.cell_axes)
    assert set(parts.train.index).isdisjoint(parts.test.index)
    assert sorted([*parts.train.index, *parts.test.index]) == list(frame.index)


def test_each_cell_holds_out_its_rounded_fifth():
    frame = records(SPEC)
    parts = split(frame, axes=UCI_FRAME.cell_axes)
    full = cell_counts(frame, axes=UCI_FRAME.cell_axes).set_index(["age_band", "sex", "target"])[
        "count"
    ]
    held = cell_counts(parts.test, axes=UCI_FRAME.cell_axes).set_index(
        ["age_band", "sex", "target"]
    )["count"]
    assert held.to_dict() == {cell: held_out_count(n) for cell, n in full.items()}


def test_training_counts_are_the_same_for_every_seed():
    frame = records(SPEC)
    baseline = cell_counts(
        split(frame, seed=0, axes=UCI_FRAME.cell_axes).train, axes=UCI_FRAME.cell_axes
    )
    for seed in range(1, 10):
        pd.testing.assert_frame_equal(
            cell_counts(
                split(frame, seed=seed, axes=UCI_FRAME.cell_axes).train, axes=UCI_FRAME.cell_axes
            ),
            baseline,
        )


def test_the_same_seed_gives_the_same_split():
    frame = records(SPEC)
    assert list(split(frame, seed=3, axes=UCI_FRAME.cell_axes).test.index) == list(
        split(frame, seed=3, axes=UCI_FRAME.cell_axes).test.index
    )
    assert split(frame, seed=3, axes=UCI_FRAME.cell_axes).seed == 3


def test_split_stratifies_on_the_given_edges():
    frame = records({(39, 0, 0): 10, (45, 0, 0): 10})
    parts = split(frame, axes=person_axes((40,)))
    held = cell_counts(parts.test, axes=person_axes((40,)))
    assert held.loc[held["count"] > 0, "count"].tolist() == [2, 2]


def test_the_parts_can_be_changed_without_a_warning_or_touching_the_frame():
    frame = records(SPEC)
    parts = split(frame, axes=UCI_FRAME.cell_axes)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        parts.train["age"] = 0
        parts.test["age"] = 0
    assert (frame["age"] != 0).all()


def test_a_different_seed_gives_a_different_split():
    """The positive control: without it a split that ignored its seed would pass the test above."""
    frame = records(SPEC)
    tests = {
        tuple(split(frame, seed=seed, axes=UCI_FRAME.cell_axes).test.index) for seed in range(10)
    }
    assert len(tests) > 1


def test_split_does_not_depend_on_row_order():
    frame = records(SPEC)
    shuffled = frame.sample(frac=1, random_state=7)
    assert sorted(split(frame, axes=UCI_FRAME.cell_axes).test.index) == sorted(
        split(shuffled, axes=UCI_FRAME.cell_axes).test.index
    )


def test_the_split_is_pinned():
    """Golden ids for one 20-record cell at seed 0, computed with hashlib on 2026-10-14."""
    parts = split(records({(YOUNG, 0, 0): 20}), seed=SPLIT_SEED, axes=UCI_FRAME.cell_axes)
    assert sorted(parts.test.index) == [7, 15, 18, 20]
    assert parts.fingerprint == hashlib.sha256(b"7,15,18,20").hexdigest()


def test_a_duplicate_record_id_is_refused():
    frame = records({(YOUNG, 0, 0): 3})
    frame.index = pd.Index([1, 1, 2], name="record_id")
    with pytest.raises(ValueError, match="unique record index"):
        split(frame, axes=UCI_FRAME.cell_axes)


def test_the_label_codes_have_meanings():
    assert set(LABEL_MEANINGS) == set(LABEL_CODES)
    assert all(meaning.strip() for meaning in LABEL_MEANINGS.values())


def test_uci_split_fetches_once_splits_and_logs_the_split(tmp_path, caplog):
    archive = uci({(40, 0): "4.0"}, "1.0", SIZES)
    source = pin(archive)
    opener = RoutingOpener({source.url: archive})
    caplog.set_level(logging.INFO)
    parts = uci_split(tmp_path, source=source, open_url=opener)
    again = uci_split(tmp_path, source=source, open_url=opener)
    assert len(opener.calls) == 1
    assert parts.fingerprint == again.fingerprint
    assert f"split seed=0 train={len(parts.train)} test={len(parts.test)}" in caplog.text


def test_uci_split_takes_its_seed(tmp_path):
    archive = uci({(40, 0): "4.0"}, "1.0", SIZES)
    source = pin(archive)
    opener = RoutingOpener({source.url: archive})
    default = uci_split(tmp_path, source=source, open_url=opener)
    seeded = uci_split(tmp_path, source=source, open_url=opener, seed=7)
    assert seeded.seed == 7
    assert seeded.fingerprint != default.fingerprint


@pytest.mark.parametrize(
    "helper",
    [
        split,
        cell_keys,
        cell_counts,
        counts_by_cell,
    ],
    ids=["split", "cell_keys", "cell_counts", "counts_by_cell"],
)
def test_each_cell_helper_requires_axes(helper):
    with pytest.raises(TypeError, match="axes"):
        helper(records({(40, 0, 0): 1}))


def test_age_band_labels_requires_edges():
    with pytest.raises(TypeError, match="edges"):
        age_band_labels()  # ty: ignore[missing-argument]


def test_person_axes_are_age_band_by_sex():
    axes = person_axes(AGE_BAND_EDGES)
    assert axes.columns == CELL_COLUMNS
    assert axes.grid((0, 1)) == (
        ("<55", "female", 0),
        ("<55", "female", 1),
        ("<55", "male", 0),
        ("<55", "male", 1),
        (">=55", "female", 0),
        (">=55", "female", 1),
        (">=55", "male", 0),
        (">=55", "male", 1),
    )


@pytest.mark.parametrize("separator", ["/", ",", " "])
def test_a_coded_label_with_a_separator_is_refused(separator):
    with pytest.raises(ValueError, match="label"):
        CodedAxis("sex", "sex", {0: "female", 1: f"ma{separator}le"})


def test_an_empty_coded_label_is_refused():
    with pytest.raises(ValueError, match="empty"):
        CodedAxis("sex", "sex", {0: "female", 1: ""})


def test_a_repeated_coded_label_is_refused():
    with pytest.raises(ValueError, match="repeat"):
        CodedAxis("sex", "sex", {0: "same", 1: "same"})


def test_cell_keys_reads_a_frames_own_axes():
    keys = cell_keys(nonperson_records(), axes=NONPERSON.cell_axes)
    assert tuple(keys.columns) == ("route", "complexity", "target")
    assert list(keys.loc[1]) == ["network", "low", 0]
    assert collections.Counter(map(tuple, keys.to_numpy().tolist()))["local", "high", 1] == 6


def test_a_value_outside_a_frames_axis_codes_is_refused():
    records = nonperson_records()
    records.loc[3, "access"] = 2
    with pytest.raises(ContractError, match=r"access of record 3 is 2, not in \[0, 1\]"):
        cell_keys(records, axes=NONPERSON.cell_axes)


def test_a_coded_axis_reads_a_label_back_to_its_code():
    axis = CodedAxis("vector", "vector", {0: "network", 3: "local"})
    assert axis.code("local") == 3
    with pytest.raises(
        KeyError, match=r"axis vector has no label 'adjacent' among \('network', 'local'\)"
    ):
        axis.code("adjacent")


def test_a_banded_second_axis_is_refused():
    with pytest.raises(TypeError, match="second axis band is not coded"):
        CellAxes(
            CodedAxis("sex", "sex", {0: "female", 1: "male"}),
            BandedAxis("age", "band", (55,)),  # ty: ignore[invalid-argument-type]
        )


@pytest.mark.parametrize("edges", [(), (50, 20), (20, 20)])
def test_a_banded_axis_refuses_edges_that_do_not_increase(edges):
    with pytest.raises(ValueError, match="age band edges must be non-empty and strictly"):
        BandedAxis("load", "band", edges)


def test_a_banded_axis_keeps_its_edges_as_a_tuple():
    axis = BandedAxis("load", "band", [20, 50])  # ty: ignore[invalid-argument-type]
    assert axis.edges == (20, 50)
    assert axis.labels == ("<20", "20-49", ">=50")


def test_a_coded_axis_refuses_empty_codes():
    with pytest.raises(ValueError, match="axis route has no codes"):
        CodedAxis("vector", "route", {})


def test_equal_axes_hash_equal():
    one = CodedAxis("vector", "route", {0: "network", 1: "local"})
    two = CodedAxis("vector", "route", {1: "local", 0: "network"})
    assert one == two
    assert hash(one) == hash(two)
    assert hash(person_axes(AGE_BAND_EDGES)) == hash(person_axes(AGE_BAND_EDGES))
    assert len({person_axes(AGE_BAND_EDGES), person_axes(AGE_BAND_EDGES)}) == 1


def test_a_coded_axis_lists_its_labels_in_codebook_order():
    assert CodedAxis("vector", "route", {2: "local", 0: "network"}).labels == ("local", "network")


_LOAD_AXES = CellAxes(
    BandedAxis("load", "load_band", (50,)),
    CodedAxis("access", "complexity", {0: "low", 1: "high"}),
)


def test_a_banded_axis_other_than_age_bands_its_own_field():
    records = nonperson_records()
    assert _LOAD_AXES.grid((0, 1)) == (
        ("<50", "low", 0),
        ("<50", "low", 1),
        ("<50", "high", 0),
        ("<50", "high", 1),
        (">=50", "low", 0),
        (">=50", "low", 1),
        (">=50", "high", 0),
        (">=50", "high", 1),
    )
    keys = cell_keys(records, axes=_LOAD_AXES)
    assert tuple(keys.columns) == ("load_band", "complexity", "target")
    expected_band = np.where(records["load"] < 50, "<50", ">=50")
    assert keys["load_band"].tolist() == expected_band.tolist()
    counts = cell_counts(records, axes=_LOAD_AXES)
    oracle = collections.Counter(
        zip(
            expected_band,
            records["access"].map({0: "low", 1: "high"}),
            records["target"],
            strict=True,
        )
    )
    assert list(
        zip(counts["load_band"], counts["complexity"], counts["target"], strict=True)
    ) == list(_LOAD_AXES.grid((0, 1)))
    assert counts["count"].tolist() == [oracle[cell] for cell in _LOAD_AXES.grid((0, 1))]
    assert counts["count"].sum() == len(records)


def test_a_missing_value_of_a_banded_axis_other_than_age_is_refused():
    records = nonperson_records().astype({"load": "float64"})
    records.loc[4, "load"] = np.nan
    with pytest.raises(ContractError, match=r"load of record 4 is nan, not a finite number"):
        cell_keys(records, axes=_LOAD_AXES)
