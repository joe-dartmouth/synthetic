"""The `diabetes-groups` dataset: the `diabetes` frame and three ICD-9 group indicators.

No test reaches the API or reads `data/`: the archives are the toy cohort `toy_archive` builds and
one of a patient per diagnosis code, and the MONDO release is `MONDO`, which holds the pinned
release's `is_a` structure over the frame's concepts and no other term but a root.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import BinaryIO, Final

import pandas as pd
import pytest

from bko.datasets.diabetes import CHANGE_CODES, DIABETES_MED_CODES, DRUG_CODES, DRUGS
from bko.datasets.frames import check_records
from bko.evaluate.context import Context
from bko.evaluate.data import Dataset, dataset_releases, digest, field_rows, frame, load
from bko.evaluate.data_reach import VARIANTS
from bko.evaluate.perturb import read_distribution
from bko.gaps.contradictions import is_a_pairs
from bko.gaps.scope import load_scope
from bko.gaps.shares import nested
from bko.ontology.frames import DIABETES_FIELD_ROWS, DIABETES_FRAME, LAB_FIELD_ROWS
from bko.ontology.icd9 import GROUP_MAPPINGS, ICD9_MAPPINGS
from bko.ontology.schema import Codes
from tests._diabetes_fixtures import (
    archive,
    diabetes_releases,
    diabetic_line,
    pin,
    text,
    toy_archive,
)
from tests._ontology_fixtures import RoutingOpener


ARCHIVE: Final = toy_archive()
PIN: Final = pin(ARCHIVE, "uci-diabetes-130")

GROUPS: Final = ("cardiovascular_disorder", "cerebrovascular_disorder", "pulmonary_emphysema")

INSIDE: Final = {
    "cardiovascular_disorder": tuple(str(code) for code in range(420, 430)),
    "cerebrovascular_disorder": tuple(str(code) for code in range(430, 439)),
    "pulmonary_emphysema": ("492",),
}
"""Each indicator's ICD-9 categories, listed here rather than read from the rows."""

TOKENS: Final = (
    *(str(code) for code in range(418, 441)),
    *("390", "401", "410", "414", "459", "491", "492", "493", "496"),
    *("427.31", "429.2", "434.91", "438.2", "492.8", "4.29", "42", "V42", "E429", "?"),
)
"""Diagnosis tokens inside each range, at and beyond its two ends, and in no category."""

IS_A: Final = {
    "MONDO:0001134": "MONDO:0004995",
    "MONDO:0004781": "MONDO:0004995",
    "MONDO:0005252": "MONDO:0004995",
    "MONDO:0011057": "MONDO:0004995",
    "MONDO:0005607": "MONDO:0005002",
    "MONDO:0004849": "MONDO:0005002",
    "MONDO:0000944": "MONDO:0011057",
    "MONDO:0005016": "MONDO:0005300",
}
"""Each narrow concept to its broad one: the pairs the pinned release's transitive reduction keeps
(`tests/test_ontology_groups_pinned.py`)."""

MONDO: Final = "\n".join(
    [
        "format-version: 1.2",
        "data-version: releases/2026-01-01",
        "ontology: mondo",
        "",
        *("[Term]", "id: MONDO:9000001", "name: disease", ""),
        *(
            line
            for row in (*ICD9_MAPPINGS, *GROUP_MAPPINGS)
            for line in (
                "[Term]",
                f"id: {row.concept}",
                f"name: {row.label}",
                f"is_a: {IS_A.get(row.concept, 'MONDO:9000001')}",
                "",
            )
        ),
    ]
)


def _refusing_opener(url: str, timeout: float) -> BinaryIO:
    msg = f"no download in this test: {url} ({timeout} s)"
    raise AssertionError(msg)


def _context(body: bytes = ARCHIVE) -> Context:
    source = pin(body, "uci-diabetes-130")
    return Context(open_url=RoutingOpener({source.url: body}), diabetes=source)


def test_groups_frame_adds_three_indicators() -> None:
    spec = frame(Dataset.DIABETES_GROUPS)
    assert (spec.name, Dataset.DIABETES_GROUPS.value) == ("diabetes-groups", "diabetes-groups")
    assert spec.columns == (
        *("age", "sex", "race"),
        *("time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications"),
        *("number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"),
        *("A1Cresult", "max_glu_serum", "insulin", "metformin", "glipizide", "glyburide"),
        *("pioglitazone", "rosiglitazone", "glimepiride", "repaglinide"),
        *("change", "diabetesMed"),
        *("diabetic_kidney_disease", "essential_hypertension", "acute_myocardial_infarction"),
        *("heart_failure", "cerebral_artery_occlusion", "pneumonia", "chronic_bronchitis"),
        *("chronic_obstructive_pulmonary_disease", "chronic_kidney_disease"),
        "chronic_ulcer_of_skin",
        *("cardiovascular_disorder", "cerebrovascular_disorder", "pulmonary_emphysema"),
        "target",
    )
    assert spec.features == (*DIABETES_FRAME.features, *GROUPS)
    assert spec.categorical == (*DIABETES_FRAME.categorical, *GROUPS)
    for name in GROUPS:
        assert dict(spec.codebook[name]) == {0: "absent", 1: "present"}
    assert {name: spec.descriptions[name] for name in GROUPS} == {
        "cardiovascular_disorder": (
            "cardiovascular disorder (ICD-9 420-429) among the three diagnoses"
        ),
        "cerebrovascular_disorder": (
            "cerebrovascular disorder (ICD-9 430-438) among the three diagnoses"
        ),
        "pulmonary_emphysema": "pulmonary emphysema (ICD-9 492) among the three diagnoses",
    }
    assert set(spec.descriptions) == set(spec.columns)
    for name in ("numeric", "ranges", "edges", "label", "label_codes", "study", "cohort"):
        assert getattr(spec, name) == getattr(DIABETES_FRAME, name), name
    for name in DIABETES_FRAME.columns:
        assert spec.descriptions[name] == DIABETES_FRAME.descriptions[name], name
        assert spec.codebook.get(name) == DIABETES_FRAME.codebook.get(name), name
    assert frame(Dataset.DIABETES_GROUPS) is spec


def test_groups_field_rows_add_three_rows_and_need_no_data() -> None:
    context = Context(open_url=_refusing_opener)
    rows = field_rows(Dataset.DIABETES_GROUPS, context)
    added = [row for row in rows if row not in DIABETES_FIELD_ROWS]
    assert [(row.when, row.concept, row.label, row.source) for row in added] == [
        (
            (Codes("cardiovascular_disorder", frozenset({1})),),
            "MONDO:0004995",
            "cardiovascular disorder",
            "mondo",
        ),
        (
            (Codes("cerebrovascular_disorder", frozenset({1})),),
            "MONDO:0011057",
            "cerebrovascular disorder",
            "mondo",
        ),
        (
            (Codes("pulmonary_emphysema", frozenset({1})),),
            "MONDO:0004849",
            "pulmonary emphysema",
            "mondo",
        ),
    ]
    curated = DIABETES_FIELD_ROWS[: -len(LAB_FIELD_ROWS)]
    assert rows == (*curated, *added, *LAB_FIELD_ROWS)
    assert dataset_releases(Dataset.DIABETES_GROUPS, context) == context.releases
    assert Dataset.DIABETES_GROUPS not in VARIANTS


def test_groups_holds_no_nested_pair() -> None:
    assert nested(field_rows(Dataset.DIABETES_GROUPS, Context())) == {}


def test_groups_concepts_hold_eight_kept_pairs_and_one_implied(tmp_path: Path) -> None:
    pins, served = diabetes_releases()
    body = MONDO.encode()
    mondo = pin(body, "mondo")
    concepts = {row.concept for row in field_rows(Dataset.DIABETES_GROUPS, Context())}
    ontologies, _ = load_scope(
        concepts,
        tmp_path,
        releases={**pins, "MONDO": mondo},
        open_url=RoutingOpener({**served, mondo.url: body}),
    )
    assert is_a_pairs(sorted(concepts), ontologies) == (
        ("MONDO:0000944", "MONDO:0004995"),
        ("MONDO:0000944", "MONDO:0011057"),
        ("MONDO:0001134", "MONDO:0004995"),
        ("MONDO:0004781", "MONDO:0004995"),
        ("MONDO:0004849", "MONDO:0005002"),
        ("MONDO:0005016", "MONDO:0005300"),
        ("MONDO:0005252", "MONDO:0004995"),
        ("MONDO:0005607", "MONDO:0005002"),
        ("MONDO:0011057", "MONDO:0004995"),
    )


@pytest.mark.parametrize(
    ("dataset", "shares"),
    [(Dataset.DIABETES_GROUPS, (0.25, 0.0)), (Dataset.DIABETES_CODES, (None, None))],
)
def test_the_reading_carries_a_coherence_share_on_the_groups_frame_and_not_on_codes(
    tmp_path: Path, dataset: Dataset, shares: tuple[float | None, float | None]
) -> None:
    data = load(dataset, tmp_path, _context())
    original = data.records.head(4).reset_index(drop=True)
    original[list(DRUGS)] = DRUG_CODES["No"]
    original["change"] = CHANGE_CODES["No"]
    original["diabetesMed"] = DIABETES_MED_CODES["No"]
    broken = original.copy()
    broken.loc[0, "change"] = CHANGE_CODES["Ch"]
    found = read_distribution(
        broken, original, data.records, fields=("change", "diabetesMed"), frame=data.frame
    )
    assert (found.incoherent, found.unperturbed_incoherent) == shares


def test_groups_records_extend_diabetes_records(tmp_path: Path, caplog) -> None:
    with caplog.at_level(logging.INFO, logger="bko.evaluate"):
        groups = load(Dataset.DIABETES_GROUPS, tmp_path, _context())
    plain = load(Dataset.DIABETES, tmp_path, _context())
    shared = list(DIABETES_FRAME.columns)
    pd.testing.assert_frame_equal(groups.records[shared], plain.records[shared])
    assert tuple(groups.records.columns) == groups.frame.columns
    assert groups.frame is frame(Dataset.DIABETES_GROUPS)
    check_records(groups.records, groups.frame)
    assert groups.field_rows == field_rows(Dataset.DIABETES_GROUPS, _context())
    assert (groups.name, groups.agreement, groups.held) == (PIN.name, None, None)
    assert groups.digest != plain.digest
    line = (
        f"data dataset=diabetes-groups frame=diabetes-groups records={len(groups.records)} "
        f"digest={digest(groups.records)} agreement=none"
    )
    assert line in caplog.messages


@pytest.mark.parametrize("column", ["diag_1", "diag_2", "diag_3"])
def test_each_group_indicator_reads_every_diagnosis_field(tmp_path: Path, column: str) -> None:
    lines = [
        diabetic_line(
            **{
                "encounter_id": str(1000 + number),
                "patient_nbr": str(9000 + number),
                "diag_1": "?",
                "diag_2": "?",
                "diag_3": "?",
                "readmitted": "<30",
                column: token,
            }
        )
        for number, token in enumerate(TOKENS)
    ]
    records = load(
        Dataset.DIABETES_GROUPS, tmp_path, _context(archive(text(*lines)))
    ).records.reset_index(drop=True)
    assert len(records) == len(TOKENS)
    for name, categories in INSIDE.items():
        shown = {token for token, held in zip(TOKENS, records[name], strict=True) if held == 1}
        assert shown == {token for token in TOKENS if token.partition(".")[0] in categories}, name
    [heart_failure] = [i for i, token in enumerate(TOKENS) if token == "428"]
    assert records.loc[heart_failure, "heart_failure"] == 1
