"""Scores, one per row: what `python -m bko.evaluate score` writes and `compare` reads.

A row names the holdout seed, the arm, the rows the score describes (`Source`), the measure and the
test records it covers (`Scope`). A measure a scope cannot define is NaN, written as an empty
field.
"""

from __future__ import annotations

import enum
import io
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

import pandas as pd

from bko.baselines.request import Method
from bko.evaluate.classifier import Model
from bko.evaluate.errors import ScoresFormatError


class Source(enum.StrEnum):
    """The rows a score describes."""

    AUGMENTED = "augmented"
    """A classifier fit on the real training rows and the arm's added rows."""
    REPLICA = "replica"
    """The arm's replica of the training split: a classifier fit on it alone, and its fidelity."""
    ADDED = "added"
    """The arm's added rows: how many, and how near they sit to the training rows."""
    HELD_OUT = "held-out"
    """The test rows: how near they sit to the training rows, and the split's held-out ratio."""
    CANDIDATES = "candidates"
    """A BKO arm's gap fill's candidates on the holdout: generated, passed and dropped, refused
    attempts included."""
    REPLICA_CANDIDATES = "replica-candidates"
    """A BKO arm's replica fill's candidates on the holdout, counted as `CANDIDATES` counts the gap
    fill's."""


class Measure(enum.StrEnum):
    """What a score measures."""

    RECALL = "recall"
    PRECISION = "precision"
    AUC_PR = "auc-pr"
    RECALL_HGB = "recall-hgb"
    """`RECALL` of the boosting model (`bko.evaluate.classifier.Model.HGB`), which no criterion
    reads; each model but the regression suffixes its measures with its name."""
    PRECISION_HGB = "precision-hgb"
    AUC_PR_HGB = "auc-pr-hgb"
    # The panel models' measures, then the calibration measures with each model's suffix.
    RECALL_RF = "recall-rf"
    PRECISION_RF = "precision-rf"
    AUC_PR_RF = "auc-pr-rf"
    RECALL_ET = "recall-et"
    PRECISION_ET = "precision-et"
    AUC_PR_ET = "auc-pr-et"
    RECALL_MLP = "recall-mlp"
    PRECISION_MLP = "precision-mlp"
    AUC_PR_MLP = "auc-pr-mlp"
    RECALL_NB = "recall-nb"
    PRECISION_NB = "precision-nb"
    AUC_PR_NB = "auc-pr-nb"
    RECALL_TABPFN = "recall-tabpfn"
    PRECISION_TABPFN = "precision-tabpfn"
    AUC_PR_TABPFN = "auc-pr-tabpfn"
    BRIER = "brier"
    """The mean squared gap between P(disease) and the label; written only when calibration is
    on (`bko.evaluate.utility.utility`), suffixed by model as `RECALL` is."""
    CALIBRATION = "calibration-in-the-large"
    """Mean P(disease) less the prevalence; written only beside `BRIER`."""
    BRIER_HGB = "brier-hgb"
    CALIBRATION_HGB = "calibration-in-the-large-hgb"
    BRIER_RF = "brier-rf"
    CALIBRATION_RF = "calibration-in-the-large-rf"
    BRIER_ET = "brier-et"
    CALIBRATION_ET = "calibration-in-the-large-et"
    BRIER_MLP = "brier-mlp"
    CALIBRATION_MLP = "calibration-in-the-large-mlp"
    BRIER_NB = "brier-nb"
    CALIBRATION_NB = "calibration-in-the-large-nb"
    BRIER_TABPFN = "brier-tabpfn"
    CALIBRATION_TABPFN = "calibration-in-the-large-tabpfn"
    AUC_ROC = "auc-roc"
    """ROC AUC; written only for a run that flags a cell by name (`Experiment.flagged_cell`,
    `bko.evaluate.utility.utility`), suffixed by model as `RECALL` is."""
    AUC_ROC_HGB = "auc-roc-hgb"
    AUC_ROC_RF = "auc-roc-rf"
    AUC_ROC_ET = "auc-roc-et"
    AUC_ROC_MLP = "auc-roc-mlp"
    AUC_ROC_NB = "auc-roc-nb"
    AUC_ROC_TABPFN = "auc-roc-tabpfn"
    QUALITY = "quality"
    COLUMN_SHAPES = "column-shapes"
    COLUMN_PAIR_TRENDS = "column-pair-trends"
    ROWS = "rows"
    DCR_P5 = "dcr-p5"
    DCR_MEDIAN = "dcr-median"
    MI_AUC_OUTSIDE = "mi-auc-outside"
    """The membership attack's AUC on the records outside the removed cell
    (`bko.evaluate.membership`); `-cell` reads the removed cell's, `-label` label 1's outside it."""
    MI_AUC_CELL = "mi-auc-cell"
    MI_AUC_LABEL = "mi-auc-label"
    MI_TPR01_OUTSIDE = "mi-tpr01-outside"
    """The attack's true positive rate at a false positive rate of 0.01, scoped as `MI_AUC_OUTSIDE`;
    `tpr001` reads it at 0.001, which the removed cell's few records cannot define."""
    MI_TPR01_CELL = "mi-tpr01-cell"
    MI_TPR01_LABEL = "mi-tpr01-label"
    MI_TPR001_OUTSIDE = "mi-tpr001-outside"
    MI_TPR001_LABEL = "mi-tpr001-label"
    NNDR_P5 = "nndr-p5"
    """The 5th percentile of each row's d1/d2, its two nearest training rows' distances
    (`bko.evaluate.privacy.nndr`); 0/0 reads 1."""
    NNDR_MEDIAN = "nndr-median"
    NNDR_TIES = "nndr-ties"
    """How many rows read 0/0: two training rows at distance 0."""
    NNDR_EXACT = "nndr-exact"
    """How many rows read d1 = 0 < d2: a copy of one training row."""
    MATCH_AUC_OUTSIDE = "match-auc-outside"
    """The match attack's AUC, a record scored by the most units one added row copies from it
    verbatim (`bko.evaluate.donor_attacks`), scoped as `MI_AUC_OUTSIDE`."""
    MATCH_AUC_CELL = "match-auc-cell"
    MATCH_AUC_LABEL = "match-auc-label"
    MATCH_TPR01_OUTSIDE = "match-tpr01-outside"
    MATCH_TPR01_CELL = "match-tpr01-cell"
    MATCH_TPR01_LABEL = "match-tpr01-label"
    MATCH_TPR001_OUTSIDE = "match-tpr001-outside"
    MATCH_TPR001_LABEL = "match-tpr001-label"
    DONOR_MAX = "donor-max"
    """The most added rows of a direct or perturbation fill one training record donates a verbatim
    unit to (`bko.evaluate.donor_attacks`)."""
    DONOR_P95 = "donor-p95"
    """The 95th percentile (linear) of donations over the training records that donate."""
    CODE_SHARE_ERROR = "code-share-error"
    """The mean over a run's tree fields (`bko.generate.tree.tree_fields`) of the total variation
    distance between an arm's added rows' value shares and the removed training rows'; written
    at the flagged scope for every arm of a run that holds `bko-tree`, NaN for a fill with no
    rows."""
    HELD_OUT_RATIO = "held-out-ratio"
    FLAGGED_FINGERPRINT = "flagged-fingerprint"
    """The holdout's flagged cells, as the first 12 hex digits of the sha256 of their sorted
    list's `repr`, read as an integer: below 2**48, so a float holds it exactly. `compare
    --beside` pairs a holdout only when both files flag the same cells."""
    COPIES_KEPT = "copies-kept"
    """1.0 on a holdout of a run that keeps copies (`Experiment.decontaminate` false), whose arms
    are scored on the whole test split; a decontaminating run writes no such row. `compare
    --beside` lets a copy pair a holdout only when both files hold it there."""
    SHARED_SPLIT = "shared-split"
    """A holdout scored on a split shared with other runs, which drops the test records their
    rows copy: the first 12 hex digits of the sha256 of the sorted kept record ids' `repr`, read
    as an integer (`bko.evaluate.shared_split.marker`). `compare --beside` lets a copy pair a
    holdout when both files hold bitwise-equal rows there."""
    REPLICA_SHORT = "replica-short"
    """The rows a replica fill lacks when it filled partially on its last attempt
    (`Experiment.partial_replica`): one `replica` row at scope `all` per such holdout and arm, the
    sum of its `arm` line's `short` params; a replica that completes writes none, and so does one
    whose generator names `short` itself under an experiment without the field, as a
    classifier-curated Messages arm's replica does."""
    GENERATED = "generated"
    PASSED = "passed"
    DROPPED_RANGE = "dropped-range"
    DROPPED_CELL = "dropped-cell"
    DROPPED_CONCEPTS = "dropped-concepts"
    """A prescribing arm's candidates dropped for showing other concepts than their line; no
    other arm writes it."""
    DROPPED_CURATION = "dropped-curation"
    """A curating arm's candidates its curator dropped; no other arm writes it."""
    DROPPED_QUOTA = "dropped-quota"
    DROPPED_LIKELIHOOD = "dropped-likelihood"
    """A ranking arm's candidates its ranking dropped; no other arm writes it."""
    TEST_COPIES = "test-copies"


class Scope(enum.StrEnum):
    """The test records a classifier's score covers."""

    ALL = "all"
    FLAGGED = "flagged-subgroups"
    """The test records of every age-sex subgroup that holds an underrepresented cell."""


CALIBRATION_MEASURES: Final = (Measure.BRIER, Measure.CALIBRATION)
"""The calibration measures, under the regression's names."""


def suffixed(measure: Measure, model: Model) -> Measure:
    """`measure` under `model`'s name: the regression's as it is, every other model's suffixed."""
    return measure if model is Model.LR else Measure(f"{measure}-{model}")


@dataclass(frozen=True, slots=True)
class Score:
    """One measured value.

    Attributes:
        holdout: The split seed.
        arm: The arm's name; the held-out rows' scores sit under `HELD_OUT_ARM`.
        source: The rows the value describes.
        measure: What it measures.
        scope: The test records it covers; `Scope.ALL` for a score of rows rather than records.
        value: The value; NaN where the scope cannot define the measure.
    """

    holdout: int
    arm: str
    source: Source
    measure: Measure
    scope: Scope
    value: float


SCORE_COLUMNS: Final = ("holdout", "arm", "source", "measure", "scope", "value")
"""The scores CSV's columns, in order."""

HELD_OUT_ARM: Final = Method.NONE.value
"""The arm the held-out rows' scores sit under: no augmentation, whose rows are the real ones."""


def is_held_out(score: Score) -> bool:
    """Whether `score` is a held-out row, which every `score` run writes under `HELD_OUT_ARM`."""
    return score.arm == HELD_OUT_ARM and score.source is Source.HELD_OUT


def arms_of(scores: Iterable[Score]) -> set[str]:
    """The arms `scores` name outside the held-out rows.

    Every run writes its held-out rows under `HELD_OUT_ARM`, that arm one of the run's or not.
    """
    return {score.arm for score in scores if not is_held_out(score)}


def render(scores: Iterable[Score]) -> str:
    """Write `scores` as the scores CSV, in the order given."""
    rows = [
        (s.holdout, s.arm, s.source.value, s.measure.value, s.scope.value, s.value) for s in scores
    ]
    return pd.DataFrame(rows, columns=list(SCORE_COLUMNS)).to_csv(index=False, lineterminator="\n")


def decoded(data: bytes) -> str:
    """A scores file's bytes as text.

    Raises:
        ScoresFormatError: If the bytes are not UTF-8.
    """
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        msg = f"the scores are not UTF-8: {exc}"
        raise ScoresFormatError(msg) from exc


def parse(text: str) -> list[Score]:
    """Read a scores CSV back.

    Raises:
        ScoresFormatError: If the text is not CSV, its columns differ, a row is malformed or names
            an unknown source, measure or scope, a holdout is not an integer, an arm is empty, or
            two rows share a holdout, arm, source, measure
            and scope.
    """
    try:
        frame = pd.read_csv(
            io.StringIO(text),
            dtype={"arm": str},
            keep_default_na=False,
            na_values={"value": [""]},
            float_precision="round_trip",
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        msg = f"the scores are not CSV: {exc}"
        raise ScoresFormatError(msg) from exc
    if tuple(frame.columns) != SCORE_COLUMNS:
        msg = f"the scores' columns are {list(frame.columns)}, not {list(SCORE_COLUMNS)}"
        raise ScoresFormatError(msg)
    if not pd.api.types.is_integer_dtype(frame["holdout"]) or frame["arm"].str.len().eq(0).any():
        msg = "a score row has a holdout that is not an integer or an empty arm"
        raise ScoresFormatError(msg)
    try:
        scores = [
            Score(int(holdout), arm, Source(source), Measure(measure), Scope(scope), float(value))
            for holdout, arm, source, measure, scope, value in frame.itertuples(index=False)
        ]
    except (TypeError, ValueError) as exc:
        msg = f"a score row is malformed: {exc}"
        raise ScoresFormatError(msg) from exc
    keys = [(s.holdout, s.arm, s.source, s.measure, s.scope) for s in scores]
    if len(set(keys)) != len(keys):
        msg = "two score rows share a holdout, arm, source, measure and scope"
        raise ScoresFormatError(msg)
    return scores
