"""Recall, precision and AUC-PR of one classifier's probabilities on the test split, per scope.

A record is called positive at `cutoff` or above, `THRESHOLD` by default. A measure a scope cannot
define is NaN, never scikit-learn's fallback: recall needs a positive record, AUC-PR and ROC AUC a
positive and a negative one, and precision a record called positive. With ROC on, ROC AUC follows
AUC-PR; with calibration on, the Brier score and calibration-in-the-large follow, each NaN on an
empty scope.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from typing import Final

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from bko.baselines.request import Stratum
from bko.datasets.cells import LABEL, cell_keys, person_axes
from bko.evaluate.scores import Measure, Scope


THRESHOLD: Final = 0.5
"""The probability at or above which a record is called positive."""


def in_scope(
    test: pd.DataFrame,
    scope: Scope,
    flagged: Collection[Stratum],
    *,
    edges: Sequence[int],
) -> pd.Series:
    """Which test records `scope` covers, as booleans on the test index; `edges` band them."""
    if scope is Scope.ALL:
        return pd.Series(True, index=test.index)
    subgroups = {(band, sex) for band, sex, *_ in flagged}
    cells = cell_keys(test, axes=person_axes(edges))
    covered = [
        (band, sex) in subgroups for band, sex in zip(cells["age_band"], cells["sex"], strict=True)
    ]
    return pd.Series(covered, index=test.index)


def utility(
    test: pd.DataFrame,
    probability: pd.Series,
    flagged: Collection[Stratum],
    *,
    edges: Sequence[int],
    cutoff: float = THRESHOLD,
    calibration: bool = False,
    roc: bool = False,
) -> dict[tuple[Measure, Scope], float]:
    """Each measure in each scope, `probability` holding P(disease) per test record by index.

    A record is called positive at `cutoff` or above; AUC-PR and ROC AUC read no cutoff. With
    `roc`, each scope holds `Measure.AUC_ROC` after AUC-PR. With `calibration`,
    each scope also holds `Measure.BRIER`, mean((p - y)^2), and `Measure.CALIBRATION`,
    mean(p) - mean(y), after its other measures.
    """
    scores: dict[tuple[Measure, Scope], float] = {}
    matched = probability.loc[test.index].to_numpy()
    for scope in Scope:
        mask = in_scope(test, scope, flagged, edges=edges).to_numpy()
        truth = test[LABEL].to_numpy()[mask]
        score = matched[mask]
        called = (score >= cutoff).astype("int64")
        positives = int(truth.sum())
        negatives = len(truth) - positives
        scores[Measure.RECALL, scope] = (
            float(recall_score(truth, called)) if positives else math.nan
        )
        scores[Measure.PRECISION, scope] = (
            float(precision_score(truth, called)) if called.any() else math.nan
        )
        scores[Measure.AUC_PR, scope] = (
            float(average_precision_score(truth, score)) if positives and negatives else math.nan
        )
        if roc:
            scores[Measure.AUC_ROC, scope] = (
                float(roc_auc_score(truth, score)) if positives and negatives else math.nan
            )
        if calibration:
            empty = not len(truth)
            scores[Measure.BRIER, scope] = (
                math.nan if empty else float(np.mean((score - truth) ** 2))
            )
            scores[Measure.CALIBRATION, scope] = (
                math.nan if empty else float(np.mean(score) - np.mean(truth))
            )
    return scores


def undefined(
    *, calibration: bool = False, roc: bool = False
) -> dict[tuple[Measure, Scope], float]:
    """Every measure in every scope as NaN, under `utility`'s keys in its order: a fit not made.

    `calibration` and `roc` add the keys they add to `utility`, so a holdout no classifier fits
    holds the keys of one a classifier fits under the same flags.
    """
    measures = [Measure.RECALL, Measure.PRECISION, Measure.AUC_PR]
    if roc:
        measures.append(Measure.AUC_ROC)
    if calibration:
        measures += [Measure.BRIER, Measure.CALIBRATION]
    return {(measure, scope): math.nan for scope in Scope for measure in measures}
