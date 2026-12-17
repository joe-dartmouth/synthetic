"""Recall, precision and AUC-PR per scope, and NaN wherever a scope cannot define one."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from bko.datasets.cells import AGE_BAND_EDGES, LABEL
from bko.evaluate.scores import Measure, Scope
from bko.evaluate.utility import undefined, utility
from tests._baselines_fixtures import EDGE


EDGES = AGE_BAND_EDGES
"""The band edges the fixture's cells are named by."""


pytestmark = [
    pytest.mark.filterwarnings("error::FutureWarning"),
    pytest.mark.filterwarnings("error::UserWarning"),
]

FLAGGED = ((f">={EDGE}", "female", 1),)
"""Women 55 and over: 2 positives and 2 negatives below."""

PROBABILITY = [0.9, 0.4, 0.6, 0.1, 0.2, 0.3, 0.8, 0.7]


def records() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [60, 60, 60, 60, 40, 40, 40, 40],
            "sex": [0, 0, 0, 0, 0, 0, 1, 1],
            LABEL: [1, 1, 0, 0, 0, 0, 1, 0],
        }
    )


def test_each_measure_in_each_scope_is_hand_computed():
    test = records()
    scores = utility(test, pd.Series(PROBABILITY, index=test.index), FLAGGED, edges=EDGES)
    assert scores[Measure.RECALL, Scope.ALL] == pytest.approx(2 / 3)
    assert scores[Measure.PRECISION, Scope.ALL] == pytest.approx(1 / 2)
    assert scores[Measure.AUC_PR, Scope.ALL] == pytest.approx(13 / 15)
    assert scores[Measure.RECALL, Scope.FLAGGED] == pytest.approx(1 / 2)
    assert scores[Measure.PRECISION, Scope.FLAGGED] == pytest.approx(1 / 2)
    assert scores[Measure.AUC_PR, Scope.FLAGGED] == pytest.approx(5 / 6)


def test_a_probability_of_one_half_is_called_positive():
    test = records()
    probability = pd.Series([0.5] + [0.0] * 7, index=test.index)
    scores = utility(test, probability, FLAGGED, edges=EDGES)
    assert scores[Measure.RECALL, Scope.FLAGGED] == pytest.approx(0.5)


def test_recall_reads_the_experiments_cutoff():
    test = records()
    probability = pd.Series(PROBABILITY, index=test.index)
    low = utility(test, probability, FLAGGED, edges=EDGES, cutoff=0.35)
    high = utility(test, probability, FLAGGED, edges=EDGES, cutoff=0.95)
    assert low[Measure.RECALL, Scope.ALL] == pytest.approx(1.0)
    assert low[Measure.PRECISION, Scope.ALL] == pytest.approx(3 / 5)
    assert high[Measure.RECALL, Scope.ALL] == pytest.approx(0.0)
    assert math.isnan(high[Measure.PRECISION, Scope.ALL])
    assert low[Measure.AUC_PR, Scope.ALL] == high[Measure.AUC_PR, Scope.ALL]


def test_a_scope_without_positives_is_nan_not_zero():
    test = records()
    scores = utility(
        test, pd.Series(0.9, index=test.index), ((f"<{EDGE}", "female", 1),), edges=EDGES
    )
    assert math.isnan(scores[Measure.RECALL, Scope.FLAGGED])
    assert math.isnan(scores[Measure.AUC_PR, Scope.FLAGGED])
    assert scores[Measure.PRECISION, Scope.FLAGGED] == pytest.approx(0.0)


def test_precision_without_a_positive_call_is_nan():
    test = records()
    scores = utility(test, pd.Series(0.1, index=test.index), FLAGGED, edges=EDGES)
    assert math.isnan(scores[Measure.PRECISION, Scope.ALL])
    assert scores[Measure.RECALL, Scope.ALL] == pytest.approx(0.0)


def test_probabilities_are_matched_to_records_by_index():
    test = records()
    probability = pd.Series(PROBABILITY, index=test.index)
    shuffled = probability.iloc[np.array([7, 2, 5, 0, 3, 6, 1, 4])]
    assert utility(test, shuffled, FLAGGED, edges=EDGES) == pytest.approx(
        utility(test, probability, FLAGGED, edges=EDGES)
    )


def test_calibration_is_hand_computed_and_off_by_default():
    test = records()
    probability = pd.Series(PROBABILITY, index=test.index)
    scores = utility(test, probability, FLAGGED, edges=EDGES, calibration=True)
    assert scores[Measure.BRIER, Scope.ALL] == pytest.approx(1.4 / 8)
    assert scores[Measure.CALIBRATION, Scope.ALL] == pytest.approx(4.0 / 8 - 3 / 8)
    assert scores[Measure.BRIER, Scope.FLAGGED] == pytest.approx((0.01 + 0.36 + 0.36 + 0.01) / 4)
    assert scores[Measure.CALIBRATION, Scope.FLAGGED] == pytest.approx(0.0)
    default = utility(test, probability, FLAGGED, edges=EDGES)
    assert list(default) == [key for key in scores if key[0] not in CALIBRATION_MEASURES]


CALIBRATION_MEASURES = (Measure.BRIER, Measure.CALIBRATION)


@pytest.mark.filterwarnings("error")
def test_calibration_is_nan_on_an_empty_scope():
    test = records()
    scores = utility(
        test,
        pd.Series(PROBABILITY, index=test.index),
        ((f">={EDGE}", "male", 1),),
        edges=EDGES,
        calibration=True,
    )
    assert math.isnan(scores[Measure.BRIER, Scope.FLAGGED])
    assert math.isnan(scores[Measure.CALIBRATION, Scope.FLAGGED])
    assert scores[Measure.BRIER, Scope.ALL] == pytest.approx(1.4 / 8)


@pytest.mark.parametrize("roc", [False, True])
@pytest.mark.parametrize("calibration", [False, True])
def test_undefined_holds_utilitys_keys_in_order(calibration, roc):
    test = records()
    probability = pd.Series(PROBABILITY, index=test.index)
    fitted = utility(test, probability, FLAGGED, edges=EDGES, calibration=calibration, roc=roc)
    blank = undefined(calibration=calibration, roc=roc)
    assert list(blank) == list(fitted)
    assert all(math.isnan(value) for value in blank.values())
