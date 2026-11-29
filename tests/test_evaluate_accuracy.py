"""`python -m bko.evaluate accuracy`: accuracy at the cutoff from recall, precision and prevalence.

ADR `research/tableshift-comparison` (Decision 9) records the reading; `bko.evaluate.accuracy`
holds it.
"""

from __future__ import annotations

import io
import logging
import math

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, precision_score, recall_score

import bko.evaluate.accuracy as accuracy_module
from bko.datasets.cells import LABEL
from bko.evaluate.__main__ import main
from bko.evaluate.accuracy import ACCURACY_COLUMNS, Derived, accuracy, derived
from bko.evaluate.errors import EvaluationError
from bko.evaluate.scores import Measure, Scope, Score, Source, render
from tests._evaluate_fixtures import GRADED, uci_data
from tests.test_evaluate_fixed_partition import _tableshift


@pytest.mark.parametrize(
    ("tp", "fp", "fn", "tn", "expected"),
    [(5, 3, 2, 10, 0.75), (8, 0, 0, 12, 1.0), (1, 7, 11, 1, 0.1)],
)
def test_accuracy_equals_the_confusion_matrixs(tp, fp, fn, tn, expected):
    total = tp + fp + fn + tn
    found = accuracy(tp / (tp + fn), tp / (tp + fp), (tp + fn) / total)
    assert found == pytest.approx(expected)
    assert found == pytest.approx((tp + tn) / total)


@pytest.mark.parametrize("seed", range(20))
def test_accuracy_agrees_with_sklearn_on_random_calls(seed):
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, 2, size=200)
    called = rng.integers(0, 2, size=200)
    truth[:2], called[:2] = (1, 0), (1, 1)
    found = accuracy(
        float(recall_score(truth, called)),
        float(precision_score(truth, called)),
        float(truth.mean()),
    )
    assert found == pytest.approx(float(accuracy_score(truth, called)))


def test_no_called_record_reads_one_minus_prevalence():
    assert accuracy(0.0, math.nan, 0.3) == pytest.approx(0.7)


def test_called_records_with_none_correct_are_undefined():
    assert math.isnan(accuracy(0.0, 0.0, 0.3))


@pytest.mark.parametrize("prevalence", [0.0, 1.0, -0.1, 1.5, math.nan])
def test_a_prevalence_outside_the_open_interval_is_refused(prevalence):
    with pytest.raises(EvaluationError, match="prevalence"):
        accuracy(0.5, 0.5, prevalence)


@pytest.mark.parametrize(("recall", "precision"), [(0.5, math.nan), (0.5, 0.0), (0.0, 0.5)])
def test_a_recall_and_precision_no_calls_can_give_are_refused(recall, precision):
    with pytest.raises(EvaluationError, match="recall"):
        accuracy(recall, precision, 0.3)


def _scores(holdout, arm, source, values):
    return [
        Score(holdout, arm, source, Measure(measure), Scope.ALL, value)
        for measure, value in values.items()
    ]


def test_each_model_the_scores_hold_is_derived():
    scores = [
        *_scores(
            0,
            "smote",
            Source.AUGMENTED,
            {"recall": 0.5, "precision": 0.5, "recall-hgb": 0.0, "precision-hgb": math.nan},
        ),
        Score(0, "smote", Source.AUGMENTED, Measure.RECALL_RF, Scope.ALL, 0.5),
        Score(0, "smote", Source.AUGMENTED, Measure.RECALL, Scope.FLAGGED, 0.9),
        *_scores(0, "smote", Source.REPLICA, {"recall": 0.0, "precision": 0.0}),
        *_scores(0, "smote", Source.CANDIDATES, {"recall": 0.5, "precision": 0.5}),
    ]
    first, second, third = derived(scores, prevalence=0.5)
    assert first == Derived(0, "smote", "augmented", "lr", 0.5, 0.5, 0.5, 0.5)
    assert (second.source, second.model, second.recall) == ("augmented", "hgb", 0.0)
    assert math.isnan(second.precision)
    assert second.accuracy == pytest.approx(0.5)
    assert (third.source, third.model, third.precision) == ("replica", "lr", 0.0)
    assert math.isnan(third.accuracy)


def _command(tmp_path, monkeypatch, data, caplog, run="p1-id-partial"):
    monkeypatch.setattr(accuracy_module, "load", lambda *args, **kwargs: data)
    scores = [
        score
        for holdout in (0, 1)
        for arm in ("none", "smote")
        for score in _scores(holdout, arm, Source.AUGMENTED, {"recall": 0.5, "precision": 0.8})
    ]
    path = tmp_path / "scores.csv"
    path.write_text(render(scores), encoding="utf-8")
    out = io.StringIO()
    with caplog.at_level(logging.INFO):
        code = main(["accuracy", run, str(path), "--data-dir", str(tmp_path)], out=out)
    return code, out.getvalue(), [record.getMessage() for record in caplog.records]


def test_the_command_reads_prevalence_from_the_held_records(tmp_path, monkeypatch, caplog):
    data = _tableshift()
    assert data.held is not None
    held = data.records.loc[sorted(data.held), LABEL]
    prevalence = float(held.mean())
    code, text, lines = _command(tmp_path, monkeypatch, data, caplog)
    assert code == 0
    frame = pd.read_csv(io.StringIO(text))
    assert tuple(frame.columns) == ACCURACY_COLUMNS
    assert len(frame) == 4
    assert set(frame["model"]) == {"lr"}
    assert frame["prevalence"].tolist() == pytest.approx([prevalence] * 4)
    assert frame["accuracy"].tolist() == pytest.approx([accuracy(0.5, 0.8, prevalence)] * 4)
    assert any(
        line.startswith("accuracy run=p1-id-partial scores_sha256=")
        and f" held={len(held)} positives={int(held.sum())} prevalence={prevalence:.6f}" in line
        for line in lines
    )
    assert "accuracy arm=smote source=augmented model=lr mean=" in "\n".join(lines)
    assert lines[-1].startswith("accuracy rows=4 sha256=")
    assert lines[-1].endswith(" undefined=0")


def test_a_seed_split_run_is_refused(tmp_path, monkeypatch, caplog):
    code, text, lines = _command(tmp_path, monkeypatch, uci_data(GRADED), caplog, run="e1")
    assert code == 2
    assert text == ""
    assert any("no fixed test split" in line for line in lines)
