"""`python -m bko.evaluate accuracy`: accuracy at the cutoff from recall, precision and prevalence.

ADR `research/tableshift-comparison` (Decision 9) records the reading; `bko.evaluate.accuracy`
holds it.
"""

from __future__ import annotations

import dataclasses
import io
import logging
import math

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, precision_score, recall_score

import bko.evaluate.accuracy as accuracy_module
from bko.evaluate.__main__ import main
from bko.evaluate.accuracy import ACCURACY_COLUMNS, Derived, accuracy, derived
from bko.evaluate.context import Context
from bko.evaluate.data import Dataset
from bko.evaluate.errors import EvaluationError, ScoresFormatError
from bko.evaluate.named_runs import RUNS
from bko.evaluate.scores import Measure, Scope, Score, Source, render
from tests._evaluate_fixtures import GRADED, SMALL, uci_data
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


@pytest.mark.parametrize(
    ("recall", "precision"),
    [
        (0.5, math.nan),
        (0.5, 0.0),
        (0.0, 0.5),
        (math.nan, 0.5),
        (-0.1, 0.5),
        (1.1, 0.5),
        (0.5, 1.1),
    ],
)
def test_a_recall_and_precision_no_calls_can_give_are_refused(recall, precision):
    with pytest.raises(ScoresFormatError, match="recall"):
        accuracy(recall, precision, 0.3)


@pytest.mark.parametrize(("recall", "precision", "prevalence"), [(1.0, 0.01, 0.5), (0.9, 0.3, 0.9)])
def test_more_false_positives_than_negatives_are_refused(recall, precision, prevalence):
    with pytest.raises(ScoresFormatError, match="false positives"):
        accuracy(recall, precision, prevalence)


def test_every_negative_called_is_a_share():
    assert accuracy(1.0, 0.5, 0.5) == pytest.approx(0.5)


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


def test_a_measure_without_its_pair_is_refused():
    scores = _scores(1, "smote", Source.REPLICA, {"recall-hgb": 0.5})
    with pytest.raises(
        ScoresFormatError, match=r"holdout=1 arm=smote source=replica model=hgb: .*precision"
    ):
        derived(scores, prevalence=0.5)


def test_an_impossible_pair_names_its_holdout_arm_source_and_model():
    scores = _scores(1, "smote", Source.AUGMENTED, {"recall": 1.0, "precision": 0.01})
    with pytest.raises(
        ScoresFormatError, match=r"holdout=1 arm=smote source=augmented model=lr: .*false positives"
    ):
        derived(scores, prevalence=0.5)


def _pairs(values=(0.75, 0.8), holdouts=(0, 1), arms=("none", "smote")):
    recall, precision = values
    return [
        score
        for holdout in holdouts
        for arm in arms
        for score in _scores(
            holdout, arm, Source.AUGMENTED, {"recall": recall, "precision": precision}
        )
    ]


def _command(
    tmp_path, monkeypatch, data, caplog, *, run="p1-id-partiala", scores=None, context=None
):
    calls = []

    def load(*args, **kwargs):
        calls.append(args)
        return data

    monkeypatch.setattr(accuracy_module, "load", load)
    path = tmp_path / "scores.csv"
    path.write_text(render(_pairs() if scores is None else scores), encoding="utf-8")
    out = io.StringIO()
    with caplog.at_level(logging.INFO):
        code = main(
            ["accuracy", run, str(path), "--data-dir", str(tmp_path)], context=context, out=out
        )
    return code, out.getvalue(), [record.getMessage() for record in caplog.records], calls


def test_the_command_reads_prevalence_from_the_held_records(tmp_path, monkeypatch, caplog):
    # The fixture's 20 held records hold 16 positives: prevalence 0.8. Recall 0.75 and precision
    # 0.8 call 15 records, 12 of them positive: (12 + 1) / 20 = 0.65.
    code, text, lines, calls = _command(tmp_path, monkeypatch, _tableshift(), caplog)
    assert code == 0
    assert len(calls) == 1
    assert calls[0][:2] == (Dataset.TABLESHIFT_ID, tmp_path.resolve())
    frame = pd.read_csv(io.StringIO(text))
    assert tuple(frame.columns) == ACCURACY_COLUMNS
    assert len(frame) == 4
    assert set(frame["model"]) == {"lr"}
    assert frame["prevalence"].tolist() == pytest.approx([0.8] * 4)
    assert frame["accuracy"].tolist() == pytest.approx([0.65] * 4)
    assert any(
        line.startswith("accuracy run=p1-id-partiala scores_sha256=")
        and line.endswith(" held=20 positives=16 prevalence=0.800000")
        for line in lines
    )
    assert (
        "accuracy arm=smote source=augmented model=lr mean=0.650000 holdouts=2 undefined=0" in lines
    )
    assert lines[-1].startswith("accuracy rows=4 sha256=")
    assert lines[-1].endswith(" undefined=0")


def test_an_undefined_holdout_is_counted(tmp_path, monkeypatch, caplog):
    scores = [*_pairs(holdouts=(0,)), *_pairs(values=(0.0, 0.0), holdouts=(1,))]
    code, text, lines, _ = _command(tmp_path, monkeypatch, _tableshift(), caplog, scores=scores)
    assert code == 0
    frame = pd.read_csv(io.StringIO(text))
    undefined = frame[frame["holdout"] == 1]
    assert len(undefined) == 2
    assert undefined["accuracy"].isna().all()
    assert not frame[frame["holdout"] == 0]["accuracy"].isna().any()
    assert (
        "accuracy arm=smote source=augmented model=lr mean=0.650000 holdouts=2 undefined=1" in lines
    )
    assert lines[-1].endswith(" undefined=2")


def test_a_blank_holdout_derives_no_accuracy_and_is_counted(tmp_path, monkeypatch, caplog):
    scores = [*_pairs(holdouts=(0,)), *_pairs(values=(math.nan, math.nan), holdouts=(1,))]
    code, text, lines, _ = _command(tmp_path, monkeypatch, _tableshift(), caplog, scores=scores)
    assert code == 0
    frame = pd.read_csv(io.StringIO(text))
    blank = frame[frame["holdout"] == 1]
    assert len(blank) == 2
    assert blank[["recall", "precision", "accuracy"]].isna().all().all()
    assert frame[frame["holdout"] == 0]["accuracy"].tolist() == pytest.approx([0.65] * 2)
    assert (
        "accuracy arm=smote source=augmented model=lr mean=0.650000 holdouts=2 undefined=1" in lines
    )
    assert lines[-1].endswith(" undefined=2")


def test_a_blank_recall_with_a_precision_is_still_refused(tmp_path, monkeypatch, caplog):
    scores = [*_pairs(holdouts=(0,)), *_pairs(values=(math.nan, 0.5), holdouts=(1,))]
    code, text, lines, _ = _command(tmp_path, monkeypatch, _tableshift(), caplog, scores=scores)
    assert code == 3
    assert text == ""
    assert any("the recall nan is not a share" in line for line in lines)


def test_a_blank_pair_is_undefined():
    assert math.isnan(accuracy(math.nan, math.nan, 0.3))


def test_an_impossible_pair_exits_3(tmp_path, monkeypatch, caplog):
    scores = _pairs(values=(1.0, 0.01))
    code, text, lines, _ = _command(tmp_path, monkeypatch, _tableshift(), caplog, scores=scores)
    assert code == 3
    assert text == ""
    assert any("false positives" in line for line in lines)


@pytest.mark.parametrize(
    ("scores", "message"),
    [
        (_pairs(holdouts=(0, 2)), "holdouts are not the run's"),
        (_pairs(holdouts=(0,)), "holdouts are not the run's"),
        (_pairs(arms=("none", "bko")), "not arms of the run"),
        (
            [
                *_scores(0, "smote", Source.CANDIDATES, {"recall": 0.5, "precision": 0.5}),
                *_scores(1, "smote", Source.CANDIDATES, {"recall": 0.5, "precision": 0.5}),
            ],
            "no recall and precision",
        ),
    ],
)
def test_scores_the_run_cannot_read_are_refused(tmp_path, monkeypatch, caplog, scores, message):
    code, text, lines, _ = _command(tmp_path, monkeypatch, _tableshift(), caplog, scores=scores)
    assert code == 2
    assert text == ""
    assert any(message in line for line in lines)


def _without_none(context_run="p1-id-partiala"):
    """The named run with the arm `none` removed, as E18's runs are."""
    run = RUNS[context_run]
    experiment = run.experiment
    return Context(
        runs={
            context_run: dataclasses.replace(
                run,
                experiment=dataclasses.replace(
                    experiment,
                    arms=tuple(arm for arm in experiment.arms if arm != "none"),
                    comparators=tuple(arm for arm in experiment.comparators if arm != "none"),
                ),
            )
        }
    )


def test_held_out_rows_are_set_aside_in_a_run_without_the_arm_none(tmp_path, monkeypatch, caplog):
    # Every `score` run writes its held-out rows under the arm `none`, an arm of the run or not.
    scores = [
        *_pairs(arms=("smote",)),
        *_scores(0, "none", Source.HELD_OUT, {"held-out-ratio": 0.25}),
        *_scores(1, "none", Source.HELD_OUT, {"held-out-ratio": 0.25}),
    ]
    code, text, _, _ = _command(
        tmp_path, monkeypatch, _tableshift(), caplog, scores=scores, context=_without_none()
    )
    assert code == 0
    assert set(pd.read_csv(io.StringIO(text))["arm"]) == {"smote"}


@pytest.mark.parametrize(
    "scores",
    [
        [*_pairs(arms=("smote", "none"))],
        [
            *_pairs(arms=("smote",)),
            *_scores(0, "bko", Source.HELD_OUT, {"held-out-ratio": 0.25}),
            *_scores(1, "bko", Source.HELD_OUT, {"held-out-ratio": 0.25}),
        ],
    ],
)
def test_rows_outside_the_held_out_rows_still_name_the_runs_arms(
    tmp_path, monkeypatch, caplog, scores
):
    code, _, lines, _ = _command(
        tmp_path, monkeypatch, _tableshift(), caplog, scores=scores, context=_without_none()
    )
    assert code == 2
    assert any("not arms of the run" in line for line in lines)


def test_a_decontaminating_run_is_refused(tmp_path, monkeypatch, caplog):
    run = RUNS["p1-id-partiala"]
    context = Context(
        runs={
            "p1-clean": dataclasses.replace(
                run, experiment=dataclasses.replace(run.experiment, decontaminate=True)
            )
        }
    )
    code, text, lines, _ = _command(
        tmp_path, monkeypatch, _tableshift(), caplog, run="p1-clean", context=context
    )
    assert code == 2
    assert text == ""
    assert any("decontaminate" in line for line in lines)


def test_an_empty_held_set_is_refused(tmp_path, monkeypatch, caplog):
    data = dataclasses.replace(_tableshift(), held=frozenset())
    code, text, lines, _ = _command(tmp_path, monkeypatch, data, caplog)
    assert code == 2
    assert text == ""
    assert any("holds no test record" in line for line in lines)


def test_a_seed_split_run_is_refused(tmp_path, monkeypatch, caplog):
    code, text, lines, _ = _command(
        tmp_path, monkeypatch, uci_data(GRADED), caplog, run="e1", context=Context(experiment=SMALL)
    )
    assert code == 2
    assert text == ""
    assert any("no fixed test split" in line for line in lines)


def test_the_run_is_required(tmp_path):
    path = tmp_path / "scores.csv"
    path.write_text(render(_pairs()), encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        main(["accuracy", str(path)], out=io.StringIO())
    assert stopped.value.code == 2
