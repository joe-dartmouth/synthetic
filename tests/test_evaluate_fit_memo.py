"""`bko.evaluate.fit_memo`: one classifier fit per identical input within a holdout."""

from __future__ import annotations

import dataclasses
import logging
import math
import re
import warnings
from typing import Final

import numpy as np
import pandas as pd
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from bko.datasets.frames import SAMPLE_WEIGHT, FrameSpec
from bko.datasets.split import split
from bko.datasets.uci import UCI_FRAME
from bko.evaluate import run as run_module
from bko.evaluate.classifier import Model, build, build_mlp
from bko.evaluate.experiment import PRIOR_SHIFT_ARM
from bko.evaluate.fit_memo import FitMemo, frame_digest
from bko.evaluate.run import score_holdout
from bko.evaluate.run_scores import _fitted
from bko.evaluate.scores import render
from bko.evaluate.shift import prior_shift
from tests._evaluate_fixtures import FAST_ARMS, GRADED, SMALL, Spy


PARTS: Final = split(GRADED, seed=0, axes=UCI_FRAME.cell_axes)

TWINS: Final = dataclasses.replace(
    SMALL,
    arms=("none", "smote"),
    candidate="smote",
    comparators=("none",),
    replica_arms=(),
    criteria=(),
)
"""Two arms whose runners both add no row, so their classifier inputs are equal."""

TWIN_ARMS: Final = {"none": FAST_ARMS["none"], "smote": FAST_ARMS["none"]}

SHIFT: Final = dataclasses.replace(TWINS, arms=("none", PRIOR_SHIFT_ARM), candidate=PRIOR_SHIFT_ARM)
SHIFT_ARMS: Final = {"none": FAST_ARMS["none"], PRIOR_SHIFT_ARM: prior_shift}

TRAINING: Final = PARTS.train.assign(**{SAMPLE_WEIGHT: 1.0})
TEST: Final = PARTS.test


def _fits(spy: Spy) -> int:
    """How many of the models `spy` built were fitted."""
    return len(spy.fitted)


def _scored(monkeypatch: pytest.MonkeyPatch, experiment, arms, *, memo: bool) -> tuple[str, int]:
    """`score_holdout`'s rendered scores at holdout 0 under a `Spy` regression, and its fits."""
    if not memo:
        monkeypatch.setattr(run_module, "FitMemo", lambda *args, **kwargs: None)
    spy = Spy()
    scores = score_holdout(
        PARTS, experiment, arms, models={Model.LR: spy}, frame=UCI_FRAME, rows=(), source_name=""
    )
    monkeypatch.undo()
    return render(scores), _fits(spy)


def test_two_arms_with_equal_inputs_share_one_fit_and_give_memo_off_rows(monkeypatch):
    shared, fits = _scored(monkeypatch, TWINS, TWIN_ARMS, memo=True)
    alone, alone_fits = _scored(monkeypatch, TWINS, TWIN_ARMS, memo=False)
    assert (fits, alone_fits) == (1, 2)
    assert shared == alone


class Tuned:
    """A regression factory whose strength is a setting, so two of them share a qualified name."""

    def __init__(self, strength: float) -> None:
        self.strength = strength

    def __call__(self, frame: FrameSpec) -> Pipeline:
        return build(frame).set_params(model__C=self.strength)


BASE: Final = Tuned(1.0)


def _key(
    training: pd.DataFrame = TRAINING,
    test: pd.DataFrame = TEST,
    *,
    seed: int = 0,
    factory: Tuned = BASE,
) -> str:
    return FitMemo(test, UCI_FRAME, seed).key(training, Model.LR, factory)


def _reweighted() -> pd.DataFrame:
    weights = TRAINING[SAMPLE_WEIGHT].to_numpy().copy()
    weights[0] = 2.0
    return TRAINING.assign(**{SAMPLE_WEIGHT: weights})


DIFFERENCES: Final = {
    "row order": lambda: _key(TRAINING.iloc[::-1]),
    "weights alone": lambda: _key(_reweighted()),
    "seed": lambda: _key(seed=1),
    "settings": lambda: _key(factory=Tuned(0.5)),
    "dtype": lambda: _key(TRAINING.astype({"age": "float64"})),
    "test rows": lambda: _key(test=TEST.iloc[:-1]),
}


@pytest.mark.parametrize("difference", list(DIFFERENCES))
def test_a_difference_refits(difference):
    assert TRAINING["age"].dtype != np.float64
    assert _key(TRAINING.copy()) == _key()
    assert DIFFERENCES[difference]() != _key()


class Noisy(MLPClassifier):
    """A perceptron that warns on every fit and counts its fits."""

    fits = 0

    def fit(self, features, labels, sample_weight=None):
        type(self).fits += 1
        warnings.warn("noisy fit", UserWarning, stacklevel=1)
        return super().fit(features, labels, sample_weight=sample_weight)


def _noisy(frame: FrameSpec) -> Pipeline:
    pipeline = build_mlp(frame)
    return pipeline.set_params(model=Noisy(**pipeline.named_steps["model"].get_params()))


def test_a_hit_replays_the_fit_line_and_warnings_per_arm(caplog):
    memo = FitMemo(TEST, UCI_FRAME, 0)
    Noisy.fits = 0
    with caplog.at_level(logging.INFO), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for arm in ("a", "b"):
            _fitted(
                0, arm, TRAINING, TEST, factory=_noisy, frame=UCI_FRAME, model=Model.MLP, memo=memo
            )
    assert Noisy.fits == 1
    issued = [str(w.message) for w in caught]
    half = len(issued) // 2
    assert issued[:half] == issued[half:]
    assert issued.count("noisy fit") == 2
    lines = [m for m in caplog.messages if m.startswith("fit ")]
    assert [re.sub(r" n_iter=.*| key=.*", "", m) for m in lines] == [
        "fit holdout=0 arm=a model=mlp",
        "fit memo hit holdout=0 arm=b model=mlp first=a",
        "fit holdout=0 arm=b model=mlp",
    ]
    assert lines[0].split(" n_iter=")[1] == lines[2].split(" n_iter=")[1]
    key = memo.key(TRAINING, Model.MLP, _noisy)
    assert lines[1].endswith(f" key={key[:12]}")


def test_the_memo_does_not_cross_holdouts(monkeypatch):
    first = _scored(monkeypatch, TWINS, TWIN_ARMS, memo=True)
    again = _scored(monkeypatch, TWINS, TWIN_ARMS, memo=True)
    assert (first[1], again[1]) == (1, 1)
    assert again[0] == first[0]


def test_returned_probabilities_are_read_only():
    memo = FitMemo(TEST, UCI_FRAME, 0)
    made = [
        _fitted(0, arm, TRAINING, TEST, factory=build, frame=UCI_FRAME, model=Model.LR, memo=memo)
        for arm in ("a", "b")
    ]
    for series in made:
        assert not series.to_numpy().flags.writeable
        assert series.index.equals(TEST.index)
        with pytest.raises(ValueError, match="read-only"):
            series.to_numpy()[0] = 0.5
    assert made[0] is not made[1]
    pd.testing.assert_series_equal(made[0], made[1])
    alone = _fitted(0, "a", TRAINING, TEST, factory=build, frame=UCI_FRAME, model=Model.LR)
    pd.testing.assert_series_equal(made[0], alone)


def test_bench_models_are_not_memoized(caplog):
    memo = FitMemo(TEST, UCI_FRAME, 0)
    spy = Spy()
    with caplog.at_level(logging.INFO):
        for arm in ("a", "b"):
            _fitted(
                0, arm, TRAINING, TEST, factory=spy, frame=UCI_FRAME, model=Model.TABPFN, memo=memo
            )
    assert _fits(spy) == 2
    assert not [m for m in caplog.messages if m.startswith("fit memo ")]


def test_prior_shift_shares_the_base_fit_but_not_its_out_of_fold_fits(monkeypatch, caplog):
    with caplog.at_level(logging.INFO):
        shared, fits = _scored(monkeypatch, SHIFT, SHIFT_ARMS, memo=True)
    (folds,) = {int(m.split(" folds=")[1]) for m in caplog.messages if m.startswith("shift ")}
    alone, alone_fits = _scored(monkeypatch, SHIFT, SHIFT_ARMS, memo=False)
    assert folds > 1
    assert (fits, alone_fits) == (1 + folds, 2 + folds)
    assert shared == alone


FRAMES: Final = {
    "copy equal": (TRAINING, TRAINING.copy(), True),
    "index ignored": (TRAINING, TRAINING.set_axis(range(1000, 1000 + len(TRAINING))), True),
    "None against NaN differ": (
        pd.DataFrame({"x": pd.Series([None, "a"], dtype=object)}),
        pd.DataFrame({"x": pd.Series([math.nan, "a"], dtype=object)}),
        False,
    ),
    "int against float differ": (
        pd.DataFrame({"x": [1, 2]}),
        pd.DataFrame({"x": [1.0, 2.0]}),
        False,
    ),
    "categories differ": (
        pd.DataFrame({"x": pd.Categorical(["a"], categories=["a", "b"])}),
        pd.DataFrame({"x": pd.Categorical(["a"], categories=["a"])}),
        False,
    ),
}


@pytest.mark.parametrize("case", list(FRAMES))
def test_frame_digest(case):
    left, right, equal = FRAMES[case]
    columns = list(left.columns)
    assert (frame_digest(left, columns) == frame_digest(right, columns)) is equal


def test_nan_payloads_and_object_types_digest_by_value():
    payload = np.frombuffer(np.uint64(0x7FF8000000000001).tobytes(), dtype=np.float64)
    assert frame_digest(pd.DataFrame({"x": payload}), ["x"]) == frame_digest(
        pd.DataFrame({"x": [math.nan]}), ["x"]
    )
    assert frame_digest(pd.DataFrame({"x": pd.Series([1, 1], dtype=object)}), ["x"]) != (
        frame_digest(pd.DataFrame({"x": pd.Series([1, 1.0], dtype=object)}), ["x"])
    )
