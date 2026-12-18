"""`bko.evaluate.fit_memo`: one classifier fit per identical input within a holdout."""

from __future__ import annotations

import dataclasses
import logging
import math
import re
import warnings
from collections.abc import Callable, Iterator, Mapping
from typing import Any, ClassVar, Final, Self

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from bko.baselines.methods import Runner
from bko.core.child import THREADS
from bko.datasets.frames import SAMPLE_WEIGHT, FrameSpec
from bko.datasets.split import split
from bko.datasets.uci import UCI_FRAME
from bko.evaluate import run as run_module
from bko.evaluate import run_scores as run_scores_module
from bko.evaluate.classifier import BENCH_MODELS, PANEL, Factory, Model, build, build_mlp
from bko.evaluate.errors import EvaluationError
from bko.evaluate.experiment import PRIOR_SHIFT_ARM, Experiment
from bko.evaluate.fit_memo import Fit, FitMemo, _sha, frame_digest, settings_digest
from bko.evaluate.run import score_holdout
from bko.evaluate.run_scores import _arm_scores, _fitted
from bko.evaluate.scores import Score, render
from bko.evaluate.shift import prior_shift
from bko.ontology.frames import DIABETES_FRAME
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


def _unmemoized(*args: Any, **kwargs: Any) -> list[Score]:
    """`_arm_scores` with no memo, however `score_holdout` calls it."""
    kwargs["memo"] = None
    return _arm_scores(*args, **kwargs)


def _scored(
    monkeypatch: pytest.MonkeyPatch,
    experiment: Experiment,
    arms: Mapping[str, Runner],
    *,
    memo: bool,
    factory: Factory | None = None,
) -> tuple[str, int]:
    """`score_holdout`'s rendered scores at holdout 0, and how many fits a `Spy` regression made.

    Without `memo`, each arm is scored with no memo, as `_arm_scores` scores one by default. Given
    `factory`, the regression is `factory`'s and the count is 0.
    """
    spy = Spy()
    with monkeypatch.context() as patched:
        if not memo:
            patched.setattr(run_module, "_arm_scores", _unmemoized)
        scores = score_holdout(
            PARTS,
            experiment,
            arms,
            models={Model.LR: spy if factory is None else factory},
            frame=UCI_FRAME,
            rows=(),
            source_name="",
        )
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


def _relabelled(frame: pd.DataFrame) -> pd.DataFrame:
    labels = frame[UCI_FRAME.label].to_numpy().copy()
    labels[0] = 1 - labels[0]
    return frame.assign(**{UCI_FRAME.label: labels})


def _regression(frame: FrameSpec) -> Pipeline:
    return build(frame)


def _same_regression(frame: FrameSpec) -> Pipeline:
    return build(frame)


IN_MEMO: Final[Mapping[str, tuple[pd.DataFrame, Model, Factory]]] = {
    "row order": (TRAINING.iloc[::-1], Model.LR, BASE),
    "weights alone": (_reweighted(), Model.LR, BASE),
    "labels alone": (_relabelled(TRAINING), Model.LR, BASE),
    "dtype": (TRAINING.astype({"age": "float64"}), Model.LR, BASE),
    "settings": (TRAINING, Model.LR, Tuned(0.5)),
    "model value": (TRAINING, Model.HGB, BASE),
}
"""Inputs that differ from `TRAINING`, `Model.LR` and `BASE` in one part, over one memo's rows."""


class Counted:
    """A fit that counts its calls and gives zeros over `TEST`."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> Fit:
        self.calls += 1
        return Fit(np.zeros(len(TEST)), TEST.index, None, (), 0)


@pytest.mark.parametrize("difference", list(IN_MEMO))
def test_a_difference_in_one_memo_refits(difference):
    assert TRAINING["age"].dtype != np.float64
    memo = FitMemo(TEST, UCI_FRAME, 0)
    fit = Counted()
    base = memo.key(TRAINING, Model.LR, BASE)
    assert memo.key(TRAINING.copy(), Model.LR, BASE) == base
    memo.fitted(base, "a", fit)
    other = memo.key(*IN_MEMO[difference])
    assert other != base
    memo.fitted(other, "b", fit)
    assert (fit.calls, memo.fits, memo.hits) == (2, 2, 0)


def test_two_factories_with_equal_settings_refit():
    memo = FitMemo(TEST, UCI_FRAME, 0)
    left = settings_digest(Model.LR, _regression, UCI_FRAME)
    right = settings_digest(Model.LR, _same_regression, UCI_FRAME)
    assert left != right
    assert left[1] is None
    assert memo.key(TRAINING, Model.LR, _regression) != memo.key(
        TRAINING, Model.LR, _same_regression
    )


ACROSS: Final = {
    "seed": lambda: _key(seed=1),
    "test rows": lambda: _key(test=TEST.iloc[:-1]),
    "a test feature": lambda: _key(test=TEST.assign(age=TEST["age"] + 1)),
}
"""Inputs that differ in what a memo holds: two memos' keys, since no holdout shares one."""


@pytest.mark.parametrize("difference", list(ACROSS))
def test_a_difference_across_memos_keys_apart(difference):
    assert ACROSS[difference]() != _key()


def test_the_key_reads_only_the_test_rows_features():
    assert UCI_FRAME.label not in UCI_FRAME.features
    assert _key(test=_relabelled(TEST)) == _key()


def test_the_thread_pin_is_in_the_key(monkeypatch):
    name = min(THREADS)
    monkeypatch.delenv(name, raising=False)
    unset = _key()
    monkeypatch.setenv(name, "1")
    one = _key()
    monkeypatch.setenv(name, "4")
    assert len({unset, one, _key()}) == 3


def test_each_part_is_hashed_after_its_length():
    assert _sha([b"ab", b"c"]) != _sha([b"a", b"bc"])


class Noisy(MLPClassifier):
    """A perceptron that warns on every fit and prediction and counts its fits."""

    fits: ClassVar[int] = 0

    def fit(
        self, features: pd.DataFrame, labels: pd.Series, sample_weight: np.ndarray | None = None
    ) -> Self:
        type(self).fits += 1
        warnings.warn("noisy fit", UserWarning, stacklevel=1)
        return super().fit(features, labels, sample_weight=sample_weight)

    def predict_proba(self, features):  # ty: ignore[invalid-method-override]  (sklearn's `X`)
        warnings.warn("noisy predict", UserWarning, stacklevel=1)
        return super().predict_proba(features)


def _noisy(frame: FrameSpec) -> Pipeline:
    pipeline = build_mlp(frame)
    return pipeline.set_params(model=Noisy(**pipeline.named_steps["model"].get_params()))


class Chatty(LogisticRegression):
    """A regression, outside `FIXED_EPOCHS`, that warns on every fit and prediction."""

    def fit(self, features, labels, sample_weight=None):
        warnings.warn("chatty fit", UserWarning, stacklevel=1)
        return super().fit(features, labels, sample_weight=sample_weight)

    def predict_proba(self, features):  # ty: ignore[invalid-method-override]  (sklearn's `X`)
        warnings.warn("chatty predict", UserWarning, stacklevel=1)
        return super().predict_proba(features)


def _chatty(frame: FrameSpec) -> Pipeline:
    pipeline = build(frame)
    return pipeline.set_params(model=Chatty(**pipeline.named_steps["model"].get_params()))


def _logged(caplog: pytest.LogCaptureFixture) -> list[tuple[str, str]]:
    """Each fit line and shown warning, with its logger's name, but the memo's own lines."""
    return [
        (record.name, record.getMessage())
        for record in caplog.records
        if record.name in {"bko.evaluate.run", "py.warnings"}
        and not record.getMessage().startswith("fit memo ")
    ]


def _stream(caplog: pytest.LogCaptureFixture, *, memo: bool) -> list[tuple[str, str]]:
    """`_logged` over two arms' LR and MLP fits, with one memo or none."""
    caplog.clear()
    held = FitMemo(TEST, UCI_FRAME, 0) if memo else None
    for arm in ("a", "b"):
        for model, factory in ((Model.LR, _chatty), (Model.MLP, _noisy)):
            _fitted(
                0, arm, TRAINING, TEST, factory=factory, frame=UCI_FRAME, model=model, memo=held
            )
    return _logged(caplog)


DEFAULT_FILTERS: Final = (
    ("default", DeprecationWarning, "__main__"),
    ("ignore", DeprecationWarning, ""),
    ("ignore", PendingDeprecationWarning, ""),
    ("ignore", ImportWarning, ""),
    ("ignore", ResourceWarning, ""),
)
"""Python's warning filters when no `-W` option or `PYTHONWARNINGS` is given."""


def _default_filters() -> None:
    warnings.resetwarnings()
    for action, category, module in reversed(DEFAULT_FILTERS):
        warnings.filterwarnings(action, category=category, module=module)


@pytest.fixture
def logged_warnings(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """Python's default filters, with each shown warning logged as `bko.core.logs` sets it up."""
    with warnings.catch_warnings(), caplog.at_level(logging.INFO):
        _default_filters()
        logging.captureWarnings(True)
        try:
            yield caplog
        finally:
            logging.captureWarnings(False)


OURS: Final = re.compile(r"UserWarning: ((?:chatty|noisy|broken) (?:fit|predict))\n")
"""A warning one of this file's estimators issues, by its text."""


def _labels(stream: list[tuple[str, str]]) -> list[str]:
    """Each fit line without its count, and each of this file's warnings by its text."""
    labels = []
    for name, message in stream:
        if name != "py.warnings":
            labels.append(message.split(" n_iter=")[0])
        elif match := OURS.search(message):
            labels.append(match.group(1))
    return labels


def test_the_memo_shows_what_memo_off_shows_in_its_order_under_default_filters(logged_warnings):
    alone = _stream(logged_warnings, memo=False)
    shared = _stream(logged_warnings, memo=True)
    assert shared == alone
    assert _labels(alone) == [
        label
        for arm in ("a", "b")
        for label in (
            "chatty fit",
            "chatty predict",
            "noisy fit",
            f"fit holdout=0 arm={arm} model=mlp",
            "noisy predict",
        )
    ]


def test_a_hit_replays_each_warning_under_its_module(logged_warnings):
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("always", category=UserWarning, module=re.escape(__name__))
    alone = _stream(logged_warnings, memo=False)
    shared = _stream(logged_warnings, memo=True)
    assert shared == alone
    assert _labels(shared).count("chatty fit") == 2


class Broken(Noisy):
    """A perceptron that warns, fits, then refuses to predict."""

    def predict_proba(self, features):
        warnings.warn("broken predict", UserWarning, stacklevel=1)
        raise EvaluationError("cannot predict")


def _broken(frame: FrameSpec) -> Pipeline:
    pipeline = build_mlp(frame)
    return pipeline.set_params(model=Broken(**pipeline.named_steps["model"].get_params()))


def test_a_failed_fit_shows_its_line_and_warnings_and_is_not_kept(logged_warnings):
    memo = FitMemo(TEST, UCI_FRAME, 0)
    Broken.fits = 0
    for arm in ("a", "b"):
        with pytest.raises(EvaluationError, match=f"^holdout 0's {arm} arm: cannot predict$"):
            _fitted(
                0, arm, TRAINING, TEST, factory=_broken, frame=UCI_FRAME, model=Model.MLP, memo=memo
            )
    assert (Broken.fits, memo.fits, memo.hits) == (2, 0, 0)
    assert _labels(_logged(logged_warnings)) == [
        "noisy fit",
        "fit holdout=0 arm=a model=mlp",
        "broken predict",
        "noisy fit",
        "fit holdout=0 arm=b model=mlp",
        "broken predict",
    ]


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
    assert [
        re.sub(r" n_iter=\d+ converged=(true|false)$| key=[0-9a-f]{12}$", "", m) for m in lines
    ] == [
        "fit holdout=0 arm=a model=mlp",
        "fit memo hit holdout=0 arm=b model=mlp first=a",
        "fit holdout=0 arm=b model=mlp",
    ]
    assert lines[0].split(" n_iter=")[1] == lines[2].split(" n_iter=")[1]
    key = memo.key(TRAINING, Model.MLP, _noisy)
    assert lines[1] == f"fit memo hit holdout=0 arm=b model=mlp first=a key={key[:12]}"


def test_a_memo_over_other_test_rows_is_refused():
    memo = FitMemo(TEST, UCI_FRAME, 0)
    with pytest.raises(
        EvaluationError, match=r"^holdout 0's a arm: the fit memo holds other test rows$"
    ):
        _fitted(
            0, "a", TRAINING, TEST.copy(), factory=build, frame=UCI_FRAME, model=Model.LR, memo=memo
        )


def test_a_key_failure_names_the_holdout_and_arm():
    def failing(frame: FrameSpec) -> Pipeline:
        raise RuntimeError("no build")

    memo = FitMemo(TEST, UCI_FRAME, 3)
    with pytest.raises(RuntimeError, match="no build") as caught:
        _fitted(3, "a", TRAINING, TEST, factory=failing, frame=UCI_FRAME, model=Model.LR, memo=memo)
    assert caught.value.__notes__ == ["keying holdout 3's a arm's lr fit in the fit memo"]


def test_each_holdout_logs_its_tally(monkeypatch, caplog):
    with caplog.at_level(logging.INFO):
        _scored(monkeypatch, TWINS, TWIN_ARMS, memo=True)
    assert [m for m in caplog.messages if m.startswith("fit memo holdout=")] == [
        "fit memo holdout=0 fits=1 hits=1"
    ]


class Holder(BaseEstimator):
    """An estimator whose one setting is any value, to digest its settings."""

    def __init__(self, weights: object = None) -> None:
        self.weights = weights


def _holding(weights: object) -> Callable[[FrameSpec], Pipeline]:
    def factory(frame: FrameSpec) -> Pipeline:
        return Pipeline([("model", Holder(weights))])

    return factory


def test_an_array_setting_digests_by_dtype_shape_and_bytes():
    base = np.zeros(2000)
    changed = base.copy()
    changed[1000] = 1.0
    assert repr(changed) == repr(base)

    def digest(weights: object) -> str:
        made, unstable = settings_digest(Model.LR, _holding(weights), UCI_FRAME)
        assert unstable is None
        return made

    assert digest(base.copy()) == digest(base)
    assert digest(changed) != digest(base)
    assert digest(base.astype(np.float32)) != digest(base)
    assert digest(base.reshape(2, 1000)) != digest(base)


UNSTABLE_SETTINGS: Final = {
    "address": object(),
    "truncated": pd.Series(range(2000)),
    "object array": np.array([object()], dtype=object),
}


@pytest.mark.parametrize("setting", list(UNSTABLE_SETTINGS))
def test_an_unstable_setting_never_shares_and_is_logged_once(setting, caplog):
    factory = _holding(UNSTABLE_SETTINGS[setting])
    assert settings_digest(Model.LR, factory, UCI_FRAME)[1] == "model__weights"
    memo = FitMemo(TEST, UCI_FRAME, 4)
    with caplog.at_level(logging.INFO):
        keys = {memo.key(TRAINING, Model.LR, factory) for _ in range(3)}
    assert len(keys) == 3
    assert [m for m in caplog.messages if m.startswith("fit memo ")] == [
        "fit memo unshared holdout=4 model=lr param=model__weights"
    ]


class Unstable(Spy):
    """A spy whose regression holds a random state, whose repr holds its address."""

    def __call__(self, frame: FrameSpec) -> Pipeline:
        return super().__call__(frame).set_params(model__random_state=np.random.RandomState(0))


def test_arms_with_an_unstable_setting_each_fit():
    memo = FitMemo(TEST, UCI_FRAME, 0)
    spy = Unstable()
    for arm in ("a", "b"):
        _fitted(0, arm, TRAINING, TEST, factory=spy, frame=UCI_FRAME, model=Model.LR, memo=memo)
    assert (_fits(spy), memo.fits, memo.hits) == (2, 2, 0)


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
    made[1].name = "renamed"
    assert made[0].name == "probability"
    pd.testing.assert_series_equal(made[0], made[1].rename("probability"))
    alone = _fitted(0, "a", TRAINING, TEST, factory=build, frame=UCI_FRAME, model=Model.LR)
    pd.testing.assert_series_equal(made[0], alone)


@pytest.mark.parametrize("model", list(BENCH_MODELS))
def test_bench_models_are_not_memoized(model, caplog):
    memo = FitMemo(TEST, UCI_FRAME, 0)
    spy = Spy()
    with caplog.at_level(logging.INFO):
        for arm in ("a", "b"):
            _fitted(0, arm, TRAINING, TEST, factory=spy, frame=UCI_FRAME, model=model, memo=memo)
    assert _fits(spy) == 2
    assert not [m for m in caplog.messages if m.startswith("fit memo ")]


def test_prior_shift_shares_the_base_fit_but_not_its_out_of_fold_fits(monkeypatch, caplog):
    with caplog.at_level(logging.INFO):
        shared, fits = _scored(monkeypatch, SHIFT, SHIFT_ARMS, memo=True)
    (folds,) = {
        int(m.split(" folds=")[1]) for m in caplog.messages if m.startswith("shift holdout=0 ")
    }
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
    "ordered differs": (
        pd.DataFrame({"x": pd.Categorical(["a"], categories=["a", "b"], ordered=True)}),
        pd.DataFrame({"x": pd.Categorical(["a"], categories=["a", "b"])}),
        False,
    ),
    "codes differ": (
        pd.DataFrame({"x": pd.Categorical(["a", "b"], categories=["a", "b"])}),
        pd.DataFrame({"x": pd.Categorical(["b", "a"], categories=["a", "b"])}),
        False,
    ),
    "bool against int differ": (
        pd.DataFrame({"x": [True, False]}),
        pd.DataFrame({"x": [1, 0]}),
        False,
    ),
    "int32 against int64 differ": (
        pd.DataFrame({"x": np.array([1, 2], dtype=np.int32)}),
        pd.DataFrame({"x": np.array([1, 2], dtype=np.int64)}),
        False,
    ),
    "float32 against float64 differ": (
        pd.DataFrame({"x": np.array([1.5], dtype=np.float32)}),
        pd.DataFrame({"x": np.array([1.5], dtype=np.float64)}),
        False,
    ),
    "-0.0 against 0.0 differ": (
        pd.DataFrame({"x": [-0.0]}),
        pd.DataFrame({"x": [0.0]}),
        False,
    ),
    "pd.NA against None differ": (
        pd.DataFrame({"x": pd.Series([pd.NA, "a"], dtype=object)}),
        pd.DataFrame({"x": pd.Series([None, "a"], dtype=object)}),
        False,
    ),
    "datetime copy equal": (
        pd.DataFrame({"x": pd.to_datetime(["2026-01-01", "2026-01-02"])}),
        pd.DataFrame({"x": pd.to_datetime(["2026-01-01", "2026-01-02"])}),
        True,
    ),
    "datetime differs": (
        pd.DataFrame({"x": pd.to_datetime(["2026-01-01", "2026-01-02"])}),
        pd.DataFrame({"x": pd.to_datetime(["2026-01-01", "2026-01-03"])}),
        False,
    ),
    "string dtype against object differ": (
        pd.DataFrame({"x": pd.Series(["a", "b"], dtype="string")}),
        pd.DataFrame({"x": pd.Series(["a", "b"], dtype=object)}),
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


@pytest.mark.parametrize("frame", [UCI_FRAME, DIABETES_FRAME], ids=["uci", "diabetes"])
@pytest.mark.parametrize("model", list(PANEL))
def test_every_panel_model_s_settings_digest_stably(model, frame):
    """Diabetes' pipeline reprs truncate, so nested estimators digest by class, not by repr."""
    first, unstable = settings_digest(model, PANEL[model], frame)
    assert unstable is None
    assert settings_digest(model, PANEL[model], frame) == (first, None)


def test_a_renamed_column_digests_apart():
    values = [1, 2]
    assert frame_digest(pd.DataFrame({"x": values}), ["x"]) != frame_digest(
        pd.DataFrame({"y": values}), ["y"]
    )


def test_arms_with_different_added_rows_fit_twice(monkeypatch, caplog):
    arms = {"none": FAST_ARMS["none"], "smote": FAST_ARMS["smote"]}
    with caplog.at_level(logging.INFO):
        _, fits = _scored(monkeypatch, TWINS, arms, memo=True)
    assert fits == 2
    assert "fit memo holdout=0 fits=2 hits=0" in caplog.messages


def test_the_real_regression_scores_the_same_with_the_memo(monkeypatch, caplog):
    with caplog.at_level(logging.INFO):
        shared, _ = _scored(monkeypatch, TWINS, TWIN_ARMS, memo=True, factory=build)
    alone, _ = _scored(monkeypatch, TWINS, TWIN_ARMS, memo=False, factory=build)
    assert shared == alone
    assert "fit memo holdout=0 fits=1 hits=1" in caplog.messages


def test_fitted_gives_the_first_arm_to_every_later_caller():
    memo = FitMemo(TEST, UCI_FRAME, 0)
    fit = Counted()
    made, first = memo.fitted("k", "a", fit)
    assert first is None
    assert memo.fitted("k", "b", fit) == (made, "a")
    assert memo.fitted("k", "c", fit) == (made, "a")
    assert (fit.calls, memo.fits, memo.hits) == (1, 1, 2)


def test_a_fit_keeps_its_first_on_fit_pair(monkeypatch, caplog):
    def twice(
        seed: int,
        arm: str,
        training: pd.DataFrame,
        clean: pd.DataFrame,
        factory: Factory,
        frame: FrameSpec,
        model: Model,
        on_fit: Callable[[int, bool], None],
    ) -> pd.Series:
        on_fit(3, False)
        on_fit(5, True)
        return pd.Series(0.5, index=clean.index, name="probability", dtype="float64")

    monkeypatch.setattr(run_scores_module, "_fit_once", twice)
    memo = FitMemo(TEST, UCI_FRAME, 0)
    with caplog.at_level(logging.INFO):
        for arm in ("a", "b"):
            _fitted(
                0, arm, TRAINING, TEST, factory=build, frame=UCI_FRAME, model=Model.MLP, memo=memo
            )
    assert [m for m in caplog.messages if m.startswith("fit holdout=")] == [
        "fit holdout=0 arm=a model=mlp n_iter=3 converged=false",
        "fit holdout=0 arm=a model=mlp n_iter=5 converged=true",
        "fit holdout=0 arm=b model=mlp n_iter=3 converged=false",
    ]
