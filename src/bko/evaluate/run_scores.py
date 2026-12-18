"""An arm's scores on one holdout: its added rows, its copies and distances, and its utility.

`_arm_scores` scores an arm's augmented training set under every model, the regression first, and
`_replica_scores` scores a replica fill alone. Each fit goes through `probabilities`, and a
fixed-epoch model's fit is logged under the harness's logger name, `bko.evaluate.run`, which
its log readers and tests filter on. Given the holdout's `FitMemo`, `_arm_scores` shares
each fit of a model outside `BENCH_MODELS` among arms whose classifier inputs are equal
(`_fitted`). `value_shares` and `code_share_error` read how far an arm's
added rows' codes sit from the removed rows' in a run that holds `bko-tree`.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Final, cast

import numpy as np
import pandas as pd

from bko.baselines.records import Baseline, training_set
from bko.baselines.request import Stratum
from bko.datasets.frames import SAMPLE_WEIGHT, FrameSpec
from bko.datasets.split import Split
from bko.evaluate.bench_classifier import SCORED
from bko.evaluate.classifier import BENCH_MODELS, MODELS, Factory, Model, probabilities
from bko.evaluate.copies import copies
from bko.evaluate.errors import EvaluationError
from bko.evaluate.experiment import PRIOR_SHIFT_ARM
from bko.evaluate.fidelity import MEASURES, fidelity
from bko.evaluate.fit_memo import Fit, FitMemo, showing
from bko.evaluate.privacy import distances
from bko.evaluate.reuse import Reuse, settings_of
from bko.evaluate.scores import Measure, Scope, Score, Source, suffixed
from bko.evaluate.shift import out_of_fold, shifted
from bko.evaluate.utility import undefined, utility


logger = logging.getLogger("bko.evaluate.run")

MIN_LABELS: Final = 2
"""The labels a replica's rows must hold for a classifier fit on them alone to be scored, and an
arm's training set for any classifier to fit; a training set of one label scores its arm's
`AUGMENTED` measures undefined, and an empty one stops the run (`_arm_scores`)."""


def _arm_scores(  # ruff: ignore[too-many-arguments]  (the share error beside the fit's inputs)
    seed: int,
    name: str,
    baseline: Baseline,
    parts: Split,
    clean: pd.DataFrame,
    cells: tuple[Stratum, ...],
    models: Mapping[Model, Factory],
    frame: FrameSpec,
    cutoff: float,
    calibration: bool,
    *,
    kept: pd.DataFrame,
    share_error: Mapping[str, pd.Series] = MappingProxyType({}),
    roc: bool = False,
    blank: list[str] | None = None,
    memo: FitMemo | None = None,
    reuse: Reuse | None = None,
) -> list[Score]:
    """ADDED rows, then copies, then distances when rows were added, then AUGMENTED utility.

    Each classifier trains on `kept`, the real rows of `parts.train` it keeps (all of them but a
    synthetic share's dropped rows), plus the arm's added rows; the distances read all of
    `parts.train`.

    With `share_error`, each tree field's value shares in the removed training rows
    (`value_shares`), the arm writes `Measure.CODE_SHARE_ERROR` at the flagged scope after its
    distances, NaN when it added no rows, so every holdout of the run holds the same keys.

    The regression's utility comes first, then each other model's in `models`' order, each with
    its calibration measures when `calibration` holds and its ROC AUC when `roc` holds.
    `PRIOR_SHIFT_ARM`'s probabilities are `shifted` per model by offsets solved on the model's
    `out_of_fold` predictions of the training split.

    A training set of one label, as a short fill at a synthetic share of 1 may leave, fits no
    classifier: the arm's `AUGMENTED` measures are NaN under the keys each model's fit writes,
    after a WARNING naming the labels it holds, and the arm's name is appended to `blank`.

    With `memo`, each model's fit is shared with an earlier arm's of the holdout whose input is
    equal (`_fitted`); `PRIOR_SHIFT_ARM`'s `out_of_fold` fits never are. With `reuse`, each model
    is first asked of it, and a model whose rows it copies makes no fit and logs no `fit` line;
    the regression, never copied, is held to its source's rows (`Reuse.canary`).

    Raises:
        EvaluationError: If the training set holds no row, or `PRIOR_SHIFT_ARM`'s holds one
            label, whose offsets no fit can solve.
    """
    train, added = parts.train, baseline.added
    counts = {
        Measure.ROWS: float(len(added)),
        Measure.TEST_COPIES: float(copies(added, parts.test, frame=frame)),
    }
    scores = _rows(seed, name, Source.ADDED, counts)
    if len(added):
        scores += _rows(seed, name, Source.ADDED, distances(added, train, frame=frame))
    if share_error:
        error = code_share_error(added, share_error) if len(added) else math.nan
        scores.append(
            Score(seed, name, Source.ADDED, Measure.CODE_SHARE_ERROR, Scope.FLAGGED, error)
        )
    training = training_set(kept, baseline, frame=frame)
    labels = sorted(training[frame.label].dropna().unique().tolist())
    ordered = [Model.LR, *(model for model in models if model is not Model.LR)]
    if len(labels) < MIN_LABELS:
        if not labels or name == PRIOR_SHIFT_ARM:
            raise EvaluationError(
                f"holdout {seed} arm {name} trains on {len(training)} rows"
                f" of {len(labels)} labels; "
                + (
                    "a classifier needs both"
                    if not labels
                    else "prior-shift's offsets need both labels"
                )
            )
        logger.warning(
            "undefined training holdout=%d arm=%s rows=%d labels=%d held=%s",
            seed,
            name,
            len(training),
            len(labels),
            ",".join(map(str, labels)),
        )
        if blank is not None:
            blank.append(name)
        missing = undefined(calibration=calibration, roc=roc)
        for model in ordered:
            scores += _scoped(seed, name, Source.AUGMENTED, _suffixed(missing, model))
        return scores
    shift_counts = (
        cast("Mapping[str, Sequence[int]]", baseline.params["shift"])
        if name == PRIOR_SHIFT_ARM
        else None
    )
    for model in ordered:
        if reuse is not None and _copied(
            reuse, scores, name, model, models[model], frame, training
        ):
            continue
        fitted = _fitted(
            seed, name, training, clean, factory=models[model], frame=frame, model=model, memo=memo
        )
        if shift_counts is not None:
            token = SCORED.set((seed, name))
            try:
                held, folds = out_of_fold(
                    training, factory=models[model], frame=frame, model=model, seed=seed
                )
            finally:
                SCORED.reset(token)
            fitted = shifted(
                fitted,
                held,
                train,
                clean,
                shift_counts,
                edges=frame.edges,
                holdout=seed,
                model=model,
                folds=folds,
            )
        measured = utility(
            clean,
            fitted,
            cells,
            edges=frame.edges,
            cutoff=cutoff,
            calibration=calibration,
            roc=roc,
        )
        scores += _scoped(seed, name, Source.AUGMENTED, _suffixed(measured, model))
        if reuse is not None and model is Model.LR:
            reuse.canary(name, scores)
    return scores


def _copied(
    reuse: Reuse,
    scores: list[Score],
    arm: str,
    model: Model,
    factory: Factory,
    frame: FrameSpec,
    training: pd.DataFrame,
) -> bool:
    """Whether `reuse` copies `arm`'s rows under `model`, which then join `scores`."""
    copied = reuse.rows(arm, model, training=training, settings=settings_of(model, factory, frame))
    if copied is not None:
        scores += copied
    return copied is not None


def tally_trainings(blank: Counter[str], total: int) -> None:
    """Log, per arm in `blank`, how many of the run's `total` holdouts its training set left blank.

    `blank` counts the holdouts whose training set fit no classifier (`_arm_scores`), not those
    whose measures are NaN for want of a positive test record.
    """
    for arm, count in blank.items():
        logger.warning("undefined trainings arm=%s holdouts=%d of=%d", arm, count, total)


def value_shares(values: pd.Series) -> pd.Series:
    """Each value's share of `values`, indexed by the value as a float; empty for no value."""
    return values.astype(float).value_counts(normalize=True, sort=False)


def code_share_error(added: pd.DataFrame, removed: Mapping[str, pd.Series]) -> float:
    """The mean over `removed`'s columns of the total variation distance from `added`'s shares.

    Each column's distance is half the sum, over every value either side holds, of the absolute
    difference between `added`'s share (`value_shares`) and `removed`'s. A column `removed` holds
    no value of reads NaN, and so does the mean.
    """
    distances = []
    for column, held in removed.items():
        if held.empty:
            distances.append(math.nan)
            continue
        drawn = value_shares(added[column])
        values = drawn.index.union(held.index)
        gaps = drawn.reindex(values, fill_value=0.0) - held.reindex(values, fill_value=0.0)
        distances.append(math.fsum(gaps.abs()) / 2)
    return math.fsum(distances) / len(distances)


def _fitted(
    seed: int,
    arm: str,
    training: pd.DataFrame,
    clean: pd.DataFrame,
    *,
    factory: Factory,
    frame: FrameSpec,
    model: Model,
    memo: FitMemo | None = None,
) -> pd.Series:
    """`probabilities` of `arm`'s fit at holdout `seed`, logging a fixed-epoch model's fit.

    The holdout and arm are `SCORED` while it fits, so a fit outside the lock names them in its
    record. The log line is `fit holdout=%d arm=%s model=%s n_iter=%d converged=true|false`. A model
    outside `MODELS` that does not converge is refused naming the holdout and the arm; a `MODELS`
    model's refusal keeps its message.

    With `memo`, whose test rows are `clean`, a model outside `BENCH_MODELS` whose input an
    earlier arm fitted reuses that fit: it logs
    `fit memo hit holdout=%d arm=%s model=%s first=%s key=%.12s`, then issues the warnings the fit
    showed before its `on_fit` pair, its `fit` line for `arm`, then the rest (`Fit.replay`). The arm
    that makes the fit shows its warnings and its `fit` line live, in the order it would without the
    memo, and a fit that fails is not kept, so the next equal arm fits again.

    Raises:
        EvaluationError: As `probabilities`, or if `memo`'s test rows are not `clean`. An error
            keying the fit carries a note naming the holdout and the arm.
    """

    def on_fit(n_iter: int, converged: bool) -> None:
        logger.info(
            "fit holdout=%d arm=%s model=%s n_iter=%d converged=%s",
            seed,
            arm,
            model,
            n_iter,
            "true" if converged else "false",
        )

    if memo is None or model in BENCH_MODELS:
        return _fit_once(seed, arm, training, clean, factory, frame, model, on_fit)
    if memo.test is not clean:
        msg = f"holdout {seed}'s {arm} arm: the fit memo holds other test rows"
        raise EvaluationError(msg)

    def fit() -> Fit:
        made: list[tuple[int, bool]] = []
        with showing() as shown:
            split = [len(shown)]

            def live(n_iter: int, converged: bool) -> None:
                if not made:
                    made.append((n_iter, converged))
                    split[0] = len(shown)
                on_fit(n_iter, converged)

            series = _fit_once(seed, arm, training, clean, factory, frame, model, live)
        values = np.array(series.to_numpy(), dtype=np.float64, copy=True)
        at = split[0] if made else len(shown)
        return Fit(values, series.index, made[0] if made else None, tuple(shown), at)

    try:
        key = memo.key(training, model, factory)
    except Exception as exc:
        exc.add_note(f"keying holdout {seed}'s {arm} arm's {model} fit in the fit memo")
        raise
    stored, first = memo.fitted(key, arm, fit)
    if first is not None:
        logger.info(
            "fit memo hit holdout=%d arm=%s model=%s first=%s key=%.12s",
            seed,
            arm,
            model,
            first,
            key,
        )
        stored.replay(on_fit)
    return stored.series()


def _fit_once(
    seed: int,
    arm: str,
    training: pd.DataFrame,
    clean: pd.DataFrame,
    factory: Factory,
    frame: FrameSpec,
    model: Model,
    on_fit: Callable[[int, bool], None],
) -> pd.Series:
    """`probabilities` with `(seed, arm)` `SCORED`, a non-`MODELS` refusal naming both."""
    token = SCORED.set((seed, arm))
    try:
        return probabilities(
            training, clean, factory=factory, frame=frame, model=model, on_fit=on_fit
        )
    except EvaluationError as exc:
        if model in MODELS:
            raise
        msg = f"holdout {seed}'s {arm} arm: {exc}"
        raise EvaluationError(msg) from exc
    finally:
        SCORED.reset(token)


def _replica_scores(
    seed: int,
    name: str,
    replica: pd.DataFrame,
    parts: Split,
    clean: pd.DataFrame,
    cells: tuple[Stratum, ...],
    factory: Factory,
    frame: FrameSpec,
    cutoff: float,
) -> list[Score]:
    """REPLICA utility of a fit on the replica alone, then fidelity, then copies.

    A replica holding rows of fewer than 2 labels, as a partial fill may, fits no classifier: its
    utility is NaN in every measure and scope, under the keys a fit writes, and its WARNING names
    the labels it holds. A replica of fewer than 2 rows has no fidelity either, so its fidelity is
    NaN too.
    """
    labels = sorted(replica[frame.label].unique().tolist())
    if len(labels) < MIN_LABELS:
        logger.warning(
            "undefined holdout=%d arm=%s rows=%d labels=%d held=%s",
            seed,
            name,
            len(replica),
            len(labels),
            ",".join(map(str, labels)) or "none",
        )
        measured = undefined()
    else:
        fitted = probabilities(
            replica.assign(**{SAMPLE_WEIGHT: 1.0}), clean, factory=factory, frame=frame
        )
        measured = utility(clean, fitted, cells, edges=frame.edges, cutoff=cutoff)
    found = (
        fidelity(parts.train, replica, frame=frame)
        if len(replica) >= MIN_LABELS
        else dict.fromkeys(MEASURES, math.nan)
    )
    copied = {Measure.TEST_COPIES: float(copies(replica, parts.test, frame=frame))}
    return [
        *_scoped(seed, name, Source.REPLICA, measured),
        *_rows(seed, name, Source.REPLICA, found),
        *_rows(seed, name, Source.REPLICA, copied),
    ]


def _replica_short(seed: int, name: str, replica: Baseline, *, partial: bool) -> list[Score]:
    """A partial replica's `Measure.REPLICA_SHORT` row, the rows its params name under `short`.

    Only an experiment that sets `partial_replica` (`partial`) writes the row. A replica that
    completes writes none, and nor does one whose generator names `short` itself under an
    experiment without the field, as a classifier-curated Messages arm's replica does
    (`bko.evaluate.guided`): its scores read as before the field existed.
    """
    short = replica.params.get("short")
    if not partial or not isinstance(short, Mapping) or not short:
        return []
    missing = float(sum(cast("Mapping[str, int]", short).values()))
    return _rows(seed, name, Source.REPLICA, {Measure.REPLICA_SHORT: missing})


def _require_regression(models: Mapping[Model, Factory]) -> None:
    """Refuse `models` without `Model.LR`, which the criteria and replica utility read.

    Raises:
        EvaluationError: If `models` lacks `Model.LR`.
    """
    if Model.LR not in models:
        msg = f"the models {[str(model) for model in models]} lack the regression {Model.LR!s}"
        raise EvaluationError(msg)


def _suffixed(
    values: Mapping[tuple[Measure, Scope], float], model: Model
) -> Mapping[tuple[Measure, Scope], float]:
    """`values` under `model`'s measure names: the regression's as they are, others suffixed."""
    return {(suffixed(measure, model), scope): value for (measure, scope), value in values.items()}


def _rows(seed: int, arm: str, source: Source, values: Mapping[Measure, float]) -> list[Score]:
    return [
        Score(seed, arm, source, measure, Scope.ALL, value) for measure, value in values.items()
    ]


def _scoped(
    seed: int, arm: str, source: Source, values: Mapping[tuple[Measure, Scope], float]
) -> list[Score]:
    return [
        Score(seed, arm, source, measure, scope, value)
        for (measure, scope), value in values.items()
    ]
