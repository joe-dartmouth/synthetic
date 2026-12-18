"""The harness: every arm on every holdout of an experiment, scored into one list.

Each holdout splits the records with its seed, under the frame's cell axes, and an experiment's
removal then thins its training rows (`bko.evaluate.prepare.prepared`); the test rows are never
thinned. An arm gets a copy of the split's training rows and the request, which carries the frame,
never the test rows, so no generator sees a test record. A runner returns a checked `Baseline`;
`augment` checks every method's. The reference arm `real` has no runner: its added rows are the
rows the removal took.

Each holdout fills every arm, then scores each on the test split, with every model; under E1's
rule (`Experiment.decontaminate`) the split first loses the records any arm's rows copy, and an
experiment that keeps copies only counts them. A model's rows follow the regression's, its measures
suffixed with its name, and replica utility reads the regression only. A BKO arm is drained after
the gap fills and again after the replica fills, so each fill's candidates enter the scores under
their own source.
"""

from __future__ import annotations

import logging
import math
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Final

import pandas as pd

from bko.baselines.methods import METHODS, Runner
from bko.baselines.records import Baseline, number, unit_weights
from bko.baselines.request import Method, Request
from bko.datasets.frames import FrameSpec, require_person
from bko.datasets.split import Split
from bko.evaluate.classifier import MODELS, Factory, Model
from bko.evaluate.copies import copies, decontaminated
from bko.evaluate.data import records_split
from bko.evaluate.direct_arms import TREE_ARM
from bko.evaluate.errors import EvaluationError
from bko.evaluate.experiment import (
    PRIOR_SHIFT_ARM,
    REAL_ARM,
    Experiment,
    flagged,
    gap_request,
    replica_request,
)
from bko.evaluate.filling import Filled, Logged, fill_arm, log_arm
from bko.evaluate.fit_memo import FitMemo
from bko.evaluate.parallel_attempts import MethodArm
from bko.evaluate.prepare import (
    Prepared,
    fingerprint,
    held_out_ratio,
    prepared,
    require_cells,
    split_line,
)
from bko.evaluate.privacy import distances
from bko.evaluate.reuse import Reuse
from bko.evaluate.run_scores import (
    MIN_LABELS,  # ruff: ignore[unused-import]  (re-exported)
    _arm_scores,
    _fitted,  # ruff: ignore[unused-import]  (re-exported)
    _replica_scores,
    _replica_short,
    _require_regression,
    _rows,
    _scoped,  # ruff: ignore[unused-import]  (re-exported)
    _suffixed,  # ruff: ignore[unused-import]  (re-exported)
    tally_trainings,
    value_shares,
)
from bko.evaluate.runtime import RUNTIME
from bko.evaluate.scores import HELD_OUT_ARM, Measure, Scope, Score, Source
from bko.evaluate.shared_split import marked, marker
from bko.evaluate.shift import prior_shift
from bko.generate.tree import tree_fields
from bko.ontology.schema import FieldMapping


logger = logging.getLogger(__name__)


def method_arms(methods: Mapping[Method, Runner] = METHODS) -> dict[str, Runner]:
    """Every method in `methods` as an arm (`bko.evaluate.parallel_attempts.MethodArm`)."""
    return {method.value: MethodArm(method, methods) for method in methods}


ARMS: Final[Mapping[str, Runner]] = MappingProxyType(
    {**method_arms(), PRIOR_SHIFT_ARM: prior_shift}
)
"""Every comparison method of `bko.baselines`, by name, and the control `prior-shift`."""

type Drain = Callable[[int, Source], Mapping[Measure, float]]
"""A BKO arm's counts since the last call, given the holdout's seed and the source they score as.
The harness drains each arm after the gap fills and, for a replica arm, after the replica fills,
and writes them per holdout as `Source.CANDIDATES` and `Source.REPLICA_CANDIDATES` scores."""


def run(  # ruff: ignore[too-many-arguments]  (the per-holdout hooks beside the run's inputs)
    records: pd.DataFrame,
    experiment: Experiment,
    arms: Mapping[str, Runner] = ARMS,
    *,
    models: Mapping[Model, Factory] = MODELS,
    drains: Mapping[str, Drain] = MappingProxyType({}),
    on_holdout: Callable[[], None] | None = None,
    after: Callable[[int, Logged], None] | None = None,
    frame: FrameSpec,
    held: frozenset[int] | None = None,
    rows: Sequence[FieldMapping],
    source_name: str,
) -> list[Score]:
    """Score every arm of `experiment` on each of its holdouts of `records`, a dataset of `frame`.

    `on_holdout` is called after each holdout, so a caller can stop the run between holdouts;
    `after`, before it, gets the holdout's seed and its `Logged` (`bko.evaluate.fill_store`).
    `held` names the test records every holdout holds out (`bko.evaluate.data.records_split`);
    None splits each holdout by its seed. `rows` are the dataset's field rows and `source_name` its
    source name, which `score_holdout` reads.
    `models` must hold `Model.LR`, which the criteria and replica utility read. `REAL_ARM` needs
    no runner.

    Raises:
        ContractError: As `require_person`, if `frame` names its own cell axes: the Messages
            prompt, the rehearsal and the name-keyed baselines read person cells only.
        EvaluationError: If the removal's or the flagged cell is not a cell of `frame`, an arm
            other than `REAL_ARM` has no runner, no cell needs filling, the experiment holds
            `TREE_ARM` and `rows` hold no tree field, or a fit does not converge.
        BaselineError: If an arm cannot fill a request.
        DatasetError: As `prepared`, if the removal's cell holds no training row of a holdout,
            or as `records_split`, if a held id is not among the records.
    """
    require_person(frame, "score")
    require_cells(experiment, frame)
    missing = sorted(set(experiment.arms) - set(arms) - {REAL_ARM})
    if missing:
        msg = f"no runner for arms {missing}"
        raise EvaluationError(msg)
    scores: list[Score] = []
    blank: Counter[str] = Counter()
    total = len(experiment.holdout_seeds)
    for done, seed in enumerate(experiment.holdout_seeds, start=1):
        started = time.perf_counter()
        parts = records_split(records, held=held, seed=seed, axes=frame.cell_axes)
        logged = Logged()
        scores += score_holdout(
            parts,
            experiment,
            arms,
            models=models,
            drains=drains,
            frame=frame,
            logged=logged,
            rows=rows,
            source_name=source_name,
        )
        blank.update(logged.blank)
        elapsed = time.perf_counter() - started
        logger.info("holdout=%d done=%d/%d seconds=%.1f", seed, done, total, elapsed)
        if after is not None:
            after(seed, logged)
        if on_holdout is not None:
            on_holdout()
    tally_trainings(blank, total)
    _tally_undefined(scores, total)
    return scores


def _tally_undefined(scores: Sequence[Score], total: int) -> None:
    """Log, per arm, how many of the run's `total` holdouts scored its replica undefined."""
    undefined_in = Counter(
        s.arm
        for s in scores
        if s.source is Source.REPLICA
        and s.measure is Measure.AUC_PR
        and s.scope is Scope.ALL
        and math.isnan(s.value)
    )
    for arm, count in undefined_in.items():
        logger.warning("undefined replicas arm=%s holdouts=%d of=%d", arm, count, total)


def score_holdout(  # ruff: ignore[too-many-arguments]  (the data's rows and name beside the run's)
    parts: Split,
    experiment: Experiment,
    arms: Mapping[str, Runner],
    *,
    models: Mapping[Model, Factory] = MODELS,
    drains: Mapping[str, Drain] = MappingProxyType({}),
    frame: FrameSpec,
    exclude: Sequence[pd.DataFrame] | None = None,
    logged: Logged | None = None,
    calibration: bool = False,
    rows: Sequence[FieldMapping],
    source_name: str,
    reuse: Reuse | None = None,
) -> list[Score]:
    """Every score of one holdout of `frame`'s data: the held-out rows' own, then each arm's.

    The holdout's training rows are `parts`' sized by the experiment's training fraction, then
    thinned by its removal (`prepared`); the held-out ratio reads the sized split. `REAL_ARM`
    adds the removed rows, with no runner. Under a synthetic share every arm fits on the whole
    training split and is asked for each cell's dropped rows, each classifier trains on the
    training split less the dropped rows plus the arm's fill, `REAL_ARM` adds the dropped rows
    back, and every distance reads the whole split. The held-out rows end with the flagged cells'
    `fingerprint`, then, for an experiment that keeps copies, `Measure.COPIES_KEPT`, then, with
    `exclude` set, `Measure.SHARED_SPLIT` (`bko.evaluate.shared_split.marker`). A given `logged`
    is reset, then receives the `split` line and every fill's `Filled` as they are logged. With
    `calibration`, each model's AUGMENTED utility adds its Brier score and calibration-in-the-large;
    replica utility never does. Under `Experiment.partial_replica`, a replica filled partially
    ends its arm's replica rows with `Measure.REPLICA_SHORT`; without the field, no replica writes
    one, though a classifier-curated replica's params name `short`. An experiment with a
    `flagged_cell` adds each model's AUGMENTED ROC AUC on each scope. When the experiment holds
    `TREE_ARM`, each arm writes `Measure.CODE_SHARE_ERROR` over the tree fields of `rows`, the
    dataset's field rows, against the rows the removal took, NaN for a fill with no rows. The gap
    request reads `rows` and `source_name`, the dataset's source name, under a share-based quota
    rule (`gap_request`). The holdout's arms share one `FitMemo`, so arms whose classifier inputs
    are equal share one fit, and the holdout ends with its `fit memo holdout=%d fits=%d hits=%d`
    line: the fits the memo made and the fits it shared. A given `reuse` starts the holdout with
    its `split` line, flagged cells and kept rows, and `_arm_scores` asks it for each model's rows.

    Raises:
        EvaluationError: If `models` lacks `Model.LR`, the experiment holds `TREE_ARM` and `rows`
            hold no tree field, or a fit does not converge.
        BaselineError: If an arm cannot fill a request.
        DatasetError: As `prepared`, if the removal's cell holds no training row.
        ContractError: As `require_person`, if `frame` names its own cell axes, before any arm
            runs.
    """
    require_person(frame, "score")
    _require_regression(models)
    _require_tree(rows, experiment, frame)
    ready = prepared(parts, experiment, axes=frame.cell_axes)
    ablated = ready.ablated
    train, seed = ablated.train, ablated.seed
    logged = Logged() if logged is None else logged
    logged.split, logged.fills, logged.blank = split_line(ablated), [], []
    logger.info("%s", logged.split)
    gap = gap_request(train, experiment, seed=seed, frame=frame, rows=rows, source_name=source_name)
    _log_quota(seed, gap)
    cells = flagged(train, experiment, axes=frame.cell_axes)
    logger.info("flagged holdout=%d cells=%s", seed, ",".join("/".join(map(str, c)) for c in cells))
    fills = {
        name: _collect(
            logged,
            _real(_real_rows(ready, experiment), train, holdout=seed, seed=gap.seed, frame=frame)
            if name == REAL_ARM
            else fill_arm(
                arms[name],
                train,
                gap,
                holdout=seed,
                attempts=experiment.attempts,
                name=name,
                kind="gap",
                at_once=RUNTIME.get().parallel_attempts,
            ),
        )
        for name in experiment.arms
    }
    gap_counts = {
        name: drains[name](seed, Source.CANDIDATES) for name in experiment.arms if name in drains
    }
    replicas = {
        name: _collect(
            logged,
            fill_arm(
                arms[name],
                train,
                replica_request(train, experiment, seed=seed, frame=frame),
                holdout=seed,
                attempts=experiment.attempts,
                name=f"{name}-replica",
                kind="replica",
                partial=experiment.partial_replica,
                at_once=RUNTIME.get().parallel_attempts,
            ),
        )
        for name in experiment.replica_arms
    }
    replica_counts = {
        name: drains[name](seed, Source.REPLICA_CANDIDATES) for name in replicas if name in drains
    }
    clean = _scored_split(
        ablated.test,
        [*(fill.added for fill in fills.values()), *(fill.added for fill in replicas.values())],
        keep_copies=not experiment.decontaminate,
        holdout=seed,
        frame=frame,
        exclude=exclude,
    )
    for name in experiment.arms:
        _log_training(seed, name, "gap", fills[name].added, train, frame=frame)
        if name in replicas:
            _log_training(seed, name, "replica", replicas[name].added, train, frame=frame)
    scores = _rows(
        seed,
        HELD_OUT_ARM,
        Source.HELD_OUT,
        {
            Measure.HELD_OUT_RATIO: held_out_ratio(ready.sized, axes=frame.cell_axes),
            **distances(ablated.test, train, frame=frame),
            Measure.FLAGGED_FINGERPRINT: fingerprint(cells),
            **({} if experiment.decontaminate else {Measure.COPIES_KEPT: 1.0}),
            **({} if exclude is None else marker(clean)),
        },
    )
    removed = _removed_shares(ready.removed, rows, experiment, frame)
    memo = FitMemo(clean, frame, seed)
    if reuse is not None:
        reuse.holdout(seed, split=logged.split, cells=cells, kept=ready.kept)
    for name in experiment.arms:
        scores += _arm_scores(
            seed,
            name,
            fills[name],
            ablated,
            clean,
            cells,
            models,
            frame,
            experiment.cutoff,
            calibration,
            kept=ready.kept,
            share_error=removed,
            roc=experiment.flagged_cell is not None,
            blank=logged.blank,
            memo=memo,
            reuse=reuse,
        )
        if name in replicas:
            scores += _replica_scores(
                seed,
                name,
                replicas[name].added,
                ablated,
                clean,
                cells,
                models[Model.LR],
                frame,
                experiment.cutoff,
            )
            scores += _replica_short(seed, name, replicas[name], partial=experiment.partial_replica)
        if name in gap_counts:
            scores += _rows(seed, name, Source.CANDIDATES, gap_counts[name])
        if name in replica_counts:
            scores += _rows(seed, name, Source.REPLICA_CANDIDATES, replica_counts[name])
    logger.info("fit memo holdout=%d fits=%d hits=%d", seed, memo.fits, memo.hits)
    return scores


def _require_tree(rows: Sequence[FieldMapping], experiment: Experiment, frame: FrameSpec) -> None:
    """Refuse an experiment holding `TREE_ARM` when `rows` hold no tree field of `frame`."""
    if TREE_ARM in experiment.arms and not tree_fields(rows, frame):
        msg = f"{TREE_ARM} needs a tree field, and the field rows of {frame.name} hold none"
        raise EvaluationError(msg)


def _removed_shares(
    removed: pd.DataFrame, rows: Sequence[FieldMapping], experiment: Experiment, frame: FrameSpec
) -> dict[str, pd.Series]:
    """Each tree field's value shares in `removed` when `experiment` holds `TREE_ARM`."""
    tree = tree_fields(rows, frame) if TREE_ARM in experiment.arms else ()
    return {column: value_shares(removed[column]) for column in tree}


def _scored_split(
    test: pd.DataFrame,
    added: Sequence[pd.DataFrame],
    *,
    keep_copies: bool,
    holdout: int,
    frame: FrameSpec,
    exclude: Sequence[pd.DataFrame] | None,
) -> pd.DataFrame:
    """The test records every arm is scored on, after logging how many some arm's rows copy.

    A test record is copied when some arm's added or replica row equals it in every one of
    `frame`'s columns. E1's rule drops each copied record; with `keep_copies` the whole split is
    scored, and the `test` line reads `kept=true`. A set `exclude` goes through `marked`.
    """
    clean = decontaminated(test, added, frame=frame)
    logger.info(
        "test holdout=%d records=%d copied=%d kept=%s",
        holdout,
        len(test),
        len(test) - len(clean),
        "true" if keep_copies else "false",
    )
    scored = test if keep_copies else clean
    if exclude is None:
        return scored
    copied = len(test) - len(clean)
    return marked(scored, exclude, records=len(test), copied=copied, holdout=holdout, frame=frame)


def _log_training(
    holdout: int,
    name: str,
    fill: str,
    added: pd.DataFrame,
    train: pd.DataFrame,
    *,
    frame: FrameSpec,
) -> None:
    """Log how many of an arm's `added` rows equal some training row in every frame column.

    A log line only, never a score: the scores' columns stay as they are.
    """
    logger.info(
        "training holdout=%d arm=%s fill=%s rows=%d copies=%d",
        holdout,
        name,
        fill,
        len(added),
        copies(added, train, frame=frame),
    )


def _log_quota(seed: int, request: Request) -> None:
    for stratum, rows in request.quota.items():
        logger.info("quota holdout=%d stratum=%s rows=%d", seed, "/".join(map(str, stratum)), rows)


def _real_rows(ready: Prepared, experiment: Experiment) -> pd.DataFrame:
    """The real rows `REAL_ARM` adds back: a synthetic share's dropped rows, else the removed."""
    return ready.removed if experiment.synthetic_share is None else ready.dropped


def _collect(logged: Logged, filled: Filled) -> Baseline:
    """Record `filled` in `logged` and return its rows."""
    logged.fills.append(filled)
    return filled.baseline


def _real(
    removed: pd.DataFrame, train: pd.DataFrame, *, holdout: int, seed: int, frame: FrameSpec
) -> Filled:
    """`REAL_ARM`'s fill: the removed rows as added rows, every training row at weight 1.0.

    No runner fills it and no `check` reads it: its rows are real, so no quota or range applies.
    Its `arm` line reads attempt 1 and the gap request's seed.
    """
    added = number(removed.loc[:, list(frame.columns)])
    baseline = Baseline(added=added, weights=unit_weights(train), params={})
    line = log_arm(baseline, holdout=holdout, name=REAL_ARM, attempt=1, seed=seed)
    return Filled(REAL_ARM, "gap", 1, baseline, line)
