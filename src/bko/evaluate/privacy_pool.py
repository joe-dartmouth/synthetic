"""The holdouts of a `privacy` reading, read in worker processes and logged as one process logs.

`scored` reads each holdout through `bko.evaluate.workers.ordered` at the process count of the
runtime in effect: in this process at 1, else in spawned workers. The parent has read and checked
every store once; a `Spec` carries what a holdout needs, each store as its path and the sha256 of
the bytes the parent read. A worker keeps one loaded store (`load`, which logs nothing), replaced
when a holdout of another store arrives, and refuses one whose bytes are no longer those the
parent read. Holdouts go out in holdout order and each store holds consecutive holdouts, so a
worker loads each store at most once.

A worker returns a holdout's scores and the log records it made (`Done`), or its exception and
records (`Failed`); the parent replays the records and logs each `done=` line in holdout order, so
the CSV and the log, apart from timing fields, are a one-process run's. It logs a `privacy
progress` line as each holdout finishes. The first failing holdout in holdout order raises
`workers.rebuilt` of its exception after its records and its `failed` line, and the `failed` line
of each other holdout already finished as failed.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path

from bko.baselines.request import Stratum
from bko.evaluate import membership, workers
from bko.evaluate.data import Data
from bko.evaluate.donor_attacks import (
    DONOR_ARMS,
    DONOR_MEASURES,
    match_groups,
    match_measures,
    read_donors,
)
from bko.evaluate.errors import EvaluationError, IdentityError
from bko.evaluate.experiment import Experiment, gap_request
from bko.evaluate.privacy_stores import Store, checked, load, read_fills
from bko.evaluate.runtime import RUNTIME, running
from bko.evaluate.scores import Measure, Score
from bko.evaluate.trace_lines import Fill
from bko.ontology.terms import Ontology


logger = logging.getLogger("bko.evaluate")


@dataclass(frozen=True, slots=True)
class Spec:
    """What every holdout of one reading needs; it crosses to each worker by pickle once.

    Attributes:
        data: The run's data.
        experiment: The run's experiment.
        cell: The removed or flagged cell the scopes read.
        ontologies: The releases an arm of `DONOR_ARMS` re-draws its fill under; None for none.
        root: The runs root the stores' folders sit under.
        stores: Each store's path and the sha256 of the bytes the parent read.
        store_of: Each holdout seed, in holdout order, and the index in `stores` of its store.
        distance_threads: The threads a holdout's distance kernel runs on.
    """

    data: Data
    experiment: Experiment
    cell: Stratum
    ontologies: Mapping[str, Ontology] | None
    root: Path
    stores: tuple[tuple[Path, str], ...]
    store_of: tuple[tuple[int, int], ...]
    distance_threads: int


@dataclass(frozen=True, slots=True)
class Done:
    """A holdout read: its scores, the records it logged and its own seconds."""

    scores: tuple[Score, ...]
    records: tuple[workers.Record, ...]
    seconds: float


@dataclass(frozen=True, slots=True)
class Failed:
    """A holdout that raised: its exception and the records it logged first."""

    failure: workers.Failure
    records: tuple[workers.Record, ...]


def specified(
    held: Mapping[int, Store],
    data: Data,
    *,
    experiment: Experiment,
    cell: Stratum,
    ontologies: Mapping[str, Ontology] | None,
    root: Path,
    distance_threads: int,
) -> Spec:
    """The `Spec` of `experiment`'s holdouts, each read from its store in `held`."""
    paths = list(dict.fromkeys(held[seed].path for seed in experiment.holdout_seeds))
    shas = {store.path: store.rows.sha256 for store in held.values()}
    return Spec(
        data=data,
        experiment=experiment,
        cell=cell,
        ontologies=ontologies,
        root=root,
        stores=tuple((path, shas[path]) for path in paths),
        store_of=tuple((seed, paths.index(held[seed].path)) for seed in experiment.holdout_seeds),
        distance_threads=distance_threads,
    )


_spec: list[Spec] = []
"""This process's `Spec`, once `initialize` has run."""

_loaded: dict[int, Store] = {}
"""The one store this process holds, by its index in `Spec.stores`."""


def initialize(spec: Spec) -> None:
    """Keep `spec` for this process's holdouts, dropping any store loaded under another."""
    _spec[:] = [spec]
    _loaded.clear()


def holdout(seed: int) -> Done | Failed:
    """Read holdout `seed` under the kept `Spec`; an exception comes back as `Failed`."""
    started = time.perf_counter()
    try:
        (spec,) = _spec
        store = _store(spec, dict(spec.store_of)[seed])
        with running(replace(RUNTIME.get(), distance_threads=spec.distance_threads)):
            scores = scores_of(
                seed,
                store,
                spec.data,
                experiment=spec.experiment,
                cell=spec.cell,
                ontologies=spec.ontologies,
            )
    except Exception as error:
        return Failed(workers.failure(error), workers.captured())
    return Done(tuple(scores), workers.captured(), time.perf_counter() - started)


def _store(spec: Spec, index: int) -> Store:
    """Store `index` of `spec`, loaded once and kept until another is asked for.

    Raises:
        OSError: As `load`.
        IdentityError: As `load`, or if its bytes' sha256 is not the one the parent read.
    """
    if index not in _loaded:
        path, sha256 = spec.stores[index]
        store = load(path, root=spec.root, data=spec.data)
        if store.rows.sha256 != sha256:
            msg = f"the store {path} changed after it was read: its sha256 is"
            msg += f" {store.rows.sha256}, not {sha256}"
            raise IdentityError(msg)
        _loaded.clear()
        _loaded[index] = store
    return _loaded[index]


def scored(spec: Spec, *, processes: int, begun: float) -> list[Score]:
    """Every holdout's scores, in holdout order, read over `processes` processes.

    It logs `privacy progress holdout=%d finished=%d/%d seconds=%.1f elapsed=%.1f` as each holdout
    finishes, then per holdout in holdout order its records and `privacy holdout=%d done=%d/%d
    seconds=%.1f elapsed=%.1f`, `seconds` the holdout's own and `elapsed` since `begun`.

    Raises:
        Exception: `workers.rebuilt` of the first failing holdout's exception, in holdout order.
    """
    seeds = tuple(seed for seed, _ in spec.store_of)
    total = len(seeds)
    failed: dict[int, Failed] = {}
    progress = [0]

    def heard(index: int, outcome: Done | Failed) -> None:
        seed = seeds[index]
        if isinstance(outcome, Failed):
            failed[seed] = outcome
            return
        progress[0] += 1
        logger.info(
            "privacy progress holdout=%d finished=%d/%d seconds=%.1f elapsed=%.1f",
            seed,
            progress[0],
            total,
            outcome.seconds,
            time.perf_counter() - begun,
        )

    scores: list[Score] = []
    results = workers.ordered(
        holdout,
        seeds,
        processes=processes,
        initializer=initialize,
        initargs=(spec,),
        finished=heard,
    )
    with closing(results):
        for done, (seed, outcome) in enumerate(zip(seeds, results, strict=True), start=1):
            workers.replay(outcome.records)
            if isinstance(outcome, Failed):
                raise _failing(seed, failed)
            scores += outcome.scores
            logger.info(
                "privacy holdout=%d done=%d/%d seconds=%.1f elapsed=%.1f",
                seed,
                done,
                total,
                outcome.seconds,
                time.perf_counter() - begun,
            )
    return scores


def _failing(seed: int, failed: Mapping[int, Failed]) -> Exception:
    """Holdout `seed`'s rebuilt exception, once each failed holdout's `failed` line is logged.

    The line, `privacy holdout=%d failed` at ERROR, is logged for `seed` and then for each other
    failed holdout in seed order, whenever its exception is one a one-process run logs it for: an
    `EvaluationError`.
    """
    for each in (seed, *sorted(set(failed) - {seed})):
        if isinstance(workers.rebuilt(failed[each].failure), EvaluationError):
            logger.error("privacy holdout=%d failed", each)
    return workers.rebuilt(failed[seed].failure)


def scores_of(
    seed: int,
    store: Store,
    data: Data,
    *,
    experiment: Experiment,
    cell: Stratum,
    ontologies: Mapping[str, Ontology] | None,
) -> list[Score]:
    """Holdout `seed`'s scores from `store`, once its split line matches the data's.

    Raises:
        EvaluationError: As `holdout_scores` and `read_donors`, or if no cell is flagged.
        IdentityError: If the split line differs, or as `frame_of`, naming the store, or as
            `read_donors`.
    """
    frame = data.frame
    ready = checked(seed, store, data, experiment)
    fills = read_fills(seed, store, experiment.arms, frame)
    train, groups = ready.ablated.train, match_groups(data.field_rows, frame=frame)
    request = None
    if DONOR_ARMS & set(fills):
        request = gap_request(
            train,
            experiment,
            seed=seed,
            frame=frame,
            rows=data.field_rows,
            source_name=data.name,
            log=False,
        )
    extra: dict[str, dict[Measure, float]] = {}
    for arm, added in fills.items():
        found = match_measures(
            added,
            train=train,
            test=ready.ablated.test,
            cell=cell,
            frame=frame,
            groups=groups,
            holdout=seed,
            arm=arm,
        )
        donors = dict.fromkeys(DONOR_MEASURES, math.nan)
        if request is not None and arm in DONOR_ARMS:
            donors = read_donors(
                Fill(seed, arm, store.folder.arms[seed, arm]),
                added,
                train,
                request,
                lines=store.folder.lines.get((seed, arm, "gap"), ()),
                data=data,
                ontologies=ontologies or {},
                budget=experiment.budget,
                groups=groups,
            )
        extra[arm] = found | donors
    return membership.holdout_scores(ready, fills, cell=cell, frame=frame, extra=extra)
