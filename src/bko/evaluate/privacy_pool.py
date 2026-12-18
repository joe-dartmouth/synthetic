"""The holdouts of a `privacy` reading, read in worker processes and logged as one process logs.

`scored` reads each holdout through `bko.evaluate.workers.ordered` at the process count it is
given: in this process at 1, else in spawned workers. The parent has read and checked every store
once; a `Spec` carries what a holdout needs, each store as its path, the sha256 of the store's
bytes and the sha256 of its folder's candidates file as the parent read them. At one process the
holdouts read the parent's stores. A spawned worker keeps one loaded store (`load`, which logs
nothing), dropped before another is loaded when a holdout of another store arrives, and refuses
one whose bytes or candidates file's bytes are not those the parent read; the folder's
`scores.log` is checked as `load` checks it, against the store's `log_sha256`. Holdouts go out in
holdout order and each store holds consecutive holdouts, so a worker loads each store at most
once.

A worker returns a holdout's scores and the log records it made (`Done`), or its exception and
records (`Failed`); the parent replays the records and logs each `done=` line in holdout order, so
the CSV and the log, apart from timing fields, are a one-process run's. It logs a `privacy
progress` line as each holdout finishes. The first failing holdout in holdout order raises its
exception after its records and its `failed` line, and the `failed` line of each other holdout
already finished as failed: at one process the exception itself, else `workers.rebuilt` of it.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass, field, replace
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
from bko.evaluate.run_folder import CANDIDATES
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
        stores: Each store's path, the sha256 of its bytes and the sha256 of its folder's
            candidates file (None with none read) as the parent read them.
        store_of: Each holdout seed, in holdout order, and the index in `stores` of its store.
        distance_threads: The threads a holdout's distance kernel runs on.
    """

    data: Data
    experiment: Experiment
    cell: Stratum
    ontologies: Mapping[str, Ontology] | None
    root: Path
    stores: tuple[tuple[Path, str, str | None], ...]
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
    """A holdout that raised: its exception, the records it logged first and its own seconds.

    `error` is the exception itself, kept in the process that raised it; it never pickles.
    """

    failure: workers.Failure
    records: tuple[workers.Record, ...]
    seconds: float
    error: Exception | None = field(default=None, compare=False, repr=False)

    def __reduce__(
        self,
    ) -> tuple[type[Failed], tuple[workers.Failure, tuple[workers.Record, ...], float]]:
        """Pickle without `error`, which may not survive pickling."""
        return (Failed, (self.failure, self.records, self.seconds))


def specified(
    held: Mapping[int, Store],
    data: Data,
    *,
    experiment: Experiment,
    cell: Stratum,
    ontologies: Mapping[str, Ontology] | None,
    root: Path,
    distance_threads: int,
    processes: int,
) -> Spec:
    """The `Spec` of `experiment`'s holdouts, each read from its store in `held`.

    Above one process each worker's distance kernel runs at one thread, whatever
    `distance_threads` asks.
    """
    paths = list(dict.fromkeys(held[seed].path for seed in experiment.holdout_seeds))
    by_path = {store.path: store for store in held.values()}
    return Spec(
        data=data,
        experiment=experiment,
        cell=cell,
        ontologies=ontologies,
        root=root,
        stores=tuple(
            (path, by_path[path].rows.sha256, by_path[path].folder.candidates_sha256)
            for path in paths
        ),
        store_of=tuple((seed, paths.index(held[seed].path)) for seed in experiment.holdout_seeds),
        distance_threads=1 if processes > 1 else distance_threads,
    )


_spec: list[Spec] = []
"""This process's `Spec`, once `initialize` has run."""

_loaded: dict[int, Store] = {}
"""The stores this process holds, by index in `Spec.stores`: one in a worker, or the parent's."""


def initialize(spec: Spec, held: Mapping[int, Store] | None = None) -> None:
    """Keep `spec` for this process's holdouts, and `held`, the parent's stores, when given.

    Any store loaded under another `Spec` is dropped.
    """
    _spec[:] = [spec]
    _loaded.clear()
    _loaded.update(held or {})


def _clear() -> None:
    """Drop the kept `Spec` and stores."""
    _spec.clear()
    _loaded.clear()


def holdout(seed: int) -> Done | Failed:
    """Read holdout `seed` under the kept `Spec`; an exception comes back as `Failed`."""
    started = time.perf_counter()
    try:
        (spec,) = _spec
        store = _store(spec, seed)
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
        seconds = time.perf_counter() - started
        return Failed(workers.failure(error), workers.captured(), seconds, error)
    return Done(tuple(scores), workers.captured(), time.perf_counter() - started)


def _store(spec: Spec, seed: int) -> Store:
    """The store of holdout `seed` in `spec`, loaded once and kept until another is asked for.

    The kept store is dropped before another is loaded, so a worker holds one at a time.

    Raises:
        EvaluationError: If `seed` is not a holdout of `spec`.
        OSError: As `load`.
        IdentityError: As `load`, or if its bytes' sha256, or its folder's candidates file's, is
            not the one the parent read.
    """
    index = dict(spec.store_of).get(seed)
    if index is None:
        msg = f"holdout {seed} is not one of the reading's"
        raise EvaluationError(msg)
    if index not in _loaded:
        _loaded.clear()
        path, sha256, candidates = spec.stores[index]
        store = load(path, root=spec.root, data=spec.data)
        if store.rows.sha256 != sha256:
            msg = f"the store {path} changed after it was read: its sha256 is"
            msg += f" {store.rows.sha256}, not {sha256}"
            raise IdentityError(msg)
        if store.folder.candidates_sha256 != candidates:
            msg = f"the candidates file {store.folder.path / CANDIDATES} changed after it was"
            msg += f" read: its sha256 is {store.folder.candidates_sha256}, not {candidates}"
            raise IdentityError(msg)
        _loaded[index] = store
    return _loaded[index]


def scored(
    spec: Spec, *, processes: int, begun: float, held: Mapping[int, Store] | None = None
) -> list[Score]:
    """Every holdout's scores, in holdout order, read over `processes` processes.

    At one process the holdouts read `held`, the parent's stores by holdout seed, when given. It
    logs `privacy progress holdout=%d finished=%d/%d seconds=%.1f elapsed=%.1f` as each holdout
    finishes, or `privacy progress holdout=%d failed seconds=%.1f elapsed=%.1f` at WARNING as one
    fails, `finished` counting both; then per holdout in holdout order its records and `privacy
    holdout=%d done=%d/%d seconds=%.1f elapsed=%.1f`, `seconds` the holdout's own and `elapsed`
    since `begun`. A warning replayed once is not replayed again, as one process warns once.

    Raises:
        Exception: The first failing holdout's exception, in holdout order: at one process the
            exception itself, else `workers.rebuilt` of it.
    """
    seeds = tuple(seed for seed, _ in spec.store_of)
    total = len(seeds)
    failed: dict[int, Failed] = {}
    progress = [0]

    def heard(index: int, outcome: Done | Failed) -> None:
        seed = seeds[index]
        progress[0] += 1
        elapsed = time.perf_counter() - begun
        if isinstance(outcome, Failed):
            failed[seed] = outcome
            logger.warning(
                "privacy progress holdout=%d failed seconds=%.1f elapsed=%.1f",
                seed,
                outcome.seconds,
                elapsed,
            )
            return
        logger.info(
            "privacy progress holdout=%d finished=%d/%d seconds=%.1f elapsed=%.1f",
            seed,
            progress[0],
            total,
            outcome.seconds,
            elapsed,
        )

    initargs: tuple[object, ...] = (spec,)
    if processes == 1 and held is not None:
        initargs = (spec, _by_index(spec, held))
    scores: list[Score] = []
    warned: set[str] = set()
    results = workers.ordered(
        holdout,
        seeds,
        processes=processes,
        initializer=initialize,
        initargs=initargs,
        finished=heard,
    )
    try:
        with closing(results):
            for done, (seed, outcome) in enumerate(zip(seeds, results, strict=True), start=1):
                workers.replay(outcome.records, warned)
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
    finally:
        _clear()
    return scores


def _by_index(spec: Spec, held: Mapping[int, Store]) -> dict[int, Store]:
    """The stores of `held`, by holdout seed, by their index in `spec.stores`."""
    by_path = {store.path: store for store in held.values()}
    return {index: by_path[path] for index, (path, _, _) in enumerate(spec.stores)}


def _failing(seed: int, failed: Mapping[int, Failed]) -> Exception:
    """Holdout `seed`'s exception, once each failed holdout's `failed` line is logged.

    The line, `privacy holdout=%d failed` at ERROR, is logged for `seed` and then for each other
    failed holdout in seed order, whenever its exception is one a one-process run logs it for: an
    `EvaluationError`, as its `Failure` records. The exception is the original when it was raised
    in this process, else `workers.rebuilt` of it.
    """
    for each in (seed, *sorted(set(failed) - {seed})):
        if failed[each].failure.evaluation:
            logger.error("privacy holdout=%d failed", each)
    error = failed[seed].error
    return error if error is not None else workers.rebuilt(failed[seed].failure)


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
