"""One arm's fill of one request, retried on a refusal, and the `arm` line each fill logs.

`bko.evaluate.run` fills every arm's gap and replica requests through `fill_arm`; a shortfall
becomes a partial fill as `bko.evaluate.shortfall` decides. Each fill comes back as a `Filled`,
which holds its `arm` line byte for byte, and a holdout's `Logged` collects them with its `split`
line, so `bko.evaluate.shared` checks what the harness logged without reading its logger.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
import warnings
from collections.abc import Generator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, field

import pandas as pd

from bko.baselines.errors import BaselineError
from bko.baselines.fills import Fill, FillKind
from bko.baselines.methods import Runner
from bko.baselines.records import Baseline, derived_seed
from bko.baselines.request import Request
from bko.evaluate.data import digest
from bko.evaluate.errors import EvaluationError, ReplayError
from bko.evaluate.parallel_attempts import (
    Outcome,
    Tally,
    call,
    free,
    kind_of,
    outcomes,
    returned,
    window,
)
from bko.evaluate.shortfall import partial_fill, shortfall_kept, structural
from bko.evaluate.workers import rebuilt, replay


logger = logging.getLogger("bko.evaluate.run")


@dataclass(frozen=True, slots=True)
class Filled:
    """One returned fill and the `arm` line it logged.

    Attributes:
        name: The `arm` line's arm: the arm's name, or `<arm>-replica` for a replica fill.
        kind: Whether it filled the gap or the replica request.
        attempt: The attempt that returned.
        baseline: The rows and params it returned.
        line: The `arm` line's message, byte for byte as logged.
    """

    name: str
    kind: FillKind
    attempt: int
    baseline: Baseline
    line: str


@dataclass(slots=True)
class Logged:
    """One holdout's `split` line, every fill's `Filled` in log order, and the arms left blank.

    Attributes:
        split: The `split` line's message; None until the harness logs it.
        fills: Each returned fill, in fill order.
        blank: Each arm whose training set fit no classifier, in scoring order.
    """

    split: str | None = None
    fills: list[Filled] = field(default_factory=list)
    blank: list[str] = field(default_factory=list)


def fill_arm(
    runner: Runner,
    train: pd.DataFrame,
    request: Request,
    *,
    holdout: int,
    attempts: int,
    name: str,
    kind: FillKind,
    partial: bool = False,
    at_once: int = 1,
) -> Filled:
    """Fill `request`, retrying a refusal with a derived seed; a contract break is never retried.

    Nor is a `ToolError`: a comparator outside the lock that broke its contract stops the run.

    On a gap fill, a generator still short at its row limit on the last attempt returns the rows
    it kept (`bko.evaluate.shortfall.partial_fill`) rather than refusing; a replica fill refuses,
    since its scores read it as a copy of every training cell, unless `partial` is set
    (`Experiment.partial_replica`), when it fills partially on its last attempt the same way. On
    a gap fill whose shortfall falls on strata of fewer than 2 training rows alone (`structural`),
    it fills partially on any attempt, since no retry changes those rows; a shortfall that also
    falls on another stratum, and a plain refusal, are retried as any other.

    The runner gets a copy of `train` on every attempt, so one that changes its input changes
    nothing the harness reads. `CURRENT_FILL` names the holdout and `kind` around each call.

    With `at_once` above 1, a free runner (`bko.evaluate.parallel_attempts.free`) runs its
    attempts `parallel_attempts.window` at a time (`parallel_attempts.outcomes`), or in this
    process when the window is 1. The decision reads them in attempt order, replaying each read
    child attempt's records before its own line and never an unread one's, so it keeps the fill
    and logs the lines the loop at 1 does, then one `parallel holdout=%d arm=%s started=%d
    kept=%d stopped=%d window=%d seconds=%.1f` line, `kept` 0 when no attempt filled. A fill is
    one warnings session (`_warnings_session`), so its `py.warnings` lines are the same at every
    window.

    Returns:
        The returned fill, with the `arm` line it logged.

    Raises:
        BaselineError: The last refusal, if every attempt is refused, a contract break or a
            `ToolError`.
        EvaluationError: If `attempts` is below 1, or a child attempt dies without a result.
        workers.ChildCrash: If a child attempt raises an exception outside `BaselineError`.
    """
    thin = structural(train, request) if kind == "gap" else frozenset()
    decided = Decision(train, holdout, attempts, name, kind, partial, thin)
    requests = [attempt_request(request, attempt) for attempt in range(1, attempts + 1)]
    fill = Fill(holdout, kind)
    if at_once == 1 or not free(runner):
        return _decided(_in_process(runner, train, requests, fill, Tally()), requests, decided)
    tally, width, began = Tally(), window(at_once, attempts, train), time.monotonic()
    try:
        results = (
            _in_process(runner, train, requests, fill, tally)
            if width == 1
            else outcomes(runner, train, requests, fill=fill, width=width, name=name, tally=tally)
        )
        with closing(results):
            return _decided(results, requests, decided, tally)
    finally:
        logger.info(
            "parallel holdout=%d arm=%s started=%d kept=%d stopped=%d window=%d seconds=%.1f",
            holdout,
            name,
            tally.started,
            tally.kept,
            tally.stopped,
            width,
            time.monotonic() - began,
        )


@dataclass(frozen=True, slots=True)
class Decision:
    """What `_decide` reads of one fill beside the attempt: `fill_arm`'s arguments."""

    train: pd.DataFrame
    holdout: int
    attempts: int
    name: str
    kind: FillKind
    partial: bool
    thin: frozenset[str]


def _in_process(
    runner: Runner, train: pd.DataFrame, requests: Sequence[Request], fill: Fill, tally: Tally
) -> Generator[Outcome | BaselineError]:
    """Each attempt's result from a call in this process, as `outcomes` gives attempt 1's."""
    for request in requests:
        tally.started += 1
        try:
            result: Outcome | BaselineError = returned(call(runner, train, request, fill))
        except BaselineError as exc:
            result = exc
        yield result


class _Once(logging.Filter):
    """Passes each message once: a record whose message it has already passed is dropped."""

    def __init__(self) -> None:
        super().__init__()
        self.passed: set[str] = set()

    def filter(self, record: logging.LogRecord) -> bool:
        """Whether `record`'s message is new to this filter."""
        message = record.getMessage()
        if message in self.passed:
            return False
        self.passed.add(message)
        return True


@contextmanager
def _warnings_session() -> Generator[None]:
    """One fill's warnings session: each `py.warnings` message logs once while the body runs.

    It starts with every module's warning registry stale, as leaving a `warnings.catch_warnings`
    block makes them, so a warning an earlier fill showed in this process is shown again; a
    `_Once` on the `py.warnings` logger then drops a message the body already logged, whether
    this process issued it or a child attempt's record replays it, and whatever warning filter
    is set. The registries and the logger are the process's: a warning issued between fills can
    show again after the next session starts, and two sessions open at once would drop each
    other's messages, so the session relies on a process running one fill at a time, as `score`
    does.
    """
    with warnings.catch_warnings():
        pass
    logger, once = logging.getLogger("py.warnings"), _Once()
    logger.addFilter(once)
    try:
        yield
    finally:
        logger.removeFilter(once)


def _decided(
    results: Generator[Outcome | BaselineError],
    requests: Sequence[Request],
    decided: Decision,
    tally: Tally | None = None,
) -> Filled:
    """The fill `_decide` keeps of `results`, read in attempt order, recorded in `tally`.

    The attempts run and replay inside one `_warnings_session`.

    Raises:
        EvaluationError: If `results` yields nothing, as for `attempts` below 1.
    """
    with _warnings_session():
        for attempt, result in enumerate(results, start=1):
            if isinstance(result, Outcome):
                replay(result.records)
            filled = _decide(attempt, result, requests[attempt - 1], decided)
            if filled is not None:
                if tally is not None:
                    tally.kept = attempt
                return filled
    msg = f"attempts {decided.attempts}: an arm needs at least one attempt"
    raise EvaluationError(msg)


def attempt_request(first: Request, attempt: int) -> Request:
    """Attempt `attempt`'s request, from 1: `first`, its seed derived from `first`'s on a retry."""
    if attempt == 1:
        return first
    return dataclasses.replace(first, seed=derived_seed(first.seed, "attempt", attempt - 1))


def _decide(
    attempt: int, result: BaselineError | Outcome, request: Request, decided: Decision
) -> Filled | None:
    """One attempt's fate under `fill_arm`'s rule: its fill, None for a retry, or the error raised.

    `result` is the refusal this process caught, raised again as itself, or an attempt's
    `Outcome`, whose failure is raised as `bko.evaluate.workers.rebuilt` of it. Logs the lines
    `fill_arm` logs for the attempt.

    Raises:
        BaselineError: A contract break, a `ToolError`, or the last refusal; or, for an
            `Outcome`, `rebuilt` of its failure, which an exception outside `BaselineError` gives
            without a line.
        EvaluationError: If an `Outcome` neither returned a fill nor holds a failure.
    """
    holdout, name, attempts = decided.holdout, decided.name, decided.attempts
    if isinstance(result, BaselineError):
        error: Exception = result
        failed, kept, replayed = (
            kind_of(result),
            shortfall_kept(result),
            isinstance(result, ReplayError),
        )
    elif result.kind == "returned" and result.baseline is not None:
        return _kept(result.baseline, attempt, request, decided)
    elif result.failure is None:
        msg = f"outcome {result.kind} of arm {name} attempt {attempt} holds no failure"
        raise EvaluationError(msg)
    else:
        error, failed, replayed = rebuilt(result.failure), result.kind, result.replay
        has_rows = result.short is not None and result.baseline is not None
        kept = (result.baseline, result.short) if has_rows else None
    if failed == "error":
        raise error
    if failed == "contract":
        # The context only; the caller logs the error itself, without a traceback.
        logger.error("contract holdout=%d arm=%s attempt=%d", holdout, name, attempt)
        raise error
    if failed == "tool":
        # A comparator outside the lock broke its contract; a retry would refit for days.
        logger.error("tool holdout=%d arm=%s attempt=%d error=%s", holdout, name, attempt, error)
        raise error
    last = attempt == attempts and (decided.kind == "gap" or decided.partial)
    if kept is not None and (last or (decided.thin and set(kept[1]) <= decided.thin)):
        baseline = partial_fill(*kept, decided.train, request, fill=(holdout, name, attempt))
        return _kept(baseline, attempt, request, decided)
    if attempt == attempts:
        logger.error("refused holdout=%d arm=%s attempts=%d", holdout, name, attempts)
        raise error
    if replayed:
        logger.info("replay holdout=%d arm=%s attempt=%d", holdout, name, attempt)
    else:
        logger.warning(
            "retry holdout=%d arm=%s attempt=%d reason=%s", holdout, name, attempt, error
        )
    return None


def _kept(baseline: Baseline, attempt: int, request: Request, decided: Decision) -> Filled:
    """`baseline` as attempt `attempt`'s fill, its `arm` line logged."""
    holdout, name = decided.holdout, decided.name
    line = log_arm(baseline, holdout=holdout, name=name, attempt=attempt, seed=request.seed)
    return Filled(name, decided.kind, attempt, baseline, line)


def arm_line(baseline: Baseline, *, holdout: int, name: str, attempt: int, seed: int) -> str:
    """A fill's `arm` line: its holdout, arm, attempt, seed, rows, sha256 and params."""
    params = json.dumps(baseline.params, sort_keys=True, default=str)
    return (
        f"arm holdout={holdout:d} arm={name} attempt={attempt:d} seed={seed:d}"
        f" added={len(baseline.added):d} sha256={digest(baseline.added)} params={params}"
    )


def log_arm(baseline: Baseline, *, holdout: int, name: str, attempt: int, seed: int) -> str:
    """Log a fill's `arm_line` and return it."""
    line = arm_line(baseline, holdout=holdout, name=name, attempt=attempt, seed=seed)
    logger.info("%s", line)
    return line
