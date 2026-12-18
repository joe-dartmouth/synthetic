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
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pandas as pd

from bko.baselines.errors import BaselineError, OutputContractError, ToolError
from bko.baselines.fills import CURRENT_FILL, Fill, FillKind
from bko.baselines.methods import Runner
from bko.baselines.records import Baseline, derived_seed
from bko.baselines.request import Request
from bko.evaluate.data import digest
from bko.evaluate.errors import EvaluationError
from bko.evaluate.shortfall import partial_fill, shortfall_kept, structural
from bko.evaluate.workers import rebuilt


if TYPE_CHECKING:
    from bko.evaluate.parallel_attempts import Outcome


logger = logging.getLogger("bko.evaluate.run")


class ReplayError(BaselineError):
    """A stored arm's refusal of an attempt before its stored one, which the run refused too.

    `fill_arm` retries it as any refusal but logs it as an INFO `replay` line, not a `retry`
    warning, since no generator ran.
    """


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

    Returns:
        The returned fill, with the `arm` line it logged.

    Raises:
        BaselineError: The last refusal, if every attempt is refused, a contract break or a
            `ToolError`.
        EvaluationError: If `attempts` is below 1.
    """
    first = request
    thin = structural(train, request) if kind == "gap" else frozenset()
    for attempt in range(1, attempts + 1):
        request = attempt_request(first, attempt)
        try:
            baseline = _call(runner, train, request, Fill(holdout, kind))
        except BaselineError as exc:
            filled = _decide(
                attempt,
                exc,
                train=train,
                request=request,
                holdout=holdout,
                attempts=attempts,
                name=name,
                kind=kind,
                partial=partial,
                thin=thin,
            )
            if filled is None:
                continue
            return filled
        line = log_arm(baseline, holdout=holdout, name=name, attempt=attempt, seed=request.seed)
        return Filled(name, kind, attempt, baseline, line)
    msg = f"attempts {attempts}: an arm needs at least one attempt"
    raise EvaluationError(msg)


def attempt_request(first: Request, attempt: int) -> Request:
    """Attempt `attempt`'s request, from 1: `first`, its seed derived from `first`'s on a retry."""
    if attempt == 1:
        return first
    return dataclasses.replace(first, seed=derived_seed(first.seed, "attempt", attempt - 1))


def _decide(
    attempt: int,
    result: BaselineError | Outcome,
    *,
    train: pd.DataFrame,
    request: Request,
    holdout: int,
    attempts: int,
    name: str,
    kind: FillKind,
    partial: bool,
    thin: frozenset[str],
) -> Filled | None:
    """One attempt's fate under `fill_arm`'s rule: its fill, None for a retry, or the error raised.

    `result` is the refusal this process caught, raised again as itself, or an attempt's
    `Outcome`, whose failure is raised as `bko.evaluate.workers.rebuilt` of it. Logs the lines
    `fill_arm` logs for the attempt.

    Raises:
        BaselineError: A contract break, a `ToolError`, or the last refusal; or, for an
            `Outcome`, `rebuilt` of its failure, which an exception outside `BaselineError` gives
            without a line.
    """
    if isinstance(result, BaselineError):
        failed: str = (
            "contract"
            if isinstance(result, OutputContractError)
            else "tool"
            if isinstance(result, ToolError)
            else "refused"
        )
        kept = shortfall_kept(result)
        replay = isinstance(result, ReplayError)
        error: Exception = result
    else:
        if result.kind == "returned" and result.baseline is not None:
            line = log_arm(
                result.baseline, holdout=holdout, name=name, attempt=attempt, seed=request.seed
            )
            return Filled(name, kind, attempt, result.baseline, line)
        if result.failure is None:
            msg = f"outcome {result.kind} of arm {name} attempt {attempt} holds no failure"
            raise EvaluationError(msg)
        error = rebuilt(result.failure)
        if result.kind == "error":
            raise error
        failed = result.kind
        kept = (
            None
            if result.short is None or result.baseline is None
            else (
                result.baseline,
                result.short,
            )
        )
        replay = result.replay
    if failed == "contract":
        # The context only; the caller logs the error itself, without a traceback.
        logger.error("contract holdout=%d arm=%s attempt=%d", holdout, name, attempt)
        raise error
    if failed == "tool":
        # A comparator outside the lock broke its contract; a retry would refit for days.
        logger.error("tool holdout=%d arm=%s attempt=%d error=%s", holdout, name, attempt, error)
        raise error
    last = attempt == attempts and (kind == "gap" or partial)
    if kept is not None and (last or (thin and set(kept[1]) <= thin)):
        baseline = partial_fill(*kept, train, request, fill=(holdout, name, attempt))
        line = log_arm(baseline, holdout=holdout, name=name, attempt=attempt, seed=request.seed)
        return Filled(name, kind, attempt, baseline, line)
    if attempt == attempts:
        logger.error("refused holdout=%d arm=%s attempts=%d", holdout, name, attempts)
        raise error
    if replay:
        logger.info("replay holdout=%d arm=%s attempt=%d", holdout, name, attempt)
    else:
        logger.warning(
            "retry holdout=%d arm=%s attempt=%d reason=%s", holdout, name, attempt, error
        )
    return None


def _call(runner: Runner, train: pd.DataFrame, request: Request, fill: Fill) -> Baseline:
    """`runner` on a copy of `train`, with `CURRENT_FILL` set to `fill` for the call alone."""
    token = CURRENT_FILL.set(fill)
    try:
        return runner(train.copy(), request)
    finally:
        CURRENT_FILL.reset(token)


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
