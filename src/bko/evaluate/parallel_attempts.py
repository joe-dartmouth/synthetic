"""One fill attempt as an `Outcome`, free method arms, and the children that run their attempts.

`bko.evaluate.filling.fill_arm` decides each attempt's fate in one place (`filling._decide`): it
returns the fill, retries with a derived seed, or raises. In this process it calls the runner
inside its own `try` (`call`), so an unexpected exception propagates with its traceback; `outcome`
gives the same decision its input when the call ran elsewhere, catching every exception as a
`bko.evaluate.workers.Failure` beside the records the call logged.

A `MethodArm` is a comparison method as an arm. Only a free arm (`free`) has attempts that may
run apart: one over `METHODS` itself, that adds rows and that is not a comparator outside the lock
(`bko.baselines.bench.BENCH`), which fits once per run and draws on demand. A method arm pickles
as its method alone, so only an arm over `METHODS` pickles.

`outcomes` runs a free arm's attempts `window` at a time: attempt 1 in this process, as a
sequential fill runs it, and each later attempt in a spawned, non-daemonic process of its own
(`bko.evaluate.workers.CONTEXT`; a daemonic one could not start the joblib workers CTGAN's
transform uses), which runs `bko.evaluate.workers.child_setup`, then `outcome`, and sends the
`Outcome` back on its own pipe. It yields the outcomes in attempt order, keeping the `window`
lowest unfinished attempts running, and stops every attempt still live when it is closed or
raises, the `KeyboardInterrupt` a SIGTERM raises included. `window` bounds the count by the
cores and by memory.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from collections.abc import Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from multiprocessing import connection
from multiprocessing.reduction import ForkingPickler
from typing import TYPE_CHECKING, Final, Literal

from bko.baselines import bench
from bko.baselines.errors import BaselineError, OutputContractError, ToolError
from bko.baselines.fills import CURRENT_FILL, Fill
from bko.baselines.methods import METHODS, Runner, augment
from bko.baselines.request import Method, Request
from bko.baselines.synthesizers import MAX_DRAWN_ROWS
from bko.evaluate import workers
from bko.evaluate.errors import EvaluationError
from bko.evaluate.shortfall import shortfall_kept


if TYPE_CHECKING:
    from multiprocessing.connection import Connection
    from multiprocessing.context import SpawnProcess

    import pandas as pd

    from bko.baselines.records import Baseline


logger = logging.getLogger("bko.evaluate.run")

MEMORY_SHARE: Final = 2
"""The share of physical memory attempts may hold, as its denominator: half stays for the parent
and the machine's other jobs."""

COPIES: Final = 4
"""The copies of its rows one attempt holds at most: the training frame, its encoded copy, the
fitted model, and the drawn rows, each counted as float64."""

STOP_SECONDS: Final = 5.0
"""How long a stopped attempt has to exit after SIGTERM, or a read one after sending, before it
is killed."""


class ReplayError(BaselineError):
    """A stored arm's refusal of an attempt before its stored one, which the run refused too.

    `fill_arm` retries it as any refusal but logs it as an INFO `replay` line, not a `retry`
    warning, since no generator ran.
    """


def call(runner: Runner, train: pd.DataFrame, request: Request, fill: Fill) -> Baseline:
    """`runner` on a copy of `train`, with `CURRENT_FILL` set to `fill` for the call alone."""
    token = CURRENT_FILL.set(fill)
    try:
        return runner(train.copy(), request)
    finally:
        CURRENT_FILL.reset(token)


type Kind = Literal["returned", "refused", "contract", "tool", "error"]
"""What an attempt came to: a fill, a refusal, a contract break, a broken tool, or an exception
outside `BaselineError`."""


@dataclass(frozen=True, slots=True)
class Outcome:
    """One attempt's result, as it crosses a process boundary.

    Attributes:
        kind: What the attempt came to.
        baseline: The returned fill, or a shortfall's kept rows; None otherwise.
        message: `str()` of the exception; empty for a returned fill.
        short: A shortfall's missing rows per stratum, when it kept rows; None otherwise.
        replay: Whether the refusal is a `ReplayError`.
        failure: The exception as a `Failure`; None for a returned fill.
        records: The records the call logged under a `Capture` handler, in the order logged.
    """

    kind: Kind
    baseline: Baseline | None
    message: str
    short: Mapping[str, int] | None
    replay: bool
    failure: workers.Failure | None
    records: tuple[workers.Record, ...]


def outcome(runner: Runner, train: pd.DataFrame, request: Request, fill: Fill) -> Outcome:
    """`runner`'s attempt at `request` on a copy of `train`, under `fill`, as an `Outcome`.

    Every `Exception` the call raises becomes the outcome's `failure`.
    """
    try:
        baseline = call(runner, train, request, fill)
    except Exception as exc:
        return _failed(exc)
    return Outcome(
        kind="returned",
        baseline=baseline,
        message="",
        short=None,
        replay=False,
        failure=None,
        records=workers.captured(),
    )


def _failed(exc: Exception) -> Outcome:
    kind: Kind = "error"
    kept = None
    if isinstance(exc, OutputContractError):
        kind = "contract"
    elif isinstance(exc, ToolError):
        kind = "tool"
    elif isinstance(exc, BaselineError):
        kind = "refused"
        kept = shortfall_kept(exc)
    return Outcome(
        kind=kind,
        baseline=None if kept is None else kept[0],
        message=str(exc),
        short=None if kept is None else kept[1],
        replay=isinstance(exc, ReplayError),
        failure=workers.failure(exc),
        records=workers.captured(),
    )


def free(runner: Runner) -> bool:
    """Whether `runner`'s attempts may run in a child: a free `MethodArm`."""
    return bool(getattr(runner, "free", False))


@dataclass(frozen=True, slots=True, eq=False)
class MethodArm:
    """A comparison method as an arm: `augment` of `method` over `methods`.

    A control gets an empty request of the request's frame, as `augment` needs.

    Attributes:
        method: The method the arm runs.
        methods: The runners it is looked up in.
    """

    method: Method
    methods: Mapping[Method, Runner] = METHODS

    def __call__(self, train: pd.DataFrame, request: Request) -> Baseline:
        """The method's checked fill of `request` from `train`."""
        asked = request if self.method.adds_rows else Request(frame=request.frame)
        return augment(train, self.method, asked, methods=self.methods)

    @property
    def free(self) -> bool:
        """Whether its attempts may run in a child: over `METHODS`, adding rows, not `BENCH`'s."""
        return self.methods is METHODS and self.method.adds_rows and self.method not in bench.BENCH

    def __reduce__(self) -> tuple[type[MethodArm], tuple[Method]]:
        """Pickle as the method alone; a child looks it up in its own `METHODS`.

        Raises:
            TypeError: If the arm runs over other methods, which a child would not run.
        """
        if self.methods is not METHODS:
            msg = f"arm {self.method}: only an arm over METHODS pickles"
            raise TypeError(msg)
        return (MethodArm, (self.method,))


def physical_bytes() -> int:
    """This machine's physical memory in bytes."""
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def window(requested: int, attempts: int, train: pd.DataFrame) -> int:
    """The attempts of a fill from `train` that run at once, at least 1.

    The fewest of `requested`, `attempts`, the cores, and the memory ceiling: `MEMORY_SHARE`'s
    share of `physical_bytes` over `COPIES` times one attempt's rows, `MAX_DRAWN_ROWS` drawn rows
    of `train`'s columns as float64 beside `train` itself.
    """
    rows = MAX_DRAWN_ROWS * len(train.columns) * 8 + int(train.memory_usage(deep=True).sum())
    ceiling = max(1, physical_bytes() // MEMORY_SHARE // (COPIES * rows))
    return max(1, min(requested, attempts, os.cpu_count() or 1, ceiling))


@dataclass(slots=True)
class Tally:
    """What `outcomes` started and stopped, for the `parallel` line.

    Attributes:
        started: The attempts started, attempt 1 in this process included.
        stopped: The attempts started that the decision did not read.
    """

    started: int = 0
    stopped: int = 0


@dataclass(slots=True)
class _Child:
    """One attempt's process, its pipes, and what it came to."""

    attempt: int
    process: SpawnProcess
    results: Connection
    sender: threading.Thread
    outcome: Outcome | None = None
    exitcode: int | None = None

    @property
    def finished(self) -> bool:
        return self.outcome is not None or self.exitcode is not None


def outcomes(
    runner: Runner,
    train: pd.DataFrame,
    requests: Sequence[Request],
    *,
    fill: Fill,
    window: int,
    name: str,
    tally: Tally,
) -> Generator[Outcome | BaselineError]:
    """Yield each attempt's result in attempt order, the `window` lowest unfinished running.

    Attempt 1 runs here, through `call`, while attempts 2 to `window` start in children: its
    refusal comes as the `BaselineError` itself, its fill as an `Outcome` with no records, and
    any other exception propagates. Each later attempt comes as its child's `Outcome`.
    `requests` holds each attempt's request, from attempt 1. Closing the generator, or an
    exception, stops every attempt started (`_stop`), each one not yielded logged as `stopped`.

    Raises:
        EvaluationError: When the attempt to yield next ended without an outcome, after the
            ERROR `died holdout=%d arm=%s attempt=%d exitcode=%d`.
    """
    children: dict[int, _Child] = {}
    task = (runner, train, fill)
    read = 0
    try:
        start = _top_up(children, 2, window - 1, task, requests, tally)
        tally.started += 1
        try:
            baseline = call(runner, train, requests[0], fill)
        except BaselineError as exc:
            first: Outcome | BaselineError = exc
        else:
            first = Outcome("returned", baseline, "", None, False, None, ())
        read = 1
        yield first
        for attempt in range(2, len(requests) + 1):
            child = children.get(attempt)
            while child is None or not child.finished:
                start = _top_up(children, start, window, task, requests, tally)
                child = children[attempt]
                if not child.finished:
                    _hear(children.values())
            read = attempt
            if child.outcome is None:
                logger.error(
                    "died holdout=%d arm=%s attempt=%d exitcode=%d",
                    fill.holdout,
                    name,
                    attempt,
                    child.exitcode,
                )
                msg = f"holdout {fill.holdout}'s {name} attempt {attempt} died without a result"
                msg += f", exit code {child.exitcode}"
                raise EvaluationError(msg)
            yield child.outcome
    finally:
        _stop(children, read, fill=fill, name=name, tally=tally)


def _top_up(
    children: dict[int, _Child],
    start: int,
    window: int,
    task: tuple[Runner, pd.DataFrame, Fill],
    requests: Sequence[Request],
    tally: Tally,
) -> int:
    """Start attempts from `start` until `window` children are unfinished; the next to start."""
    while start <= len(requests) and sum(not c.finished for c in children.values()) < window:
        runner, train, fill = task
        children[start] = _started(start, (runner, train, requests[start - 1], fill))
        tally.started += 1
        start += 1
    return start


def _started(attempt: int, task: tuple[Runner, pd.DataFrame, Request, Fill]) -> _Child:
    """Start attempt `attempt`'s child, `THREADS` in its environment, and send it `task`.

    The task is pickled here, so one that cannot pickle raises at once, and sent from a thread,
    since a pipe holds less than a frame and the child reads only once it has imported.
    """
    payload = bytes(ForkingPickler.dumps(task))
    tasks, sending = workers.CONTEXT.Pipe(duplex=False)
    results, answering = workers.CONTEXT.Pipe(duplex=False)
    process = workers.CONTEXT.Process(
        target=_attempt, args=(tasks, answering), name=f"attempt-{attempt}", daemon=False
    )
    with workers.capped():
        process.start()
    tasks.close()
    answering.close()
    sender = threading.Thread(target=_send, args=(sending, payload), daemon=True)
    sender.start()
    return _Child(attempt, process, results, sender)


def _send(sending: Connection, payload: bytes) -> None:
    """Send `payload`, then close; a child stopped before it read it leaves it unsent."""
    with contextlib.suppress(OSError):
        sending.send_bytes(payload)
    sending.close()


def _attempt(tasks: Connection, answering: Connection) -> None:
    """A child's target: `child_setup`, then `outcome` of the task it reads, sent back."""
    workers.child_setup()
    runner, train, request, fill = tasks.recv()
    tasks.close()
    answering.send(outcome(runner, train, request, fill))
    answering.close()


def _hear(children: Iterable[_Child]) -> None:
    """Wait until an unfinished child sends its outcome or exits, and record what it came to."""
    waiting = [child for child in children if not child.finished]
    handles: list[Connection | int] = []
    for child in waiting:
        handles += [child.results, child.process.sentinel]
    ready = set(connection.wait(handles))
    for child in waiting:
        if child.results in ready or child.process.sentinel in ready:
            _take(child)


def _take(child: _Child) -> None:
    """Record `child`'s outcome if it sent one, else its exit code once it has exited."""
    if child.results.poll():
        try:
            child.outcome = child.results.recv()
        except EOFError:
            pass
        else:
            return
    if not child.process.is_alive():
        child.exitcode = child.process.exitcode


def _stop(children: dict[int, _Child], read: int, *, fill: Fill, name: str, tally: Tally) -> None:
    """End every child, in attempt order; one above `read` is logged as `stopped` and counted.

    A read child, which sent its outcome, has `STOP_SECONDS` to exit; any child still alive is
    terminated, given `STOP_SECONDS`, then killed. Each is joined and closed.
    """
    for attempt in sorted(children):
        child = children[attempt]
        process = child.process
        if attempt > read:
            logger.info("stopped holdout=%d arm=%s attempt=%d", fill.holdout, name, attempt)
            tally.stopped += 1
        else:
            process.join(STOP_SECONDS)
        if process.is_alive():
            process.terminate()
            process.join(STOP_SECONDS)
        if process.is_alive():
            process.kill()
        process.join()
        process.close()
        child.results.close()
        child.sender.join(STOP_SECONDS)
