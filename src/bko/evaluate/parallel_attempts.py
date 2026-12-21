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
raises, the `KeyboardInterrupt` a SIGTERM raises included. Each child starts a session of its
own, so stopping it signals its process group and no grandchild, such as a joblib worker,
outlives it; once the child has exited, the group has `STOP_SECONDS` to empty before it is killed,
so loky's resource tracker, which ignores SIGTERM, unlinks the semaphores the child left.
`window` bounds the count by the attempts, the cores and memory.
"""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import threading
import time
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from multiprocessing import connection
from multiprocessing.reduction import ForkingPickler
from typing import TYPE_CHECKING, Final, Literal, cast

from bko.baselines import bench
from bko.baselines.errors import BaselineError, OutputContractError, ToolError
from bko.baselines.fills import CURRENT_FILL, Fill
from bko.baselines.methods import METHODS, Runner, augment
from bko.baselines.request import Method, Request
from bko.baselines.synthesizers import MAX_DRAWN_ROWS
from bko.core.child import exit_status
from bko.evaluate import workers
from bko.evaluate.errors import EvaluationError, ReplayError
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

PROCESS_BYTES: Final = 1 << 30
"""One attempt process's memory beside its rows: pandas, scikit-learn and torch imported."""

STOP_SECONDS: Final = 5.0
"""How long a stopped attempt has to exit after SIGTERM, or a read one after sending, before it
is killed, and a stopped attempt's process group to empty before it is killed."""

POLL_SECONDS: Final = 0.05
"""How often a stopped attempt's process group is checked for emptiness."""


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
        short: A shortfall's missing rows per stratum, when it kept rows; None otherwise.
        replay: Whether the refusal is a `ReplayError`.
        failure: The exception as a `Failure`; None for a returned fill.
        records: The records the call logged under a `Capture` handler, in the order logged.
    """

    kind: Kind
    baseline: Baseline | None
    short: Mapping[str, int] | None
    replay: bool
    failure: workers.Failure | None
    records: tuple[workers.Record, ...]


def returned(baseline: Baseline, records: tuple[workers.Record, ...] = ()) -> Outcome:
    """A returned fill's `Outcome`."""
    return Outcome("returned", baseline, None, False, None, records)


def kind_of(exc: BaselineError) -> Kind:
    """What a `BaselineError` makes of its attempt: a contract break, a broken tool or a refusal."""
    if isinstance(exc, OutputContractError):
        return "contract"
    if isinstance(exc, ToolError):
        return "tool"
    return "refused"


def outcome(runner: Runner, train: pd.DataFrame, request: Request, fill: Fill) -> Outcome:
    """`runner`'s attempt at `request` on a copy of `train`, under `fill`, as an `Outcome`.

    Every `Exception` the call raises becomes the outcome's `failure`.
    """
    try:
        baseline = call(runner, train, request, fill)
    except Exception as exc:
        return failed(exc)
    return returned(baseline, workers.captured())


def failed(exc: Exception, records: tuple[workers.Record, ...] | None = None) -> Outcome:
    """`exc` as an `Outcome`, with `records`, or the records captured so far when None."""
    kind: Kind = "error"
    kept = None
    if isinstance(exc, BaselineError):
        kind = kind_of(exc)
        kept = shortfall_kept(exc) if kind == "refused" else None
    return Outcome(
        kind=kind,
        baseline=None if kept is None else kept[0],
        short=None if kept is None else kept[1],
        replay=isinstance(exc, ReplayError),
        failure=workers.failure(exc),
        records=workers.captured() if records is None else records,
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
    share of `physical_bytes` over one attempt's memory, `PROCESS_BYTES` beside `COPIES` times
    its rows, `MAX_DRAWN_ROWS` drawn rows of `train`'s columns as float64 beside `train` itself.
    """
    rows = MAX_DRAWN_ROWS * len(train.columns) * 8 + int(train.memory_usage(deep=True).sum())
    ceiling = max(1, physical_bytes() // MEMORY_SHARE // (PROCESS_BYTES + COPIES * rows))
    return max(1, min(requested, attempts, os.cpu_count() or 1, ceiling))


@dataclass(slots=True)
class Tally:
    """What a fill at once started, kept and stopped, for the `parallel` line.

    Attributes:
        started: The attempts started, attempt 1 in this process included.
        kept: The attempt whose fill was kept; 0 when none was.
        stopped: The attempts started that the decision did not read.
    """

    started: int = 0
    kept: int = 0
    stopped: int = 0


@dataclass(slots=True)
class _Child:
    """One attempt's process, its pipes, what it came to or why that is `lost`, and if read."""

    attempt: int
    process: SpawnProcess
    pid: int
    results: Connection
    sender: threading.Thread
    outcome: Outcome | None = None
    exitcode: int | None = None
    lost: str | None = None
    read: bool = False

    @property
    def finished(self) -> bool:
        return self.outcome is not None or self.exitcode is not None or self.lost is not None


def outcomes(
    runner: Runner,
    train: pd.DataFrame,
    requests: Sequence[Request],
    *,
    fill: Fill,
    width: int,
    name: str,
    tally: Tally,
) -> Generator[Outcome | BaselineError]:
    """Yield each attempt's result in attempt order, the `width` lowest unfinished running.

    Attempt 1 runs here, through `call`, while attempts 2 to `width` start in children: its
    refusal comes as the `BaselineError` itself, its fill as an `Outcome` with no records, and
    any other exception propagates. Each later attempt comes as its child's `Outcome`.
    `requests` holds each attempt's request, from attempt 1. Closing the generator, or an
    exception, stops every attempt started (`_stop`), each one not yielded logged as `stopped`;
    a failure to stop one is raised on a close, and added as a note to any other exception.

    Raises:
        EvaluationError: When the attempt to yield next ended without an outcome, after the
            ERROR `died holdout=%d arm=%s attempt=%d exitcode=%s cause=%s`.
    """
    children: dict[int, _Child] = {}
    try:
        yield from _attempts(children, (runner, train, fill), requests, width, name, tally)
    except BaseException as exc:
        error = _stop(children, fill=fill, name=name, tally=tally)
        if error is not None and isinstance(exc, GeneratorExit):
            raise error from None
        if error is not None:
            exc.add_note(f"stopping an attempt raised {error!r}")
        raise
    error = _stop(children, fill=fill, name=name, tally=tally)
    if error is not None:
        raise error


def _attempts(
    children: dict[int, _Child],
    task: tuple[Runner, pd.DataFrame, Fill],
    requests: Sequence[Request],
    width: int,
    name: str,
    tally: Tally,
) -> Generator[Outcome | BaselineError]:
    """`outcomes`' results, `children` holding each child started, marked once it is read."""
    runner, train, fill = task
    start = _top_up(children, 2, width - 1, task, requests, tally)
    tally.started += 1
    try:
        first: Outcome | BaselineError = returned(call(runner, train, requests[0], fill))
    except BaselineError as exc:
        first = exc
    yield first
    for attempt in range(2, len(requests) + 1):
        child = children.get(attempt)
        while child is None or not child.finished:
            start = _top_up(children, start, width, task, requests, tally)
            child = children[attempt]
            if not child.finished:
                _hear(children.values())
        child.read = True
        if child.outcome is None:
            raise _died(child, fill, name)
        yield child.outcome


def _died(child: _Child, fill: Fill, name: str) -> EvaluationError:
    """Log the `died` line of a child that ended without an outcome; the error to raise."""
    code = "none" if child.exitcode is None else str(child.exitcode)
    cause = child.lost or exit_status(child.exitcode)
    args = (fill.holdout, name, child.attempt, code, cause)
    logger.error("died holdout=%d arm=%s attempt=%d exitcode=%s cause=%s", *args)
    msg = f"holdout {fill.holdout}'s {name} attempt {child.attempt} died without a result: {cause}"
    return EvaluationError(msg)


def _top_up(
    children: dict[int, _Child],
    start: int,
    width: int,
    task: tuple[Runner, pd.DataFrame, Fill],
    requests: Sequence[Request],
    tally: Tally,
) -> int:
    """Start attempts from `start` until `width` children are unfinished; the next to start."""
    while start <= len(requests) and sum(not c.finished for c in children.values()) < width:
        runner, train, fill = task
        _started(children, start, (runner, train, requests[start - 1], fill))
        tally.started += 1
        start += 1
    return start


def _started(
    children: dict[int, _Child], attempt: int, task: tuple[Runner, pd.DataFrame, Request, Fill]
) -> None:
    """Start attempt `attempt`'s child, `THREADS` in its environment, and send it `task`.

    The task is pickled here, so one that cannot pickle raises at once, and sent from a thread,
    since a pipe holds less than a frame and the child reads only once it has imported. The child
    enters `children` before that thread starts, so a stop reaches it; should it fail to start,
    its four pipe ends are closed.
    """
    payload = bytes(ForkingPickler.dumps(task))
    tasks, sending = workers.CONTEXT.Pipe(duplex=False)
    results, answering = workers.CONTEXT.Pipe(duplex=False)
    process = workers.CONTEXT.Process(
        target=_attempt, args=(tasks, answering), name=f"attempt-{attempt}", daemon=False
    )
    try:
        with workers.capped():
            process.start()
    except BaseException:
        for end in (tasks, sending, results, answering):
            end.close()
        raise
    tasks.close()
    answering.close()
    sender = threading.Thread(target=_send, args=(sending, payload), daemon=True)
    pid = cast("int", process.pid)  # a started process has one
    children[attempt] = _Child(attempt, process, pid, results, sender)
    sender.start()


def _send(sending: Connection, payload: bytes) -> None:
    """Send `payload`, then close; a child stopped before it read it leaves it unsent."""
    with contextlib.suppress(OSError):
        sending.send_bytes(payload)
    sending.close()


def _attempt(tasks: Connection, answering: Connection) -> None:
    """A child's target: its own session, `child_setup`, then `outcome` of its task, sent back.

    A task that fails to arrive or unpickle comes back as its failure's `Outcome`, and so does an
    outcome that fails to pickle, with the records the attempt logged.
    """
    os.setsid()
    workers.child_setup()
    try:
        runner, train, request, fill = tasks.recv()
        result = outcome(runner, train, request, fill)
    except Exception as exc:
        result = failed(exc)
    finally:
        tasks.close()
    try:
        answering.send(result)
    except OSError:
        pass  # the parent closed its end, as it does for an attempt it stopped
    except Exception as exc:  # the outcome does not pickle
        answering.send(failed(exc, result.records))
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
    """Record `child`'s outcome if it sent one, else what it came to once it has exited.

    A closed pipe (`EOFError`), a message cut short (`OSError`) or one that fails to unpickle
    gives the child `STOP_SECONDS` to exit; only the last two, or a child still alive after a
    closed pipe, are `lost`.
    """
    if child.results.poll():
        try:
            child.outcome = child.results.recv()
        except Exception as exc:  # the result is unreadable: a closed pipe, a cut or a bad pickle
            child.process.join(STOP_SECONDS)
            if not isinstance(exc, EOFError):
                child.lost = f"unreadable result: {type(exc).__name__}: {exc}"
            elif child.process.is_alive():
                child.lost = "closed its pipe without a result"
        else:
            return
    if not child.process.is_alive():
        child.exitcode = child.process.exitcode


def _stop(
    children: dict[int, _Child], *, fill: Fill, name: str, tally: Tally
) -> BaseException | None:
    """End every child, in attempt order; one not yet read is logged as `stopped` and counted.

    First every unread child's process group gets SIGTERM; then each read child, which sent its
    outcome, has `STOP_SECONDS` to exit before SIGTERM, any child still alive `STOP_SECONDS` more
    before SIGKILL, and each is joined, its group given `STOP_SECONDS` to empty (`_emptied`) so
    a resource tracker can unlink the child's semaphores, then killed, and its pipe closed. A
    failure on one child does not skip the others.

    Returns:
        The first exception a child's stop raised, or None.
    """
    errors: list[BaseException] = []
    for attempt in sorted(children):
        if not children[attempt].read:
            logger.info("stopped holdout=%d arm=%s attempt=%d", fill.holdout, name, attempt)
            tally.stopped += 1
            _guarded(errors, _signal, children[attempt].pid, signal.SIGTERM)
    for attempt in sorted(children):
        _guarded(errors, _end, children[attempt], not children[attempt].read)
    return errors[0] if errors else None


def _guarded[*A](errors: list[BaseException], step: Callable[[*A], object], *args: *A) -> None:
    """`step(*args)`, any exception it raises appended to `errors`."""
    try:
        step(*args)
    except BaseException as exc:
        errors.append(exc)


def _end(child: _Child, signaled: bool) -> None:
    """Join `child`, signalling its group as `_stop` says, kill what is left and close it."""
    process = child.process
    if not signaled:
        process.join(STOP_SECONDS)
        if process.is_alive():
            _signal(child.pid, signal.SIGTERM)
    process.join(STOP_SECONDS)
    if process.is_alive():
        _signal(child.pid, signal.SIGKILL)
    process.join()
    _emptied(child.pid)
    # Any grandchild left: while one lives, the group's id cannot be taken by a new process.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(child.pid, signal.SIGKILL)
    process.close()
    child.results.close()
    if child.sender.ident is not None:
        child.sender.join(STOP_SECONDS)


def _emptied(pgid: int) -> None:
    """Wait up to `STOP_SECONDS` for process group `pgid` to empty, polling every `POLL_SECONDS`.

    A grandchild that outlives the child, such as loky's resource tracker, which ignores SIGTERM
    and unlinks the child's leaked semaphores once the child is gone, gets that long to exit. On
    macOS a group of only exited processes raises `PermissionError`.
    """
    deadline = time.monotonic() + STOP_SECONDS
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError, PermissionError:
            return
        time.sleep(POLL_SECONDS)


def _signal(pid: int, signum: int) -> None:
    """Send `signum` to `pid`'s group, or to the process alone when the group cannot be signalled.

    That is before the child has made its group, or, on macOS (`PermissionError`), when the group
    holds only the exited child.
    """
    try:
        os.killpg(pid, signum)
    except ProcessLookupError, PermissionError:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signum)
