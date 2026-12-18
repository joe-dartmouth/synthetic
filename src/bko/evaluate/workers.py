"""Process pools whose results, log lines and errors read as one process's.

The rule: a pool's children start by `spawn` on every platform (`CONTEXT`), never `fork`, so a
child holds no copy of the parent's threads, locks or open handles. A worker function and its
initializer live in an importable module (a test's fakes in `tests/_*_fixtures.py`), since a
spawned child imports them by name, and every input crosses by pickle.

`ordered` runs one function over a sequence of tasks and yields one result per task in task
order, whatever order the children finish in. In a child, `child_setup` points file descriptor 1
at descriptor 2, so nothing a child prints can reach the parent's CSV; restores the default
SIGINT, SIGTERM and SIGHUP handling; holds BLAS and OpenMP at one thread; and sends every log
record at INFO and above, warnings included, to a `Capture` handler in place of stderr. A worker
function returns the records it logged (`captured`) inside its result, and the parent re-emits
them through its own loggers (`replay`) at the place a serial run would have logged them.

A function that raises in a child crosses as a `Failure`, since an exception whose constructor
takes more than a message does not survive pickling; `rebuilt` turns it back into an exception
`bko.evaluate.__main__.main` treats as it treats the original: the same message and exit code
for the families it catches and for an `OSError`, and a traceback for anything else.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import signal
import sys
import traceback
from collections.abc import Callable, Generator, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Final, NamedTuple, cast

from threadpoolctl import threadpool_limits

from bko.baselines.errors import BaselineError
from bko.bkb.errors import BKBError
from bko.core.child import THREADS
from bko.datasets.errors import DatasetError
from bko.evaluate.errors import EvaluationError
from bko.generate.errors import GenerationError


if TYPE_CHECKING:
    from multiprocessing.context import SpawnContext


CONTEXT: Final[SpawnContext] = multiprocessing.get_context("spawn")
"""The start method of every pool: `spawn`, whatever the platform's default."""

FAMILIES: Final = (EvaluationError, BaselineError, DatasetError, GenerationError, BKBError)
"""The exception families `main` reports by message and exit code, without a traceback."""

QUIET: Final = ("sdv", "SingleTableSynthesizer", "httpx2")
"""The loggers `main` holds at WARNING: SDV's (`bko.baselines.synthesizers.QUIET_LOGGERS`) and
the SDK's HTTP client's (`bko.generate.api.HTTP_LOGGERS`). Named here so a child need not import
torch or the SDK to quiet them."""

_HELD: Final[list[object]] = []
"""The thread limit a child holds for its life."""


class Record(NamedTuple):
    """One log record as it crosses a process boundary.

    Attributes:
        name: The logger's name.
        levelno: The record's level.
        message: The formatted message, an exception's traceback appended when it carried one.
        created: When it was logged, as `time.time()`.
        msecs: Its milliseconds part, as the stamp prints it.
    """

    name: str
    levelno: int
    message: str
    created: float
    msecs: float


class Capture(logging.Handler):
    """A handler that keeps each record it is given in place of writing it."""

    def __init__(self) -> None:
        """Start with no record."""
        super().__init__()
        self.records: list[Record] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Keep `record` as a `Record`."""
        message = record.getMessage()
        if record.exc_info:
            message = f"{message}\n{logging.Formatter().formatException(record.exc_info)}"
        self.records.append(
            Record(record.name, record.levelno, message, record.created, record.msecs)
        )

    def take(self) -> tuple[Record, ...]:
        """The records kept so far, in the order logged; the handler then holds none."""
        taken = tuple(self.records)
        self.records.clear()
        return taken


def captured() -> tuple[Record, ...]:
    """Take the records the root logger's `Capture` holds; empty when it has none."""
    for handler in logging.getLogger().handlers:
        if isinstance(handler, Capture):
            return handler.take()
    return ()


def replay(records: Iterable[Record]) -> None:
    """Re-emit each record through its logger when that logger is enabled for its level.

    Each keeps its `created` and `msecs`, so its stamp is the time it was logged. A `py.warnings`
    message already replayed in this call is dropped, as one process warns once.
    """
    warned: set[str] = set()
    for record in records:
        if record.name == "py.warnings":
            if record.message in warned:
                continue
            warned.add(record.message)
        logger = logging.getLogger(record.name)
        if not logger.isEnabledFor(record.levelno):
            continue
        entry = logger.makeRecord(record.name, record.levelno, "", 0, record.message, (), None)
        entry.created = record.created
        entry.msecs = record.msecs
        logger.handle(entry)


def child_setup() -> None:
    """Make this spawned child's output and threads a serial run's; run only in a child.

    Descriptor 1 becomes a copy of descriptor 2; SIGINT, SIGTERM and SIGHUP take their default
    action; the root logger drops its handlers, logs INFO and above to a `Capture`, and receives
    warnings; `QUIET` logs WARNING and above; `bko.core.child.THREADS` enters `os.environ` and a
    one-thread `threadpool_limits` is held for the child's life.
    """
    sys.stdout.flush()
    os.dup2(2, 1)
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, signal.SIG_DFL)
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    root.setLevel(logging.INFO)
    root.addHandler(Capture())
    for name in QUIET:
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.captureWarnings(True)
    os.environ.update(THREADS)
    _HELD.append(threadpool_limits(limits=1))


@dataclass(frozen=True, slots=True)
class Failure:
    """An exception as it crosses a process boundary.

    Attributes:
        name: Its class as `module.qualname`, which tells apart classes that share a name.
        message: `str()` of it.
        traceback: Its formatted traceback.
        exit_code: The exit code `main` returns for it: the family's for the families it
            catches, 2 for an `OSError`, None for an exception it lets propagate.
    """

    name: str
    message: str
    traceback: str
    exit_code: int | None


def failure(exc: BaseException) -> Failure:
    """`exc` as a `Failure`."""
    cls = type(exc)
    exit_code: int | None = None
    if isinstance(exc, FAMILIES):
        exit_code = exc.exit_code
    elif isinstance(exc, OSError):
        exit_code = 2
    text = "".join(traceback.format_exception(exc))
    return Failure(f"{cls.__module__}.{cls.__qualname__}", str(exc), text, exit_code)


class ChildCrash(RuntimeError):  # ruff: ignore[error-suffix-on-exception-name]
    """A child raised an exception `main` would let propagate; the message holds its traceback."""


class ChildFailure(EvaluationError):  # ruff: ignore[error-suffix-on-exception-name]
    """A child raised a reported exception the parent cannot rebuild as its own class."""


@cache
def child_failure(exit_code: int) -> type[ChildFailure]:
    """The one `ChildFailure` subclass whose exit code is `exit_code`."""
    return type(
        f"ChildFailure{exit_code}",
        (ChildFailure,),
        {"exit_code": exit_code, "__module__": __name__, "__doc__": ChildFailure.__doc__},
    )


def _named(name: str) -> type[Exception] | None:
    """The imported subclass of `FAMILIES` whose `module.qualname` is `name`, if any."""
    pending: list[type[Exception]] = list(FAMILIES)
    while pending:
        cls = pending.pop()
        if f"{cls.__module__}.{cls.__qualname__}" == name:
            return cls
        pending.extend(cls.__subclasses__())
    return None


def rebuilt(failure: Failure) -> Exception:
    """The exception a parent raises for a child's `failure`.

    An exception `main` lets propagate gives a `ChildCrash` naming its class and traceback. A
    reported one gives its own class when the parent has imported it and it takes a message
    alone; otherwise a `ChildFailure` with its exit code.
    """
    if failure.exit_code is None:
        return ChildCrash(f"{failure.name}: {failure.message}\n{failure.traceback}")
    cls = _named(failure.name)
    if cls is not None:
        try:
            return cls(failure.message)
        except TypeError:
            pass
    return child_failure(failure.exit_code)(failure.message)


@dataclass(frozen=True, slots=True)
class _Returned[R]:
    value: R


@dataclass(frozen=True, slots=True)
class _Raised:
    failure: Failure
    records: tuple[Record, ...]


def _child(initializer: Callable[..., object], initargs: tuple[object, ...]) -> None:
    """A pool child's initializer: `child_setup`, then the caller's."""
    child_setup()
    initializer(*initargs)


def _call[T, R](function: Callable[[T], R], task: T) -> _Returned[R] | _Raised:
    """Run `function` on `task` in a child; an exception comes back with the records before it."""
    try:
        return _Returned(function(task))
    except Exception as exc:
        return _Raised(failure(exc), captured())


class _Pool(ProcessPoolExecutor):
    """A process pool that can stop its children at once and wait for them to exit."""

    def stop(self) -> None:
        """Cancel pending tasks, terminate every child and join each."""
        processes = tuple((self._processes or {}).values())
        self.terminate_workers()
        for process in processes:
            process.join()


@contextmanager
def _capturing(capture: Capture) -> Generator[None]:
    """Give the root logger `capture` alone while the block runs, then its own handlers back.

    Should the block raise, the records it logged are replayed before the exception propagates.
    """
    root = logging.getLogger()
    held = list(root.handlers)
    for handler in held:
        root.removeHandler(handler)
    root.addHandler(capture)
    try:
        yield
    except BaseException:
        _restore(root, capture, held)
        replay(capture.take())
        raise
    _restore(root, capture, held)


def _restore(root: logging.Logger, capture: Capture, held: list[logging.Handler]) -> None:
    root.removeHandler(capture)
    for handler in held:
        root.addHandler(handler)


def _in_process[T, R](
    function: Callable[[T], R],
    tasks: Iterable[T],
    initializer: Callable[..., object],
    initargs: tuple[object, ...],
    finished: Callable[[int, R], object] | None,
) -> Iterator[R]:
    """`ordered` at one process: the same calls in this process, never `child_setup`."""
    capture = Capture()
    with _capturing(capture):
        initializer(*initargs)
    for index, task in enumerate(tasks):
        value = _under(capture, function, task)
        if finished is not None:
            finished(index, value)
        yield value


def _under[T, R](capture: Capture, function: Callable[[T], R], task: T) -> R:
    """`function(task)` with `capture` the root logger's one handler; not across a `yield`."""
    with _capturing(capture):
        return function(task)


def ordered[T, R](
    function: Callable[[T], R],
    tasks: Iterable[T],
    *,
    processes: int,
    initializer: Callable[..., object],
    initargs: tuple[object, ...],
    finished: Callable[[int, R], object] | None = None,
) -> Generator[R]:
    """Yield `function(task)` for each task, in task order, over `processes` processes.

    Above one process each child runs `child_setup`, then `initializer(*initargs)`, then tasks.
    The first task, in task order, whose function raises stops the pool: pending tasks are
    cancelled, every child is terminated, the records it logged are replayed and `rebuilt` of
    its exception is raised. A `KeyboardInterrupt`, or the caller closing the iterator, stops the
    pool the same way. At one process `initializer` and `function` run here, with the root
    logger's handlers replaced by a `Capture` during each call alone, so `captured` works
    unchanged and the log reads the same once a caller replays the records.

    `finished`, when given, is called here with each task's index and value as the task finishes,
    in the order the tasks finish, and before the value is yielded; a task that raises is not
    passed to it.

    Raises:
        Exception: `rebuilt` of the first failing task's exception above one process: a
            `ChildCrash`, the exception's own class among `FAMILIES`' subclasses, or a
            `ChildFailure`. At one process the function's own exception propagates.
    """
    if processes == 1:
        yield from _in_process(function, tasks, initializer, initargs, finished)
        return
    with _Pool(
        processes, mp_context=CONTEXT, initializer=_child, initargs=(initializer, initargs)
    ) as pool:
        futures = cast(
            "list[Future[_Returned[R] | _Raised]]",
            [pool.submit(_call, function, task) for task in tasks],
        )
        pending = dict(zip(futures, range(len(futures)), strict=True))
        complete = False
        try:
            for future in futures:
                while future in pending:
                    _hear(pending, finished)
                outcome = future.result()
                if isinstance(outcome, _Raised):
                    replay(outcome.records)
                    raise rebuilt(outcome.failure)
                yield outcome.value
            complete = True
        finally:
            if not complete:
                pool.stop()


def _hear[R](
    pending: dict[Future[_Returned[R] | _Raised], int],
    finished: Callable[[int, R], object] | None,
) -> None:
    """Wait for a pending task to finish; pass each finished one's value to `finished`, by index.

    Each finished task leaves `pending`, whose values are the tasks' indexes.
    """
    done, _ = wait(pending, return_when=FIRST_COMPLETED)
    for future in sorted(done, key=pending.__getitem__):
        index = pending.pop(future)
        outcome = future.result()
        if finished is not None and isinstance(outcome, _Returned):
            finished(index, outcome.value)
