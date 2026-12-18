"""Worker functions `tests/test_evaluate_workers.py` runs in spawned children, and the guard.

They live in an importable module, since a spawned child imports a worker by name. `guarded`
bounds a spawning test's time and fails it if it leaves a child alive.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import signal
import time
import types
import warnings
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from bko.core.child import THREADS
from bko.evaluate import workers


logger = logging.getLogger("tests.pool")

IMPORT_ENVIRON = {name: os.environ.get(name) for name in THREADS}
"""The thread caps in this process's environment when it imported this module: in a spawned
child, before `workers.child_setup` runs."""


class Alarm(BaseException):
    """A guard's alarm fired."""


def _alarm(signum: int, frame: types.FrameType | None) -> None:
    raise Alarm


@contextmanager
def guarded(seconds: float) -> Generator[None]:
    """Raise `Alarm` if the block runs past `seconds`; then fail if a child is left alive."""
    previous = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert multiprocessing.active_children() == []


MARK = "module"
"""A value the parent may change at run time; a spawned child sees the module's own."""

FLAG_SECONDS = 30.0
"""How long a waiting task waits for its flag file."""


def nothing() -> None:
    """An initializer that does nothing."""


def remember(value: str) -> None:
    """An initializer that keeps `value` in `MARK`."""
    global MARK  # ruff: ignore[global-statement]
    MARK = value


def marked(task: int) -> str:
    """`MARK` as this process holds it."""
    return MARK


def wait_or_flag(task: tuple[int, str, str]) -> int:
    """Return the task's index; `wait` first waits for the flag file, `flag` writes it.

    Raises:
        TimeoutError: If the flag file does not appear in `FLAG_SECONDS`.
    """
    index, flag, role = task
    path = Path(flag)
    if role == "wait":
        deadline = time.monotonic() + FLAG_SECONDS
        while not path.exists():
            if time.monotonic() > deadline:
                msg = f"no flag at {flag}"
                raise TimeoutError(msg)
            time.sleep(0.01)
    elif role == "flag":
        path.write_text("done", encoding="utf-8")
    return index


def die(task: int) -> int:
    """End this process at once, as a crash would, with no result sent back."""
    os._exit(1)


def echo(value: object) -> object:
    """`value`, back across the process boundary."""
    return value


def print_marks(task: int) -> int:
    """Print through `sys.stdout` and write to descriptor 1 directly."""
    print(f"child print {task}", flush=True)  # ruff: ignore[print]
    os.write(1, f"child fd1 {task}\n".encode())
    return task


def log_and_take(task: int) -> tuple[workers.Record, ...]:
    """Log at each level and warn once, then return the records captured."""
    logger.debug("child debugged %d", task)
    logger.info("child informed %d", task)
    logger.warning("child warned %d", task)
    warnings.warn(f"child warning {task}", UserWarning, stacklevel=1)
    return workers.captured()


def log_then_fail(task: int) -> None:
    """Log a line, then raise an `IdentityError`.

    Raises:
        IdentityError: Always.
    """
    from bko.evaluate.errors import IdentityError

    logger.warning("before failing %d", task)
    msg = f"identity broke {task}"
    raise IdentityError(msg)


def fail_at(task: tuple[int, int]) -> int:
    """Return the index unless it is the failing one.

    Raises:
        IdentityError: At the failing index.
    """
    from bko.evaluate.errors import IdentityError

    index, failing = task
    if index == failing:
        msg = f"identity broke {index}"
        raise IdentityError(msg)
    return index


def state(task: int) -> dict[str, object]:
    """What `child_setup` set in this process: descriptors, signals, logging and threads.

    It loads scikit-learn's OpenMP, so the thread pools it reports are not empty.
    """
    import numpy as np
    import sklearn.ensemble  # ruff: ignore[unused-import]  (loads OpenMP)
    from threadpoolctl import threadpool_info

    np.ones(2) @ np.ones(2)
    root = logging.getLogger()
    return {
        "pid": os.getpid(),
        "fd1_is_fd2": os.path.samestat(os.fstat(1), os.fstat(2)),
        "signals": [
            signal.getsignal(signum) == signal.SIG_DFL
            for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        ],
        "environ": {name: os.environ.get(name) for name in THREADS},
        "environ_at_import": IMPORT_ENVIRON,
        "threads": [pool["num_threads"] for pool in threadpool_info()],
        "handlers": [type(handler).__name__ for handler in root.handlers],
        "level": root.level,
        "quiet": [logging.getLogger(name).level for name in workers.QUIET],
        "warnings_logged": warnings.showwarning.__module__ == "logging",
    }


def hidden(task: int) -> None:
    """Raise an exception of a class made here, which the parent never imports.

    Raises:
        EvaluationError: A subclass named in a module the parent never loads, exit code 3.
    """
    from bko.evaluate.errors import EvaluationError

    cls = type("Hidden", (EvaluationError,), {"exit_code": 3, "__module__": "tests._pool_unseen"})
    msg = "a hidden class broke"
    raise cls(msg)


def raised(kind: str) -> Exception:
    """The exception of `kind`, as the code that raises it builds it."""
    import pandas as pd

    from bko.baselines.errors import BaselineError, ShortfallError
    from bko.bkb.errors import BKBError
    from bko.datasets.errors import DatasetError
    from bko.evaluate import parallel_attempts
    from bko.evaluate.errors import EvaluationError, IdentityError, StopRuleError
    from bko.generate import errors as generate_errors

    built: dict[str, Exception] = {
        "EvaluationError": EvaluationError("evaluation broke"),
        "IdentityError": IdentityError("identity broke"),
        "BaselineError": BaselineError("baseline broke"),
        "DatasetError": DatasetError("dataset broke"),
        "GenerationError": generate_errors.GenerationError("generation broke", attempts=3),
        "BKBError": BKBError("bkb broke"),
        "SamplingError": generate_errors.SamplingError("sampling broke"),
        "StopRuleError": StopRuleError("the ceiling fired", "ceiling"),
        "ShortfallError": ShortfallError("strata short", {"a/b/1": 2}, pd.DataFrame()),
        "parallel_attempts.ReplayError": parallel_attempts.ReplayError("stored refusal"),
        "generate.ReplayError": generate_errors.ReplayError("log mismatch"),
        "FileNotFoundError": FileNotFoundError(2, "No such file or directory", "absent.csv"),
        "ValueError": ValueError("a defect"),
    }
    return built[kind]


def failures(kinds: tuple[str, ...]) -> tuple[workers.Failure, ...]:
    """Raise each kind and return its `Failure`, built in this process."""
    return tuple(_caught(kind) for kind in kinds)


def _raise(kind: str) -> None:
    raise raised(kind)


def _caught(kind: str) -> workers.Failure:
    """The `Failure` of `kind`, raised so it carries a traceback."""
    try:
        _raise(kind)
    except Exception as exc:
        return workers.failure(exc)
    msg = f"{kind} did not raise"
    raise AssertionError(msg)
