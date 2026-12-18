"""Worker functions `tests/test_evaluate_privacy_pool.py` runs in spawned children.

They live in an importable module, since a spawned child imports a worker by name. Each wraps
`bko.evaluate.privacy_pool`'s own; a flag file under the directory `FLAGS` names, which a child
inherits through its environment and the parent writes once it has heard a holdout (`FlagOn`),
orders the holdouts' finishing.
"""

from __future__ import annotations

import logging
import os
import re
import time
import warnings
from collections.abc import Callable
from pathlib import Path

from bko.evaluate import distance_kernel, privacy_pool, workers
from bko.evaluate.errors import IdentityError
from bko.evaluate.runtime import RUNTIME


FLAGS = "BKO_TEST_PRIVACY_POOL_FLAGS"
"""The environment variable naming the directory the flag files sit in."""

RAISE = "BKO_TEST_PRIVACY_POOL_RAISE"
"""The environment variable naming the exception `raising` raises at holdout 2."""

FLAG_SECONDS = 30.0
"""How long a waiting holdout waits for its flag file."""

logger = logging.getLogger("tests.privacy_pool")

_HOLDOUT = privacy_pool.holdout
"""The real worker function, held so a wrapper that a test sets in its place can call it."""


def _flag(name: str) -> Path:
    return Path(os.environ[FLAGS]) / name


def _wait(name: str) -> None:
    """Wait for the flag file `name`.

    Raises:
        TimeoutError: If it does not appear in `FLAG_SECONDS`.
    """
    deadline = time.monotonic() + FLAG_SECONDS
    while not _flag(name).exists():
        if time.monotonic() > deadline:
            msg = f"no flag {name}"
            raise TimeoutError(msg)
        time.sleep(0.01)


class FlagOn(logging.Handler):
    """A parent's handler that writes a flag file once it is given a matching record."""

    def __init__(self, pattern: str, flag: Path) -> None:
        """Write `flag` when a record's message matches `pattern` from its start."""
        super().__init__()
        self.pattern = re.compile(pattern)
        self.flag = flag

    def emit(self, record: logging.LogRecord) -> None:
        """Write the flag file if `record` matches."""
        if self.pattern.match(record.getMessage()):
            self.flag.write_text("done", encoding="utf-8")


def first_last(seed: int) -> privacy_pool.Done | privacy_pool.Failed:
    """Holdout `seed`, holdout 0 finishing only once holdout 3 has."""
    if seed == 0:
        _wait("3")
    found = _HOLDOUT(seed)
    if seed == 3:
        _flag("3").write_text("done", encoding="utf-8")
    return found


def _planted(seed: int) -> privacy_pool.Failed:
    logger.warning("planting a failure at %d", seed)
    error = IdentityError(f"planted failure {seed}")
    return privacy_pool.Failed(workers.failure(error), workers.captured(), 0.0)


def two_failures(seed: int) -> privacy_pool.Done | privacy_pool.Failed:
    """Holdout `seed`, holdouts 1 and 3 failing, holdout 3 first."""
    if seed not in {1, 3}:
        return _HOLDOUT(seed)
    if seed == 1:
        _wait("3")
    failed = _planted(seed)
    if seed == 3:
        _flag("3").write_text("done", encoding="utf-8")
    return failed


def last_fails(seed: int) -> privacy_pool.Done | privacy_pool.Failed:
    """Holdout `seed`, holdout 3 failing, 0 finishing only once the parent has heard 3."""
    if seed == 3:
        return _planted(seed)
    if seed == 0:
        _wait("heard")
    return _HOLDOUT(seed)


def _boom(kind: str) -> Callable[..., object]:
    """A stand-in for `privacy_pool.scores_of` that raises `kind`."""

    def boom(*args: object, **kwargs: object) -> object:
        built: dict[str, Exception] = {
            "ValueError": ValueError("a defect"),
            "OSError": FileNotFoundError(2, "No such file or directory", "absent.csv"),
            "IdentityError": IdentityError("identity broke"),
        }
        raise built[kind]

    return boom


def raising(seed: int) -> privacy_pool.Done | privacy_pool.Failed:
    """Holdout `seed`, holdout 2 raising the exception `RAISE` names inside `holdout`."""
    real = privacy_pool.scores_of
    if seed == 2:
        privacy_pool.scores_of = _boom(os.environ[RAISE])  # ty: ignore[invalid-assignment]
    try:
        return _HOLDOUT(seed)
    finally:
        privacy_pool.scores_of = real


def warning(seed: int) -> privacy_pool.Done | privacy_pool.Failed:
    """Holdout `seed`, each holdout warning the same warning from the same line first."""
    warnings.warn("every holdout warns", UserWarning, stacklevel=1)
    return _HOLDOUT(seed)


def spying_initialize(spec: privacy_pool.Spec) -> None:
    """`privacy_pool.initialize`, with each distance kernel call logging its thread count.

    It replaces the kernel's functions for the process's life, so it runs in a spawned child only.
    """
    for name in ("row_minima", "both_minima"):
        real = getattr(distance_kernel, name)

        def spy(*args: object, _real: object = real, _name: str = name, **kwargs: object) -> object:
            logger.info(
                "kernel %s threads=%d runtime=%d",
                _name,
                kwargs["threads"],
                RUNTIME.get().distance_threads,
            )
            return _real(*args, **kwargs)  # ty: ignore[call-non-callable]

        setattr(distance_kernel, name, spy)
    privacy_pool.initialize(spec)
