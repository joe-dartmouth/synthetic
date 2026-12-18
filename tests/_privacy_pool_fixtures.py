"""Worker functions `tests/test_evaluate_privacy_pool.py` runs in spawned children.

They live in an importable module, since a spawned child imports a worker by name. Each wraps
`bko.evaluate.privacy_pool`'s own; a flag file under the directory `FLAGS` names, which a child
inherits through its environment, orders the holdouts' finishing.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

from bko.evaluate import distance_kernel, privacy_pool, workers
from bko.evaluate.errors import IdentityError
from bko.evaluate.runtime import RUNTIME


FLAGS = "BKO_TEST_PRIVACY_POOL_FLAGS"
"""The environment variable naming the directory the flag files sit in."""

FLAG_SECONDS = 30.0
"""How long a waiting holdout waits for its flag file."""

logger = logging.getLogger("tests.privacy_pool")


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


def first_last(seed: int) -> privacy_pool.Done | privacy_pool.Failed:
    """Holdout `seed`, holdout 0 finishing only once holdout 3 has."""
    if seed == 0:
        _wait("3")
    found = privacy_pool.holdout(seed)
    if seed == 3:
        _flag("3").write_text("done", encoding="utf-8")
    return found


def two_failures(seed: int) -> privacy_pool.Done | privacy_pool.Failed:
    """Holdout `seed`, holdouts 1 and 3 failing, holdout 3 first."""
    if seed not in {1, 3}:
        return privacy_pool.holdout(seed)
    if seed == 1:
        _wait("3")
    logger.warning("planting a failure at %d", seed)
    failed = privacy_pool.Failed(
        workers.failure(IdentityError(f"planted failure {seed}")), workers.captured()
    )
    if seed == 3:
        _flag("3").write_text("done", encoding="utf-8")
    return failed


def spying_initialize(spec: privacy_pool.Spec) -> None:
    """`privacy_pool.initialize`, with each distance kernel call logging its thread count."""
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
