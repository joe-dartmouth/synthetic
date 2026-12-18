"""Free runners `tests/test_evaluate_parallel_attempts.py` runs as attempts in spawned children.

They live in an importable module, since a spawned child imports a runner by name. A `Scripted`
runner reads its attempt from the request's seed and acts as its script says; flag files in its
folder order attempts across processes and record each attempt's process id.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import signal
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import pandas as pd

from bko.baselines.errors import BaselineError, OutputContractError, ShortfallError
from bko.baselines.fills import CURRENT_FILL
from bko.baselines.methods import augment
from bko.baselines.records import Baseline, derived_seed, number
from bko.baselines.request import Method, Request
from tests._baselines_fixtures import cell_list


logger = logging.getLogger("tests.retry")

FLAG_SECONDS: Final = 60.0
"""How long an attempt waits for another's flag file."""

HANG_SECONDS: Final = 600.0
"""How long a hanging attempt sleeps: past any test's guard."""


def seed_of(first: int, attempt: int) -> int:
    """Attempt `attempt`'s seed, from 1, as `bko.evaluate.filling.attempt_request` derives it."""
    return first if attempt == 1 else derived_seed(first, "attempt", attempt - 1)


@dataclass(frozen=True, slots=True)
class Scripted:
    """A free runner whose attempt `k` acts as `script[k - 1]` says.

    A step is an action, optionally after `wait<k>:`, which waits for attempt `k`'s `done-<k>`
    flag. Every attempt writes `pid-<k>` as it starts and `done-<k>` as it ends, and logs
    `attempt <k> <action>` on `tests.retry`. Actions: `fill` (the method's fill, its params
    naming the `CURRENT_FILL`), `refuse`, `replay`, `short` (a shortfall of the quota stratum with
    the fewest training rows), `contract`, `error` (a `ValueError`), `kill` (SIGKILL itself),
    `hang`, `spawn` (start a child process, join it, then fill) and `interrupt` (a
    `KeyboardInterrupt`).

    Attributes:
        first: The first attempt's seed.
        script: Each attempt's step.
        folder: Where its flag files go.
        method: The method a fill runs, over `tests._evaluate_fixtures.FAST_METHODS` unless
            SMOTE.
    """

    first: int
    script: tuple[str, ...]
    folder: str
    method: Method = Method.SMOTE

    @property
    def free(self) -> bool:
        """Always: its attempts may run in a child."""
        return True

    def attempt(self, request: Request) -> int:
        """The attempt whose seed `request` carries."""
        for attempt in range(1, len(self.script) + 1):
            if seed_of(self.first, attempt) == request.seed:
                return attempt
        msg = f"seed {request.seed} is no attempt's"
        raise AssertionError(msg)

    def __call__(self, train: pd.DataFrame, request: Request) -> Baseline:
        """Act as the script says for the request's attempt."""
        attempt = self.attempt(request)
        folder = Path(self.folder)
        (folder / f"pid-{attempt}").write_text(str(os.getpid()), encoding="utf-8")
        wait, _, action = self.script[attempt - 1].rpartition(":")
        try:
            if wait:
                _wait_for(folder / f"done-{wait.removeprefix('wait')}")
            logger.info("attempt %d %s", attempt, action)
            return self._act(action, train, request)
        finally:
            (folder / f"done-{attempt}").write_text("done", encoding="utf-8")

    def _act(self, action: str, train: pd.DataFrame, request: Request) -> Baseline:
        match action:
            case "fill":
                return self.fill(train, request)
            case "refuse":
                raise BaselineError("past its budget")
            case "replay":
                from bko.evaluate.parallel_attempts import ReplayError

                raise ReplayError("stored refusal")
            case "short":
                return short(self.fill(train, request), train, request)
            case "contract":
                raise OutputContractError("bad rows")
            case "error":
                raise ValueError("a defect")
            case "kill":
                os.kill(os.getpid(), signal.SIGKILL)
            case "hang":
                time.sleep(HANG_SECONDS)
            case "spawn":
                child = multiprocessing.get_context("spawn").Process(target=_nothing)
                child.start()
                child.join()
                return self.fill(train, request)
            case "interrupt":
                raise KeyboardInterrupt
        msg = f"no action {action!r}"
        raise AssertionError(msg)

    def fill(self, train: pd.DataFrame, request: Request) -> Baseline:
        """The method's fill, its params naming the `CURRENT_FILL`."""
        methods = None
        if self.method is not Method.SMOTE:
            from tests._evaluate_fixtures import FAST_METHODS

            methods = FAST_METHODS
        baseline = (
            augment(train, self.method, request)
            if methods is None
            else augment(train, self.method, request, methods=methods)
        )
        return replace(baseline, params={**baseline.params, "fill": repr(CURRENT_FILL.get())})


def short(full: Baseline, train: pd.DataFrame, request: Request) -> Baseline:
    """Raise `full` less every row of the quota stratum with the fewest training rows.

    Raises:
        ShortfallError: Always, holding the rows kept.
    """
    counts = pd.Series(cell_list(train)).value_counts()
    cell = min(request.quota, key=lambda stratum: (counts.get(stratum, 0), str(stratum)))
    strata = cell_list(full.added)
    keep = [stratum != cell for stratum in strata]
    missing = {"/".join(map(str, cell)): request.quota[cell]}
    kept = Baseline(number(full.added.loc[keep]), full.weights, {"short": missing})
    msg = f"short of {missing}"
    raise ShortfallError(msg, missing, kept.added, kept)


def _wait_for(path: Path) -> None:
    deadline = time.monotonic() + FLAG_SECONDS
    while not path.exists():
        if time.monotonic() > deadline:
            msg = f"no flag at {path}"
            raise TimeoutError(msg)
        time.sleep(0.01)


def _nothing() -> None:
    """A child's target that does nothing."""
