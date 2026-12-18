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
import subprocess
import sys
import threading
import time
import warnings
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


WARNINGS: Final = {"warn": ("scripted",), "warnboth": ("scripted", "other")}
"""The warnings a step's leading token has its attempt issue, in order."""


def warn(text: str) -> None:
    """Issue `text` as a `UserWarning` from this one line, in whichever process calls it."""
    warnings.warn(text, UserWarning, stacklevel=1)


def seed_of(first: int, attempt: int) -> int:
    """Attempt `attempt`'s seed, from 1, as `bko.evaluate.filling.attempt_request` derives it."""
    return first if attempt == 1 else derived_seed(first, "attempt", attempt - 1)


@dataclass(frozen=True, slots=True)
class Scripted:
    """A free runner whose attempt `k` acts as `script[k - 1]` says.

    A step is an action after any number of `<flag>:` prefixes, each waiting for the file `flag`
    in its folder, `wait<k>` standing for attempt `k`'s `done-<k>`. A leading `warn:` is no flag:
    the attempt issues the `UserWarning` `scripted` before it acts, and under `warnboth:` the
    warning `other` after it. Every attempt writes
    `pid-<k>` as it starts and `done-<k>` as it ends, and logs `attempt <k> <action>` on
    `tests.retry`. Actions: `fill` (the method's fill, its params naming the `CURRENT_FILL`),
    `refuse`, `replay`, `short` (a shortfall of the quota stratum with the fewest training rows),
    `contract`, `error` (a `ValueError`), `kill` (SIGKILL itself), `exit0` and `exit1` (exit at
    once with that status), `hang`, `spawn` (start a child process, join it, then fill),
    `grandchild` (start a sleeping process, write its id to `grand-<k>`, then hang),
    `interrupt` (a `KeyboardInterrupt`), `term` (SIGTERM its parent, then hang), `unpicklable`
    (a fill whose params do not pickle) and `unloadable` (a fill whose params pickle but do not
    unpickle).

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
        *flags, action = self.script[attempt - 1].split(":")
        texts = WARNINGS.get(flags[0], ()) if flags else ()
        if misplaced := WARNINGS.keys() & flags[1:]:
            msg = f"{sorted(misplaced)} must lead its step"
            raise AssertionError(msg)
        try:
            for flag in flags[1:] if texts else flags:
                waited = f"done-{flag.removeprefix('wait')}" if flag.startswith("wait") else flag
                _wait_for(folder / waited)
            logger.info("attempt %d %s", attempt, action)
            for text in texts:
                warn(text)
            return self._act(action, train, request, attempt)
        finally:
            (folder / f"done-{attempt}").write_text("done", encoding="utf-8")

    def _act(self, action: str, train: pd.DataFrame, request: Request, attempt: int) -> Baseline:
        match action:
            case "fill":
                return self.fill(train, request)
            case "refuse":
                raise BaselineError("past its budget")
            case "replay":
                from bko.evaluate.errors import ReplayError

                raise ReplayError("stored refusal")
            case "short":
                return short(self.fill(train, request), train, request)
            case "contract":
                raise OutputContractError("bad rows")
            case "error":
                raise ValueError("a defect")
            case "spawn":
                child = multiprocessing.get_context("spawn").Process(target=_nothing)
                child.start()
                child.join()
                return self.fill(train, request)
            case "interrupt":
                raise KeyboardInterrupt
            case "kill" | "exit0" | "exit1" | "hang" | "grandchild" | "term":
                self._stall(action, attempt)
            case "unpicklable":
                baseline = self.fill(train, request)
                return replace(baseline, params={**baseline.params, "bad": threading.Lock()})
            case "unloadable":
                baseline = self.fill(train, request)
                return replace(baseline, params={**baseline.params, "bad": Unloadable()})
        msg = f"no action {action!r}"
        raise AssertionError(msg)

    def _stall(self, action: str, attempt: int) -> None:
        """End this process, or hang, as `action` says."""
        match action:
            case "kill":
                os.kill(os.getpid(), signal.SIGKILL)
            case "exit0" | "exit1":
                os._exit(int(action.removeprefix("exit")))
            case "grandchild":
                sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
                (Path(self.folder) / f"grand-{attempt}").write_text(str(sleeper.pid), "utf-8")
            case "term":
                os.kill(os.getppid(), signal.SIGTERM)
        time.sleep(HANG_SECONDS)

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


class Unloadable:
    """An object that pickles but raises as it unpickles."""

    def __reduce__(self) -> tuple[object, tuple[()]]:
        """Unpickle through `_unload`, which raises."""
        return (_unload, ())


def _unload() -> None:
    msg = "this object does not unpickle"
    raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class RefuseHere:
    """A free runner that refuses in the process with id `pid` and fills with SMOTE elsewhere.

    Attributes:
        pid: The process it refuses in: the test's, which runs attempt 1.
    """

    pid: int

    @property
    def free(self) -> bool:
        """Always: its attempts may run in a child."""
        return True

    def __call__(self, train: pd.DataFrame, request: Request) -> Baseline:
        """Refuse here; fill elsewhere."""
        if os.getpid() == self.pid:
            raise BaselineError("refused in the parent")
        return augment(train, Method.SMOTE, request)


@dataclass(frozen=True, slots=True)
class Pickled:
    """`scripted`, which pickles `limit` times in this process, then raises `TypeError`.

    Attributes:
        scripted: The runner it runs.
        limit: The pickles it allows.
        pickles: The pickles made so far, one entry each.
    """

    scripted: Scripted
    limit: int
    pickles: list[int]

    @property
    def free(self) -> bool:
        """Always: its attempts may run in a child."""
        return True

    def __call__(self, train: pd.DataFrame, request: Request) -> Baseline:
        """`scripted`'s attempt."""
        return self.scripted(train, request)

    def __reduce__(self) -> tuple[type[Pickled], tuple[Scripted, int, list[int]]]:
        """Pickle as a fresh copy, or raise once past `limit`.

        Raises:
            TypeError: On each pickle past `limit`.
        """
        self.pickles.append(1)
        if len(self.pickles) > self.limit:
            msg = f"pickle {len(self.pickles)} is past the limit"
            raise TypeError(msg)
        return (Pickled, (self.scripted, self.limit, []))
