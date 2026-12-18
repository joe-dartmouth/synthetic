"""One fill attempt as an `Outcome`, and the method arms whose attempts may run in a child.

`bko.evaluate.filling.fill_arm` decides each attempt's fate in one place (`filling._decide`): it
returns the fill, retries with a derived seed, or raises. In this process it calls the runner
inside its own `try`, so an unexpected exception propagates with its traceback; `outcome` gives
the same decision its input when the call ran elsewhere, catching every exception as a
`bko.evaluate.workers.Failure` beside the records the call logged.

A `MethodArm` is a comparison method as an arm. Only a free arm (`free`) has attempts that may
run apart: one over `METHODS` itself, that adds rows and that is not a comparator outside the lock
(`bko.baselines.bench.BENCH`), which fits once per run and draws on demand. A method arm pickles
as its method alone, so only an arm over `METHODS` pickles.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from bko.baselines import bench
from bko.baselines.errors import BaselineError, OutputContractError, ToolError
from bko.baselines.methods import METHODS, Runner, augment
from bko.baselines.request import Method, Request
from bko.evaluate import workers
from bko.evaluate.filling import ReplayError, _call
from bko.evaluate.shortfall import shortfall_kept


if TYPE_CHECKING:
    import pandas as pd

    from bko.baselines.fills import Fill
    from bko.baselines.records import Baseline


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
        baseline = _call(runner, train, request, fill)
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
