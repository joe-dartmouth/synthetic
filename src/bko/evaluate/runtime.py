"""Runtime settings: how a command spends the machine, never what it writes.

A setting here changes no byte of a CSV or a fill, so it is logged on a `runtime` line of its own,
which `merge` does not compare, beside the `versions` line rather than on the `data`, `versions`
or `experiment` lines. `main` sets `RUNTIME` once from the command's flags (`from_args`) for the
command's whole run; a command without a flag reads its field's default. `docs/DEVELOPMENT.md`
holds the line's sentence.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import logging
from collections.abc import Generator
from contextvars import ContextVar
from typing import Final

from bko.evaluate.distance_kernel import BLOCK


logger = logging.getLogger("bko.evaluate")


@dataclasses.dataclass(frozen=True, slots=True)
class Runtime:
    """The settings in effect for one command.

    Attributes:
        distance_threads: The threads the record-distance kernel runs its row blocks on.
        forest_threads: The joblib threads the panel's random forest and extra trees fit on;
            each predicts on one.
        processes: The worker processes `privacy` reads holdouts in; above 1 each worker's
            distance kernel runs at one thread.
        parallel_attempts: The attempts of a free arm's fill that `score` runs at once, each
            after the first in a process of its own (`bko.evaluate.parallel_attempts`).
    """

    distance_threads: int = 1
    forest_threads: int = 1
    processes: int = 1
    parallel_attempts: int = 1


DEFAULTS: Final = Runtime()
"""Every field at its default: what a command reads when given no flag."""

RUNTIME: Final[ContextVar[Runtime]] = ContextVar("RUNTIME", default=DEFAULTS)
"""The settings of the command running now; `DEFAULTS` outside `running`."""

_HELP: Final = {
    "distance_threads": (
        "the threads the record-distance kernel runs on, one in each worker of privacy above one"
        f" process; default: {DEFAULTS.distance_threads}"
    ),
    "forest_threads": (
        f"the threads the panel's forests fit on; default: {DEFAULTS.forest_threads}"
    ),
    "processes": (
        "the worker processes the holdouts are read in, each running the distance kernel at one"
        f" thread above 1; default: {DEFAULTS.processes}"
    ),
    "parallel_attempts": (
        "the attempts of a free arm's fill run at once, above 1 the first in this process and"
        f" each later one in a process of its own; default: {DEFAULTS.parallel_attempts}"
    ),
}


def count(text: str) -> int:
    """A count of at least 1, as argparse reads one.

    Raises:
        argparse.ArgumentTypeError: If `text` is not an integer of at least 1.
    """
    try:
        value = int(text)
    except ValueError:
        msg = f"not a whole number: {text!r}"
        raise argparse.ArgumentTypeError(msg) from None
    if value < 1:
        msg = f"must be at least 1, not {value}"
        raise argparse.ArgumentTypeError(msg)
    return value


def add_arguments(parser: argparse.ArgumentParser, *fields: str) -> None:
    """Add one `--<field-with-dashes> N` flag per name of `fields`, defaulting to the field's."""
    for name in fields:
        parser.add_argument(
            f"--{name.replace('_', '-')}",
            dest=name,
            type=count,
            default=getattr(DEFAULTS, name),
            metavar="N",
            help=_HELP[name],
        )


def from_args(args: argparse.Namespace) -> Runtime:
    """The settings `args` names, each field it lacks or holds as None at its default.

    `launch` and `supervise` hold `parallel_attempts` as None unless given, to forward it.
    """
    given = {field.name: getattr(args, field.name, None) for field in dataclasses.fields(Runtime)}
    return Runtime(**{name: value for name, value in given.items() if value is not None})


@contextlib.contextmanager
def running(runtime: Runtime) -> Generator[None]:
    """Hold `runtime` in `RUNTIME` for the block, restoring the settings before it after."""
    token = RUNTIME.set(runtime)
    try:
        yield
    finally:
        RUNTIME.reset(token)


def log_runtime() -> None:
    """Log the settings in effect at INFO.

    The line is
    `runtime distance_threads=%d block=%d forest_threads=%d processes=%d parallel_attempts=%d`.
    """
    settings = RUNTIME.get()
    logger.info(
        "runtime distance_threads=%d block=%d forest_threads=%d processes=%d parallel_attempts=%d",
        settings.distance_threads,
        BLOCK,
        settings.forest_threads,
        settings.processes,
        settings.parallel_attempts,
    )
