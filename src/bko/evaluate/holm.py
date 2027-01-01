"""Holm's step-down adjustment over a family of p values, absent contrasts included.

`holm` adjusts the values given, and with `size` it reads them as part of a larger family whose
absent members sit at p = 1, so a contrast that was registered and never ran cannot shrink the
family (ADR `research/paired-contrast-reading`). `bko.evaluate.paired` reads it through
`sized_holm`, which logs the size. `--holm-family` names a registered family of
`bko.evaluate.runs_confirmatory.HOLM`: `family_of` refuses a contrast that is no member of it, and
`log_family` names the members that are absent or undefined.
"""

from __future__ import annotations

import argparse
import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from bko.evaluate.errors import EvaluationError
from bko.evaluate.runs_confirmatory import HOLM
from bko.evaluate.runtime import count


logger = logging.getLogger("bko.evaluate")


def holm(p_values: Sequence[float], *, size: int | None = None) -> list[float]:
    """Holm's step-down adjusted p values, in the order given.

    The defined values are sorted ascending; the k-th smallest of m is multiplied by m - k + 1,
    capped at 1, and each adjusted value is at least the one before it in that order. A NaN is
    left out of the family and passes through.

    Args:
        p_values: The family's p values; NaN for an undefined one.
        size: The family's size m, its absent members at p = 1; the count of defined values when
            None.

    Raises:
        ValueError: If `size` is below the count of defined values.
    """
    found = [math.nan] * len(p_values)
    defined = sorted((p, index) for index, p in enumerate(p_values) if not math.isnan(p))
    members = len(defined) if size is None else size
    if members < len(defined):
        msg = f"holm size {members} is below the {len(defined)} defined p values of the family"
        raise ValueError(msg)
    running = 0.0
    for rank, (p, index) in enumerate(defined):
        running = max(running, min(1.0, (members - rank) * p))
        found[index] = running
    return found


def sized_holm(p_values: Sequence[float], *, size: int | None) -> list[float]:
    """`holm` for the `paired` command, logging the size in use beside the defined count.

    Raises:
        EvaluationError: If `size` is below the count of defined values, or too large to convert
            to a float.
    """
    defined = sum(not math.isnan(p) for p in p_values)
    members = defined if size is None else size
    if members < defined:
        msg = (
            f"--holm-size {members} is below the {defined} defined p values, those of the "
            "--holm-with files included"
        )
        raise EvaluationError(msg)
    try:
        float(members)
    except OverflowError as exc:
        msg = "--holm-size is too large to convert to a float"
        raise EvaluationError(msg) from exc
    logger.info("paired holm-size size=%d defined=%d", members, defined)
    return holm(p_values, size=members)


@dataclass(frozen=True, slots=True)
class Family:
    """What Holm's correction covers beside the invocation's own contrasts.

    Attributes:
        name: `--holm-family`'s family, or None.
        size: The family's size; the defined count when None.
        others: The p value of each contrast of the `--holm-with` files, NaN for an undefined one,
            as `bko.evaluate.paired_inputs.joined` keys it: its run, its second file's run or "",
            its two arms, then the rest.
    """

    name: str | None
    size: int | None
    others: Mapping[tuple[str, ...], float]

    @property
    def defined(self) -> int:
        """How many of `others` are defined."""
        return sum(not math.isnan(p) for p in self.others.values())


def family_of(
    args: argparse.Namespace,
    own: Iterable[tuple[str, ...]],
    others: Mapping[tuple[str, ...], float],
) -> Family:
    """The family of `--holm-family` or `--holm-size`, or of the defined contrasts for neither.

    Args:
        args: The `paired` arguments.
        own: The invocation's contrasts, each opening with its arm and the arm subtracted.
        others: As `Family.others`.

    Raises:
        EvaluationError: If a contrast is no member of `--holm-family`'s family, which one read
            across two runs never is, or a member is given twice, such as in two measures.
    """
    name: str | None = args.holm_family
    if name is None:
        return Family(None, args.holm_size, others)
    seen: set[tuple[str, ...]] = set()
    for run, other, arm, against, *_ in (
        *((args.run, args.against_run or "", *contrast) for contrast in own),
        *others,
    ):
        member = (run, arm, against)
        if other or member not in HOLM[name]:
            across = f" against run {other}" if other else ""
            msg = f"the contrast {':'.join(member)}{across} is no member of the Holm family {name}"
            raise EvaluationError(msg)
        if member in seen:
            msg = f"the contrast {':'.join(member)} of the Holm family {name} is given twice"
            raise EvaluationError(msg)
        seen.add(member)
    return Family(name, len(HOLM[name]), others)


def log_family(family: Family, run: str, own: Iterable[tuple[str, str, float]]) -> None:
    """Log a `--holm-family`, its size and the members that count at p = 1; nothing without one.

    Args:
        family: The family, each of its contrasts a member.
        run: The invocation's run.
        own: Each of the invocation's contrasts as its two arms and its p, NaN when undefined.
    """
    if family.name is None:
        return
    given = {(key[0], *key[2:4]): p for key, p in family.others.items()}
    given |= {(run, arm, against): p for arm, against, p in own}
    members = HOLM[family.name]
    absent = [":".join(member) for member in members if member not in given]
    undefined = [":".join(member) for member in members if math.isnan(given.get(member, 0.0))]
    logger.info(
        "paired holm-family name=%s size=%d defined=%d absent=%s undefined=%s",
        family.name,
        len(members),
        len(members) - len(absent) - len(undefined),
        ",".join(absent) or "none",
        ",".join(undefined) or "none",
    )


def add_holm_arguments(reading: argparse.ArgumentParser) -> None:
    """Add `--holm-with`, and `--holm-size` or `--holm-family`, to `paired`'s parser."""
    reading.add_argument(
        "--holm-with",
        dest="holm_with",
        type=Path,
        action="append",
        default=[],
        metavar="PAIRED_CSV",
        help="another reading's paired.csv, of any run, joined to Holm's family; repeatable",
    )
    sizing = reading.add_mutually_exclusive_group()
    sizing.add_argument(
        "--holm-family",
        dest="holm_family",
        choices=tuple(HOLM),
        default=None,
        metavar="NAME",
        help="the registered family, which every contrast given must belong to; its size is "
        f"Holm's, its absent contrasts at p = 1; one of {', '.join(HOLM)}",
    )
    sizing.add_argument(
        "--holm-size",
        dest="holm_size",
        type=count,
        default=None,
        metavar="N",
        help="the family's size, its absent contrasts at p = 1; default: the defined ones",
    )
