"""Holm's step-down adjustment over a family of p values, absent contrasts included.

`holm` adjusts the values given, and with `size` it reads them as part of a larger family whose
absent members sit at p = 1, so a contrast that was registered and never ran cannot shrink the
family (ADR `research/paired-contrast-reading`). `bko.evaluate.paired` reads it through
`sized_holm`, which logs the size.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

from bko.evaluate.errors import EvaluationError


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
    """`holm` for the `paired` command, logging a `--holm-size` beside the defined count.

    Raises:
        EvaluationError: If `size` is below the count of defined values.
    """
    try:
        found = holm(p_values, size=size)
    except ValueError as exc:
        raise EvaluationError(str(exc)) from exc
    if size is not None:
        defined = sum(not math.isnan(p) for p in p_values)
        logger.info("paired holm-size size=%d defined=%d", size, defined)
    return found
