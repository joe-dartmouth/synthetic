"""`python -m bko.evaluate paired`: any paired contrast of one run, with p and Holm's adjustment.

`paired` reads a run's scores CSV and writes, per pair of arms and measure, the contrast's mean and
corrected resampled t interval as `compare` reads it (`bko.evaluate.criteria.corrected_interval`,
family 1, at the held-out ratio `held_out_ratio_of` gives), a two-sided p from the same scale, and
Holm's step-down adjusted p over the invocation's defined contrasts and the `p` values of the
`paired.csv` files `--holm-with` names (ADR `research/paired-contrast-reading`). With `--kind`
it reads a `contradictions --rows` CSV instead, by kind or by the sum of kinds, and with
`--fidelity` a `truth` CSV by aggregate fidelity measure, each at the held-out ratio of a scores
file of the same run (`bko.evaluate.paired_inputs`). A holdout where either
value is absent or blank is left out and counted. It writes no verdict and makes no API call.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from scipy.stats import t as student

from bko.evaluate.added_contradictions import ADDED_KINDS
from bko.evaluate.criteria import (
    Interval,
    corrected_interval,
    differing,
    held_out_ratio_of,
    series_of,
)
from bko.evaluate.errors import EvaluationError
from bko.evaluate.named_runs import DEFAULT_RUN
from bko.evaluate.paired_inputs import (
    COUNTS_SCOPE,
    COUNTS_SOURCE,
    FIDELITY_MEASURES,
    PAIRED_COLUMNS,
    TRUTH_SCOPE,
    SeriesKey,
    check_fidelity,
    check_holdouts,
    check_series,
    count_series,
    joined,
    log_sizes,
    ratio_from,
    truth_series,
)
from bko.evaluate.provenance import log_versions
from bko.evaluate.scores import Measure, Scope, Score, Source, decoded, parse


if TYPE_CHECKING:
    from bko.evaluate.context import Context


logger = logging.getLogger("bko.evaluate")

type Mode = Literal["scores", "counts", "truth"]
"""The file a reading reads: a scores, `contradictions --rows` or `truth` CSV."""


@dataclass(frozen=True, slots=True)
class Paired:
    """One paired contrast, `arm` less `against`, with no verdict.

    Attributes:
        arm: The arm whose values are read first.
        against: The arm whose values are subtracted.
        source: The rows the values describe.
        measure: The measure contrasted.
        scope: The test records the values cover.
        interval: The contrast's interval, family 1; None with fewer than 2 defined holdouts.
        holdouts: The holdouts where both values are defined.
        differing: Those of them where the two values differ.
        undefined: The run's holdouts where either value is absent or blank.
        p: The two-sided p; NaN with no interval.
        p_holm: Holm's adjusted p over the family; NaN with no interval.
    """

    arm: str
    against: str
    source: str
    measure: str
    scope: str
    interval: Interval | None
    holdouts: int
    differing: int
    undefined: int
    p: float
    p_holm: float


def two_sided_p(contrast: Sequence[float], *, ratio: float) -> float:
    """The two-sided p of `contrast`'s mean under the corrected resampled t scale.

    It is `2 * sf(|mean| / scale, J - 1)` with `scale` the one `corrected_interval` multiplies,
    so the interval at confidence `1 - p` touches zero. Equal contrasts, and contrasts whose scale
    underflows to 0, give 1.0 when their mean is 0 and 0.0 otherwise.

    Raises:
        EvaluationError: If fewer than 2 contrasts are given, or one is not finite.
    """
    values = np.asarray(contrast, dtype="float64")
    if len(values) < 2 or not np.isfinite(values).all():
        msg = f"a p value needs 2 or more finite contrasts; got {len(values)}"
        raise EvaluationError(msg)
    holdouts = len(values)
    mean = float(values.mean())
    scale = math.sqrt((1 / holdouts + ratio) * float(values.var(ddof=1)))
    if values.min() == values.max() or not scale > 0:
        return 1.0 if mean == 0 else 0.0
    return float(2 * student.sf(abs(mean) / scale, holdouts - 1))


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm's step-down adjusted p values, in the order given.

    The defined values are sorted ascending; the k-th smallest of m is multiplied by m - k + 1,
    capped at 1, and each adjusted value is at least the one before it in that order. A NaN is
    left out of the family and passes through.
    """
    found = [math.nan] * len(p_values)
    defined = sorted((p, index) for index, p in enumerate(p_values) if not math.isnan(p))
    running = 0.0
    for rank, (p, index) in enumerate(defined):
        running = max(running, min(1.0, (len(defined) - rank) * p))
        found[index] = running
    return found


def read(
    series: Mapping[SeriesKey, Mapping[int, float]],
    pairs: Sequence[tuple[SeriesKey, SeriesKey]],
    *,
    holdouts: Collection[int],
    ratio: float,
    confidence: float,
    others: Sequence[float] = (),
) -> list[Paired]:
    """Each pair's contrast over `holdouts`, with its p and Holm's p over the defined ones.

    Args:
        series: Each key's value by holdout.
        pairs: Each contrast's keys, the first less the second.
        holdouts: The run's holdouts.
        ratio: The held-out ratio, n2/n1.
        confidence: The two-sided level of each interval.
        others: The defined p values of other invocations Holm's family holds.

    Raises:
        EvaluationError: If `series` lacks a key of a pair.
    """
    check_series(series, pairs)
    parts = []
    for left, right in pairs:
        ours, theirs = [], []
        for holdout in sorted(holdouts):
            a, b = series[left].get(holdout, math.nan), series[right].get(holdout, math.nan)
            if math.isfinite(a) and math.isfinite(b):
                ours.append(a)
                theirs.append(b)
        contrast = [a - b for a, b in zip(ours, theirs, strict=True)]
        interval, p = None, math.nan
        if len(contrast) >= 2:
            interval = corrected_interval(contrast, ratio=ratio, confidence=confidence, family=1)
            p = two_sided_p(contrast, ratio=ratio)
        parts.append((left, right, interval, len(contrast), differing(ours, theirs), p))
    adjusted = holm([*(part[5] for part in parts), *others])
    return [
        Paired(
            left[0],
            right[0],
            left[1],
            left[2],
            left[3],
            interval,
            defined,
            differ,
            len(holdouts) - defined,
            p,
            p_holm,
        )
        for (left, right, interval, defined, differ, p), p_holm in zip(
            parts, adjusted[: len(parts)], strict=True
        )
    ]


def score_series(scores: Sequence[Score]) -> dict[SeriesKey, dict[int, float]]:
    """Each (arm, source, measure, scope)'s score by holdout, keyed by their text."""
    return {
        (key.arm, str(key.source), str(key.measure), str(key.scope)): values
        for key, values in series_of(scores).items()
    }


def table(found: Sequence[Paired], *, confidence: float) -> str:
    """Write `found` as the paired CSV, in the order given; an undefined cell is empty."""
    rows = [
        (
            f.arm,
            f.against,
            f.source,
            f.measure,
            f.scope,
            confidence,
            math.nan if f.interval is None else f.interval.mean,
            math.nan if f.interval is None else f.interval.low,
            math.nan if f.interval is None else f.interval.high,
            f.holdouts,
            f.differing,
            f.undefined,
            f.p,
            f.p_holm,
        )
        for f in found
    ]
    return pd.DataFrame(rows, columns=list(PAIRED_COLUMNS)).to_csv(index=False, lineterminator="\n")


def run_paired(args: argparse.Namespace, named: Context) -> str:
    """The `paired` command over `named`, the context of the run `args.run`.

    Logs the `versions` line first and the CSV's rows and sha256 last.

    Returns:
        The paired CSV.

    Raises:
        EvaluationError: As `_mode`, if the file's holdouts are not the run's, it lacks a series
            a pair reads or holds no held-out ratio, or as `joined` and `ratio_from`.
        ScoresFormatError: If the file is not a scores CSV, or with `--kind` a counts CSV
            (`count_series`), or with `--fidelity` a truth CSV (`truth_series`), or as `joined`
            and `ratio_from`.
        OSError: If a file cannot be read.
    """
    log_versions()
    mode = _mode(args)
    holdouts = list(named.experiment.holdout_seeds)
    level = named.experiment.confidence if args.confidence is None else args.confidence
    path: Path = args.file
    raw = path.read_bytes()
    series, sizes, scores = _series(args, decoded(raw), holdouts, mode=mode)
    logger.info(
        "paired run=%s input=%s path=%s sha256=%s holdouts=%d confidence=%s",
        args.run,
        mode,
        path,
        hashlib.sha256(raw).hexdigest(),
        len(holdouts),
        level,
    )
    ratio = (
        ratio_from(args.ratio_from, holdouts, args.run)
        if mode != "scores"
        else held_out_ratio_of(series_of(scores))
    )
    pairs = _pairs(args, mode=mode)
    if mode != "scores":
        log_sizes(sizes, args.pairs)
    own = [(left[0], right[0], *left[1:]) for left, right in pairs]
    others = joined(args.holm_with, args.run, own)
    found = read(series, pairs, holdouts=holdouts, ratio=ratio, confidence=level, others=others)
    family = sum(f.interval is not None for f in found) + len(others)
    for f in found:
        _log(f, family=family)
    out = table(found, confidence=level)
    logger.info(
        "paired rows=%d sha256=%s family=%d undefined=%d",
        len(found),
        hashlib.sha256(out.encode()).hexdigest(),
        family,
        sum(f.interval is None for f in found),
    )
    return out


def _series(
    args: argparse.Namespace, text: str, holdouts: Sequence[int], *, mode: Mode
) -> tuple[dict[SeriesKey, dict[int, float]], dict[str, dict[int, int]], list[Score]]:
    """The file's series, its sizes (counts, truth) and its scores (scores), holdouts checked.

    Raises:
        EvaluationError: If the file's holdouts are not the run's.
        ScoresFormatError: As `count_series` for counts, `truth_series` for truth, else `parse`.
    """
    if mode != "scores":
        series, sizes = (
            count_series(text, args.kinds, total=args.total)
            if mode == "counts"
            else truth_series(text, args.fidelities)
        )
        check_holdouts({h for held in sizes.values() for h in held}, holdouts, args.run)
        return series, sizes, []
    scores = parse(text)
    check_holdouts({score.holdout for score in scores}, holdouts, args.run)
    return score_series(scores), {}, scores


def _pairs(args: argparse.Namespace, *, mode: Mode) -> list[tuple[SeriesKey, SeriesKey]]:
    """Each contrast's keys, each pair's in turn, its measures or kinds in the order given."""
    if mode == "counts":
        measures = ["+".join(args.kinds)] if args.total else list(args.kinds)
        source, scope = COUNTS_SOURCE, COUNTS_SCOPE
    elif mode == "truth":
        measures, source, scope = list(args.fidelities), COUNTS_SOURCE, TRUTH_SCOPE
    else:
        measures = [str(measure) for measure in args.measures]
        source, scope = str(args.source or Source.AUGMENTED), str(args.scope)
    return [
        ((arm, source, measure, scope), (against, source, measure, scope))
        for arm, against in args.pairs
        for measure in measures
    ]


def _mode(args: argparse.Namespace) -> Mode:
    """Whether `args` read scores (`--measure`), counts (`--kind`) or truth (`--fidelity`).

    Raises:
        EvaluationError: If a pair names one arm twice, a pair, measure, kind or fidelity
            measure repeats, `--measure` comes without `--scope` or with `--ratio-from` or
            `--total`, `--kind` comes with `--scope` or `--source`, without `--ratio-from`, or
            with `--total` and one kind, or as `check_fidelity`.
    """
    for arm, against in args.pairs:
        if arm == against:
            msg = f"the pair {arm}:{against} names one arm twice"
            raise EvaluationError(msg)
    if len(set(args.pairs)) != len(args.pairs):
        msg = "a --pair is given twice"
        raise EvaluationError(msg)
    if args.measures is not None:
        if len(set(args.measures)) != len(args.measures):
            msg = "a --measure is given twice"
            raise EvaluationError(msg)
        if args.scope is None:
            msg = "--measure reads its scores in one scope, so it needs --scope"
            raise EvaluationError(msg)
        if args.ratio_from is not None or args.total:
            msg = "--ratio-from and --total read counts, so they need --kind, not --measure"
            raise EvaluationError(msg)
        return "scores"
    if args.fidelities is not None:
        check_fidelity(args.fidelities, args)
        return "truth"
    if len(set(args.kinds)) != len(args.kinds):
        msg = "a --kind is given twice"
        raise EvaluationError(msg)
    if args.scope is not None or args.source is not None:
        msg = "--kind reads counts of added rows in scope all, so it takes no --scope or --source"
        raise EvaluationError(msg)
    if args.total and len(args.kinds) < 2:
        msg = "--total reads the sum of two or more kinds"
        raise EvaluationError(msg)
    if args.ratio_from is None:
        msg = "--kind reads counts, which hold no held-out ratio, so it needs --ratio-from"
        raise EvaluationError(msg)
    return "counts"


def _log(f: Paired, *, family: int) -> None:
    """Log one contrast's line, or its skip line when it has no interval."""
    if f.interval is None:
        logger.info(
            "paired skip arm=%s against=%s source=%s measure=%s scope=%s reason=undefined "
            "defined=%d total=%d",
            f.arm,
            f.against,
            f.source,
            f.measure,
            f.scope,
            f.holdouts,
            f.holdouts + f.undefined,
        )
        return
    logger.info(
        "paired arm=%s against=%s source=%s measure=%s scope=%s mean=%.6f low=%.6f high=%.6f "
        "holdouts=%d differing=%d undefined=%d p=%.6g p_holm=%.6g family=%d",
        f.arm,
        f.against,
        f.source,
        f.measure,
        f.scope,
        f.interval.mean,
        f.interval.low,
        f.interval.high,
        f.holdouts,
        f.differing,
        f.undefined,
        f.p,
        f.p_holm,
        family,
    )


def pair(text: str) -> tuple[str, str]:
    """`--pair`'s value: two non-empty arm names, `ARM:AGAINST`."""
    parts = text.split(":")
    if len(parts) != 2 or not all(parts):
        msg = f"a pair is ARM:AGAINST, two arm names, not {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return parts[0], parts[1]


def confidence(text: str) -> float:
    """`--confidence`'s value: a two-sided level strictly between 0 and 1."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0 < value < 1:
        msg = f"the confidence must lie strictly between 0 and 1, not {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return value


def add_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the `paired` subcommand to `commands`."""
    reading = commands.add_parser(
        "paired", help="read any pair's contrast of a run's scores, with p and Holm's p"
    )
    reading.add_argument("run", nargs="?", default=DEFAULT_RUN, help="the named run; default: e1")
    reading.add_argument(
        "file",
        type=Path,
        help="a CSV that `score` or `merge` wrote, with --kind one that "
        "`contradictions --rows` wrote, or with --fidelity one that `truth` wrote",
    )
    reading.add_argument(
        "--pair",
        dest="pairs",
        type=pair,
        action="append",
        required=True,
        metavar="ARM:AGAINST",
        help="the arm read and the arm subtracted; repeat for more pairs",
    )
    reading_of = reading.add_mutually_exclusive_group(required=True)
    reading_of.add_argument(
        "--measure",
        dest="measures",
        type=Measure,
        action="append",
        help="a measure of the scores; repeat for more",
    )
    reading_of.add_argument(
        "--kind",
        dest="kinds",
        choices=ADDED_KINDS,
        action="append",
        help="a kind of a contradictions --rows CSV, read in place of scores; repeat for more",
    )
    reading_of.add_argument(
        "--fidelity",
        dest="fidelities",
        choices=FIDELITY_MEASURES,
        action="append",
        help="an aggregate measure of a truth CSV, read in place of scores; repeat for more",
    )
    reading.add_argument(
        "--total", action="store_true", help="with --kind: read the kinds' sum as one series"
    )
    reading.add_argument(
        "--ratio-from",
        dest="ratio_from",
        type=Path,
        default=None,
        metavar="SCORES",
        help="with --kind or --fidelity: the run's scores file, whose held-out ratio is used",
    )
    reading.add_argument(
        "--scope", type=Scope, default=None, help="with --measure: the scores' scope"
    )
    reading.add_argument(
        "--source", type=Source, default=None, help="the scores' source; default: augmented"
    )
    reading.add_argument(
        "--confidence",
        type=confidence,
        default=None,
        help="the intervals' two-sided level; default: the run's",
    )
    reading.add_argument(
        "--holm-with",
        dest="holm_with",
        type=Path,
        action="append",
        default=[],
        metavar="PAIRED_CSV",
        help="another reading's paired.csv, of any run, joined to Holm's family; repeatable",
    )
