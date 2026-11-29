"""`python -m bko.evaluate paired`: any paired contrast of one run, with p and Holm's adjustment.

`paired` reads a run's scores CSV and writes, per pair of arms and measure, the contrast's mean and
corrected resampled t interval as `compare` reads it (`bko.evaluate.criteria.corrected_interval`,
family 1, at the held-out ratio `held_out_ratio_of` gives), a two-sided p from the same scale, and
Holm's step-down adjusted p over the invocation's defined contrasts and the `p` values of the
`paired.csv` files `--holm-with` names (ADR `research/paired-contrast-reading`). A holdout where
either value is absent or blank is left out and counted. It writes no verdict and makes no API
call.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import logging
import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import starmap
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import pandas as pd
from scipy.stats import t as student

from bko.evaluate.criteria import Interval, corrected_interval, held_out_ratio_of, series_of
from bko.evaluate.errors import EvaluationError, ScoresFormatError
from bko.evaluate.named_runs import DEFAULT_RUN
from bko.evaluate.provenance import log_versions
from bko.evaluate.scores import Measure, Scope, Score, Source, decoded, parse


if TYPE_CHECKING:
    from bko.evaluate.context import Context


logger = logging.getLogger("bko.evaluate")

type SeriesKey = tuple[str, str, str, str]
"""One series of values across holdouts: arm, source, measure and scope."""

PAIRED_COLUMNS: Final = (
    "arm",
    "against",
    "source",
    "measure",
    "scope",
    "confidence",
    "mean",
    "low",
    "high",
    "holdouts",
    "differing",
    "undefined",
    "p",
    "p_holm",
)
"""The paired CSV's columns, in order."""

RUN_LINE: Final = re.compile(r"\bpaired run=(\S+) input=")
"""The opening line of a `paired.log`, which names its run."""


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
    so the interval at confidence `1 - p` touches zero. Equal contrasts, whose scale is 0 but for
    rounding, give 1.0 when they are 0 and 0.0 otherwise.

    Raises:
        EvaluationError: If fewer than 2 contrasts are given, or one is not finite.
    """
    values = np.asarray(contrast, dtype="float64")
    if len(values) < 2 or not np.isfinite(values).all():
        msg = f"a p value needs 2 or more finite contrasts; got {len(values)}"
        raise EvaluationError(msg)
    if values.min() == values.max():
        return 1.0 if values[0] == 0 else 0.0
    holdouts = len(values)
    mean = float(values.mean())
    scale = math.sqrt((1 / holdouts + ratio) * float(values.var(ddof=1)))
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
    joined: Sequence[float] = (),
) -> list[Paired]:
    """Each pair's contrast over `holdouts`, with its p and Holm's p over the defined ones.

    Args:
        series: Each key's value by holdout.
        pairs: Each contrast's keys, the first less the second.
        holdouts: The run's holdouts.
        ratio: The held-out ratio, n2/n1.
        confidence: The two-sided level of each interval.
        joined: The defined p values of other invocations Holm's family holds.

    Raises:
        EvaluationError: If `series` lacks a key of a pair.
    """
    for pair in pairs:
        for key in pair:
            if key not in series:
                arm, source, measure, scope = key
                msg = (
                    f"the file holds no series arm={arm} source={source} measure={measure} "
                    f"scope={scope}"
                )
                raise EvaluationError(msg)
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
        differing = sum(a != b for a, b in zip(ours, theirs, strict=True))
        parts.append((left, right, interval, len(contrast), differing, p))
    adjusted = holm([*(part[5] for part in parts), *joined])
    return [
        Paired(
            left[0],
            right[0],
            left[1],
            left[2],
            left[3],
            interval,
            defined,
            differing,
            len(holdouts) - defined,
            p,
            p_holm,
        )
        for (left, right, interval, defined, differing, p), p_holm in zip(
            parts, adjusted, strict=False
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
        EvaluationError: If a pair names one arm twice, a pair or measure repeats, `--measure`
            comes without `--scope`, the file's holdouts are not the run's, it lacks a series a
            pair reads or holds no held-out ratio, or a `--holm-with` file has no sibling log,
            is another run's or repeats a contrast.
        ScoresFormatError: If the file is not a scores CSV, or a `--holm-with` file's columns are
            not `PAIRED_COLUMNS` or its `p` is not a number.
        OSError: If a file cannot be read.
    """
    log_versions()
    _check_usage(args)
    experiment = named.experiment
    confidence = experiment.confidence if args.confidence is None else args.confidence
    path: Path = args.file
    raw = path.read_bytes()
    scores = parse(decoded(raw))
    holdouts = list(experiment.holdout_seeds)
    _check_holdouts({score.holdout for score in scores}, holdouts, args.run)
    logger.info(
        "paired run=%s input=%s path=%s sha256=%s holdouts=%d confidence=%s",
        args.run,
        "scores",
        path,
        hashlib.sha256(raw).hexdigest(),
        len(holdouts),
        confidence,
    )
    ratio = held_out_ratio_of(series_of(scores))
    source = str(args.source or Source.AUGMENTED)
    pairs = [
        (
            (arm, source, str(measure), str(args.scope)),
            (against, source, str(measure), str(args.scope)),
        )
        for arm, against in args.pairs
        for measure in args.measures
    ]
    joined = _joined(args.holm_with, args.run, list(starmap(_contrast, pairs)))
    found = read(
        score_series(scores),
        pairs,
        holdouts=holdouts,
        ratio=ratio,
        confidence=confidence,
        joined=joined,
    )
    family = sum(f.interval is not None for f in found) + len(joined)
    for f in found:
        _log(f, family=family)
    out = table(found, confidence=confidence)
    logger.info(
        "paired rows=%d sha256=%s family=%d undefined=%d",
        len(found),
        hashlib.sha256(out.encode()).hexdigest(),
        family,
        sum(f.interval is None for f in found),
    )
    return out


def _check_usage(args: argparse.Namespace) -> None:
    """Refuse a pair naming one arm twice, a repeated pair or measure, or a measure with no scope.

    Raises:
        EvaluationError: If one holds.
    """
    for arm, against in args.pairs:
        if arm == against:
            msg = f"the pair {arm}:{against} names one arm twice"
            raise EvaluationError(msg)
    if len(set(args.pairs)) != len(args.pairs):
        msg = "a --pair is given twice"
        raise EvaluationError(msg)
    if len(set(args.measures)) != len(args.measures):
        msg = "a --measure is given twice"
        raise EvaluationError(msg)
    if args.scope is None:
        msg = "--measure reads its scores in one scope, so it needs --scope"
        raise EvaluationError(msg)


def _check_holdouts(held: Collection[int], holdouts: Sequence[int], run: str) -> None:
    """Refuse `held` unless it is the run's `holdouts`.

    Raises:
        EvaluationError: If it is not.
    """
    missing = sorted(set(holdouts) - set(held))
    extra = sorted(set(held) - set(holdouts))
    if missing or extra:
        msg = (
            f"the file's holdouts are not the run's: missing {missing}, not the run's {extra} "
            f"(run {run!r})"
        )
        raise EvaluationError(msg)


def _contrast(left: SeriesKey, right: SeriesKey) -> tuple[str, ...]:
    """A contrast's identity: arm, against, source, measure and scope."""
    return (left[0], right[0], *left[1:])


def _joined(paths: Sequence[Path], run: str, own: Sequence[tuple[str, ...]]) -> list[float]:
    """The defined `p` values of each `--holm-with` file, logged per file.

    Raises:
        EvaluationError: If a file has no sibling `.log`, its log names no run or another run, or
            a contrast is read twice across the invocation and the files.
        ScoresFormatError: If a file's columns are not `PAIRED_COLUMNS`, a row's width differs,
            or a `p` is not a number.
        OSError: If a file cannot be read.
    """
    seen = set(own)
    found: list[float] = []
    for path in paths:
        raw = path.read_bytes()
        rows = list(csv.reader(io.StringIO(decoded(raw))))
        if not rows or tuple(rows[0]) != PAIRED_COLUMNS:
            msg = f"{path}'s columns are {rows[0] if rows else []}, not {list(PAIRED_COLUMNS)}"
            raise ScoresFormatError(msg)
        _check_run(path, run)
        defined = 0
        for row in rows[1:]:
            if len(row) != len(PAIRED_COLUMNS):
                msg = f"{path} holds a row of {len(row)} fields, not {len(PAIRED_COLUMNS)}"
                raise ScoresFormatError(msg)
            fields = dict(zip(PAIRED_COLUMNS, row, strict=True))
            contrast = tuple(fields[c] for c in ("arm", "against", "source", "measure", "scope"))
            if contrast in seen:
                msg = f"the contrast {' '.join(contrast)} is read twice; {path} holds it again"
                raise EvaluationError(msg)
            seen.add(contrast)
            if not fields["p"]:
                continue
            try:
                p = float(fields["p"])
            except ValueError as exc:
                msg = f"{path} holds a p that is not a number: {fields['p']!r}"
                raise ScoresFormatError(msg) from exc
            found.append(p)
            defined += 1
        logger.info(
            "paired holm-with path=%s sha256=%s defined=%d",
            path,
            hashlib.sha256(raw).hexdigest(),
            defined,
        )
    return found


def _check_run(path: Path, run: str) -> None:
    """Refuse `path` unless its sibling `.log` opens one `paired` reading of the run `run`.

    Raises:
        EvaluationError: If the log is missing, names no run or several, or names another run.
    """
    log = path.with_suffix(".log")
    if not log.is_file():
        msg = f"{path} has no sibling {log.name}, so its run cannot be checked"
        raise EvaluationError(msg)
    runs = RUN_LINE.findall(log.read_text(encoding="utf-8", errors="replace"))
    if len(runs) != 1:
        msg = f"{log} holds {len(runs)} `paired run=` lines, not 1"
        raise EvaluationError(msg)
    if runs[0] != run:
        msg = f"{path} is the run {runs[0]}'s reading, not {run}'s"
        raise EvaluationError(msg)


def _log(f: Paired, *, family: int) -> None:
    """Log one contrast's line, or its skip line when it has no interval."""
    if f.interval is None:
        logger.info(
            "paired skip arm=%s against=%s source=%s measure=%s scope=%s reason=undefined "
            "defined=%d holdouts=%d",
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
    reading.add_argument("file", type=Path, help="a CSV that `score` or `merge` wrote")
    reading.add_argument(
        "--pair",
        dest="pairs",
        type=pair,
        action="append",
        required=True,
        metavar="ARM:AGAINST",
        help="the arm read and the arm subtracted; repeat for more pairs",
    )
    reading.add_argument(
        "--measure",
        dest="measures",
        type=Measure,
        action="append",
        required=True,
        help="a measure of the scores; repeat for more",
    )
    reading.add_argument("--scope", type=Scope, default=None, help="the scores' scope")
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
        help="another reading's paired.csv of the same run, joined to Holm's family; repeatable",
    )
