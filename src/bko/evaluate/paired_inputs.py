"""The files `python -m bko.evaluate paired` reads besides a scores CSV, and the checks on them.

`count_series` reads a `contradictions --rows` CSV (`bko.evaluate.added_contradictions`) as
series by kind, or by the sum of kinds; `ratio_from` reads the held-out ratio a counts reading
takes from a scores file of the same run; `joined` reads the `p` values of other invocations'
`paired.csv` files, of any run, for Holm's family; `truth_series` reads a `truth` CSV
(`bko.evaluate.truth`) as series by fidelity measure; `score_series` keys a scores CSV's series
by their text; `pair` and `confidence` check the values of `--pair` and `--confidence`.
`bko.evaluate.paired` holds the reading (ADR `research/paired-contrast-reading`).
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
from pathlib import Path
from typing import Final

from bko.evaluate.added_contradictions import ADDED_COLUMNS, ADDED_KINDS
from bko.evaluate.criteria import held_out_ratio_of, series_of
from bko.evaluate.errors import EvaluationError, ScoresFormatError
from bko.evaluate.scores import Measure, Score, Source, decoded, parse
from bko.evaluate.truth import TRUTH_COLUMNS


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

CONTRAST: Final = ("arm", "against", "source", "measure", "scope")
"""The paired CSV's columns that name a contrast."""

ADDED_SOURCE: Final = str(Source.ADDED)
"""The source a counts or fidelity series is written with: the fill's added rows."""

COUNTS_SCOPE: Final = "all"
"""The scope a counts series is written with."""

FIDELITY_MEASURES: Final = (str(Measure.COLUMN_SHAPES), str(Measure.COLUMN_PAIR_TRENDS))
"""The `truth` measures `--fidelity` reads: those written on rows with an empty `column`."""

TRUTH_SCOPE: Final = "removed-cell"
"""The scope a fidelity series is written with: the run's removed cell."""

RUN_LINE: Final = re.compile(r"\bpaired run=(\S+) input=")
"""The opening line of a `paired.log`, which names its run."""

ROWS_LINE: Final = re.compile(
    r"\bpaired rows=[0-9]+ sha256=([0-9a-f]{64}) .*?(?: against=(\S+))?$", re.MULTILINE
)
"""The closing line of a `paired.log`: the sha256 of the CSV its run wrote and, across two
files, the run the second file is of."""

WHOLE: Final = re.compile(r"[0-9]{1,15}")
"""A count, a fill's size or a holdout: a whole number of at most 15 decimal digits, exact as a
float."""


def check_holdouts(held: Collection[int], holdouts: Sequence[int], run: str) -> None:
    """Refuse `held`, a file's holdouts, unless they are the run's `holdouts`.

    Raises:
        EvaluationError: If they are not.
    """
    missing = sorted(set(holdouts) - set(held))
    extra = sorted(set(held) - set(holdouts))
    if missing or extra:
        msg = (
            f"the file's holdouts are not the run's: missing {missing}, not the run's {extra} "
            f"(run {run!r})"
        )
        raise EvaluationError(msg)


def check_arms(arms: Collection[str], run_arms: Sequence[str], run: str) -> None:
    """Refuse `arms`, a file's arms, unless they are among the run's `run_arms`.

    Raises:
        EvaluationError: If one is not.
    """
    stray = sorted(set(arms) - set(run_arms))
    if stray:
        msg = f"the scores name {stray}, which are not arms of the run {run!r}"
        raise EvaluationError(msg)


def check_kinds(kinds: Sequence[str], args: argparse.Namespace) -> None:
    """Refuse a `--kind` reading's `args` unless they are a counts reading's.

    Raises:
        EvaluationError: If a kind repeats, `--scope` or `--source` is given, `--total` comes
            with one kind, or `--ratio-from` is not given.
    """
    if len(set(kinds)) != len(kinds):
        msg = "a --kind is given twice"
        raise EvaluationError(msg)
    if args.scope is not None or args.source is not None:
        msg = "--kind reads counts of added rows in scope all, so it takes no --scope or --source"
        raise EvaluationError(msg)
    if args.total and len(kinds) < 2:
        msg = "--total reads the sum of two or more kinds"
        raise EvaluationError(msg)
    if args.ratio_from is None:
        msg = "--kind reads counts, which hold no held-out ratio, so it needs --ratio-from"
        raise EvaluationError(msg)


def check_fidelity(fidelities: Sequence[str], args: argparse.Namespace) -> None:
    """Refuse a `--fidelity` reading's `args` unless they are a truth reading's.

    Raises:
        EvaluationError: If a fidelity measure repeats, `--scope`, `--source` or `--total` is
            given, or `--ratio-from` is not.
    """
    if len(set(fidelities)) != len(fidelities):
        msg = "a --fidelity is given twice"
        raise EvaluationError(msg)
    if args.scope is not None or args.source is not None or args.total:
        msg = (
            "--fidelity reads added rows in the removed cell, so it takes no --scope, --source "
            "or --total"
        )
        raise EvaluationError(msg)
    if args.ratio_from is None:
        msg = (
            "--fidelity reads truth scores, which hold no held-out ratio, so it needs --ratio-from"
        )
        raise EvaluationError(msg)


def check_keys(series: Mapping[SeriesKey, object], keys: Sequence[SeriesKey]) -> None:
    """Refuse `keys` unless `series` holds each of them.

    Raises:
        EvaluationError: If it lacks one, named by arm, source, measure and scope.
    """
    for key in keys:
        if key not in series:
            arm, source, measure, scope = key
            msg = (
                f"the file holds no series arm={arm} source={source} measure={measure} "
                f"scope={scope}"
            )
            raise EvaluationError(msg)


def score_series(scores: Sequence[Score]) -> dict[SeriesKey, dict[int, float]]:
    """Each (arm, source, measure, scope)'s score by holdout, keyed by their text."""
    return {
        (key.arm, str(key.source), str(key.measure), str(key.scope)): values
        for key, values in series_of(scores).items()
    }


def count_series(
    text: str, kinds: Sequence[str], *, total: bool
) -> tuple[dict[SeriesKey, dict[int, float]], dict[str, dict[int, int]]]:
    """A `contradictions --rows` CSV's series of `kinds`, and each arm's fill size by holdout.

    Each kind's series is keyed `(arm, "added", kind, "all")`; with `total`, the kinds' sum per
    holdout is one series, its measure the kinds joined by `+`, NaN at a holdout where a kind is
    blank or absent. A blank count is NaN.

    Raises:
        ScoresFormatError: If the text is not CSV (`rows`), the columns are not
            `ADDED_COLUMNS`, a row's width differs, its holdout, size or non-blank count is not a
            whole number (`WHOLE`), its arm is empty, its kind is not one of `ADDED_KINDS`, a
            holdout, arm and kind repeat, or one holdout's fill of an arm has two sizes.
    """
    rows = _rows(text, "the counts")
    if not rows or tuple(rows[0]) != ADDED_COLUMNS:
        msg = f"the counts' columns are {rows[0] if rows else []}, not {list(ADDED_COLUMNS)}"
        raise ScoresFormatError(msg)
    values: dict[tuple[str, str], dict[int, float]] = {}
    sizes: dict[str, dict[int, int]] = {}
    for number, row in enumerate(rows[1:], start=2):
        if len(row) != len(ADDED_COLUMNS):
            msg = f"counts line {number} holds {len(row)} fields, not {len(ADDED_COLUMNS)}"
            raise ScoresFormatError(msg)
        holdout_text, arm, size_text, kind, count_text = row
        if not arm or kind not in ADDED_KINDS:
            msg = f"counts line {number} has an empty arm or a kind not of {list(ADDED_KINDS)}"
            raise ScoresFormatError(msg)
        holdout = _whole(holdout_text, f"counts line {number}")
        size = _whole(size_text, f"counts line {number}")
        held = values.setdefault((arm, kind), {})
        if holdout in held:
            msg = f"counts line {number} repeats holdout {holdout}, arm {arm} and kind {kind}"
            raise ScoresFormatError(msg)
        held[holdout] = (
            math.nan if not count_text else float(_whole(count_text, f"counts line {number}"))
        )
        if sizes.setdefault(arm, {}).setdefault(holdout, size) != size:
            msg = f"counts line {number} gives holdout {holdout}'s fill of {arm} a second size"
            raise ScoresFormatError(msg)
    series: dict[SeriesKey, dict[int, float]] = {}
    if not total:
        for (arm, kind), held in values.items():
            if kind in kinds:
                series[arm, ADDED_SOURCE, kind, COUNTS_SCOPE] = held
        return series, sizes
    for arm, held in sizes.items():
        parts = [values.get((arm, kind)) for kind in kinds]
        if any(part is None for part in parts):
            continue
        series[arm, ADDED_SOURCE, "+".join(kinds), COUNTS_SCOPE] = {
            holdout: sum(part.get(holdout, math.nan) for part in parts if part is not None)
            for holdout in held
        }
    return series, sizes


def truth_series(
    text: str, measures: Sequence[str]
) -> tuple[dict[SeriesKey, dict[int, float]], dict[str, dict[int, int]]]:
    """A `truth` CSV's series of `measures`, and each arm's `rows` by holdout.

    Only rows with an empty `column` are read into series; each measure's series is keyed
    `(arm, "added", measure, "removed-cell")`, and a blank value is NaN. A per-column row is
    checked but not read.

    Raises:
        ScoresFormatError: If the text is not CSV (`rows`), the columns are not `TRUTH_COLUMNS`,
            a row's width differs, its holdout or `rows` is not a whole number (`WHOLE`), its arm
            is empty, its non-blank value is not a finite number, a holdout, arm and measure
            repeat among empty-column rows, or one holdout's arm has two `rows`.
    """
    rows = _rows(text, "the truth file")
    if not rows:
        msg = "the truth file is empty"
        raise ScoresFormatError(msg)
    if tuple(rows[0]) != TRUTH_COLUMNS:
        msg = f"the truth file's columns are {rows[0]}, not {list(TRUTH_COLUMNS)}"
        raise ScoresFormatError(msg)
    series: dict[SeriesKey, dict[int, float]] = {}
    sizes: dict[str, dict[int, int]] = {}
    for number, row in enumerate(rows[1:], start=2):
        if len(row) != len(TRUTH_COLUMNS):
            msg = f"truth line {number} holds {len(row)} fields, not {len(TRUTH_COLUMNS)}"
            raise ScoresFormatError(msg)
        holdout_text, arm, size_text, measure, column, value_text = row
        if not arm:
            msg = f"truth line {number} has an empty arm"
            raise ScoresFormatError(msg)
        holdout = _whole(holdout_text, f"truth line {number}")
        size = _whole(size_text, f"truth line {number}")
        value = _finite(value_text, number)
        if sizes.setdefault(arm, {}).setdefault(holdout, size) != size:
            msg = f"truth line {number} gives holdout {holdout}'s {arm} a second rows"
            raise ScoresFormatError(msg)
        if column or measure not in measures:
            continue
        held = series.setdefault((arm, ADDED_SOURCE, measure, TRUTH_SCOPE), {})
        if holdout in held:
            msg = f"truth line {number} repeats holdout {holdout}, arm {arm} and measure {measure}"
            raise ScoresFormatError(msg)
        held[holdout] = value
    return series, sizes


def _finite(text: str, number: int) -> float:
    """`text`, a value of truth line `number`, as a finite float; blank is NaN.

    Raises:
        ScoresFormatError: If it is not blank and not a finite number.
    """
    if not text:
        return math.nan
    msg = f"truth line {number} holds {text!r}, which is not a finite number"
    try:
        value = float(text)
    except ValueError:
        raise ScoresFormatError(msg) from None
    if not math.isfinite(value):
        raise ScoresFormatError(msg)
    return value


def _rows(text: str, name: str) -> list[list[str]]:
    """`text`'s CSV rows; `name` names the file in the refusal.

    Raises:
        ScoresFormatError: If the reader refuses it, as for a field over its limit.
    """
    try:
        return list(csv.reader(io.StringIO(text)))
    except csv.Error as exc:
        msg = f"{name} cannot be read as CSV: {exc}"
        raise ScoresFormatError(msg) from exc


def _whole(text: str, line: str) -> int:
    """`text` as a whole number, from `line`, which names the file and line in the refusal.

    Raises:
        ScoresFormatError: If it is not one of `WHOLE`'s digits.
    """
    if WHOLE.fullmatch(text) is None:
        msg = f"{line} holds {text!r}, which is not a whole number"
        raise ScoresFormatError(msg)
    return int(text)


def log_sizes(sizes: Mapping[str, Mapping[int, int]], pairs: Sequence[tuple[str, str]]) -> None:
    """Log, per pair of arms, the holdouts both fills hold and those whose sizes differ."""
    for arm, against in pairs:
        ours, theirs = sizes.get(arm, {}), sizes.get(against, {})
        both = sorted(set(ours) & set(theirs))
        logger.info(
            "paired sizes arm=%s against=%s holdouts=%d differing=%d",
            arm,
            against,
            len(both),
            sum(ours[holdout] != theirs[holdout] for holdout in both),
        )


def ratio_from(path: Path, holdouts: Sequence[int], run: str) -> float:
    """The held-out ratio of the scores file at `path`, of the run `run`, logged.

    Raises:
        EvaluationError: If the file's holdouts are not `holdouts` or it holds no held-out ratio.
        ScoresFormatError: As `parse`.
        OSError: If it cannot be read.
    """
    raw = path.read_bytes()
    scores = parse(decoded(raw))
    check_holdouts({score.holdout for score in scores}, holdouts, run)
    ratio = held_out_ratio_of(series_of(scores))
    logger.info("paired ratio=%r path=%s sha256=%s", ratio, path, hashlib.sha256(raw).hexdigest())
    return ratio


def joined(
    paths: Sequence[Path],
    run: str,
    own: Collection[tuple[str, ...]],
    *,
    against: str | None = None,
) -> dict[tuple[str, ...], float]:
    """Each contrast of the `--holm-with` files with its `p`, NaN for a blank one, logged per file.

    A contrast is named by its run, the run its second file is of (none in one file) and
    `CONTRAST`'s values, so the same pair read in one file and across files, or across files
    against two runs, is two contrasts.

    Args:
        paths: The `paired.csv` files.
        run: The run the invocation reads.
        own: The invocation's contrasts, each as `CONTRAST`'s values.
        against: The run the invocation's second file is of; None in one file.

    Raises:
        EvaluationError: If a file has no sibling `.log`, or its log names no run or several, is
            not UTF-8 or closes on another file's sha256, or a contrast of one run is read twice
            across the invocation and the files.
        ScoresFormatError: If a file is not UTF-8 or not CSV, its columns are not
            `PAIRED_COLUMNS`, a row's width differs, or a non-blank `p` is not a number in [0, 1].
        OSError: If a file cannot be read.
    """
    seen = {(run, against or "", *contrast) for contrast in own}
    found: dict[tuple[str, ...], float] = {}
    for path in paths:
        raw = path.read_bytes()
        rows = _rows(decoded(raw), str(path))
        if not rows or tuple(rows[0]) != PAIRED_COLUMNS:
            msg = f"{path}'s columns are {rows[0] if rows else []}, not {list(PAIRED_COLUMNS)}"
            raise ScoresFormatError(msg)
        file_run, file_against = _run_of(path, raw)
        defined = 0
        for row in rows[1:]:
            if len(row) != len(PAIRED_COLUMNS):
                msg = f"{path} holds a row of {len(row)} fields, not {len(PAIRED_COLUMNS)}"
                raise ScoresFormatError(msg)
            fields = dict(zip(PAIRED_COLUMNS, row, strict=True))
            contrast = (file_run, file_against, *(fields[column] for column in CONTRAST))
            if contrast in seen:
                across = f" against run {file_against}" if file_against else ""
                msg = (
                    f"the contrast {' '.join(contrast[2:])} of run {file_run}{across} is read "
                    f"twice; {path} holds it again"
                )
                raise EvaluationError(msg)
            seen.add(contrast)
            found[contrast] = _probability(fields["p"], path) if fields["p"] else math.nan
            defined += bool(fields["p"])
        logger.info(
            "paired holm-with path=%s sha256=%s run=%s defined=%d%s",
            path,
            hashlib.sha256(raw).hexdigest(),
            file_run,
            defined,
            f" against={file_against}" if file_against else "",
        )
    return found


def _probability(text: str, path: Path) -> float:
    """`text`, a `p` of the file at `path`, as a finite number in [0, 1].

    Raises:
        ScoresFormatError: If it is not one.
    """
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0 <= value <= 1:
        msg = f"{path} holds a p that is not a number in [0, 1]: {text!r}"
        raise ScoresFormatError(msg)
    return value


def _run_of(path: Path, raw: bytes) -> tuple[str, str]:
    """The runs `path`'s sibling `.log` names: its run, and its second file's run or "".

    The run is the one `paired run=` line's, and the second file's run the closing line's
    `against=`, absent for a reading in one file.

    Args:
        path: The `paired.csv`.
        raw: The bytes read from `path`; the log's closing line must hold their sha256.

    Raises:
        EvaluationError: If the log is missing, is not UTF-8, names no run or several, has no one
            closing `paired rows=` line, or that line's sha256 is not that of `raw`.
    """
    log = path.with_suffix(".log")
    if not log.is_file():
        msg = f"{path} has no sibling {log.name}, so its run cannot be read"
        raise EvaluationError(msg)
    try:
        text = log.read_text(encoding="utf-8", errors="strict")
    except UnicodeDecodeError as error:
        msg = f"{log} is not UTF-8: {error}"
        raise EvaluationError(msg) from error
    runs = RUN_LINE.findall(text)
    if len(runs) != 1:
        msg = f"{log} holds {len(runs)} `paired run=` lines, not 1"
        raise EvaluationError(msg)
    closing = ROWS_LINE.findall(text)
    if len(closing) != 1:
        msg = f"{log} holds {len(closing)} closing `paired rows=` lines, not 1"
        raise EvaluationError(msg)
    digest = hashlib.sha256(raw).hexdigest()
    sha, against = closing[0]
    if sha != digest:
        msg = f"{log} closes on sha256={sha}, but {path} hashes to {digest}"
        raise EvaluationError(msg)
    return runs[0], against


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
