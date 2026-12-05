"""`python -m bko.evaluate means`: each arm's mean of any measure, scope and source of its scores.

`means` reads a run's scores CSV and writes, per arm, source, measure and scope the file holds, the
mean and the sample standard deviation over the holdouts whose value is defined, with the defined
and the blank holdouts counted. It is a description: it writes no verdict and makes no API call.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import statistics
from collections.abc import Sequence
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import pandas as pd

from bko.evaluate.errors import EvaluationError
from bko.evaluate.paired_inputs import check_holdouts
from bko.evaluate.provenance import log_versions
from bko.evaluate.scores import Measure, Scope, Score, Source, decoded, parse


if TYPE_CHECKING:
    from bko.evaluate.context import Context


logger = logging.getLogger("bko.evaluate")

MEANS_COLUMNS: Final = ("arm", "source", "measure", "scope", "holdouts", "undefined", "mean", "sd")
"""The means CSV's columns, in order."""


@dataclass(frozen=True, slots=True)
class Mean:
    """One arm's mean of one source, measure and scope over a run's holdouts.

    Attributes:
        arm: The arm's name.
        source: The rows the values describe.
        measure: The measure read.
        scope: The test records the values cover.
        holdouts: The holdouts whose value is defined.
        undefined: The holdouts whose value is blank, left out.
        mean: The mean over the defined holdouts; NaN with none.
        sd: Their sample standard deviation; NaN with fewer than 2.
    """

    arm: str
    source: str
    measure: str
    scope: str
    holdouts: int
    undefined: int
    mean: float
    sd: float


def means(
    scores: Sequence[Score],
    *,
    measures: Sequence[Measure],
    scopes: Sequence[Scope],
    sources: Sequence[Source],
) -> list[Mean]:
    """Each arm's mean of each of `sources`, `measures` and `scopes` that `scores` hold.

    Arms come in the order the scores first name them, and within an arm sources, measures and
    scopes in the order given; a combination no score of the arm holds writes no row.

    Raises:
        EvaluationError: If a measure and scope pair is held by no score of `sources`.
    """
    values: dict[tuple[str, Source, Measure, Scope], list[float]] = {}
    for score in scores:
        values.setdefault((score.arm, score.source, score.measure, score.scope), []).append(
            score.value
        )
    held = {(source, measure, scope) for _, source, measure, scope in values}
    for measure in measures:
        for scope in scopes:
            if not any((source, measure, scope) in held for source in sources):
                msg = (
                    f"no row holds measure={measure} scope={scope} in sources "
                    f"{', '.join(map(str, sources))}"
                )
                raise EvaluationError(msg)
    arms = list(dict.fromkeys(score.arm for score in scores))
    found: list[Mean] = []
    for arm in arms:
        for source in sources:
            for measure in measures:
                for scope in scopes:
                    series = values.get((arm, source, measure, scope))
                    if series is not None:
                        found.append(_mean(arm, source, measure, scope, series))
    return found


def _mean(arm: str, source: Source, measure: Measure, scope: Scope, series: list[float]) -> Mean:
    """`series`' mean and sample standard deviation over its defined values."""
    defined = [value for value in series if not math.isnan(value)]
    return Mean(
        arm,
        str(source),
        str(measure),
        str(scope),
        len(defined),
        len(series) - len(defined),
        statistics.fmean(defined) if defined else math.nan,
        statistics.stdev(defined) if len(defined) > 1 else math.nan,
    )


def run_means(args: argparse.Namespace, named: Context) -> str:
    """Read the scores at `args.scores` for the run `args.run`, whose context is `named`.

    Logs the `versions` line first, the scores' path and sha256, one line per row, and the CSV's
    rows and sha256 last. Rows come in the run's arm order.

    Returns:
        The means CSV.

    Raises:
        EvaluationError: If a measure, scope or source is given twice, the scores' holdouts are
            not the run's or name an arm the run lacks, or as `means`.
        ScoresFormatError: If the scores file is not UTF-8 or breaks the scores' format.
        OSError: If the scores file cannot be read.
    """
    log_versions()
    sources: list[Source] = args.sources or [Source.AUGMENTED]
    for name, given in (
        ("--measure", args.measures),
        ("--scope", args.scopes),
        ("--source", sources),
    ):
        if len(set(given)) != len(given):
            msg = f"a {name} is given twice"
            raise EvaluationError(msg)
    path: Path = args.scores
    raw = path.read_bytes()
    scores = parse(decoded(raw))
    logger.info("means scores=%s sha256=%s", path, hashlib.sha256(raw).hexdigest())
    experiment = named.experiment
    check_holdouts({score.holdout for score in scores}, experiment.holdout_seeds, args.run)
    stray = sorted({score.arm for score in scores} - set(experiment.arms))
    if stray:
        msg = f"the scores name {stray}, which are not arms of the run {args.run!r}"
        raise EvaluationError(msg)
    order = {arm: index for index, arm in enumerate(experiment.arms)}
    rows = sorted(
        means(scores, measures=args.measures, scopes=args.scopes, sources=sources),
        key=lambda row: order[row.arm],
    )
    for row in rows:
        logger.info(
            "mean arm=%s source=%s measure=%s scope=%s holdouts=%d undefined=%d mean=%.6f sd=%.6f",
            row.arm,
            row.source,
            row.measure,
            row.scope,
            row.holdouts,
            row.undefined,
            row.mean,
            row.sd,
        )
    out = pd.DataFrame([astuple(row) for row in rows], columns=list(MEANS_COLUMNS)).to_csv(
        index=False, lineterminator="\n"
    )
    logger.info("means rows=%d sha256=%s", len(rows), hashlib.sha256(out.encode()).hexdigest())
    return out


def add_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the `means` subcommand to `commands`."""
    reading = commands.add_parser(
        "means", help="write each arm's mean of any measure, scope and source of a run's scores"
    )
    reading.add_argument("run", help="the named run whose scores are read")
    reading.add_argument("scores", type=Path, help="a CSV that `score` or `merge` wrote")
    reading.add_argument(
        "--measure",
        dest="measures",
        type=Measure,
        action="append",
        required=True,
        help="a measure of the scores; repeat for more",
    )
    reading.add_argument(
        "--scope",
        dest="scopes",
        type=Scope,
        action="append",
        required=True,
        help="a scope of the scores; repeat for more",
    )
    reading.add_argument(
        "--source",
        dest="sources",
        type=Source,
        action="append",
        default=None,
        help="a source of the scores; repeat for more; default: augmented",
    )
