"""`python -m bko.evaluate accuracy`: accuracy at the 0.5 cutoff, derived from a run's scores.

A run on a published partition's fixed test split, such as P1's, is read beside published
accuracy, which the scores do not hold. With recall `r`, precision `p` and the test prevalence
`pi`, the true positives are `r * pi` of the records and the false positives `r * pi * (1/p - 1)`,
so accuracy is `1 - pi + r * pi * (2 - 1/p)`, and the false positives can be no more than the
negatives, `1 - pi`. No record called (recall 0, precision NaN) reads
`1 - pi`; records called with none correct (recall and precision 0) leave the false positives
unknown, so accuracy is undefined, as it is for a blank holdout (recall and precision NaN),
which a training set of one label leaves (ADR `research/tableshift-comparison`, Decision 9).
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
from collections.abc import Sequence
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import Final

import pandas as pd

from bko.datasets.cells import LABEL
from bko.evaluate.classifier import Model
from bko.evaluate.context import Context
from bko.evaluate.data import held_split, load
from bko.evaluate.errors import EvaluationError, ScoresFormatError
from bko.evaluate.experiment import Experiment
from bko.evaluate.paired_inputs import check_arms
from bko.evaluate.provenance import log_versions
from bko.evaluate.scores import (
    Measure,
    Scope,
    Score,
    Source,
    arms_of,
    decoded,
    parse,
    suffixed,
)
from bko.evaluate.scoring import data_dir


logger = logging.getLogger("bko.evaluate")

ACCURACY_COLUMNS: Final = (
    "holdout",
    "arm",
    "source",
    "model",
    "recall",
    "precision",
    "prevalence",
    "accuracy",
)
"""The accuracy CSV's columns, in order."""

TOLERANCE: Final = 1e-9
"""How far the implied false positives may exceed the negatives before `accuracy` refuses them, so
a float rounding of a possible pair is not refused."""

SOURCES: Final = (Source.AUGMENTED, Source.REPLICA)
"""The sources whose scores accuracy is derived for: each arm's fill and each replica."""


@dataclass(frozen=True, slots=True)
class Derived:
    """One holdout's accuracy for one arm, source and model.

    Attributes:
        holdout: The split seed.
        arm: The arm's name.
        source: The rows the classifier was fit on, `augmented` or `replica`.
        model: The downstream model.
        recall: Its recall in scope `all`.
        precision: Its precision in scope `all`; NaN where no record is called.
        prevalence: The label mean over the held test records.
        accuracy: The derived accuracy; NaN where it is undefined.
    """

    holdout: int
    arm: str
    source: str
    model: str
    recall: float
    precision: float
    prevalence: float
    accuracy: float


def accuracy(recall: float, precision: float, prevalence: float) -> float:
    """Accuracy at the cutoff from `recall`, `precision` and the test `prevalence`.

    Returns:
        `1 - prevalence + recall * prevalence * (2 - 1/precision)`, a share in [0, 1]; `1 -
        prevalence` when no record is called (recall 0, precision NaN); NaN when records are
        called and none is correct (recall and precision 0), and when both are NaN, a blank
        holdout, as a training set of one label leaves.

    Raises:
        EvaluationError: If `prevalence` is not strictly between 0 and 1.
        ScoresFormatError: If recall is NaN beside a precision or outside [0, 1], recall and
            precision are a pair no calls give (recall above 0 with precision NaN, 0 or above 1,
            or recall 0 with precision above 0), or the false positives they imply,
            `recall * prevalence * (1/precision - 1)`, exceed the negatives, `1 - prevalence`.
    """
    if not 0 < prevalence < 1:
        msg = f"the prevalence {prevalence} must lie strictly between 0 and 1"
        raise EvaluationError(msg)
    if math.isnan(recall) and math.isnan(precision):
        return math.nan
    if not 0 <= recall <= 1:
        msg = f"the recall {recall} is not a share"
        raise ScoresFormatError(msg)
    if recall == 0:
        if math.isnan(precision):
            return 1 - prevalence
        if precision == 0:
            return math.nan
    elif 0 < precision <= 1:
        false_positives = recall * prevalence * (1 / precision - 1)
        if false_positives > 1 - prevalence + TOLERANCE:
            msg = (
                f"the recall {recall} and precision {precision} imply false positives "
                f"{false_positives} of the records, more than the {1 - prevalence} negatives at "
                f"the prevalence {prevalence}"
            )
            raise ScoresFormatError(msg)
        return 1 - prevalence + recall * prevalence * (2 - 1 / precision)
    msg = f"the recall {recall} and precision {precision} are not a pair any calls give"
    raise ScoresFormatError(msg)


def derived(scores: Sequence[Score], *, prevalence: float) -> list[Derived]:
    """Each holdout, arm, source and model's accuracy, in the order the scores first name them.

    A source of `SOURCES` is read in scope `all`, once for each model whose recall and precision
    it holds, in `Model`'s order; every other score is ignored.

    Raises:
        EvaluationError: As `accuracy`.
        ScoresFormatError: If a model's recall is held without its precision or the reverse, as a
            scores file never writes them, or as `accuracy`; each names the holdout, arm, source
            and model.
    """
    values: dict[tuple[int, str, Source], dict[Measure, float]] = {}
    for score in scores:
        if score.source in SOURCES and score.scope is Scope.ALL:
            key = (score.holdout, score.arm, score.source)
            values.setdefault(key, {})[score.measure] = score.value
    found: list[Derived] = []
    for (holdout, arm, source), measures in values.items():
        for model in Model:
            recall = measures.get(suffixed(Measure.RECALL, model))
            precision = measures.get(suffixed(Measure.PRECISION, model))
            if recall is None and precision is None:
                continue
            where = f"holdout={holdout} arm={arm} source={source} model={model}"
            if recall is None or precision is None:
                msg = f"{where}: the scores hold one of recall and precision without the other"
                raise ScoresFormatError(msg)
            try:
                value = accuracy(recall, precision, prevalence)
            except ScoresFormatError as exc:
                msg = f"{where}: {exc}"
                raise ScoresFormatError(msg) from exc
            found.append(
                Derived(holdout, arm, str(source), str(model), recall, precision, prevalence, value)
            )
    return found


def run_accuracy(args: argparse.Namespace, named: Context) -> str:
    """Read the scores at `args.scores` for the run `args.run`, whose context is `named`.

    The prevalence is the label mean over the test records of the run's fixed partition, the
    split scoring reads (`bko.evaluate.data.held_split`), so the run's dataset must hold one and
    the run must keep copied test records, as every holdout's test split is then the same.

    Returns:
        The accuracy CSV.

    Raises:
        EvaluationError: If the scores' holdouts are not the run's or name an arm the run lacks,
            the run splits each holdout by its seed, removes copied test records
            (`Experiment.decontaminate`) or holds no test record, or the scores hold no recall and
            precision to derive from.
        ScoresFormatError: If the scores file is not UTF-8, breaks the scores' format, or as
            `derived`.
        OSError: If the scores file cannot be read.
    """
    log_versions()
    path: Path = args.scores
    raw = path.read_bytes()
    scores = parse(decoded(raw))
    _check_run(scores, args.run, named.experiment)
    data = load(named.dataset, data_dir(args), named)
    if data.held is None:
        msg = (
            f"the run {args.run!r} splits each holdout by its seed, so it has no fixed test split "
            f"to read a prevalence over"
        )
        raise EvaluationError(msg)
    if named.experiment.decontaminate:
        msg = (
            f"the run {args.run!r} sets decontaminate, so each holdout's test split loses the "
            f"records its arms copy and no one prevalence holds"
        )
        raise EvaluationError(msg)
    if not data.held:
        msg = f"the data of the run {args.run!r} holds no test record to read a prevalence over"
        raise EvaluationError(msg)
    labels = held_split(data, 0).test[LABEL]
    positives = int(labels.sum())
    prevalence = positives / len(labels)
    logger.info(
        "accuracy run=%s scores_sha256=%s data=%s held=%d positives=%d prevalence=%.6f",
        args.run,
        hashlib.sha256(raw).hexdigest(),
        data.digest,
        len(labels),
        positives,
        prevalence,
    )
    rows = derived(scores, prevalence=prevalence)
    if not rows:
        msg = (
            f"the scores hold no recall and precision in scope all for sources "
            f"{', '.join(map(str, SOURCES))}, so there is no accuracy to derive"
        )
        raise EvaluationError(msg)
    _log_means(rows)
    out = pd.DataFrame([astuple(row) for row in rows], columns=list(ACCURACY_COLUMNS)).to_csv(
        index=False, lineterminator="\n"
    )
    logger.info(
        "accuracy rows=%d sha256=%s undefined=%d",
        len(rows),
        hashlib.sha256(out.encode()).hexdigest(),
        sum(math.isnan(row.accuracy) for row in rows),
    )
    return out


def _check_run(scores: Sequence[Score], run: str, experiment: Experiment) -> None:
    """Refuse `scores` unless their holdouts are `experiment`'s and their arms among its arms.

    Raises:
        EvaluationError: If they are not.
    """
    held = {score.holdout for score in scores}
    missing = sorted(set(experiment.holdout_seeds) - held)
    extra = sorted(held - set(experiment.holdout_seeds))
    if missing or extra:
        msg = (
            f"the scores' holdouts are not the run's: missing {missing}, not the run's {extra} "
            f"(run {run!r})"
        )
        raise EvaluationError(msg)
    check_arms(arms_of(scores), experiment.arms, run)


def _log_means(rows: Sequence[Derived]) -> None:
    """Log each arm, source and model's mean accuracy over its defined holdouts."""
    series: dict[tuple[str, str, str], list[float]] = {}
    for row in rows:
        series.setdefault((row.arm, row.source, row.model), []).append(row.accuracy)
    for (arm, source, model), values in series.items():
        defined = [value for value in values if not math.isnan(value)]
        logger.info(
            "accuracy arm=%s source=%s model=%s mean=%.6f holdouts=%d undefined=%d",
            arm,
            source,
            model,
            sum(defined) / len(defined) if defined else math.nan,
            len(values),
            len(values) - len(defined),
        )


def add_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the `accuracy` subcommand to `commands`."""
    reading = commands.add_parser(
        "accuracy", help="derive accuracy at the 0.5 cutoff from a fixed-partition run's scores"
    )
    reading.add_argument("run", help="the named run, which scores a fixed test split")
    reading.add_argument("scores", type=Path, help="a CSV that `score` or `merge` wrote")
    reading.add_argument(
        "--data-dir", type=Path, default=None, help="the data root; default: the repository's"
    )
