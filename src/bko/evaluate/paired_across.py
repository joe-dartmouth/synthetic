"""`python -m bko.evaluate paired --against-run R --against-scores S`: a pair across two files.

The across form reads each pair's `arm` from the run's scores CSV and its `against` from the
scores CSV of the run `--against-run` names, over the holdouts both files hold and
`bko.evaluate.beside.pairable` pairs, the one home of that rule, with copies allowed where the
run keeps them (`Experiment.decontaminate` false), as `compare --beside` reads them. The two runs
must share their frame, removal, training fraction, cutoff, quota rule and `decontaminate`.
`bko.evaluate.paired` holds the interval, p and Holm (ADR `research/paired-contrast-reading`).
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from bko.evaluate.beside import Pairing, check, pairable
from bko.evaluate.errors import EvaluationError
from bko.evaluate.paired_inputs import SeriesKey, check_holdouts, score_series
from bko.evaluate.scores import Score, Source, decoded, parse


if TYPE_CHECKING:
    from bko.evaluate.context import Context


logger = logging.getLogger("bko.evaluate")

SHARED_FIELDS: Final = ("removal", "training_fraction", "cutoff", "quota_rule", "decontaminate")
"""The `Experiment` fields two runs read across must share, beside their frame."""


def is_across(args: argparse.Namespace) -> bool:
    """Whether `args` read a pair across two files.

    Raises:
        EvaluationError: If one of `--against-run` and `--against-scores` comes without the
            other, or beside `--kind`, `--fidelity` or `--ratio-from`.
    """
    given = (args.against_run is not None, args.against_scores is not None)
    if not any(given):
        return False
    if not all(given):
        msg = "--against-run and --against-scores name the other file together; give both"
        raise EvaluationError(msg)
    if args.measures is None or args.ratio_from is not None:
        msg = "--against-scores reads scores, so it needs --measure and admits no --ratio-from"
        raise EvaluationError(msg)
    return True


@dataclass(frozen=True, slots=True)
class Across:
    """The second file of a reading across two files, read and paired with the run's.

    Attributes:
        run: The run the file is of.
        path: The file.
        sha256: The sha256 of its bytes.
        scores: Its scores.
        pairing: The holdouts `bko.evaluate.beside.pairable` pairs, with its counts.
    """

    run: str
    path: Path
    sha256: str
    scores: tuple[Score, ...]
    pairing: Pairing

    @property
    def holdouts(self) -> list[int]:
        """The holdouts that pair, in order."""
        return sorted(self.pairing.holdouts)


def across(
    args: argparse.Namespace, named: Context, against: Context, ours: Sequence[Score]
) -> Across:
    """The file `args.against_scores`, of the run `args.against_run`, paired with `ours`.

    Args:
        args: The `paired` arguments, across two files.
        named: The context of the run `args.run`.
        against: The context of the run `args.against_run`.
        ours: The run's scores.

    Raises:
        EvaluationError: If the two runs' frame or a field of `SHARED_FIELDS` differs, or the
            file's holdouts are not its run's.
        ScoresFormatError: If the file is not a scores CSV.
        OSError: If it cannot be read.
    """
    _check_runs(named, against, args.against_run)
    path: Path = args.against_scores
    raw = path.read_bytes()
    theirs = tuple(parse(decoded(raw)))
    check_holdouts({s.holdout for s in theirs}, against.experiment.holdout_seeds, args.against_run)
    pairing = pairable(ours, theirs, allow_copies=not named.experiment.decontaminate)
    return Across(args.against_run, path, hashlib.sha256(raw).hexdigest(), theirs, pairing)


def against_series(
    found: Across, ours: Sequence[Score], pairs: Sequence[tuple[SeriesKey, SeriesKey]]
) -> dict[SeriesKey, dict[int, float]]:
    """The second file's series, after logging the pairing's counts and checking each pair.

    A warning names the shared holdouts that do not pair, when there are any.

    Args:
        found: The second file, paired.
        ours: The run's scores.
        pairs: Each contrast's keys, the first read from `ours`, the second from `found`.

    Raises:
        EvaluationError: As `bko.evaluate.beside.check`, in each pair's source.
    """
    pairing = found.pairing
    for holdout, mine, other in pairing.flagged:
        logger.info("paired across flagged holdout=%d ours=%d theirs=%d", holdout, mine, other)
    logger.info(
        "paired across copies_excluded=%s shared=%d paired=%d excluded=%d copied=%d "
        "mismatched=%d run=%s path=%s sha256=%s",
        "true" if pairing.copies_excluded else "false",
        pairing.shared,
        len(pairing.holdouts),
        pairing.excluded,
        pairing.copied,
        pairing.mismatched,
        found.run,
        found.path,
        found.sha256,
    )
    if pairing.excluded:
        logger.warning(
            "paired across excluded=%d shared=%d paired=%d: a shared holdout that does not pair "
            "is left out of every contrast",
            pairing.excluded,
            pairing.shared,
            len(pairing.holdouts),
        )
    for left, right in pairs:
        check(
            ours,
            found.scores,
            arm=left[0],
            against=right[0],
            holdouts=pairing.holdouts,
            source=Source(left[1]),
        )
    return score_series(found.scores)


def _check_runs(named: Context, against: Context, name: str) -> None:
    """Refuse a run whose frame or a field of `SHARED_FIELDS` differs from the run's."""
    differ = [
        f"{field}={getattr(named.experiment, field)} against {getattr(against.experiment, field)}"
        for field in SHARED_FIELDS
        if getattr(named.experiment, field) != getattr(against.experiment, field)
    ]
    if named.dataset != against.dataset:
        differ.insert(0, f"frame={named.dataset} against {against.dataset}")
    if differ:
        msg = f"the run {name!r} reads another configuration: {', '.join(differ)}"
        raise EvaluationError(msg)


def add_across_arguments(reading: argparse.ArgumentParser) -> None:
    """Add the across form's two flags to `paired`'s parser."""
    reading.add_argument(
        "--against-run",
        default=None,
        metavar="RUN",
        help="with --against-scores: the named run whose scores each pair's AGAINST is read from",
    )
    reading.add_argument(
        "--against-scores",
        type=Path,
        default=None,
        metavar="SCORES",
        help="with --against-run: that run's scores CSV; the holdouts pair as compare --beside's",
    )
