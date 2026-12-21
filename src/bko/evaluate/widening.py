"""`python -m bko.evaluate widening`: two families' `bko-direct` fills split at widened records.

A record is widened when its draw's `bko.generate.draws.Draw.widened` names a field, one read
from `bko.generate.patterns.widen`'s pool. `widening` reads the `run` family (the automatic one)
and the `against` family from their folders, holdout by holdout:
`bko.evaluate.widening_fill.masks` rebuilds a family's `bko-direct` gap fill from its candidates
file and re-draws it at its `arm` line's seed under `trace`'s identity check, and `_forms`
scores the fill in three forms under the run's own models on the family's test split
(`bko.evaluate.run_scores`): `full`, which must reproduce the folder's `bko-direct` scores;
`unwidened`; and `placebo`.

`drops` chooses the rows each form drops. A family's fill holds `widened` records among `n`. The
unwidened form drops every widened record and enough seeded unwidened ones to total `k`, the
count the `run` fill widens; the placebo drops `k` seeded unwidened records. Both choices rank by
`bko.baselines.records.keep`, so a holdout's label fixes them. The output is the scores CSV, so
`paired` reads it unchanged; it writes no verdict and makes no API call (ADR
`research/automatic-mapping`, Decision 10).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import logging
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Final

from bko.baselines.records import Baseline, keep, number, unit_weights
from bko.datasets.frames import FrameSpec
from bko.evaluate.direct_arms import TREE_ARM
from bko.evaluate.errors import EvaluationError, IdentityError
from bko.evaluate.experiment import DIRECT_ARM, Experiment, flagged
from bko.evaluate.fit_memo import FitMemo
from bko.evaluate.named_runs import wholes_of
from bko.evaluate.prepare import held_out_ratio
from bko.evaluate.provenance import experiment_line
from bko.evaluate.rows import folder_scores
from bko.evaluate.run import _removed_shares
from bko.evaluate.run_folder import Folder, check_folders
from bko.evaluate.run_scores import _arm_scores
from bko.evaluate.scores import HELD_OUT_ARM, Measure, Scope, Score, Source, render
from bko.evaluate.widening_fill import Family, Marked, masks


logger = logging.getLogger("bko.evaluate")

SIDES: Final = ("run", "against")
"""The two families, as each output arm and log line names them."""

FORMS: Final = ("full", "unwidened", "placebo")
"""Each family's forms of its fill, as each output arm names them after its side."""

_OWN: Final = frozenset(
    {"arms", "candidate", "comparators", "replica_arms", "spend_ceiling", "criteria"}
)
"""The experiment fields two families may differ in: their own arms, ceiling and criteria."""


def drops(
    n: int, widened: Collection[int], k: int, *, seed: int, label: str
) -> tuple[frozenset[int], frozenset[int]]:
    """Choose the rows the unwidened form and the placebo drop from a fill of `n` rows.

    Args:
        n: The fill's row count; rows are indexed `0..n-1`.
        widened: The indexes of the fill's widened rows.
        k: The widened count of the `run` fill, and each family's drop count.
        seed: The holdout's seed.
        label: The rank's label, `widening:<dataset name>` of the family's data.

    Returns:
        The unwidened form's drops, every widened row plus `k - len(widened)` unwidened ones, and
        the placebo's `k` unwidened drops.

    Raises:
        EvaluationError: When `n` is negative, a widened index lies outside `0..n-1`, more than
            `k` rows are widened, or the unwidened rows are fewer than a count to draw.
    """
    marked = frozenset(widened)
    if n < 0:
        raise EvaluationError(f"{label}: a fill of a negative {n} rows")
    outside = sorted(row for row in marked if not 0 <= row < n)
    if outside:
        raise EvaluationError(f"{label}: widened rows {outside} are outside the fill's {n}")
    if len(marked) > k:
        raise EvaluationError(f"{label}: {len(marked)} widened rows exceed the drop count {k}")
    pool = [row for row in range(n) if row not in marked]
    if len(pool) < k:
        raise EvaluationError(f"{label}: {len(pool)} unwidened rows are fewer than {k} to drop")
    make_up = keep(k - len(marked), len(pool), seed=seed, label=f"{label}:make-up")
    placebo = keep(k, len(pool), seed=seed, label=f"{label}:placebo")
    return (
        marked | frozenset(pool[i] for i in make_up),
        frozenset(pool[i] for i in placebo),
    )


def widening(run: Family, against: Family) -> str:
    """Score each holdout's `bko-direct` fill of `run` and `against` in its three forms.

    Per holdout, in `run`'s order: the held-out ratio under `HELD_OUT_ARM`, then each family's
    `full`, `unwidened` and `placebo` rows, their arms `<side>-<form>`. Every folder is checked
    before the first holdout, and a holdout's forms are scored once both families' fills on it
    pass their checks, so a later holdout's refusal comes after earlier holdouts were scored.

    Raises:
        EvaluationError: As `_require`; if the `against` fill of a holdout widens more records
            than the `run` fill, or a fill's unwidened records are fewer than a count (`drops`),
            each found before the holdout's first fit.
        IdentityError: As `_holdouts`, `_stored` and `masks`; if the families' `split` lines of a
            holdout differ, or a `full` form's scores are not its folder's.
    """
    _require(run, against)
    held = {side: _holdouts(side, each) for side, each in zip(SIDES, (run, against), strict=True)}
    stored = {folder.path: _stored(folder) for each in (run, against) for folder in each.folders}
    scores: list[Score] = []
    for holdout in run.experiment.holdout_seeds:
        ours, theirs = held["run"][holdout], held["against"][holdout]
        if ours.splits[holdout] != theirs.splits[holdout]:
            msg = f"holdout {holdout}'s split lines of {ours.path} and {theirs.path} differ"
            raise IdentityError(msg)
        marked = (masks(run, ours, holdout), masks(against, theirs, holdout))
        k = len(marked[0].widened)
        if len(marked[1].widened) > k:
            msg = f"holdout {holdout}'s against fill widens {len(marked[1].widened)} records,"
            msg += f" more than the run fill's {k}"
            raise EvaluationError(msg)
        chosen = [
            _drops(side, each, holdout, mark, k)
            for side, each, mark in zip(SIDES, (run, against), marked, strict=True)
        ]
        ratio = held_out_ratio(marked[0].ready.sized, axes=run.data.frame.cell_axes)
        scores.append(
            Score(holdout, HELD_OUT_ARM, Source.HELD_OUT, Measure.HELD_OUT_RATIO, Scope.ALL, ratio)
        )
        for side, each, folder, mark, dropped in zip(
            SIDES, (run, against), (ours, theirs), marked, chosen, strict=True
        ):
            scores += _forms(side, each, folder, holdout, mark, k, dropped, stored[folder.path])
    text = render(scores)
    logger.info(
        "widening rows=%d sha256=%s", len(scores), hashlib.sha256(text.encode()).hexdigest()
    )
    return text


def _require(run: Family, against: Family) -> None:
    """Refuse two families the reading cannot pair, before any folder is checked.

    Raises:
        EvaluationError: If a folder is given twice, a run lacks `bko-direct` or keeps no copies
            (`decontaminate` true, so its test split would depend on every arm's rows), the
            experiments differ outside `_OWN` or the models differ, one run holds `TREE_ARM`
            and the other does not, so only one writes `code-share-error`, or the frames'
            fields differ.
    """
    seen: set[Path] = set()
    for each in (*run.folders, *against.folders):
        resolved = each.path.resolve()
        if resolved in seen:
            msg = f"the folder {each.path} is given twice"
            raise EvaluationError(msg)
        seen.add(resolved)
    for each in (run, against):
        if DIRECT_ARM not in each.experiment.arms:
            msg = f"the run {each.run!r} has no {DIRECT_ARM} arm to split"
            raise EvaluationError(msg)
        if each.experiment.decontaminate:
            msg = f"the run {each.run!r} sets decontaminate, so its test split depends on every"
            msg += " arm's rows"
            raise EvaluationError(msg)
    ours, theirs = (_shared_fields(each.experiment) for each in (run, against))
    if ours != theirs or list(run.models) != list(against.models):
        msg = f"the runs {run.run!r} and {against.run!r} differ outside their arms, ceiling and"
        msg += " criteria, or their models differ"
        raise EvaluationError(msg)
    if (TREE_ARM in run.experiment.arms) != (TREE_ARM in against.experiment.arms):
        msg = f"one of the runs {run.run!r} and {against.run!r} holds {TREE_ARM}, whose"
        msg += " code-share error every arm of its run writes, and the other does not"
        raise EvaluationError(msg)
    ours, theirs = _frame_fields(run.data.frame), _frame_fields(against.data.frame)
    differing = [name for name in ours if ours[name] != theirs[name]]
    if differing:
        msg = f"the runs {run.run!r} and {against.run!r} score frames whose {differing[0]}"
        msg += f" differs: {run.data.frame.name} and {against.data.frame.name}"
        raise EvaluationError(msg)


def _frame_fields(frame: FrameSpec) -> dict[str, object]:
    """`frame`'s fields, by name: frames compare by identity, and two loads give two objects."""
    return {field.name: getattr(frame, field.name) for field in dataclasses.fields(frame)}


def _shared_fields(experiment: Experiment) -> dict[str, object]:
    """`experiment`'s fields outside `_OWN`, which two paired families hold equal."""
    return {
        field.name: getattr(experiment, field.name)
        for field in dataclasses.fields(experiment)
        if field.name not in _OWN
    }


def _holdouts(side: str, family: Family) -> dict[int, Folder]:
    """The folder that holds each of `family`'s holdouts, each folder checked and logged.

    Raises:
        IdentityError: If a folder is not of the run or one of its slices, fails
            `check_folders`, or the folders' holdouts overlap or are not the run's.
    """
    found: dict[int, Folder] = {}
    names = [model.value for model in family.models]
    for folder in family.folders:
        name = folder.experiment.get("run", "")
        if name == family.run:
            experiment = family.experiment
        elif family.run in wholes_of(name, family.runs):
            experiment = family.runs[name].experiment
        else:
            msg = f"{folder.path} is run {name!r}'s, which is not {family.run!r} or a slice of it"
            raise IdentityError(msg)
        current = experiment_line(name, experiment, names, frame=family.data.frame.name)
        check_folders(folder, [], run=name, current=current, data=family.data, uci=family.uci)
        logger.info(
            "widening folder=%s side=%s run=%s log_sha256=%s candidates_sha256=%s scores_sha256=%s",
            folder.path,
            side,
            name,
            folder.log_sha256,
            folder.candidates_sha256 or "none",
            folder.scores_sha256 or "none",
        )
        overlap = sorted(set(folder.splits) & set(found))
        if overlap:
            msg = f"{folder.path}'s holdouts {overlap} are another folder's too"
            raise IdentityError(msg)
        found |= dict.fromkeys(folder.splits, folder)
    if set(found) != set(family.experiment.holdout_seeds):
        msg = f"the folders' holdouts {sorted(found)} are not run {family.run!r}'s"
        msg += f" {sorted(family.experiment.holdout_seeds)}"
        raise IdentityError(msg)
    return found


def _stored(folder: Folder) -> list[Score]:
    """The folder's `bko-direct` added and augmented scores, its `scores.csv` checked.

    Raises:
        IdentityError: As `bko.evaluate.rows.folder_scores`: no `scores` line, or a file whose
            sha256 is not its.
        OSError: If it cannot be read.
        ScoresFormatError: As `parse`.
    """
    return [
        s
        for s in folder_scores(folder)
        if s.arm == DIRECT_ARM and s.source in {Source.ADDED, Source.AUGMENTED}
    ]


def _forms(
    side: str,
    family: Family,
    folder: Folder,
    holdout: int,
    marked: Marked,
    k: int,
    dropped: tuple[frozenset[int], frozenset[int]],
    stored: Sequence[Score],
) -> list[Score]:
    """One family's three forms of its fill on `holdout`, scored, then its `widening` line.

    `dropped` holds the unwidened form's and the placebo's drops (`_drops`). Each form is scored
    as `bko.evaluate.run.score_holdout` scores the arm, on the whole test split, which a run that
    keeps copies scores, its fits shared through one `FitMemo` of the family's holdout.

    Raises:
        IdentityError: If the `full` form's scores are not the folder's `bko-direct` scores.
    """
    data, experiment = family.data, family.experiment
    frame, ready, rows = data.frame, marked.ready, marked.rows
    split, placebo = dropped
    train = ready.ablated.train
    memo = FitMemo(ready.ablated.test, frame, holdout)
    cells = flagged(train, experiment, axes=frame.cell_axes)
    removed = _removed_shares(ready.removed, data.field_rows, experiment, frame)
    scores: list[Score] = []
    for form, left_out in zip(FORMS, (frozenset(), split, placebo), strict=True):
        kept = number(rows.iloc[[i for i in range(len(rows)) if i not in left_out]])
        found = _arm_scores(
            holdout,
            f"{side}-{form}",
            Baseline(kept, unit_weights(train), {}),
            ready.ablated,
            ready.ablated.test,
            cells,
            family.models,
            frame,
            experiment.cutoff,
            False,
            kept=ready.kept,
            share_error=removed,
            roc=experiment.flagged_cell is not None,
            memo=memo,
        )
        if form == "full":
            _require_full(found, stored, holdout, folder)
        scores += found
    either = sum("either" in steps for steps in marked.steps)
    logger.info(
        "widening holdout=%d side=%s run=%s rows=%d widened=%d either=%d nearest=%d count=%d"
        " made_up=%d placebo=%d sha256=%s",
        holdout,
        side,
        folder.experiment.get("run", ""),
        len(rows),
        len(marked.widened),
        either,
        sum("nearest" in steps for steps in marked.steps),
        k,
        k - len(marked.widened),
        len(placebo),
        marked.sha256,
    )
    return scores


def _drops(
    side: str, family: Family, holdout: int, marked: Marked, k: int
) -> tuple[frozenset[int], frozenset[int]]:
    """`drops` of one family's fill on `holdout`, its refusal naming the holdout and side.

    Raises:
        EvaluationError: As `drops`.
    """
    label = f"widening:{family.data.name}"
    try:
        return drops(len(marked.rows), marked.widened, k, seed=holdout, label=label)
    except EvaluationError as exc:
        msg = f"holdout {holdout}'s {side} fill: {exc}"
        raise EvaluationError(msg) from exc


def _require_full(
    found: Sequence[Score], stored: Sequence[Score], holdout: int, folder: Folder
) -> None:
    """Refuse a `full` form whose scores, renamed `bko-direct`, are not the folder's.

    Raises:
        IdentityError: If they differ.
    """
    mine = render(dataclasses.replace(s, arm=DIRECT_ARM) for s in found)
    theirs = render(s for s in stored if s.holdout == holdout)
    if mine != theirs:
        msg = f"holdout {holdout}'s full form's scores are not {folder.path}'s {DIRECT_ARM}"
        msg += " scores"
        raise IdentityError(msg)


def add_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the `widening` subcommand to `commands`."""
    splitting = commands.add_parser(
        "widening",
        help="score each bko-direct fill of two run families whole, less its widened records"
        " and less as many unwidened ones, with no API call",
    )
    splitting.add_argument("run", help="the named run whose widened count each family drops")
    splitting.add_argument("--against", required=True, help="the named run it is read against")
    splitting.add_argument(
        "--folder",
        dest="folders",
        type=Path,
        action="append",
        required=True,
        help="a folder of the run or of a slice of it; repeat it for each slice",
    )
    splitting.add_argument(
        "--against-folder",
        dest="against_folders",
        type=Path,
        action="append",
        required=True,
        help="a folder of the --against run or of a slice of it; repeat it for each slice",
    )
    splitting.add_argument(
        "--data-dir", type=Path, default=None, help="the data root; default: the repository's"
    )
