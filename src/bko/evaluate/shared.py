"""`python -m bko.evaluate shared`: rescore a run from its folder on a split shared with others.

A run folder holds what its scores were built from: `scores.log` names the data, the experiment,
each holdout's split and each arm's rows by sha256, and `holdout-candidates.jsonl` holds every row
a BKO arm kept. `rescore` scores the folder's run again through `bko.evaluate.run.score_holdout`:
each BKO arm is a `StoredArm` that returns its last returned attempt's `kept` lines, grouped by
each row's own cell in the request's grid order, and counts its candidates from the file; each
baseline is answered by the runner it is given, which `shared`'s command reads from the folder's
`fills.jsonl` for a kept arm (`bko.evaluate.fill_store.kept_runners`). With `--with` folders,
their BKO arms' gap and replica rows are rebuilt the same way and passed as `exclude`, so every
record any of the runs copies leaves the test split and each holdout writes a `shared-split` row
(`bko.evaluate.shared_split`). Their baselines' rows are the folder's own, which identity check 5
holds, so they exclude nothing more.

ADR `research/shared-test-split-reading` lists seven identity checks. The command holds checks 1
to 5 (`bko.evaluate.run_folder.check_folders`, `excluded` and `_check_holdout`) and stops with
`IdentityError` (exit 3) when one fails; check 6 is its scoring path, and check 7 is pinned by its
tests and logged as `matches_folder=` on the `scores` line. `--with` on a run that keeps copied
test records is refused too (exit 3). A missing file is an `OSError` (exit 2).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path

import pandas as pd

from bko.baselines.errors import BaselineError
from bko.baselines.fills import CURRENT_FILL
from bko.baselines.methods import Runner
from bko.baselines.records import Baseline, Drop, no_rows, number, unit_weights
from bko.baselines.request import Request, Strata, stratum_keys
from bko.datasets.frames import FrameSpec
from bko.datasets.split import Split
from bko.evaluate import runtime
from bko.evaluate.attempts import Attempt, Tally
from bko.evaluate.classifier import Factory, Model
from bko.evaluate.data import Data, digest, held_split
from bko.evaluate.errors import EvaluationError, IdentityError
from bko.evaluate.experiment import (
    MESSAGES_ARMS,
    REAL_ARM,
    Curation,
    Experiment,
    gap_request,
    replica_request,
)
from bko.evaluate.filling import Logged
from bko.evaluate.holdout_candidates import FILLS, KEPT, REJECTED, Candidate
from bko.evaluate.named_runs import DEFAULT_RUN
from bko.evaluate.prepare import prepared, require_cells
from bko.evaluate.provenance import experiment_line, log_experiment
from bko.evaluate.reuse import Reuse
from bko.evaluate.run import score_holdout
from bko.evaluate.run_folder import (
    ARM,
    ASSUMED,
    BKO,
    REPLICA,
    SCORES_LOG,
    SPLIT,
    Folder,
    Key,
    check_folders,
    fields,
    fill_key,
)
from bko.evaluate.run_scores import tally_trainings
from bko.evaluate.scores import Measure, Score, Source, render
from bko.ontology.schema import FieldMapping
from bko.validate.checks import validate


logger = logging.getLogger("bko.evaluate")


def returned_attempt(lines: Sequence[Candidate]) -> int:
    """The last attempt whose lines read `returned`; 1 for a fill with no lines.

    Raises:
        IdentityError: If none does: a shortfall's partial fill, whose rows the file does not mark.
    """
    returned = [line.attempt for line in lines if line.returned]
    if lines and not returned:
        msg = f"holdout {lines[0].holdout}'s {lines[0].arm} {lines[0].fill} fill has no returned"
        msg += " attempt: a shortfall's partial fill, whose rows a rescore does not rebuild"
        raise IdentityError(msg)
    return max(returned, default=1)


def rebuilt(lines: Sequence[Candidate], request: Request, *, where: str) -> pd.DataFrame:
    """The rows a fill's last returned attempt kept, as `bko.evaluate.attempts.Attempt.rows` does.

    Each kept candidate counts toward the cell its own values name; the cells come in the
    request's grid order, and the rows in generation order within one.

    Args:
        lines: The fill's candidate lines.
        request: The request the fill answered.
        where: The fill, as a refusal names it.

    Raises:
        IdentityError: As `returned_attempt`, or if a kept candidate no longer passes validation
            or falls in no cell the request asks for.
    """
    attempt = returned_attempt(lines)
    kept = [line.candidate for line in lines if line.attempt == attempt and line.outcome == KEPT]
    frame = request.frame
    if not kept:
        return no_rows(frame)
    rows = validate(kept, frame=frame).accepted
    if len(rows) != len(kept):
        msg = f"{where}: {len(kept) - len(rows)} kept candidates no longer pass validation"
        raise IdentityError(msg)
    keys = stratum_keys(rows, Strata.CELL, axes=frame.cell_axes)
    frames = [rows.loc[[key == cell for key in keys]] for cell in request.quota]
    placed = sum(len(part) for part in frames)
    if placed != len(rows):
        msg = f"{where}: {len(rows) - placed} kept rows fall in no cell its request asks for"
        raise IdentityError(msg)
    return number(pd.concat([part for part in frames if len(part)]))


def tally(lines: Sequence[Candidate], template: Tally) -> Tally:
    """`template`'s reasons, counting `lines`: every line generated, every unrejected one passed.

    Each `dropped-` outcome names a `Drop`, since `bko.evaluate.holdout_candidates.read` refuses
    any other outcome.
    """
    passed = [line for line in lines if line.outcome != REJECTED]
    dropped = Counter(
        Drop(line.outcome.removeprefix("dropped-")) for line in passed if line.outcome != KEPT
    )
    return Tally(len(lines), len(passed), dropped, template.reasons)


class StoredArm:
    """A BKO arm answered from a run folder's candidates file, with no call.

    Each fill's attempts before its last returned one refuse, so the harness retries them as the
    run did and logs the same `arm` line.
    """

    def __init__(self, name: str, folder: Folder) -> None:
        """Answer `name`'s fills from `folder`'s candidate lines and `arm` lines' params."""
        self.name = name
        self._folder = folder
        self._tries: Counter[Key] = Counter()
        spec = MESSAGES_ARMS.get(name)
        prescribing = spec is not None and spec.prescribes
        curation = None if spec is None else spec.curation
        self._template = Attempt.tally_for(
            prescribing=prescribing,
            curating=curation is Curation.CLASSIFIER,
            ranking=curation is Curation.LIKELIHOOD,
        )

    def __call__(self, train: pd.DataFrame, request: Request) -> Baseline:
        """The fill's stored rows on its last returned attempt; a refusal before it.

        Raises:
            BaselineError: On an attempt the run's fill did not return.
            IdentityError: As `rebuilt`, or if its `arm` line is missing or its params are not a
                JSON object.
            EvaluationError: Outside a harness fill.
        """
        fill = CURRENT_FILL.get()
        if fill is None:
            msg = f"the stored arm {self.name} runs inside a harness fill only"
            raise EvaluationError(msg)
        key = (fill.holdout, fill.kind)
        self._tries[key] += 1
        lines = self._folder.lines.get((fill.holdout, self.name, fill.kind), ())
        expected = returned_attempt(lines)
        if self._tries[key] != expected:
            msg = f"{self.name}'s stored attempt {self._tries[key]} did not return; holdout"
            msg += f" {fill.holdout}'s {fill.kind} fill returned attempt {expected}"
            raise BaselineError(msg)
        _, arm = fill_key(self.name, fill)
        logged = self._folder.arms.get((fill.holdout, arm))
        if logged is None:
            msg = f"{self._folder.path / SCORES_LOG} logs no arm line for holdout"
            msg += f" {fill.holdout}'s {arm}, so its params are unknown"
            raise IdentityError(msg)
        where = f"{self._folder.path}'s holdout {fill.holdout} {self.name} {fill.kind} fill"
        return Baseline(
            rebuilt(lines, request, where=where), unit_weights(train), logged_params(logged)
        )

    def drain(self, holdout: int, source: Source) -> dict[Measure, float]:
        """The fill's candidate counts, read from its lines."""
        lines = self._folder.lines.get((holdout, self.name, FILLS[source]), ())
        return tally(lines, self._template).measures()


def refuse_partial_replica(folder: Folder) -> None:
    """Refuse a folder whose replica fill filled partially, as `shared` reads no partial replica.

    A BKO arm's partial gap fill is refused too, by `returned_attempt`, but for another reason: the
    candidates file does not mark the rows it kept, so they cannot be rebuilt. A baseline's partial
    replica is re-drawn as any baseline fill (`rows` and `panel` read it); `shared` refuses it
    because it reads a replica as a copy of every training cell. Only a folder whose `experiment`
    line sets `partial_replica` is read, since only that field lets a replica fill partially
    (`Experiment.partial_replica`); its partial replica's `arm` line names the shortfall under
    `short` in its params. A folder without the field is left to the rescore, as before the field
    existed, even where a classifier-curated Messages arm's replica names its own `short`
    (`bko.evaluate.guided`).

    Raises:
        IdentityError: If such a folder's replica `arm` line names a shortfall, or its params are
            not a JSON object (`logged_params`).
    """
    if folder.experiment.get("partial_replica", ASSUMED["partial_replica"]) != "true":
        return
    for (holdout, arm), line in sorted(folder.arms.items()):
        if not arm.endswith(REPLICA):
            continue
        short = logged_params(line).get("short")
        if short:
            shown = json.dumps(short, sort_keys=True, separators=(",", ":"))
            msg = f"{folder.path}'s holdout {holdout}'s {arm} fill is a partial replica, short"
            msg += f" of {shown}, which a shared rescore does not read; `rows` or `panel` read it"
            raise IdentityError(msg)


def logged_params(line: str) -> dict[str, object]:
    """The params an `arm` line logs.

    Raises:
        IdentityError: If they are not a JSON object.
    """
    # `json.JSONDecodeError` is a `ValueError`: malformed params fall through to the refusal.
    with suppress(ValueError):
        if isinstance(params := json.loads(fields(line)["params"]), dict):
            return params
    msg = f"the params of {line!r} are not a JSON object"
    raise IdentityError(msg)


def excluded(
    others: Sequence[Folder], holdout: int, gap: Request, replica: Request
) -> list[pd.DataFrame]:
    """Every BKO gap and replica row set of `others` on `holdout`, each checked by its `arm` line.

    Raises:
        IdentityError: If a fill its `experiment` line asks for has no `arm` line, or a rebuilt
            row set's attempt, rows or sha256 is not its `arm` line's.
    """
    found: list[pd.DataFrame] = []
    for other in others:
        for arm, name, kind in other.bko_fills():
            logged = other.arms.get((holdout, arm))
            if logged is None:
                msg = f"{other.path / SCORES_LOG} logs no arm line for holdout {holdout}'s {arm}"
                raise IdentityError(msg)
            lines = other.lines.get((holdout, name, kind), ())
            where = f"{other.path}'s holdout {holdout} {name} {kind} fill"
            rows = rebuilt(lines, gap if kind == "gap" else replica, where=where)
            got = (str(returned_attempt(lines)), str(len(rows)), digest(rows))
            if got != fields(logged).group("attempt", "added", "sha256"):
                msg = f"{other.path}'s rebuilt rows {got} differ from its line {logged!r}"
                raise IdentityError(msg)
            found.append(rows)
    return found


def _check_holdout(folder: Folder, holdout: int, logged: Logged) -> None:
    """Identity checks 3 and 4 for one rescored holdout: the harness's `split` and `arm` lines.

    `logged` holds the lines `score_holdout` logged, collected as it logged them, so the check
    holds whatever the process's logging setup.

    Raises:
        IdentityError: If a line differs from the folder's, or one is missing.
    """
    splits = [] if logged.split is None or not SPLIT.match(logged.split) else [logged.split]
    theirs = folder.splits.get(holdout)
    if splits != [theirs]:
        msg = f"holdout {holdout}'s split lines {splits} differ from {folder.path}'s"
        msg += f" {_shown(theirs)}"
        raise IdentityError(msg)
    lines = [fill.line for fill in logged.fills]
    arms = {(int(f["holdout"]), f["arm"]): m for m in lines if (f := ARM.fullmatch(m))}
    logged_arms = {key: line for key, line in folder.arms.items() if key[0] == holdout}
    for key in sorted(set(arms) | set(logged_arms)):
        if arms.get(key) != logged_arms.get(key):
            msg = f"{folder.path}'s holdout {holdout} arm {key[1]}: rescored"
            msg += (
                f" {_shown(arms.get(key))} differs from the logged {_shown(logged_arms.get(key))}"
            )
            raise IdentityError(msg)


def _shown(line: str | None) -> str:
    """A log line as a refusal quotes it; `no line` for a missing one."""
    return "no line" if line is None else repr(line)


def _exclude(
    others: Sequence[Folder],
    parts: Split,
    experiment: Experiment,
    frame: FrameSpec,
    *,
    rows: Sequence[FieldMapping],
    source_name: str,
) -> list[pd.DataFrame]:
    """`excluded` on the holdout `parts` splits, under the requests its harness makes.

    `rows` and `source_name` are the data's field rows and source name, which the gap request
    reads; it logs no `quota-rule` line, which `score_holdout` writes for the holdout.
    """
    ablated = prepared(parts, experiment, axes=frame.cell_axes).ablated
    train, seed = ablated.train, ablated.seed
    gap = gap_request(
        train,
        experiment,
        seed=seed,
        frame=frame,
        rows=rows,
        source_name=source_name,
        log=False,
    )
    return excluded(others, seed, gap, replica_request(train, experiment, seed=seed, frame=frame))


def _admit(folder: Folder, others: Sequence[Folder], *, run: str, experiment: Experiment) -> None:
    """Log each input folder's `shared folder=` line, then refuse `--with` on a copy-keeping run.

    Raises:
        IdentityError: If `others` are given and `experiment` keeps copied test records, whose
            split no other run's copies can share.
    """
    for each, role in ((folder, "folder"), *((other, "with") for other in others)):
        logger.info(
            "shared folder=%s role=%s log_sha256=%s candidates_sha256=%s",
            each.path,
            role,
            each.log_sha256,
            each.candidates_sha256 or "none",
        )
    if others and not experiment.decontaminate:
        msg = f"run {run!r} keeps copied test records (decontaminate=false), so no --with folder"
        msg += " can share its test split"
        raise IdentityError(msg)


def rescore(  # ruff: ignore[too-many-arguments]  (panel's two keywords beside the shared ones)
    folder: Folder,
    others: Sequence[Folder],
    *,
    run: str,
    experiment: Experiment,
    data: Data,
    arms: Mapping[str, Runner],
    models: Mapping[Model, Factory],
    uci: bool,
    after: Callable[[int, Logged, Sequence[Score]], None] | None = None,
    calibration: bool = False,
    extend_models: bool = False,
    reuse: Reuse | None = None,
) -> str:
    """Score `folder`'s run again, less every record `others` copy, and return the scores CSV.

    With no `others`, no holdout is marked, so the CSV is the bytes the run wrote; the `scores`
    line's `matches_folder=` says whether its sha256 is the one the folder's `scores` line logs.
    A run scored before a held-out row joined the harness gains that row, so it reads false
    without failing. A given `after` is called with each holdout's seed, its `Logged` lines and
    its scores, once its checks pass; `calibration` and `reuse` are `score_holdout`'s, and
    `extend_models` `check_folders`'. `shared`'s partial-replica refusal
    (`refuse_partial_replica`) sits in its command handler, not here, because `rows` and `panel`
    rescore through this function too and read a partial replica.

    Raises:
        IdentityError: As `check_folders`, `excluded` and `_check_holdout`, or if `others` are
            given for a run that keeps copied test records.
        EvaluationError, BaselineError: As `bko.evaluate.run.run`.
    """
    _admit(folder, others, run=run, experiment=experiment)
    frame = data.frame
    names = [m.value for m in models]
    check_folders(
        folder,
        others,
        run=run,
        current=experiment_line(run, experiment, names, frame=frame.name),
        data=data,
        uci=uci,
        extend_models=extend_models,
    )
    require_cells(experiment, frame)
    stored = {name: StoredArm(name, folder) for name in experiment.arms if name in BKO}
    runners = {**arms, **stored}
    _require_runners(experiment, runners)
    drains = {name: arm.drain for name, arm in stored.items()}
    log_experiment(run, experiment, names, frame=frame.name)
    scores: list[Score] = []
    blank: Counter[str] = Counter()
    total = len(experiment.holdout_seeds)
    for done, seed in enumerate(experiment.holdout_seeds, start=1):
        started = time.perf_counter()
        parts = held_split(data, seed)
        exclude = (
            None
            if not others
            else _exclude(
                others,
                parts,
                experiment,
                frame,
                rows=data.field_rows,
                source_name=data.name,
            )
        )
        logged = Logged()
        scored = score_holdout(
            parts,
            experiment,
            runners,
            models=models,
            drains=drains,
            frame=frame,
            exclude=exclude,
            logged=logged,
            calibration=calibration,
            rows=data.field_rows,
            source_name=data.name,
            reuse=reuse,
        )
        _check_holdout(folder, seed, logged)
        if after is not None:
            after(seed, logged, scored)
        scores += scored
        blank.update(logged.blank)
        elapsed = time.perf_counter() - started
        logger.info("holdout=%d done=%d/%d seconds=%.1f", seed, done, total, elapsed)
    tally_trainings(blank, total)
    text = render(scores)
    _log_scores(text, folder)
    return text


def _require_runners(experiment: Experiment, runners: Mapping[str, Runner]) -> None:
    """Refuse an experiment arm with no runner but the real arm, which has none.

    Raises:
        EvaluationError: If an arm has no runner.
    """
    missing = sorted(set(experiment.arms) - set(runners) - {REAL_ARM})
    if missing:
        msg = f"no runner for arms {missing}"
        raise EvaluationError(msg)


def _log_scores(text: str, folder: Folder) -> None:
    """Log the `scores` line: rows, sha256 and whether it is the folder's logged sha256."""
    sha = hashlib.sha256(text.encode()).hexdigest()
    matches = "true" if sha == folder.scores_sha256 else "false"
    logger.info("scores rows=%d sha256=%s matches_folder=%s", text.count("\n") - 1, sha, matches)


def add_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the `shared` subcommand to `commands`."""
    sharing = commands.add_parser(
        "shared", help="rescore a run's folder on the test split no compared run copies"
    )
    sharing.add_argument("run", nargs="?", default=DEFAULT_RUN, help="the named run; default: e1")
    sharing.add_argument("--folder", type=Path, required=True, help="the run's folder under runs/")
    sharing.add_argument(
        "--with",
        dest="others",
        type=Path,
        action="append",
        default=[],
        help="a compared run's folder, whose BKO rows leave the test split; repeatable",
    )
    sharing.add_argument(
        "--data-dir", type=Path, default=None, help="the data root; default: the repository's"
    )
    runtime.add_arguments(sharing, "distance_threads")
