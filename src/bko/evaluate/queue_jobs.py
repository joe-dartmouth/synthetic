"""The job graph of a run family: every command its runs of record take, with flags and needs.

`plan` turns each request, a registered run's name and its first folder id, into the jobs the
documented commands give it: `score`, `rows` and `panel` per run, or per holdout slice of a
sliced run with a `merge` of the slices' scores and a `panel-merge` of their panel scores, then
the readings that apply to the run (`readings`). Each job carries its share of the cores as its
flags and as its weight, `cpu`, and a GPU slot, `gpu`, when its stage needs one. Outputs are
relative to the job's stage directory and inputs absolute, so a runner commits a finished stage
into the runs root.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from bko.baselines import bench
from bko.evaluate import fit_log, panel
from bko.evaluate.classifier import BENCH_MODELS, PANEL
from bko.evaluate.errors import EvaluationError
from bko.evaluate.experiment import PAID_ARMS, REAL_ARM
from bko.evaluate.named_run import NamedRun
from bko.evaluate.named_runs import RUNS, wholes_of
from bko.evaluate.reference import applies, reference_of
from bko.evaluate.run_folder import BKO


WIDTH: Final = 4
"""The most cores one `score`, `rows` or `panel` job is given as its flags."""

READINGS: Final = ("privacy", "truth", "representativeness", "contradictions")
"""Every reading a family may take, in plan order."""

FOLDER_ID: Final = re.compile(r"(?P<entry>[a-z]\d+)-(?P<n>\d+)", re.ASCII)
"""A request's first folder id, such as `e23-1`; match it with `fullmatch`."""

type Reading = Literal["privacy", "truth", "representativeness", "contradictions"]
type Stage = Literal["score", "rows", "panel", "merge", "panel-merge"] | Reading


@dataclass(frozen=True, slots=True)
class Job:
    """One command of a run family.

    Attributes:
        id: `<run>/<stage>`, unique in a plan.
        stage: The command.
        run: The run it reads: a slice for a slice's job, else the family.
        family: The requested run.
        folder: The final folder name under the runs root, also the folder under the stage.
        argv: The arguments after `-m bko.evaluate`; outputs relative to the stage, inputs
            absolute.
        stdout: Where its standard output goes, relative to the stage.
        stderr: Where its standard error goes, relative to the stage.
        outputs: Every file the job must leave, relative to the stage.
        optional: Files it may leave.
        commit: `folder` to move the whole folder, `files` to link each file into an existing
            one.
        needs: The ids of the jobs that must be complete before it starts.
        cpu: Its weight in cores.
        gpu: The GPU slots it holds.
    """

    id: str
    stage: Stage
    run: str
    family: str
    folder: str
    argv: tuple[str, ...]
    stdout: str
    stderr: str
    outputs: tuple[str, ...]
    optional: tuple[str, ...]
    commit: Literal["folder", "files"]
    needs: tuple[str, ...]
    cpu: int
    gpu: int


@dataclass(frozen=True, slots=True)
class _Family:
    """What every job of one request reads: its runs, folders, share and roots."""

    name: str
    slices: tuple[tuple[str, str], ...]
    """Each run that scores, with its folder: the slices in seed order, or the run alone."""
    home: str
    """The folder the readings go in: the whole's merged folder, or the run's own."""
    runs: Mapping[str, NamedRun]
    width: int
    cpus: int
    root: str
    data: tuple[str, ...] = ()
    """`--data-dir <abs>` when a data root was given, else nothing."""

    @property
    def sliced(self) -> bool:
        """Whether the family scores through holdout slices and merges them."""
        return self.slices != ((self.name, self.home),)


def readings(run: str, runs: Mapping[str, NamedRun]) -> tuple[Reading, ...]:
    """The readings of `READINGS` that `run` of `runs` takes, in that order.

    `privacy` when the run's family has a reference arm and a cell scope (`reference.applies`),
    `truth` when its experiment removes a cell, `representativeness` when `real` is an arm,
    `contradictions` always.

    Raises:
        EvaluationError: As `reference_of`, for a run privacy applies to whose family is
            misregistered.
    """
    experiment = runs[run].experiment
    taken: list[Reading] = []
    if applies(run, experiment, runs):
        reference_of(run, experiment, runs)
        taken.append("privacy")
    if experiment.removal is not None:
        taken.append("truth")
    if REAL_ARM in experiment.arms:
        taken.append("representativeness")
    return (*taken, "contradictions")


def plan(
    requests: Sequence[tuple[str, str]],
    *,
    cpus: int,
    runs_dir: Path,
    data_dir: Path | None,
    runs: Mapping[str, NamedRun] = RUNS,
    complete: Collection[str] = frozenset(),
) -> list[Job]:
    """Every job of each request, a run name and its first folder id, in request order.

    Args:
        requests: Each run of `runs` and the id its first folder takes.
        cpus: The cores the queue holds; each job's share is `min(WIDTH, cpus)`.
        runs_dir: The runs root its folders go in.
        data_dir: The data root every command but `merge` is given, or None for the default.
        runs: The registered runs.
        complete: The folders this queue's state records complete, which may exist.

    Raises:
        EvaluationError: If a run is unknown, a slice of a whole, has a paid arm, or has slices
            that do not partition its holdouts; an id is not `FOLDER_ID` of the run's entry; or
            a planned folder exists and is not in `complete`, or is planned twice.
    """
    width = min(WIDTH, cpus)
    root = str(runs_dir.absolute())
    data = ("--data-dir", str(data_dir.absolute())) if data_dir is not None else ()
    jobs: list[Job] = []
    for name, first in requests:
        family = _family(name, first, runs, width=width, cpus=cpus, root=root, data=data)
        jobs.extend(_jobs(family))
    _refuse_folders(jobs, runs_dir, complete)
    return jobs


def _family(
    name: str,
    first: str,
    runs: Mapping[str, NamedRun],
    *,
    width: int,
    cpus: int,
    root: str,
    data: tuple[str, ...],
) -> _Family:
    """The request `name` at `first`, its slices placed on consecutive folder ids.

    Raises:
        EvaluationError: As `plan`, for each check on one request.
    """
    if name not in runs:
        msg = f"{name!r} is not a registered run"
        raise EvaluationError(msg)
    if wholes := wholes_of(name, runs):
        msg = f"{name!r} is a slice of {', '.join(map(repr, sorted(wholes)))}; request the whole"
        raise EvaluationError(msg)
    paid = [arm for arm in runs[name].experiment.arms if arm in PAID_ARMS]
    if paid:
        msg = f"{name!r} has the paid arms {paid}; the queue runs free runs only"
        raise EvaluationError(msg)
    match = FOLDER_ID.fullmatch(first)
    if match is None or match["entry"] != name.partition("-")[0]:
        msg = f"{first!r} is not a folder id of the run {name!r}, such as"
        msg += f" {name.partition('-')[0]}-4"
        raise EvaluationError(msg)
    entry, start = match["entry"], int(match["n"])
    slices = _slices(name, runs)
    folders = [f"{entry}-{start + index}" for index in range(len(slices) + 1)]
    if not slices:
        placed = ((name, folders[0]),)
        home = folders[0]
    else:
        placed = tuple(zip(slices, folders, strict=False))
        home = folders[-1]
    return _Family(name, placed, home, runs, width, cpus, root, data)


def _slices(name: str, runs: Mapping[str, NamedRun]) -> list[str]:
    """The slices of `name` in `runs`, ordered by their first holdout seed; empty for none.

    Raises:
        EvaluationError: If the slices do not partition `name`'s holdout seeds.
    """
    slices = sorted(
        (other for other in runs if name in wholes_of(other, runs)),
        key=lambda other: runs[other].experiment.holdout_seeds[0],
    )
    if not slices:
        return []
    seeds = [seed for other in slices for seed in runs[other].experiment.holdout_seeds]
    whole = runs[name].experiment.holdout_seeds
    if len(seeds) != len(set(seeds)) or set(seeds) != set(whole):
        msg = f"the slices {slices} of {name!r} do not partition its holdouts {list(whole)}"
        raise EvaluationError(msg)
    return slices


def _jobs(family: _Family) -> list[Job]:
    """`family`'s jobs: each slice's chain, the merges of a sliced family, then its readings."""
    jobs = [job for run, folder in family.slices for job in _chain(family, run, folder)]
    if family.sliced:
        merges = (
            ("merge", family.home, "", "score"),
            ("panel-merge", f"{family.home}-panel", "-panel", "panel"),
        )
        jobs.extend(_merge(family, *merge) for merge in merges)
    jobs.extend(_reading(family, stage) for stage in readings(family.name, family.runs))
    return jobs


def _chain(family: _Family, run: str, folder: str) -> list[Job]:
    """The `score`, `rows` and `panel` jobs of `run`, which scores into `folder`.

    `rows` keeps `score`'s GPU slot and weight: a holdout with no kept fill refits its arms, so
    the reservation is the conservative one. `panel` takes a GPU slot and `--fits` when its
    models (`panel.models_of`) include one outside the lock.
    """
    arms = family.runs[run].experiment.arms
    benches = [bench.BENCH[method] for method in bench.BENCH if method.value in arms]
    cpu = max([family.width, *(spec.threads for spec in benches)])
    gpu = int(any(spec.device == "cuda" for spec in benches))
    share = str(family.width)
    flagged = ["--fills", f"{folder}/fills.jsonl"]
    named: list[str] = []
    if any(arm in BKO for arm in arms):
        flagged += ["--candidates", f"{folder}/holdout-candidates.jsonl"]
        named.append(f"{folder}/holdout-candidates.jsonl")
    if fit_log.bench_arms(arms):
        flagged += ["--fits", f"{folder}/fits.jsonl"]
        named.append(f"{folder}/fits.jsonl")
    score = _job(
        family,
        run,
        "score",
        folder,
        ("score", run, "--parallel-attempts", share, "--distance-threads", share, *flagged),
        outputs=named,
        optional=(f"{folder}/fills.jsonl",),
        needs=(),
        cpu=cpu,
        gpu=gpu,
    )
    store = f"{folder}-rows/rows.jsonl"
    rows = _job(
        family,
        run,
        "rows",
        f"{folder}-rows",
        (
            "rows",
            run,
            "--folder",
            f"{family.root}/{folder}",
            "--rows",
            store,
            "--distance-threads",
            share,
        ),
        outputs=[store],
        needs=(score.id,),
        cpu=cpu,
        gpu=gpu,
    )
    extra = any(model in BENCH_MODELS for model in panel.models_of(run, family.runs, PANEL))
    fits = [f"{folder}-panel/fits.jsonl"] if extra else []
    panel_job = _job(
        family,
        run,
        "panel",
        f"{folder}-panel",
        (
            "panel",
            run,
            "--folder",
            f"{family.root}/{folder}",
            "--rows",
            f"{family.root}/{store}",
            "--forest-threads",
            share,
            "--distance-threads",
            share,
            *(["--fits", *fits] if extra else []),
        ),
        outputs=fits,
        needs=(rows.id,),
        cpu=family.width,
        gpu=int(extra),
    )
    return [score, rows, panel_job]


def _merge(family: _Family, stage: Stage, folder: str, suffix: str, after: str) -> Job:
    """The merge of every slice's `<folder><suffix>/scores.csv`, after each slice's `after`."""
    scores = [f"{family.root}/{part}{suffix}/scores.csv" for _, part in family.slices]
    return Job(
        id=f"{family.name}/{stage}",
        stage=stage,
        run=family.name,
        family=family.name,
        folder=folder,
        argv=("merge", family.name, *scores),
        stdout=f"{folder}/scores.csv",
        stderr=f"{folder}/merge.log",
        outputs=(f"{folder}/scores.csv", f"{folder}/merge.log"),
        optional=(),
        commit="folder",
        needs=tuple(f"{run}/{after}" for run, _ in family.slices),
        cpu=1,
        gpu=0,
    )


def _reading(family: _Family, stage: Reading) -> Job:
    """The reading `stage` of every slice's store, its files linked into the family's folder."""
    stores = [
        flag
        for _, folder in family.slices
        for flag in ("--rows", f"{family.root}/{folder}-rows/rows.jsonl")
    ]
    processes = ("--processes", str(family.cpus)) if stage == "privacy" else ()
    folder = family.home
    needs = [f"{run}/rows" for run, _ in family.slices]
    if family.sliced:
        needs.append(f"{family.name}/merge")
    return Job(
        id=f"{family.name}/{stage}",
        stage=stage,
        run=family.name,
        family=family.name,
        folder=folder,
        argv=(stage, family.name, "--runs-dir", family.root, *stores, *processes, *family.data),
        stdout=f"{folder}/{stage}.csv",
        stderr=f"{folder}/{stage}.log",
        outputs=(f"{folder}/{stage}.csv", f"{folder}/{stage}.log"),
        optional=(),
        commit="files",
        needs=tuple(needs),
        cpu=family.cpus if stage == "privacy" else 1,
        gpu=0,
    )


def _job(
    family: _Family,
    run: str,
    stage: Stage,
    folder: str,
    argv: tuple[str, ...],
    *,
    outputs: Sequence[str],
    optional: tuple[str, ...] = (),
    needs: tuple[str, ...],
    cpu: int,
    gpu: int,
) -> Job:
    """A `score`, `rows` or `panel` job writing `scores.csv` and `scores.log` into `folder`."""
    return Job(
        id=f"{run}/{stage}",
        stage=stage,
        run=run,
        family=family.name,
        folder=folder,
        argv=(*argv, *family.data),
        stdout=f"{folder}/scores.csv",
        stderr=f"{folder}/scores.log",
        outputs=(f"{folder}/scores.csv", f"{folder}/scores.log", *outputs),
        optional=optional,
        commit="folder",
        needs=needs,
        cpu=cpu,
        gpu=gpu,
    )


def _refuse_folders(jobs: Sequence[Job], runs_dir: Path, complete: Collection[str]) -> None:
    """Refuse a folder two jobs commit whole, or one that exists and is not recorded complete.

    Raises:
        EvaluationError: Naming the folder.
    """
    seen: set[str] = set()
    for job in jobs:
        if job.commit != "folder":
            continue
        if job.folder in seen:
            msg = f"the folder {job.folder} is planned twice; give the requests apart ids"
            raise EvaluationError(msg)
        seen.add(job.folder)
        if job.folder not in complete and (runs_dir / job.folder).exists():
            msg = f"the folder {runs_dir / job.folder} exists and this queue did not complete it"
            raise EvaluationError(msg)
