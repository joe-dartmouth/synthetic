"""`python -m bko.evaluate panel`: score a recorded run's stored fills under the classifier panel.

`panel` rescores a folder through `bko.evaluate.shared.rescore` at `bko.evaluate.classifier.PANEL`
with the calibration measures, and makes no API call. Each BKO arm is a `StoredArm`, rebuilt from
the folder's candidates file; `none`, `class-weight` and `prior-shift`, which add no rows, are
regenerated; every other arm is a `StoredBaseline`, answered from the `rows` store. After a
holdout passes identity checks 3 and 4, `bko.evaluate.rows.compare_holdout` holds it to the strict
check 7 against the folder's `scores.csv`, admitting what `rows` admits and the panel models'
and the calibration measures (`admitted`), so any moved regression or boosting value exits 3. A
run family `EXTRA` names adds its models outside the lock, TabPFN's, to the panel (`models_of`).
Check 2 lets the panel's `models=` list extend the folder's. The whole reading runs inside
`threadpool_limits(limits=1)`, which bounds every thread-pool API threadpoolctl detects; the
documented command's `VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1` bounds Accelerate and OpenMP from
process start. ADR `research/classifier-panel` records the panel and how it reads a folder.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Final

from threadpoolctl import threadpool_limits

from bko.baselines.methods import Runner
from bko.datasets.run_folders import runs_dir_argument
from bko.evaluate import runtime
from bko.evaluate.classifier import BENCH_MODELS, MODELS, PANEL, Factory, Model
from bko.evaluate.data import Data
from bko.evaluate.errors import EvaluationError
from bko.evaluate.experiment import Experiment
from bko.evaluate.fill_store import REGENERATED, StoredBaseline, kept_arm
from bko.evaluate.filling import Logged
from bko.evaluate.named_run import NamedRun
from bko.evaluate.named_runs import DEFAULT_RUN, RUNS, wholes_of
from bko.evaluate.reuse import Reuse, ReuseFiles, model_settings, reading_line
from bko.evaluate.reuse_source import opened
from bko.evaluate.rows import ScoreKey, compare_holdout, folder_scores, held_out, subsampled
from bko.evaluate.rows_read import Rows, bind
from bko.evaluate.run_folder import Folder
from bko.evaluate.runs_comparators import CLASSIFIER_FAMILIES
from bko.evaluate.runs_confirmatory import CONFIRMATORY_CLASSIFIERS
from bko.evaluate.scores import CALIBRATION_MEASURES, Measure, Score, Source, suffixed
from bko.evaluate.shared import rescore


logger = logging.getLogger("bko.evaluate")

EXTRA: Final[Mapping[str, tuple[Model, ...]]] = MappingProxyType(
    {
        name: (model,)
        for families in (CLASSIFIER_FAMILIES, CONFIRMATORY_CLASSIFIERS)
        for name, model in families.items()
    }
)
"""The models outside the lock (`BENCH_MODELS`) each whole run's family adds to the panel: TabPFN
for its own runs and their slices (`runs_comparators.CLASSIFIER_FAMILIES` and
`runs_confirmatory.CONFIRMATORY_CLASSIFIERS`), which run on the third
machine (ADR `research/modern-comparators`)."""

ADMITTED: Final = frozenset(
    {
        *(
            suffixed(measure, model)
            for model in (*PANEL, *BENCH_MODELS)
            if model not in MODELS
            for measure in (Measure.RECALL, Measure.PRECISION, Measure.AUC_PR, Measure.AUC_ROC)
        ),
        *(
            suffixed(measure, model)
            for model in (*PANEL, *BENCH_MODELS)
            for measure in CALIBRATION_MEASURES
        ),
    }
)
"""The augmented measures `panel` writes beyond a folder scored at `MODELS`; a panel model's ROC
AUC only for a run that flags a cell by name."""


def models_of(
    run: str, runs: Mapping[str, NamedRun], base: Mapping[Model, Factory]
) -> Mapping[Model, Factory]:
    """The models `panel` scores `run` under: `base` less `BENCH_MODELS`, then its family's own.

    The family is `run`'s own `EXTRA` entry, or else the entries of the runs it slices, as
    `bko.evaluate.reference.reference_of` finds a run's family. Each model the family names comes
    from `base` when `base` holds it, so a test can stand in for it, else from `BENCH_MODELS`.
    """
    families = {run} if run in EXTRA else wholes_of(run, runs) & EXTRA.keys()
    extra = [model for family in sorted(families) for model in EXTRA[family]]
    found = {model: factory for model, factory in base.items() if model not in BENCH_MODELS}
    for model in dict.fromkeys(extra):
        found[model] = base.get(model, BENCH_MODELS[model])
    return found


def admitted(key: ScoreKey) -> bool:
    """Whether `panel` admits `key` beyond the folder's.

    It admits what `rows` admits (`held_out`), so a folder `rows` passes also passes here, and a
    panel model's or calibration measure's augmented key.
    """
    return held_out(key) or (key[2] == Source.AUGMENTED.value and key[3] in ADMITTED)


def runners(
    experiment: Experiment, arms: Mapping[str, Runner], rows: Rows, folder: Folder
) -> dict[str, Runner]:
    """Each non-BKO arm's runner: a `StoredBaseline` for a `kept_arm`, `arms`' for `REGENERATED`.

    BKO arms are `rescore`'s `StoredArm`s, and `REAL_ARM` has no runner; a `REGENERATED` arm
    `arms` lacks gets none, which `rescore` refuses.
    """
    found: dict[str, Runner] = {}
    for name in experiment.arms:
        if kept_arm(name):
            found[name] = StoredBaseline(name, rows.lines, folder)
        elif name in REGENERATED and name in arms:
            found[name] = arms[name]
    return found


def panel(  # ruff: ignore[too-many-arguments]  (the reuse source beside the reading's inputs)
    folder: Folder,
    rows: Rows,
    *,
    store: Path,
    run: str,
    experiment: Experiment,
    data: Data,
    arms: Mapping[str, Runner],
    models: Mapping[Model, Factory] = PANEL,
    uci: bool,
    reuse: ReuseFiles | None = None,
    root: Path | None = None,
    runs: Mapping[str, NamedRun] = RUNS,
) -> str:
    """Score `folder`'s run under `models`, with calibration, from `rows`; return the scores CSV.

    `rows` is the store read from `store`. It logs `panel rows=%s sha256=%s` first, then the
    `panel reading` line (`bko.evaluate.reuse.reading_line`), each model's settings digest
    computed once (`bko.evaluate.reuse.model_settings`), a
    `panel holdout=%d differing=%d partial=%d subsampled=true|false` line per holdout once its
    strict check 7 passes (`partial=` the fills whose `arm` line logs a shortfall), and
    `panel done holdouts=%d` after the last. A given `reuse` names an earlier reading's folder,
    the store it read and the `--reused` file to create: the source, opened under the runs root
    `root` and the registered `runs`, gives each model's rows whose inputs are equal
    (`bko.evaluate.reuse.Reuse`), and the CSV keeps the bytes of a full reading. The `--reused`
    file is written once the last holdout passes, before the
    `panel reuse reused=%d computed=%d` line, so a refused reading leaves none.

    Raises:
        IdentityError: As `bind`, `folder_scores`, `rescore`, `compare_holdout` and
            `bko.evaluate.reuse_source.opened`.
        EvaluationError: If `reuse` comes without `root`, or as `rescore`.
        BaselineError: As `rescore`.
        FileExistsError: If the `--reused` file exists.
    """
    if reuse is not None and root is None:
        msg = "panel reads a reuse source's folder under a runs root, so it needs one"
        raise EvaluationError(msg)
    sha = hashlib.sha256(store.read_bytes()).hexdigest()
    logger.info("panel rows=%s sha256=%s", store, sha)
    settings = model_settings(models, data.frame)
    logger.info("%s", reading_line(settings))
    bind(rows, folder, data.frame, run=run, data=data.digest)
    theirs = folder_scores(folder)
    reusing = None
    if reuse is not None and root is not None:
        source = opened(reuse.reading, reuse.rows, root=root, data=data, runs=runs)
        reusing = Reuse(source, experiment, data.frame, settings=settings, sink=reuse.sink)

    def after(holdout: int, logged: Logged, scored: Sequence[Score]) -> None:
        sampled = subsampled(logged.split)
        differing = compare_holdout(
            scored, theirs, holdout=holdout, admitted=admitted, sampled=sampled
        )
        partial = sum("short" in fill.baseline.params for fill in logged.fills)
        logger.info(
            "panel holdout=%d differing=%d partial=%d subsampled=%s",
            holdout,
            differing,
            partial,
            "true" if sampled else "false",
        )

    with threadpool_limits(limits=1):
        text = rescore(
            folder,
            [],
            run=run,
            experiment=experiment,
            data=data,
            arms=runners(experiment, arms, rows, folder),
            models=models,
            uci=uci,
            after=after,
            calibration=True,
            extend_models=True,
            reuse=reusing,
        )
    if reusing is not None:
        reusing.write()
        logger.info("panel reuse reused=%d computed=%d", reusing.reused, reusing.computed)
    logger.info("panel done holdouts=%d", len(experiment.holdout_seeds))
    return text


def add_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the `panel` subcommand to `commands`."""
    reading = commands.add_parser(
        "panel", help="score a run's stored fills under the classifier panel, with no verdict"
    )
    reading.add_argument("run", nargs="?", default=DEFAULT_RUN, help="the named run; default: e1")
    reading.add_argument("--folder", type=Path, required=True, help="the run's folder under runs/")
    reading.add_argument(
        "--rows", type=Path, required=True, help="the folder's store, which `rows` wrote"
    )
    reading.add_argument(
        "--data-dir", type=Path, default=None, help="the data root; default: the repository's"
    )
    reading.add_argument(
        "--runs-dir",
        type=runs_dir_argument,
        default=None,
        help="the root a --reuse source's folder sits under; default: runs/ beside the code",
    )
    runtime.add_arguments(reading, "distance_threads", "forest_threads")
    reading.add_argument(
        "--reuse", type=Path, default=None, help="an earlier panel reading's folder to copy from"
    )
    reading.add_argument(
        "--reuse-rows", type=Path, default=None, help="the store that earlier reading read"
    )
    reading.add_argument(
        "--reused", type=Path, default=None, help="the file each copied model's rows are listed in"
    )
    reading.add_argument(
        "--fits",
        type=Path,
        default=None,
        help="the file each fit of a classifier outside the lock is recorded in; required by a"
        " run whose family scores one, refused otherwise",
    )
