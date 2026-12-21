"""The reader subcommands of `python -m bko.evaluate`: each reads a recorded run's files.

`bko.evaluate.__main__` dispatches `shared`, `rows`, `panel`, `privacy`, `truth`,
`representativeness`, `contradictions` and `widening` to the handlers here; each reads its run
through `bko.evaluate.run_context`.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import replace

from bko.evaluate import fit_log
from bko.evaluate.added_contradictions import run_added
from bko.evaluate.classifier import BENCH_MODELS, Model
from bko.evaluate.context import Context
from bko.evaluate.contradictions import run as census
from bko.evaluate.data import Data, Dataset, dataset_releases, load
from bko.evaluate.donor_attacks import DONOR_ARMS
from bko.evaluate.errors import EvaluationError
from bko.evaluate.fill_store import Sources, kept_runners, read_fills
from bko.evaluate.membership import privacy
from bko.evaluate.named_run import NamedRun
from bko.evaluate.named_runs import DEFAULT_RUN
from bko.evaluate.panel import models_of, panel
from bko.evaluate.provenance import log_versions
from bko.evaluate.representativeness import representativeness
from bko.evaluate.reuse import ReuseFiles
from bko.evaluate.rows import creatable, store
from bko.evaluate.rows_read import RowsLine, read_rows
from bko.evaluate.run_context import named as named_run
from bko.evaluate.run_context import runs_root
from bko.evaluate.run_folder import KEPT_FILLS, read_folder
from bko.evaluate.runtime import RUNTIME, log_runtime, running
from bko.evaluate.scoring import data_dir
from bko.evaluate.shared import refuse_partial_replica, rescore
from bko.evaluate.truth import truth
from bko.evaluate.widening import widening
from bko.evaluate.widening_fill import family
from bko.gaps.scope import load_scope


logger = logging.getLogger("bko.evaluate")


def _shared(args: argparse.Namespace, context: Context) -> str:
    """Rescore the folder's run less every `--with` folder's copies; read every file first.

    The folder, or a `--with` folder, whose replica filled partially is refused before the
    dataset is loaded (`refuse_partial_replica`). A kept arm's fill the folder's `fills.jsonl`
    holds is read from it and every other fill is drawn, a comparator outside the lock's refused
    (`kept_runners`), with `rows`' log lines under `shared` (`_kept`, `Sources.log`).
    """
    named = named_run(args.run, context)
    folder, others = read_folder(args.folder), [read_folder(path) for path in args.others]
    for each in (folder, *others):
        refuse_partial_replica(each)
    data = load(named.dataset, data_dir(args), named)
    kept = _kept(args, data, "shared")
    sources = Sources("shared")
    text = rescore(
        folder,
        others,
        run=args.run,
        experiment=named.experiment,
        data=data,
        arms=kept_runners(named.arms, kept, folder, sources),
        models=named.models,
        uci=named.dataset is Dataset.UCI,
    )
    sources.log(len(kept))
    return text


def _kept(args: argparse.Namespace, data: Data, command: str) -> Mapping[tuple[int, str], RowsLine]:
    """The kept fill lines of the folder's `fills.jsonl`, bound to the run, data and frame.

    It logs `<command> fills path=%s lines=%d sha256=%s`, the fill lines read and the sha256 of
    the bytes read, or `<command> fills none path=%s` for a folder without the file.
    """
    path = args.folder / KEPT_FILLS
    if not path.exists():
        logger.info("%s fills none path=%s", command, path)
        return {}
    fills = read_fills(path, run=args.run, data=data.digest, frame=data.frame.name)
    logger.info(
        "%s fills path=%s lines=%d sha256=%s", command, path, len(fills.lines), fills.sha256
    )
    return fills.lines


def _rows(args: argparse.Namespace, context: Context) -> str:
    """Rescore the folder's run and store every checked holdout's fills at `--rows`.

    A `--rows` path that exists, or whose directory does not, is refused before any file is read.
    A kept arm's fill the folder's `fills.jsonl` holds is read from it, bound to the run, the
    data's digest and frame, and every other fill is drawn (`kept_runners`). It logs `_kept`'s
    `rows fills` line and, once the store is written, `rows fills used kept=%d drawn=%d unused=%d`
    (`Sources.log`).
    """
    creatable(args.rows)
    named = named_run(args.run, context)
    folder = read_folder(args.folder)
    data = load(named.dataset, data_dir(args), named)
    kept = _kept(args, data, "rows")
    sources = Sources()
    text = store(
        folder,
        args.rows,
        run=args.run,
        experiment=named.experiment,
        data=data,
        arms=kept_runners(named.arms, kept, folder, sources),
        models=named.models,
        uci=named.dataset is Dataset.UCI,
    )
    sources.log(len(kept))
    return text


def _panel(args: argparse.Namespace, context: Context) -> str:
    """Score the folder's run under its panel from its `--rows` store, recording bench fits.

    The panel is the context's, with the models outside the lock the run's family adds
    (`models_of`); such a run records each of their fits in its `--fits` file. `--reuse`,
    `--reuse-rows` and `--reused` come together; the source reading's folder sits under the
    runs root (`--runs-dir`), and its run is a registered one or `e1`, the context's own.

    Raises:
        EvaluationError: If the three reuse flags are not given together, `--runs-dir` comes
            without them, or as `_refuse_fits`.
        FileExistsError, FileNotFoundError: As `bko.evaluate.rows.creatable`, for `--reused`.
    """
    flags = (args.reuse, args.reuse_rows, args.reused)
    if any(flag is None for flag in flags) and any(flag is not None for flag in flags):
        msg = "--reuse, --reuse-rows and --reused are given together or not at all"
        raise EvaluationError(msg)
    if args.runs_dir is not None and args.reuse is None:
        msg = "panel reads --runs-dir only for a --reuse source's folder, so it needs --reuse"
        raise EvaluationError(msg)
    if args.reused is not None:
        creatable(args.reused)
    named = named_run(args.run, context)
    models = models_of(args.run, context.runs, named.panel)
    _refuse_fits(args, models)
    folder, rows = read_folder(args.folder), read_rows(args.rows)
    data = load(named.dataset, data_dir(args), named)
    own = NamedRun(context.experiment, context.settings, context.dataset)
    with nullcontext() if args.fits is None else fit_log.recorded(args.fits):
        return panel(
            folder,
            rows,
            store=args.rows,
            run=args.run,
            experiment=named.experiment,
            data=data,
            arms=named.arms,
            models=models,
            uci=named.dataset is Dataset.UCI,
            reuse=None if args.reuse is None else ReuseFiles(*flags),
            root=runs_root(args, context),
            runs={**context.runs, DEFAULT_RUN: own},
        )


def _refuse_fits(args: argparse.Namespace, models: Mapping[Model, object]) -> None:
    """Refuse `--fits` where the panel's models outside the lock do not match it, before reading.

    Raises:
        EvaluationError: If a model of `BENCH_MODELS` is scored without `--fits`, `--fits` is
            given with none, it names the `--rows` store, the model's environment cannot run
            (`fit_log.require_tools`), or the machine is on battery or its power cannot be read
            (`fit_log.require_mains`).
        FileExistsError, FileNotFoundError: As `bko.evaluate.rows.creatable`.
    """
    benches = [str(model) for model in models if model in BENCH_MODELS]
    if benches and args.fits is None:
        msg = f"--fits is required: the models {benches} run outside the lock"
        raise EvaluationError(msg)
    if args.fits is None:
        return
    if not benches:
        msg = "--fits needs a model outside the lock, which this run's family does not score"
        raise EvaluationError(msg)
    if args.fits.resolve() == args.rows.resolve():
        msg = f"--fits names the --rows store, {args.fits}"
        raise EvaluationError(msg)
    creatable(args.fits)
    fit_log.require_tools(benches)
    fit_log.require_mains()


def _privacy(args: argparse.Namespace, context: Context) -> str:
    """Read the run's privacy from its `--rows` stores, whose folders sit under the runs root.

    A run with an arm of `DONOR_ARMS` loads the pinned releases of the data's mapped concepts,
    which its fills are re-drawn under. Above one process each worker's distance kernel runs at
    one thread, and the `runtime` line says so.
    """
    settings = RUNTIME.get()
    if settings.processes > 1:
        with running(replace(settings, distance_threads=1)):
            return _read_privacy(args, context)
    return _read_privacy(args, context)


def _read_privacy(args: argparse.Namespace, context: Context) -> str:
    """`_privacy` under the runtime it runs at."""
    log_versions()
    log_runtime()
    named = named_run(args.run, context)
    root = data_dir(args)
    data = load(named.dataset, root, named)
    ontologies = None
    if DONOR_ARMS & set(named.experiment.arms):
        concepts = {row.concept for row in data.field_rows}
        releases = dataset_releases(named.dataset, named)
        ontologies, _ = load_scope(concepts, root, releases=releases, open_url=named.open_url)
    return privacy(
        args.run,
        args.stores,
        experiment=named.experiment,
        data=data,
        runs=named.runs,
        root=runs_root(args, context),
        ontologies=ontologies,
    )


def _truth(args: argparse.Namespace, context: Context) -> str:
    """Read the run's fills against its removed records from its `--rows` stores."""
    log_versions()
    named = named_run(args.run, context)
    data = load(named.dataset, data_dir(args), named)
    return truth(
        args.run,
        args.stores,
        experiment=named.experiment,
        data=data,
        runs=named.runs,
        root=runs_root(args, context),
    )


def _representativeness(args: argparse.Namespace, context: Context) -> str:
    """Read the run's fills against their cells' fused shares from its `--rows` stores."""
    log_versions()
    named = named_run(args.run, context)
    data = load(named.dataset, data_dir(args), named)
    return representativeness(
        args.run,
        args.stores,
        experiment=named.experiment,
        data=data,
        runs=named.runs,
        root=runs_root(args, context),
    )


def _contradictions(args: argparse.Namespace, context: Context) -> str:
    """The census, or with `--rows` the named run's added rows, loading its data's releases.

    Raises:
        EvaluationError: If a run comes with `--dataset`, or a run or `--runs-dir` without
            `--rows`.
    """
    if args.datasets is not None and args.run is not None:
        msg = (
            f"contradictions --dataset reads the census of the named frames, which takes no run, "
            f"not {args.run!r}; a run's added rows are read with --rows"
        )
        raise EvaluationError(msg)
    if args.stores is None:
        if args.run is not None or args.runs_dir is not None:
            msg = "contradictions reads a run's added rows from its stores, so it needs --rows"
            raise EvaluationError(msg)
        return census(data_dir(args), context, args.datasets)
    log_versions()
    run = args.run or DEFAULT_RUN
    named = named_run(run, context)
    root = data_dir(args)
    data = load(named.dataset, root, named)
    concepts = {row.concept for row in data.field_rows}
    releases = dataset_releases(named.dataset, named)
    ontologies, _ = load_scope(concepts, root, releases=releases, open_url=named.open_url)
    return run_added(
        run,
        args.stores,
        data=data,
        ontologies=ontologies,
        experiment=named.experiment,
        runs=named.runs,
        root=runs_root(args, context),
    )


def _widening(args: argparse.Namespace, context: Context) -> str:
    """Split each `bko-direct` fill of the run and the `--against` run at its widened records.

    Each run is loaded as `trace` loads one, its data and its mapped concepts' releases
    (`bko.evaluate.widening_fill.family`).
    """
    log_versions()
    root = data_dir(args)
    run = family(args.run, args.folders, context, root)
    against = family(args.against, args.against_folders, context, root)
    return widening(run, against)
