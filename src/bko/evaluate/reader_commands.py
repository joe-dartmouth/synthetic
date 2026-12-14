"""The reader subcommands of `python -m bko.evaluate`: each reads a recorded run's files.

`bko.evaluate.__main__` dispatches `shared`, `rows`, `panel`, `privacy`, `truth`,
`representativeness` and `contradictions` to the handlers here; each reads its run through
`bko.evaluate.run_context`.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping

from bko.evaluate.added_contradictions import run_added
from bko.evaluate.context import Context
from bko.evaluate.contradictions import run as census
from bko.evaluate.data import Data, Dataset, dataset_releases, load
from bko.evaluate.donor_attacks import DONOR_ARMS
from bko.evaluate.errors import EvaluationError
from bko.evaluate.fill_store import Sources, kept_runners, read_fills
from bko.evaluate.membership import privacy
from bko.evaluate.named_runs import DEFAULT_RUN
from bko.evaluate.panel import panel
from bko.evaluate.provenance import log_versions
from bko.evaluate.representativeness import representativeness
from bko.evaluate.rows import creatable, store
from bko.evaluate.rows_read import RowsLine, read_rows
from bko.evaluate.run_context import named as named_run
from bko.evaluate.run_context import runs_root
from bko.evaluate.run_folder import KEPT_FILLS, read_folder
from bko.evaluate.scoring import data_dir
from bko.evaluate.shared import refuse_partial_replica, rescore
from bko.evaluate.truth import truth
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
    """Score the folder's run under the context's panel from its `--rows` store."""
    named = named_run(args.run, context)
    folder, rows = read_folder(args.folder), read_rows(args.rows)
    data = load(named.dataset, data_dir(args), named)
    return panel(
        folder,
        rows,
        store=args.rows,
        run=args.run,
        experiment=named.experiment,
        data=data,
        arms=named.arms,
        models=named.panel,
        uci=named.dataset is Dataset.UCI,
    )


def _privacy(args: argparse.Namespace, context: Context) -> str:
    """Read the run's privacy from its `--rows` stores, whose folders sit under the runs root.

    A run with an arm of `DONOR_ARMS` loads the pinned releases of the data's mapped concepts,
    which its fills are re-drawn under.
    """
    log_versions()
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
