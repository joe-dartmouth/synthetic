"""The fills `python -m bko.evaluate widening` splits: each family's run and its marked rows.

`family` reads one run family's folders and loads its data and releases as `trace` loads a run.
`masks` rebuilds a family's `bko-direct` gap fill on one holdout from its candidates file and
re-draws it at its `arm` line's seed under `trace`'s identity check, giving each row its draw's
`bko.generate.draws.Draw.widened` steps (ADR `research/automatic-mapping`, Decision 10).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from bko.evaluate.classifier import Factory, Model
from bko.evaluate.data import Data, Dataset, dataset_releases, digest, held_split, load
from bko.evaluate.errors import IdentityError
from bko.evaluate.experiment import DIRECT_ARM, Experiment, gap_request
from bko.evaluate.named_run import NamedRun
from bko.evaluate.prepare import Prepared, prepared, split_line
from bko.evaluate.redraw import redraw
from bko.evaluate.run_context import named as named_run
from bko.evaluate.run_folder import Folder, fields, read_folder
from bko.evaluate.shared import rebuilt
from bko.evaluate.trace_direct import arm_spec
from bko.evaluate.trace_lines import ordered, select
from bko.gaps.scope import load_scope
from bko.ontology.terms import Ontology


if TYPE_CHECKING:
    from bko.evaluate.context import Context


@dataclass(frozen=True, slots=True)
class Family:
    """One family's run, data and folders, as `widening` reads them.

    Attributes:
        run: The named run.
        experiment: Its experiment.
        data: Its loaded data.
        ontologies: The pinned releases of its data's mapped concepts, which a re-draw reads.
        models: The classifiers each form is scored under, the run's own.
        folders: The folders of the run or of its slices, which hold its holdouts once each.
        runs: The registered runs, which name a folder's slice.
        uci: Whether the run scores UCI Heart Disease (`check_folders`).
    """

    run: str
    experiment: Experiment
    data: Data
    ontologies: Mapping[str, Ontology]
    models: Mapping[Model, Factory]
    folders: tuple[Folder, ...]
    runs: Mapping[str, NamedRun]
    uci: bool


def family(name: str, paths: Sequence[Path], context: Context, root: Path) -> Family:
    """Read the run `name`'s folders at `paths` and load its data and releases from `root`.

    Raises:
        EvaluationError: As `bko.evaluate.run_context.named`.
        OSError: If a folder cannot be read.
        DatasetError: As `bko.evaluate.data.load`.
    """
    named = named_run(name, context)
    folders = tuple(read_folder(path) for path in paths)
    data = load(named.dataset, root, named)
    concepts = {row.concept for row in data.field_rows}
    releases = dataset_releases(named.dataset, named)
    ontologies, _ = load_scope(concepts, root, releases=releases, open_url=named.open_url)
    return Family(
        name,
        named.experiment,
        data,
        ontologies,
        named.models,
        folders,
        named.runs,
        named.dataset is Dataset.UCI,
    )


@dataclass(frozen=True, slots=True)
class Marked:
    """One family's `bko-direct` gap fill on one holdout, each row with its draw's steps.

    Attributes:
        ready: The holdout's prepared split, its `split` line the folder's.
        rows: The fill's rows, in the order `bko.evaluate.shared.rebuilt` places them.
        steps: Each row's widening steps, `either`, `nearest` or both; empty for an unwidened row.
        sha256: The rows' sha256, the `arm` line's.
    """

    ready: Prepared
    rows: pd.DataFrame
    steps: tuple[frozenset[str], ...]
    sha256: str

    @property
    def widened(self) -> frozenset[int]:
        """The positions of the widened rows."""
        return frozenset(i for i, steps in enumerate(self.steps) if steps)


def masks(family: Family, folder: Folder, holdout: int) -> Marked:
    """`folder`'s `bko-direct` gap fill on `holdout`, each row with its re-drawn draw's steps.

    The fill is rebuilt from the candidates file and re-drawn at its `arm` line's seed and spec
    (`bko.evaluate.trace_direct.arm_spec`), as `trace` re-draws it; each kept draw is placed at
    its row by `bko.evaluate.trace_lines.ordered`.

    Raises:
        IdentityError: If the holdout's split is not the folder's, the rebuilt or the re-drawn
            rows do not hash to the `arm` line's sha256, or as `rebuilt`, `ordered` and
            `arm_spec`.
        EvaluationError: As `select` and `arm_spec`.
    """
    data, experiment = family.data, family.experiment
    ready = prepared(held_split(data, holdout), experiment, axes=data.frame.cell_axes)
    if split_line(ready.ablated) != folder.splits.get(holdout):
        msg = f"holdout {holdout}'s split is not {folder.path}'s {folder.splits.get(holdout)!r}"
        raise IdentityError(msg)
    train = ready.ablated.train
    request = gap_request(
        train,
        experiment,
        seed=holdout,
        frame=data.frame,
        rows=data.field_rows,
        source_name=data.name,
        log=False,
    )
    fill = select(folder, holdout=holdout, arm=DIRECT_ARM)
    where = f"{folder.path}'s holdout {holdout} {DIRECT_ARM} fill"
    logged = fields(fill.line)["sha256"]
    rows = rebuilt(folder.lines.get((holdout, DIRECT_ARM, "gap"), ()), request, where=where)
    if digest(rows) != logged:
        msg = f"{where} rebuilt hashes to {digest(rows)}, not its arm line's {logged}"
        raise IdentityError(msg)
    spec = arm_spec(fill, data, family.ontologies)
    seeded = dataclasses.replace(request, seed=fill.seed)
    redrawn = redraw(
        train,
        seeded,
        data=data,
        ontologies=family.ontologies,
        budget=experiment.budget,
        tag=(holdout, fill.kind),
        spec=spec,
    )
    if digest(redrawn.rows) != logged:
        msg = f"{where} re-drawn at seed {fill.seed} hashes to {digest(redrawn.rows)}, not"
        msg += f" its arm line's {logged}"
        raise IdentityError(msg)
    order = ordered([draw.record for draw in redrawn.kept], seeded, where=where)
    steps = tuple(frozenset(redrawn.kept[k].widened.values()) for k in order)
    return Marked(ready, rows, steps, logged)
