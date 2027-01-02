"""A direct arm's fill re-drawn at its logged seed, and the facts behind each draw's concepts.

`redraw` draws a request again through `bko.generate.direct.sample` and takes the draws through an
`bko.evaluate.attempts.Attempt` as `bko.evaluate.direct.DirectArm` does, so its rows are the fill's
rows byte for byte when the code and the data are the run's. `Shares` holds each asked cell's
records and its label group's, from which `concept_facts` reads one concept's share, its parts,
its S-nodes and its label, and, given the hierarchy the draw reads
(`bko.generate.reduced_hierarchy.hierarchy_for`), each broad concept's part, and given the groups it
draws as one category (`bko.generate.exclusive`), each of their concepts' chance. `TreeShares` reads
a `bko-tree` draw's tree fields instead, through the draw's own
`bko.generate.tree_draw.TreeDraw`: each drawn leaf's parts at every level of its tree (ADR
`research/ancestor-shrunk-shares`).
`bko.evaluate.trace_direct` and `bko.evaluate.trace_perturb` read them (ADR
`research/record-explainability`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Mapping
from dataclasses import dataclass

import pandas as pd

from bko.baselines.request import Request
from bko.bkb.fusion import source_component
from bko.datasets.cells import cell_keys
from bko.evaluate.attempts import Attempt
from bko.evaluate.call_prompts import Json
from bko.evaluate.data import Data
from bko.evaluate.holdout_candidates import KEPT
from bko.gaps.observe import Cell, Observed, record_cells
from bko.gaps.shares import GROUP_WEIGHT, SharePart, share_parts
from bko.generate.direct import Draw, label_group, sample
from bko.generate.donors import _records, cell_records, members
from bko.generate.draw_spec import DEFAULT_SPEC, DrawSpec
from bko.generate.exclusive import NO_GROUPS, Exclusive
from bko.generate.hierarchy import Hierarchy
from bko.generate.reduced_hierarchy import ReducedHierarchy, unions
from bko.generate.tree import TOP, column_trees, leaf_concept
from bko.generate.tree_draw import Placed, TreeDraw
from bko.ontology.fragments import INDIVIDUAL
from bko.ontology.terms import Ontology


@dataclass(frozen=True, slots=True, eq=False)
class Redrawn:
    """A fill drawn again.

    Attributes:
        rows: The rows the arm returns.
        kept: The draws those rows came from, in generation order.
        drawn: Every draw, in generation order, as the attempt's candidate lines hold them.
    """

    rows: pd.DataFrame
    kept: tuple[Draw, ...]
    drawn: tuple[Draw, ...] = ()


def redraw(
    train: pd.DataFrame,
    request: Request,
    *,
    data: Data,
    ontologies: Mapping[str, Ontology],
    budget: int,
    tag: tuple[int, str],
    spec: DrawSpec = DEFAULT_SPEC,
    arm: str = "-",
) -> Redrawn:
    """Draw `request` at its seed as the direct arm does, with no other random draw.

    `spec` is the arm's (`bko.evaluate.experiment.DIRECT_ARMS`), and `arm` its name, for the
    draw's log lines.

    Raises:
        SamplingError: As `sample`.
    """
    drawn = sample(
        train,
        request.quota,
        rows=data.field_rows,
        ontologies=ontologies,
        name=data.name,
        seed=request.seed,
        frame=data.frame,
        tag=tag,
        spec=spec,
        arm=arm,
    )
    attempt = Attempt(train, request, budget * request.rows)
    draws: list[Draw] = []
    for cell, each in drawn.items():
        attempt.add(None, cell, len(each), [dict(draw.record) for draw in each])
        draws += each
    kept = tuple(draws[j] for j, seen in enumerate(attempt.seen) if seen.outcome == KEPT)
    return Redrawn(attempt.rows(), kept, tuple(draws))


class Shares:
    """Each asked cell's records and its label group's, as the direct sampler reads them."""

    def __init__(
        self,
        train: pd.DataFrame,
        cells: Collection[Cell],
        *,
        data: Data,
        ontologies: Mapping[str, Ontology],
        hierarchy: Hierarchy | ReducedHierarchy | None = None,
        exclusive: Exclusive = NO_GROUPS,
    ) -> None:
        """Observe `train`'s cells and the label groups of `cells`, counting what `hierarchy` reads.

        Raises:
            GapError: As `record_cells` and `label_group`.
        """
        rows, frame = data.field_rows, data.frame
        pairs = () if hierarchy is None else hierarchy.pairs
        several = unions(hierarchy)
        self._cells = record_cells(
            train, rows, name=data.name, axes=frame.cell_axes, pairs=pairs, several=several
        ).each
        self._groups = {
            label: label_group(
                train, label, rows, name=data.name, frame=frame, pairs=pairs, several=several
            )
            for label in {int(cell[2]) for cell in cells}
        }
        self._ontologies = ontologies
        self._hierarchy = hierarchy
        self._exclusive = exclusive

    def concepts(self, draw: Draw) -> tuple[Json, ...]:
        """`concept_facts` of every mapped concept at `draw`'s cell, in sorted order.

        Given a hierarchy, a broad concept's facts add `hierarchy`, its part at the cell as the
        draw reads it (`bko.generate.reduced_hierarchy.Part`), and a concept drawn in a category
        adds `exclusive` (`bko.generate.exclusive.Exclusive.facts`).
        """
        records, group = self._cells[draw.cell], self._groups[int(draw.cell[2])]
        parts = share_parts(records, group)
        share = {concept: part.share for concept, part in parts.items()}
        hierarchy = self._hierarchy
        pairs = {} if hierarchy is None else hierarchy.at(records.observed, group, share)
        categories = self._exclusive.facts(share)
        facts = []
        for concept, part in parts.items():
            fact = concept_facts(
                concept, part, draw.concepts, records.observed, group, self._ontologies
            )
            if concept in pairs:
                fact = {**fact, "hierarchy": dataclasses.asdict(pairs[concept])}
            if concept in categories:
                fact = {**fact, "exclusive": categories[concept]}
            facts.append(fact)
        return tuple(facts)


class TreeShares:
    """A `bko-tree` draw's facts: concept shares off the tree fields, then each drawn leaf."""

    def __init__(
        self,
        train: pd.DataFrame,
        cells: Collection[Cell],
        *,
        data: Data,
        ontologies: Mapping[str, Ontology],
    ) -> None:
        """Read each tree field's parts at each of `cells` through the draw's `TreeDraw`.

        Raises:
            GapError: As `Shares`.
            SamplingError: As `TreeDraw.at`, if a record's value of a tree field is not finite.
        """
        self._shares = Shares(train, cells, data=data, ontologies=ontologies)
        self._trees = column_trees(data.field_rows, data.frame, ontologies)
        self._read = {
            row.concept
            for row in data.field_rows
            if any(clause.field in self._trees for clause in row.when)
        }
        self._ontologies = ontologies
        frame = data.frame
        keys = cell_keys(train, axes=frame.cell_axes)
        draw = TreeDraw(self._trees)
        groups = {
            label: _records(members(train, label, frame), frame)
            for label in {int(cell[2]) for cell in cells}
        }
        self._placed: dict[Cell, dict[str, Placed]] = {
            cell: draw.at(cell, cell_records(train, keys, cell, frame), groups[int(cell[2])])
            for cell in cells
        }

    def concepts(self, draw: Draw) -> tuple[Json, ...]:
        """`Shares.concepts` of each concept no tree field reads, then each tree field's leaf.

        A leaf's entry names its field, the leaf, its concept and label (None for `unmapped`),
        and `parts`, each level's `TreePart` from the top's child down to the leaf.
        """
        facts = [f for f in self._shares.concepts(draw) if f["concept"] not in self._read]
        for column, tree in self._trees.items():
            leaf = tree.leaf(draw.record)
            parts = self._placed[draw.cell][column].parts
            path = [parts[leaf]]
            while path[-1].parent != TOP:
                path.append(parts[path[-1].parent])
            concept = leaf_concept(leaf)
            release = None if concept is None else self._ontologies.get(concept.partition(":")[0])
            term = None if release is None or concept is None else release.terms.get(concept)
            facts.append(
                {
                    "field": column,
                    "leaf": leaf,
                    "concept": concept,
                    "label": None if term is None else term.name,
                    "parts": [dataclasses.asdict(part) for part in reversed(path)],
                }
            )
        return tuple(facts)


def concept_facts(
    concept: str,
    part: SharePart,
    present: Collection[str],
    cell: Observed,
    group: Observed,
    ontologies: Mapping[str, Ontology],
) -> Json:
    """One concept's share at a cell, its parts with their counts, its S-nodes and its label.

    The label is the term's name in its pinned release, None when the release lacks it. Each
    fragment that holds a prior for the concept names one S-node: head `(concept, INDIVIDUAL)`,
    tail `(__Source__[concept], <fragment>)`. `dataset_fragment` gives a prior to each concept
    its records hold (`Observed.held`), so the S-node is named by that presence, whatever its
    probability.
    """
    release = ontologies.get(concept.partition(":")[0])
    term = None if release is None else release.terms.get(concept)
    snodes = [
        {"head": [concept, INDIVIDUAL], "tail": [[source_component(concept), seen.name]], "prob": p}
        for seen, p in ((cell, part.p_cell), (group, part.p_group))
        if concept in seen.held
    ]
    return {
        "concept": concept,
        "label": None if term is None else term.name,
        "present": concept in present,
        "share": part.share,
        "cell_prior": part.p_cell,
        "group_prior": part.p_group,
        "cell_records": part.n_cell,
        "cell_holders": cell.holders.get(concept, 0),
        "group_records": group.records,
        "group_holders": group.holders.get(concept, 0),
        "group_weight": GROUP_WEIGHT,
        "snodes": snodes,
    }
