"""Records drawn from the fused BKB's concept shares, with no API call.

The fused BKB holds, per mapped concept, a prior from the cell's dataset fragment and one from its
label group's (`bko.gaps.observe.dataset_fragment`), and every `is_a` S-node at probability 1, so
what a sampler can draw is each concept's presence. `bko.gaps.shares.shares` reads a concept's share
from the two priors; `sample` draws each concept present at its share, records the drawn set's
closure upward under `is_a`, and reads field values back from training records that show exactly the
drawn concepts of each field group, widening to either label's records, then to the label group's
nearest pattern, when neither the cell nor its label group shows them. Draws come from one
`numpy.random.default_rng(seed)`, consumed in quota, record and column order, so `bko.bkb` stays
standard-library only. ADR
`research/bkb-direct-generation` records each decision and its reasons. With `Presence.LOGIC`,
`sample` reads no share: each concept's presence comes from `bko.generate.logic`, and the drawn
set's closure is forced into the fields (ADR `research/logic-only-ablation`). At a spec with
`mapped=False`, `sample` reads an empty mapping table: no concept is drawn, and every column but
`age`, `sex` and the label is a free field (ADR `research/no-mapping-ablation`). At a spec with
`tree=True`, each tree field is drawn as one leaf of its ontology tree at its ancestor-shrunk share
(`bko.generate.tree` and `bko.generate.tree_draw`; ADR `research/ancestor-shrunk-shares`). At a
spec with `hierarchy` or `closed`, each `is_a` pair's broad concept is drawn given its narrow one
(`bko.generate.hierarchy`), or at `reduced` given whether any of its narrow ones is present
(`bko.generate.reduced_hierarchy`; ADR `research/bkb-direct-generation`). At a spec with
`exclusive`, a field whose concepts exclude each other is one category (`bko.generate.exclusive`).
With `Presence.POOLED`, `sample` draws as `mapped=False` does but for the units
`bko.generate.pooling` pools, each copied by the pooled rule (ADR
`research/matched-knowledge-controls`). At a spec with `donors=False`, `sample` reads only the
training split's age range (`bko.generate.knowledge_draw`).
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from functools import cache, partial
from types import MappingProxyType
from typing import cast

import numpy as np
import pandas as pd

from bko.datasets.cells import cell_keys
from bko.datasets.frames import FrameSpec, require_person
from bko.gaps.observe import Cell, CellRecords, by_concept, cell_key, record_cells
from bko.gaps.shares import GROUP_WEIGHT, label_only, nested, shares
from bko.generate.donors import (
    _Group,
    _label_groups,
    _observe_group,  # ruff: ignore[unused-import]  (re-exported)
    _pick,
    _pick_pooled,
    _records,
    _Source,
    cell_records,
    label_group,  # ruff: ignore[unused-import]  (re-exported)
)
from bko.generate.draw_spec import DEFAULT_SPEC, DrawSpec
from bko.generate.draws import (
    Draw,
    Record,  # ruff: ignore[unused-import]  (re-exported)
    draw_line,  # ruff: ignore[unused-import]  (re-exported)
)
from bko.generate.errors import SamplingError
from bko.generate.exclusive import Exclusive
from bko.generate.fields import FieldGroup, field_groups, free_fields
from bko.generate.hierarchy import Hierarchy, PairPart, log_pairs
from bko.generate.knowledge_draw import kb_sample
from bko.generate.logic import Component, components, implied, logic_assignment
from bko.generate.micro import MeanError, averaged_fields, fill_limits
from bko.generate.patterns import Sources, Widened, log_fallback, matching, showing, swap, widen
from bko.generate.pooling import pooled_for
from bko.generate.presence import Presence
from bko.generate.reduced_hierarchy import (
    ReducedHierarchy,
    draw_present,
    groups_for,
    hierarchy_for,
    share_present,
    unions,
)
from bko.generate.tree import column_trees
from bko.generate.tree_draw import TreeDraw, log_trees
from bko.ontology.schema import FieldMapping
from bko.ontology.terms import Ontology, closure


logger = logging.getLogger(__name__)


def sample(  # ruff: ignore[too-many-arguments]  (a draw's inputs beside its log names)
    train: pd.DataFrame,
    quota: Mapping[Cell, int],
    *,
    rows: Sequence[FieldMapping],
    ontologies: Mapping[str, Ontology],
    name: str,
    seed: int,
    frame: FrameSpec,
    tag: tuple[int, str] | None = None,
    spec: DrawSpec = DEFAULT_SPEC,
    steps: Counter[str] | None = None,
    arm: str = "-",
) -> dict[Cell, tuple[Draw, ...]]:
    """Draw `quota` records per cell from the fused BKB's concept shares.

    Per record: every concept but the label-only ones is drawn present at its share, in sorted
    order, a nested concept after the one inside it (`nested`); the label-only ones follow the
    cell's label. Then, in column order: `age` from a cell record, else a label-group record in
    the cell's band; `sex` and the label from the cell; each field group from one record showing
    exactly the group's drawn concepts, the cell's, else the label group's, else any training
    record's (step `either`), else a label-group record whose pattern differs from the drawn one in
    the fewest of the group's concepts (step `nearest`, which sets the draw's concepts of that group
    to the ones the record shows); and every other field from a cell record, else a label-group
    record. A widened group's fields are fallback fields, and a `widen` line per cell, field,
    step, pool size and substitution follows the `fallback` lines and counts its draws
    (`bko.generate.patterns.log_fallback`).

    Args:
        train: The training records, never the test split.
        quota: Records per cell, in the order drawn.
        rows: The field mappings.
        ontologies: Each loaded release by concept prefix, for the closure.
        name: The dataset's source name, as `bko.gaps.observe.record_cells` takes it.
        seed: The generator's seed.
        frame: The frame the records belong to.
        tag: The holdout and the fill the draw serves, which its `direct` and `fallback` lines
            name; they read `holdout=-1 fill=none` when None.
        spec: What the draw reads. Its `presence` says how each concept's presence is drawn:
            at its share, or by logic alone, which reads no share, draws every component of
            `bko.generate.logic` once per record, in component order, and then adds every mapped
            concept the drawn and label-only concepts imply through `is_a` and nesting before
            any field is read. At `mapped=False` the draw reads `rows` as empty, so it draws no
            concept and picks every column but `age`, `sex` and the label alone, from a cell
            record, else a label-group record. `min_donors` and `reuse_cap` limit who donates
            (ADR `research/sampler-donor-limits`): a unit whose cell holds fewer than
            `min_donors` records showing the drawn pattern reads the label group's, less the
            cell's under a cap and the cell's among them with none, and a record that
            has given a unit's values `reuse_cap` times in this call is skipped for that unit.
            The `direct` and `fallback` lines name its presence, after a ` name=value` token
            per other field off its default (`tokens`).
            When either limit is set, a `limits` line per cell follows its `direct` line and
            counts `floor_redirects`, the cell's picks below the floor with at least one
            matching cell record, `cap_skips`, its picks whose first pool held a donor at the
            cap, and under a floor with no cap `cell_picks`, the redirects that chose a record
            of the cell. At `tree=True`, each tree field leaves the concept draw and the field
            groups: per record, in column order, one uniform places its leaf by cumulative
            share over the leaves of positive share (`bko.generate.tree_draw.TreeDraw`, the
            cell's records against the label group's), and its value is
            copied from a record whose column shows the leaf, the cell's, else the label
            group's; the leaf's concept joins the draw's concepts. At `hierarchy` or `closed`,
            the cells and label groups count each `is_a` pair of drawn concepts, every concept
            takes its uniform in the order above, and presence is decided narrow before broad,
            a broad concept at its part's chance (`bko.generate.reduced_hierarchy.Part`); a
            `hier` line per cell, or at `reduced` a `pairs` line, counts the pairs and clamps. At
            `exclusive`, each of a group's concepts takes its uniform too, and the first's places
            the category (`bko.generate.exclusive`); an `exclusive` line per cell names the
            fields drawn so and the ones left out. At `Presence.POOLED`, the draw reads `rows`
            only for `bko.generate.pooling.pooled_for`. At `microaggregate`, a unit holding a
            numeric field but a banded first axis's is averaged over that many donors
            (`bko.generate.micro.Means.pick`), and a `micro-field` line per cell and averaged field
            follows the `limits` line.
        steps: When given, counts per widening step the draws reading a pool of that step, each
            as it is taken, so a call that raises keeps its counts so far.
        arm: The arm its `pairs` and `exclusive` lines name; `-` where none is given.

    Returns:
        Each cell's draws, in quota order.

    Raises:
        SamplingError: If `age` has no cell record and no label-group record in the cell's
            band, or a tree field no leaf of positive share; under a cap, if a unit's pool is
            empty once the donors at the cap, and below the floor the cell's records, are left
            out, a floor with no cap refusing no pick the draw without it makes; at
            `microaggregate`, if neither pool holds a class of k donors, naming the dataset, the
            frame, the holdout and the fill. A field group never refuses for want of a matching
            record: it widens (`bko.generate.patterns.widen`).
        GapError: As `bko.gaps.observe.record_cells` and `observe_records`, among them for a
            quota label no training record holds.
        ValueError: As `nested`, for nesting deeper or wider than one pair, as
            `bko.generate.logic.components`, for a component too large to enumerate, or as
            `bko.generate.reduced_hierarchy.hierarchy_for`, or at `donors=False` as
            `bko.generate.knowledge_draw.kb_sample`, naming the dataset, the frame, the holdout
            and the fill; at `donors=False`, `SamplingError` as `kb_sample`.
        ContractError: At `donors=False`, as `require_person`, if `frame` names its own axes.
    """
    presence = spec.presence
    mappings = tuple(rows) if spec.reads_concepts else ()
    holdout, fill = (-1, "none") if tag is None else tag
    try:
        if not spec.donors:  # It reads no training record beyond the age range's two ends.
            require_person(frame, "a draw with no donors")
            return kb_sample(
                quota,
                rows=rows,
                ontologies=ontologies,
                frame=frame,
                seed=seed,
                age_range=(int(train["age"].min()), int(train["age"].max())),
                tag=tag,
            )
        plan = _Plan(
            mappings,
            ontologies,
            frame,
            spec,
            pooled_for(rows, frame, spec, seed=seed, tag=(holdout, fill)),
            steps,
        )
    except ValueError as exc:
        msg = f"{name} frame={frame.name} holdout={holdout} fill={fill} cannot draw: {exc}"
        raise ValueError(msg) from exc
    cells = record_cells(
        train, mappings, name=name, axes=frame.cell_axes, pairs=plan.pairs, several=plan.several
    )
    keys = cell_keys(train, axes=frame.cell_axes)
    groups = _label_groups(
        train, keys, {int(c[2]) for c in quota}, mappings, name, frame, plan.pairs, plan.several
    )
    rng = np.random.default_rng(seed)
    everyone = cache(partial(_records, train, frame))
    drawn: dict[Cell, tuple[Draw, ...]] = {}
    for cell, count in quota.items():
        own = cell_records(train, keys, cell, frame)
        sources = plan.sources(cell, cells.each[cell], groups[int(cell[2])], own, everyone)
        logger.info(
            "direct holdout=%d fill=%s key=%s rows=%d records=%d group_records=%d%s presence=%s",
            holdout,
            fill,
            cell_key(cell),
            count,
            len(sources.own),
            len(sources.group),
            spec.tokens(),
            presence,
        )
        log_trees(holdout, fill, cell, sources.trees)
        if isinstance(plan.hierarchy, ReducedHierarchy):
            plan.hierarchy.log(arm, holdout, fill, cell, sources.pairs)
        elif plan.hierarchy is not None:
            # A plain `Hierarchy`'s `at` yields `PairPart`s alone.
            log_pairs(holdout, fill, cell, cast("Mapping[str, PairPart]", sources.pairs))
        if spec.exclusive:
            plan.exclusive.log(arm, holdout, fill, cell, sources.share)
        try:
            draws = tuple(plan.draw(sources, rng) for _ in range(count))
        except MeanError as exc:
            msg = f"{name} frame={frame.name} holdout={holdout} fill={fill} cannot draw: {exc}"
            raise SamplingError(msg) from exc
        if plan.limits is not None:
            plan.limits.log(holdout, fill, cell)
        if plan.means is not None:
            plan.means.log(holdout, fill, cell, draws, sources.group, sources.everyone)
        log_fallback(draws, plan.widened, (holdout, fill), spec.tokens(), presence)
        drawn[cell] = draws
    return drawn


def logic_components(
    rows: Sequence[FieldMapping], ontologies: Mapping[str, Ontology], frame: FrameSpec
) -> tuple[Component, ...]:
    """The components a logic-only draw of `rows` enumerates, built before any record is drawn.

    Raises:
        ValueError: As `nested` and `bko.generate.logic.components`.
    """
    plan = _Plan(tuple(rows), ontologies, frame, DrawSpec(presence=Presence.LOGIC))
    return () if plan.components is None else plan.components


def plan_hierarchy(
    rows: Sequence[FieldMapping],
    ontologies: Mapping[str, Ontology],
    frame: FrameSpec,
    spec: DrawSpec,
) -> Hierarchy | ReducedHierarchy | None:
    """The `hierarchy_for` a draw of `rows` at `spec` reads; None unless `spec.conditional`.

    Raises:
        ValueError: As `bko.generate.reduced_hierarchy.hierarchy_for`.
    """
    return _Plan(tuple(rows) if spec.mapped else (), ontologies, frame, spec).hierarchy


def plan_exclusive(
    rows: Sequence[FieldMapping],
    ontologies: Mapping[str, Ontology],
    frame: FrameSpec,
    spec: DrawSpec,
) -> Exclusive:
    """The groups a draw of `rows` at `spec` draws as one category, refused as `plan_hierarchy`."""
    return _Plan(tuple(rows) if spec.mapped else (), ontologies, frame, spec).exclusive


class _Plan:
    """What every draw reads: the concept order, the nesting, the groups and the free fields."""

    def __init__(
        self,
        rows: Sequence[FieldMapping],
        ontologies: Mapping[str, Ontology],
        frame: FrameSpec,
        spec: DrawSpec,
        pooled: Sequence[tuple[str, ...]] = (),
        steps: Counter[str] | None = None,
    ) -> None:
        """`spec` is the draw's; `pooled` holds the pooled rule's units; `steps` is `sample`'s."""
        self._frame = frame
        self._spec = spec
        self.limits, self.means = fill_limits(spec, rows, frame)
        self.trees = column_trees(rows, frame, ontologies) if spec.tree else {}
        self.tree_draw = TreeDraw(self.trees)
        rows = tuple(r for r in rows if not any(c.field in self.trees for c in r.when))
        self._by_concept = by_concept(rows)
        self._label_only = label_only(rows, frame=frame)
        self._inner_of = {outer: inner for inner, outer in nested(rows).items()}
        self._order = sorted(
            (c for c in self._by_concept if c not in self._label_only),
            key=lambda concept: (concept in self._inner_of, concept),
        )
        groups = field_groups(rows, frame=frame)
        self._first = {group.fields[0]: group for group in groups}
        self._pooled = {unit[0]: unit for unit in pooled}
        held = {field for unit in pooled for field in unit}
        self._free = frozenset(free_fields(rows, frame=frame)) - self.trees.keys() - held
        self._ontologies = ontologies
        self._drawn = frozenset(self._order)
        self.widened: Widened = Counter()
        self.steps: Counter[str] = Counter() if steps is None else steps
        self.components: tuple[Component, ...] | None = None
        self.hierarchy = hierarchy_for(
            self._order, self._inner_of, ontologies, rows=rows, spec=spec
        )
        self.exclusive: Exclusive = groups_for(self.hierarchy, self._order, rows=rows, spec=spec)
        self.pairs = () if self.hierarchy is None else self.hierarchy.pairs
        self.several = unions(self.hierarchy)
        if spec.presence is Presence.LOGIC:
            implies = [(inner, outer) for outer, inner in self._inner_of.items()]
            implies += [(c, a) for c in self._order for a in closure({c}, self._ontologies) - {c}]
            self.components = components(self._drawn, implies)

    def sources(
        self,
        cell: Cell,
        records: CellRecords,
        group: _Group,
        own: list[_Source],
        everyone: Callable[[], Sequence[_Source]],
    ) -> Sources:
        """What `cell`'s draws read: its shares, its pairs' parts and the records it copies.

        `everyone` gives every training record (`Sources.everyone`).
        """
        share = shares(records, group.observed) if self._spec.presence is Presence.SHARES else {}
        hierarchy = self.hierarchy
        return Sources(
            cell=cell,
            share=MappingProxyType(share),
            pairs={}
            if hierarchy is None
            else hierarchy.at(records.observed, group.observed, share),
            own=own,
            group=group.records,
            banded=[
                r for r, band in zip(group.records, group.bands, strict=True) if band == cell[0]
            ],
            trees=self.tree_draw.at(cell, own, group.records),
            everyone=everyone,
            categories=self.exclusive.categories(share),
        )

    def draw(self, sources: Sources, rng: np.random.Generator) -> Draw:
        """One record: its concepts, then its fields in column order, then the closure.

        Each pick reads the plan's `limits` when its spec sets any (`_choose`).
        """
        present = self._concepts(sources, rng)
        averaged: dict[str, tuple[int, ...]] = {}
        record: dict[str, int | float] = {}
        fallback: set[str] = set()
        read: dict[str, int] = {}
        shown: set[str] = set()
        stepped: dict[str, str] = {}
        for column in self._frame.columns:
            if column == self._frame.cell_axes.first.field:
                picked, fell, ids = self._choose(
                    sources.cell, (column,), sources.own, sources.banded, rng
                )
                fields: tuple[str, ...] = (column,)
            elif column == self._frame.cell_axes.second.field:
                record[column] = self._frame.cell_axes.second.code(str(sources.cell[1]))
                continue
            elif column == self._frame.label:
                record[column] = int(sources.cell[2])
                continue
            elif column in self.trees:
                fields = (column,)
                own, other = showing(sources.trees[column], sources.cell, rng, shown)
                picked, fell, ids = self._choose(sources.cell, fields, own, other, rng)
            elif column in self._pooled:
                fields, own, other = self._pooled[column], sources.own, sources.group
                picked, fell = _pick_pooled(
                    sources.cell, fields, own, other, rng, weight=GROUP_WEIGHT
                )
                ids = ()
            elif column in self._first:
                fields = self._first[column].fields
                picked, fell, ids = self._group(self._first[column], present, sources, rng, stepped)
            elif column in self._free:
                fields = (column,)
                picked, fell, ids = self._choose(
                    sources.cell, fields, sources.own, sources.group, rng
                )
            else:
                continue
            record.update({name: self._value(name, picked[1]) for name in fields})
            read.update(dict.fromkeys(fields, picked[0]))
            if fell:
                fallback.update(fields)
            if ids:
                averaged.update(dict.fromkeys(averaged_fields(fields, self._frame), ids))
        record = {column: record[column] for column in self._frame.columns}
        concepts = frozenset(present | shown)
        closed = closure(concepts, self._ontologies)
        return Draw(
            sources.cell, record, concepts, closed, frozenset(fallback), read, averaged, stepped
        )

    def _group(
        self,
        group: FieldGroup,
        present: set[str],
        sources: Sources,
        rng: np.random.Generator,
        stepped: dict[str, str],
    ) -> tuple[_Source, bool, tuple[int, ...]]:
        """A field group's pick: a record showing exactly its drawn concepts, else `widen`'s.

        The cell's records first, else the label group's, else `widen`'s pool, logged in
        `self.widened`, the draw in `steps` once per step `stepped` (its `Draw.widened`) lacks;
        a `nearest` pick sets the group's concepts in `present` to the ones its record shows.
        """
        own, other = matching(group, present, sources, self._by_concept)
        if own or other:
            return self._choose(sources.cell, group.fields, own, other, rng)
        other, widening = widen(group, present, sources, self._by_concept)
        step = widening.step
        if step not in stepped.values():
            self.steps[step] += 1
        stepped.update(dict.fromkeys(group.fields, step))
        picked = self._choose(sources.cell, group.fields, own, other, rng)
        apart = swap(widening, group, present, picked[0][1], self._by_concept)
        self.widened.update((field, step, len(other), *apart) for field in group.fields)
        return picked

    def _choose(
        self,
        cell: Cell,
        fields: tuple[str, ...],
        own: Sequence[_Source],
        other: Sequence[_Source],
        rng: np.random.Generator,
    ) -> tuple[_Source, bool, tuple[int, ...]]:
        """`_pick`, `_Limits.pick` or, for an averaged unit, `Means.pick`, with its donor ids."""
        if self.limits is None:
            return *_pick(cell, fields, own, other, rng), ()
        if self.means is None or not averaged_fields(fields, self._frame):
            return *self.limits.pick(cell, fields, own, other, rng), ()
        return self.means.pick(cell, fields, own, other, rng)

    def _concepts(self, sources: Sources, rng: np.random.Generator) -> set[str]:
        """The concepts drawn present: label-only ones by the label, each other at its share.

        By logic, each other comes from its component's draw, then `implied` adds what the drawn
        and label-only concepts imply.
        """
        label = {self._frame.label: int(sources.cell[2])}
        present = {
            concept
            for concept in self._label_only
            if any(row.applies(label) for row in self._by_concept[concept])
        }
        if self.components is not None:
            for component in self.components:
                present |= logic_assignment(component, rng)
            return implied(present, self._drawn, self._inner_of, self._ontologies)
        share = sources.share
        if self.hierarchy is not None and self.hierarchy.draws:
            uniforms = [rng.random() for _ in self._order]
            return draw_present(
                self.hierarchy, present, uniforms, share, sources.pairs, sources.categories
            )
        return share_present(
            self._order, self._inner_of, present, share, sources.categories, rng.random
        )

    def _value(self, field: str, record: Mapping[str, float]) -> int | float:
        value = record[field]
        return float(value) if field in self._frame.fractional else int(value)
