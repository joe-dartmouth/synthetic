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
(`bko.generate.hierarchy`; ADR `research/bkb-direct-generation`, Decision 12). With
`Presence.POOLED`, `sample` draws as `mapped=False` does but for the units `bko.generate.pooling`
pools, each copied by the pooled rule (ADR `research/matched-knowledge-controls`). At a spec with
`donors=False`, `sample` reads only the training split's age range (`bko.generate.knowledge_draw`).
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from functools import cache, partial
from types import MappingProxyType

import numpy as np
import pandas as pd

from bko.datasets.cells import SEXES, cell_keys
from bko.datasets.frames import FrameSpec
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
from bko.generate.fields import (
    FieldGroup,
    field_groups,
    free_fields,
)
from bko.generate.hierarchy import Hierarchy, log_pairs
from bko.generate.knowledge_draw import kb_sample
from bko.generate.logic import Component, components, logic_assignment
from bko.generate.micro import MeanError, averaged_fields, fill_limits
from bko.generate.patterns import (
    Sources,
    Widened,
    concepts_shown,
    log_widened,
    matching,
    showing,
    widen,
)
from bko.generate.pooling import pooled_for
from bko.generate.presence import Presence
from bko.generate.tree import column_trees
from bko.generate.tree_draw import TreeDraw, log_trees
from bko.ontology.schema import FieldMapping
from bko.ontology.terms import Ontology, ancestors


logger = logging.getLogger(__name__)


def sample(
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
    (`bko.generate.patterns.log_widened`).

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
            `min_donors` records showing the drawn pattern reads the label group less the
            cell's records, and a record that has given a unit's values `reuse_cap` times in
            this call is skipped for that unit. The `direct` and `fallback` lines name its
            presence, after a ` name=value` token per other field off its default (`tokens`).
            When either limit is set, a `limits` line per cell follows its `direct` line and
            counts `floor_redirects`, the cell's picks below the floor with at least one
            matching cell record, and `cap_skips`, its picks whose first pool held a donor at
            the cap. At `tree=True`, each tree field leaves the concept draw and the field
            groups: per record, in column order, one uniform places its leaf by cumulative
            share over the leaves of positive share (`bko.generate.tree_draw.TreeDraw`, the
            cell's records against the label group's), and its value is
            copied from a record whose column shows the leaf, the cell's, else the label
            group's; the leaf's concept joins the draw's concepts. At `hierarchy` or `closed`,
            the cells and label groups count each `is_a` pair of drawn concepts, every concept
            takes its uniform in the order above, and presence is decided narrow before broad,
            a pair's broad concept at its `bko.generate.hierarchy.PairPart` chance; a
            `hier` line per cell counts the pairs and the clamped complements. At
            `Presence.POOLED`, the draw reads `rows` only for `bko.generate.pooling.pooled_for`.
            At `microaggregate`, a unit holding a numeric field but `age` is averaged over that
            many donors (`bko.generate.micro.Means.pick`), and a `micro-field` line per cell and
            averaged field follows the `limits` line.
        steps: When given, counts, per widening step, the draws that read at least one field
            group from a pool of that step, each as the step is taken, so a call that then
            raises keeps its counts so far.

    Returns:
        Each cell's draws, in quota order.

    Raises:
        SamplingError: If `age` has no cell record and no label-group record in the cell's
            band, or a tree field no leaf of positive share; under a floor or a cap, if a unit's
            pool is empty once the records it bars or holds at the cap are left out; at
            `microaggregate`, if neither pool holds a class of k donors, naming the dataset, the
            frame, the holdout and the fill. A field group never refuses for want of a matching
            record: it widens (`bko.generate.patterns.widen`).
        GapError: As `bko.gaps.observe.record_cells` and `observe_records`, among them for a
            quota label no training record holds.
        ValueError: As `nested`, for nesting deeper or wider than one pair, as
            `bko.generate.logic.components`, for a component too large to enumerate, or as
            `bko.generate.hierarchy.Hierarchy`, or at `donors=False` as
            `bko.generate.knowledge_draw.kb_sample`, naming the dataset, the frame, the holdout
            and the fill; at `donors=False`, `SamplingError` as `kb_sample`.
    """
    presence = spec.presence
    mappings = tuple(rows) if spec.reads_concepts else ()
    holdout, fill = (-1, "none") if tag is None else tag
    try:
        if not spec.donors:  # bko-kb reads no training record beyond the age range's two ends.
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
    cells = record_cells(train, mappings, name=name, edges=frame.edges, pairs=plan.pairs)
    keys = cell_keys(train, edges=frame.edges)
    labels = {int(cell[2]) for cell in quota}
    groups = _label_groups(train, keys, labels, mappings, name, frame, plan.pairs)
    rng = np.random.default_rng(seed)
    drawn: dict[Cell, tuple[Draw, ...]] = {}
    for cell, count in quota.items():
        own = cell_records(train, keys, cell, frame)
        sources = plan.sources(
            cell,
            cells.each[cell],
            groups[int(cell[2])],
            own,
            cache(partial(_records, train, frame)),
        )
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
        if plan.hierarchy is not None:
            log_pairs(holdout, fill, cell, sources.pairs)
        try:
            draws = tuple(plan.draw(sources, rng) for _ in range(count))
        except MeanError as exc:
            msg = f"{name} frame={frame.name} holdout={holdout} fill={fill} cannot draw: {exc}"
            raise SamplingError(msg) from exc
        if plan.limits is not None:
            logger.info(
                "limits holdout=%d fill=%s key=%s floor_redirects=%d cap_skips=%d",
                holdout,
                fill,
                cell_key(cell),
                *plan.limits.taken(),
            )
        if plan.means is not None:
            plan.means.log(holdout, fill, cell, draws, sources.group, sources.everyone)
        for field, times in sorted(Counter(f for d in draws for f in d.fallback).items()):
            logger.info(
                "fallback holdout=%d fill=%s key=%s field=%s draws=%d%s presence=%s",
                holdout,
                fill,
                cell_key(cell),
                field,
                times,
                spec.tokens(),
                presence,
            )
        log_widened(plan.widened, (holdout, fill), cell, spec.tokens(), presence)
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
) -> Hierarchy | None:
    """The `Hierarchy` a draw of `rows` at `spec` reads; None unless `spec.conditional`.

    Raises:
        ValueError: As `bko.generate.hierarchy.Hierarchy`.
    """
    return _Plan(tuple(rows) if spec.mapped else (), ontologies, frame, spec).hierarchy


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
        """`spec` is the draw's; `pooled` holds the units the pooled rule copies.

        `steps` counts the draws per widening step (`sample`); a new `Counter` when None.
        """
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
        self.hierarchy = (
            Hierarchy(self._order, self._inner_of, ontologies, pseudo=spec.hierarchy)
            if spec.conditional
            else None
        )
        self.pairs = () if self.hierarchy is None else self.hierarchy.pairs
        if spec.presence is Presence.LOGIC:
            implies = [(inner, outer) for outer, inner in self._inner_of.items()]
            implies += [(c, a) for c in self._order for a in self._closure(frozenset({c})) - {c}]
            self.components = components(self._drawn, implies)

    def sources(
        self,
        cell: Cell,
        records: CellRecords,
        group: _Group,
        own: list[_Source],
        everyone: Callable[[], Sequence[_Source]] = tuple,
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
        stepped: set[str] = set()
        for column in self._frame.columns:
            if column == "age":
                picked, fell, ids = self._choose(
                    sources.cell, (column,), sources.own, sources.banded, rng
                )
                fields: tuple[str, ...] = (column,)
            elif column == "sex":
                record[column] = next(code for code, sex in SEXES.items() if sex == sources.cell[1])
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
        closure = self._closure(concepts)
        return Draw(sources.cell, record, concepts, closure, frozenset(fallback), read, averaged)

    def _group(
        self,
        group: FieldGroup,
        present: set[str],
        sources: Sources,
        rng: np.random.Generator,
        stepped: set[str],
    ) -> tuple[_Source, bool, tuple[int, ...]]:
        """A field group's pick: a record showing exactly its drawn concepts, else `widen`'s.

        The cell's records first, else the label group's. When neither shows the drawn pattern,
        the pick reads `widen`'s pool and counts in `widened`, and the draw counts in `steps`
        once per step, which `stepped`, the draw's steps so far, records; a `nearest` pick sets
        the group's concepts in `present` to the ones its record shows.
        """
        own, other = matching(group, present, sources, self._by_concept)
        if own or other:
            return self._choose(sources.cell, group.fields, own, other, rng)
        other, widening = widen(group, present, sources, self._by_concept)
        step = widening.step
        if step not in stepped:
            stepped.add(step)
            self.steps[step] += 1
        picked = self._choose(sources.cell, group.fields, own, other, rng)
        added = removed = 0
        if step == "nearest":
            held = present & set(group.concepts)
            shows = concepts_shown(group, picked[0][1], self._by_concept)
            added, removed = len(shows - held), len(held - shows)
            present -= held
            present |= shows
        apart = (len(other), widening.distance, added, removed)
        self.widened.update((field, step, *apart) for field in group.fields)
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

        By logic, each other comes from its component's draw, then `_implied` adds what the drawn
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
            return self._implied(present)
        share = sources.share
        if self.hierarchy is not None:
            uniforms = [rng.random() for _ in self._order]
            return self.hierarchy.present(present, uniforms, share, sources.pairs)
        for concept in self._order:
            inner = self._inner_of.get(concept)
            if inner is None:
                chance = share[concept]
            elif inner in present or share[inner] == 1:
                present.add(concept)
                continue
            else:
                chance = (share[concept] - share[inner]) / (1 - share[inner])
            if rng.random() < chance:
                present.add(concept)
        return present

    def _implied(self, present: set[str]) -> set[str]:
        """`present` with every drawn concept its `is_a` closure and nested pairs imply.

        Repeated until nothing joins, so a label-only concept whose ancestor is a nested inner
        brings that inner's outer too.
        """
        while True:
            grown = (
                present
                | (self._closure(frozenset(present)) & self._drawn)
                | {outer for outer, inner in self._inner_of.items() if inner in present}
            )
            if grown == present:
                return present
            present = grown

    def _closure(self, concepts: frozenset[str]) -> frozenset[str]:
        closed = set(concepts)
        for concept in concepts:
            prefix = concept.partition(":")[0]
            ontology = self._ontologies.get(prefix)
            if ontology is not None:
                closed |= ancestors(ontology, concept, prefix=prefix)
        return frozenset(closed)

    def _value(self, field: str, record: Mapping[str, float]) -> int | float:
        value = record[field]
        return float(value) if field in self._frame.fractional else int(value)
