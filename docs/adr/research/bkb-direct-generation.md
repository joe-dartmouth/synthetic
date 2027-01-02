---
status: accepted
topic: research
created: 2026-10-27
updated: 2027-01-01
---
# Direct generation draws each mapped concept at its fused share and reads fields from matching records

## Context

Every BKO arm of E1 generates through the Messages API, so its result mixes what the ontology
contributes with what the model's prior contributes; C1's Limits note that `cell`-level
candidates, whose prompt names no gap, closed the same per-subgroup gaps as `ontology`-level ones
([EVIDENCE.md](../../EVIDENCE.md#c1-gap-closure-after-fusion)). A sampler that draws records from
the fused BKB alone is free, seeded and sends nothing off the machine.

What the fused BKB holds fixes what such a sampler can draw. Every class component has one state,
the individual `a` (ADR `research/bko-fragment-encoding`); each dataset fragment is one prior per
mapped concept its records show, at that concept's share (ADR `research/dataset-fragment-encoding`);
and every `is_a` S-node has probability 1. There is no absent state, so a sampler cannot walk the
BKB choosing states; it can draw each concept's presence at a share read from the dataset priors,
and close the drawn set upward under `is_a`. The ontology fragments carry no prior, and the mapping
table says when a record shows a concept, never what values a concept implies (ADR
`research/ontology-mapping-design`). `bko-direct` therefore isolates the mapping table and the
data's concept shares, not the ontology's structure: its closure is recorded and never read into a
field.
A logic-only configuration of the same sampler draws presence from the ontology's constraints
instead (ADR `research/logic-only-ablation`), and a no-mapping configuration draws with an empty
mapping table (ADR `research/no-mapping-ablation`).

## Decision Drivers

* **Must draw only from what the fused BKB and the mapping table hold**, so the arm measures them
  and no model prior.
* **Must let a cell draw a concept its own records never show**, or the arm cannot close a
  per-subgroup gap.
* **Must write a candidates file `bko.validate`, the drop rule and `bko.fusion` read unchanged.**
* **Must be reproducible from a seed**, with `bko.bkb` kept standard-library only (ADR
  `research/bkb-layer-source`).

## Decision

1. **Share.** A concept's share in a cell is `s(c) = (n_c p_c + w p_g) / (n_c + w)`: `p_c` is
   the cell's dataset-fragment prior, `p_g` its label group's (every training record of the
   cell's label), each 0 where the fragment holds no S-node for the concept, `n_c` the cell's
   record count, and `w` is `bko.gaps.shares.GROUP_WEIGHT`, which is `UNDERREPRESENTED_BELOW`.
2. **Concepts are drawn independently, except a nested pair's.** Each concept but the label-only
   ones is drawn present when a uniform draw falls below its share. The order is sorted by name,
   with each concept that holds a nested one after the rest, so the nested one is drawn first. The
   nesting is read from the rows: one concept whose one row's codes lie strictly inside another's
   on the same field (`bko.gaps.shares.nested`); on UCI it pairs the two `restecg` rows,
   `HP:0001712` inside `HP:0003115`. The inner is drawn at its share; the outer is present when
   the inner is, and otherwise drawn at `(s_outer - s_inner) / (1 - s_inner)`, present outright
   when `s_inner = 1`. Only one level is drawn: a concept inside two others, or holding two, is
   refused.
3. **Closure upward** (`bko.ontology.terms.ancestors`, within each concept's release) is recorded in
   the draw log and, for `bko-direct`, never forces an ancestor's row: an ancestor with a row of its
   own, drawn absent, keeps its fields' absent side. Diabetes 130 shows why: `MONDO:0005016` appears
   without its ancestor `MONDO:0005300` in most records (ADR
   `research/data-contradiction-handling`).
4. **Label-only rows** (`MONDO:0006715`, `HP:0005145`, every row of which reads only the label)
   follow the cell's label: present in a target 1 cell, absent in a target 0 cell, drawing nothing.
5. **Field groups.** The rows' fields join when one concept's rows read both
   (`bko.generate.fields.field_groups`); on UCI this gives `cp`+`exang`, `oldpeak`+`slope`, and
   each other field a row reads alone, a cutoff row's field by the side of its `AtLeast` limit in
   `bko.ontology.mapping.FIELD_MAPPINGS`. Each group's fields are copied together
   from one record drawn uniformly from the cell's records that show exactly the group's drawn
   concepts, else from the label group's such records. When neither holds one, the pool widens:
   first to every training record, of either label, showing exactly the drawn concepts (step
   `either`); else to the label group's records whose shown concepts differ from the drawn ones
   in the fewest of the group's concepts (step `nearest`), and the draw's concepts of that group
   become the ones its record shows, so the record's fields and concepts agree. The attempt
   refuses (`SamplingError`) only when the label group holds no record. A concept drawn absent
   reads as the contrapositive of its rows: a matching record satisfies none of them. A group
   read from outside the cell is a fallback, recorded per field on the draw and logged per cell
   and field; a widened group is also logged on a `widen` line per cell, field, step, pool size
   and substitution with its draw count, and each attempt's draws that widened are counted per
   step on its `widened` line. The widening reads only on the draws that refused before it, and
   takes the same one `integers(n)` over its pool, so every draw that found a cell or label-group
   match is unchanged byte for byte.
6. **The other fields.** A field no row reads, such as UCI's `thalach`, comes from a cell record,
   else a label-group record. The first cell axis's field (`age` on a person frame) comes from a
   cell record, else a label-group record of the cell's first-axis value (on a person frame, its
   age band), so the record stays in its cell; each is a fallback when it comes from the label
   group. The second axis's field (`sex` on a person frame) and the label come from the cell (ADR
   [`research/generalised-cell-axes`](generalised-cell-axes.md)).
7. **Randomness.** One `numpy.random.default_rng(seed)`, held by `bko.generate.direct`, consumed in
   quota order, then record order. Per record, each concept but the label-only ones takes one
   `random()` in the order of Decision 2, a share of 0 or 1 included; an outer whose inner is
   present, or whose inner's share is 1, takes none. Then each pick of a record, in column order
   (the first axis's field, `age` on a person frame, then each field group at its first field, then
   each other field), takes one `integers(n)` over
   the `n` records it may read; numpy draws nothing when `n` is 1.
8. **The file.** A direct candidates file's call plan is `chunks(quota, per_call)` at
   `SETTINGS.per_call`, the plan a Messages run of the same request writes, so fusion's line
   checks read it unchanged. Its header is schema 2, naming `generator` `direct` and the `seed`,
   with `definition` and `guidance` null (ADR `research/gap-closure-design`). `--log` names the
   draw log: one `draw` line per record with its call, cell, position, drawn concepts, closure and
   fallback fields.
9. **Prescriptions.** `sample`'s draw at a request's seed also feeds `bko-skeleton`'s
   prescriptions (`bko.evaluate.skeleton`): each record's drawn concepts, label-only ones left
   out, become one line of a Messages request, which the model fills (ADR
   `research/record-generation-design`, What every level sends). The lines equal the draws
   `bko-direct` makes for the same request.
10. **Sources.** `Draw.sources` keeps, per field, the id of the training record the pick read.
    Keeping it adds no draw, so a seed's records are the same with or without it, and
    `bko.evaluate`'s `trace` re-draws a logged attempt to read it (ADR
    `research/record-explainability`).
11. **The draw spec.** The sampler takes a `DrawSpec` of `presence`, `mapped`, `min_donors`,
    `reuse_cap`, `tree`, `hierarchy`, `closed`, `pool`, `donors`, `microaggregate`, `reduced` and
    `exclusive`. At its default, shares and the mapping table, Decisions 1 to 3 apply and the arm is
    `bko-direct`. At logic, the arm is `bko-logic`: ADR `research/logic-only-ablation` replaces the
    share and the concept draw of Decisions 1, 2 and 7 with one uniform draw per component of
    consistent assignments, and the closure is read into fields in place of Decision 3. Decisions 4
    to 6, 8 and 10 hold for both, so the two arms differ only in presence and closure. At
    `mapped=False`, the arm is `bko-nomap`: ADR `research/no-mapping-ablation` reads an empty
    mapping table, so no concept is drawn and every field but `age`, `sex` and the label is a free
    field of Decision 6. At `min_donors=2` and `reuse_cap=1`, the arm is `bko-capped`: ADR
    `research/sampler-donor-limits` reads a pattern below the donor floor from outside the cell and
    skips a donor at the reuse cap, so only the pools of Decisions 4 to 6 change. At `bko-capped`'s
    limits with `microaggregate=3`, the arm is `bko-micro`: ADR `research/microaggregated-donors`
    writes each numeric field but `age` as the mean of three donors of one key class. At
    `tree=True`, the arm is `bko-tree`: ADR `research/ancestor-shrunk-shares` draws each tree field,
    a column whose rows partition its codes, as one leaf at its ancestor-shrunk share and copies it
    from a donor of that column alone, so its concepts leave Decisions 1, 2 and 5. At
    `hierarchy=0.0`, `hierarchy=20.0` and `closed=True`, the arms are `bko-hier-0`, `bko-hier-w` and
    `bko-hier-closed`: Decision 12 draws each `is_a` pair's broad concept given its narrow one, so
    only the pairs' concepts leave Decision 2. `bko-coherent` draws at the default spec, as
    `bko-direct` does, and then redraws Decision 6's free fields by sequential CART outside the
    sampler (ADR `research/free-field-synthesis`). `bko-direct-2` draws at `hierarchy=20.0`, as
    `bko-hier-w` does, and then redraws the free fields as `bko-coherent` does (ADR
    `research/bko-direct-candidate`). `bko-draw` draws at `hierarchy=20.0` with `reduced=True`,
    `min_donors=20` and `exclusive=True`: `reduced` needs `hierarchy`, Decision 13 draws each broad
    concept given whether any of its narrow ones is present, Decision 14 sets the donor floor,
    Decision 15 draws an exclusive field as one category, and the free fields are then redrawn as
    `bko-coherent` redraws them, under the redraw floor of Decision 14. At `presence` pooled, the
    arms are `bko-donor` (`pool` mapped), `bko-pool-random` (`pool` random) and `bko-pool-all`
    (`pool` all), and at logic with `donors=False` the arm is `bko-kb`, which reads no training
    record: ADR `research/matched-knowledge-controls` fixes all four. Of the core ablations of
    `bko-draw`, `bko-draw-base` draws at the default spec and `bko-draw-kb` at `bko-kb`'s. The
    others carry the floor of Decision 14, `min_donors=20`, but for `bko-draw-nofloor`:
    `bko-draw-nohier` beside `exclusive=True`, `bko-draw-nocoherent` beside `hierarchy=20.0`,
    `reduced=True` and `exclusive=True`, `bko-draw-noexclusive` beside `hierarchy=20.0` and
    `reduced=True`, `bko-draw-nomap` beside `mapped=False` and `bko-draw-logic` beside `presence`
    logic. `bko-draw-nofloor` draws at `hierarchy=20.0` with `reduced=True` and `exclusive=True`.
    `bko-draw-nohier`, `bko-draw-noexclusive`, `bko-draw-nomap` and `bko-draw-logic` then redraw the
    free fields as `bko-draw` does, and `bko-draw-nofloor` as `bko-coherent` does (ADR
    `research/bko-direct-candidate`, Core ablations).
12. **Conditional `is_a` draws.** Under `hierarchy` or `closed`, each `is_a` pair of drawn
    concepts (`bko.gaps.contradictions.is_a_pairs`), narrow `N` under broad `B`, draws `B` given
    `N`. With `n_c` and `w` as in Decision 1, `p` a source's prior of `N` and `c` its conditional
    of `B` given `N` (the S-node `bko.gaps.observe.conditional_fragment` holds; a source no record
    of which shows `N` contributes 0), `m = n_c p_c + w p_g` and `b = n_c p_c c_c + w p_g c_g`. At
    pseudo-count `h` the conditional is `c_h = (b + h) / (m + h)`, shrunk toward the `is_a`
    S-node's probability 1; `closed` sets `c_h = 1`. `N` is drawn at its share `s(N)`; `B` at
    `c_h` when `N` is present, else at the complement `(s(B) - s(N) c_h) / (1 - s(N))` clamped to
    [0, 1], which keeps `B`'s marginal at `s(B)` whenever the clamp does not fire. When
    `s(N) = 1`, `N` is always present and no complement is read. At `h = 0`, `c_0 = b / m` and
    the pair's joint is the two sources' joints weighted as Decision 1 weighs their priors. Each
    concept still takes one `random()` in Decision 7's order, and presence is then decided narrow
    before broad (`bko.gaps.shares.draw_order`), so a concept outside every pair is present
    exactly when `bko-direct` draws it present at the same seed. The `bko-hier` arms and
    `bko-direct-2` refuse three shapes, which `bko-draw` draws (Decision 13). A broad concept with
    two narrow ones is refused, so each broad concept has one conditional, as is a frame with no
    pair, which would draw as `bko-direct`, and a frame whose rows hold a nested pair: Decision 7
    spends no uniform on an outer concept whose inner one is present, so the two rules cannot share
    one stream. The registered pseudo-counts are 0 (`bko-hier-0`) and `w` (`bko-hier-w`);
    `bko-hier-closed`, which forces each pair's closure, is an ablation and registers no value.
    A spec with `tree` beside `hierarchy` or `closed` is refused: a tree field leaves the concept
    draw, so its pairs would have no conditional to read.
13. **Reduced pairs, `bko-draw`, `bko-draw-nocoherent` and `bko-draw-nofloor`.** At `hierarchy`
    with `reduced=True` the broad concept `B` is drawn given whether any of its narrow concepts,
    the set `K`, is present. What follows names `bko-draw`; the concept draw of
    `bko-draw-nocoherent` and of `bko-draw-nofloor` is the same, and `bko-draw-noexclusive`'s is
    too but for Decision 15.
    - *Pairs* (`bko.generate.reduced_hierarchy.selected_pairs`). A pair whose two concepts hold on
      disjoint codes of one field, and on nothing else, is dropped, since no record can show both;
      the mapping rows decide it, not the records. The rest are then reduced to their transitive
      reduction ([`aho-1972`](../../literature.md#ontologies-reasoners-and-knowledge-graphs)), so a
      pair implied only through a dropped one is kept.
    - *Part.* `m` and `b` are Decision 12's with the records showing any concept of `K` in place of
      those showing `N`, each record counted once, and the conditional `c` is `(b + h) / (m + h)`.
      `P` is the draw's own chance that any concept of `K` is present, and the complement is
      `(s(B) - P c) / (1 - P)`. With one narrow concept and no clamp the part is Decision 12's.
    - *Cap.* Only where that complement would clamp, `c` becomes `s(B) / P` with complement 0, or
      `1 - (1 - s(B)) / P` with complement 1, so `B` is drawn with marginal `s(B)`. Where `P` is at
      least the largest float below 1 (`bko.generate.hierarchy.always_present`), `B` is drawn at `c`
      with no complement and does not keep `s(B)`. *Nested pair* and Decision 15, under *`P` at 1*,
      each read a `P` just below 1 as 1. At `P = 0` the complement is `s(B)`. Here and under *Nested
      pair*, keeping `s(B)` is a statement about the concept draw, not about the row after widening:
      where no record shows the drawn pattern of `B`'s field group, Decision 5's `nearest` step
      writes the donor's concepts over the drawn ones, and `B`'s share of the rows can leave `s(B)`.
    - *`P` is exact*, computed in `Fraction` (`bko.generate.absent_sets`). A concept's marginal is
      its share, but for one whose own part has no complement: it enters `P` at its drawn marginal,
      the conditional. A chain of pairs can reach that, and `nhamcs`, a confirmatory frame, holds
      chains: each of its implied pairs (Rationale) spans one. Concepts whose descendant sets, each
      holding the concept itself, are disjoint are independent, unless Decision 15 draws concepts of
      both sets as one category, so there `P` is `1 - prod(1 - marginal)`. Concepts whose descendant
      sets overlap, or reach one category, form a group. `Pabs(S)`, the chance that every concept of
      `S` is absent, is the product over the groups of `S`, and a group of two or more is opened at
      `X`, its last concept decided:
      `Pabs(R + K_X) (1 - q0) + max(0, Pabs(R) - Pabs(R + K_X)) (1 - q1)`, with `+` the set union,
      `R` the other concepts of the group and `X`'s nested inner one, `K_X` the narrow concepts of
      `X`, and `q1` and `q0` the stored conditional and complement of `X`, `q0` the conditional too
      where `X` has no complement.
    - *The set count.* The plan counts the distinct groups, one-concept groups among them, that
      opening each broad concept's narrow concepts reaches, alone and with its nested inner one, and
      refuses a mapping above `2**14`. A cell can also hold the chance of one inner concept alone
      per nested pair, which the count leaves out. The bound limits the number of sets, not the time
      to count them. The graph comes only from committed mapping rows and pinned releases.
    - *Nested pair.* An outer concept `B` is present whenever its inner one `I` is, and `I` leaves
      `K`. With `a = Pabs({I})`, `k = Pabs(K)` and `ak = Pabs({I} + K)`, the part and its cap are
      read where `I` is absent: `P = 1 - ak / a`, `r = max(0, 1 - (1 - s(B)) / a)` in place of
      `s(B)`, and `t = max(0, 1 - (1 - c)(1 - k) / (a - ak))` in place of `c`. `B` keeps `s(B)`
      where `r > 0`, but for a `P` that is at least the largest float below 1, as under *Cap*; and
      `I` never appears without `B`. Where `I` is always present `B` is present; where `K` is empty,
      or `a - ak` is at most `2**-50` (`bko.generate.absent_sets.ROUNDING`), so that a narrow
      concept present with `I` absent is treated as none, `B` is drawn at `r`. Where `ak` itself is
      at most `2**-50`, `P` is read as 1, by the same bound. A nested outer concept's marginal,
      inside another concept's `P`, is `1 - a (1 - r)`, or `1 - a (1 - t)` where its part has no
      complement.
    - *Randomness.* Every concept takes one `random()` up front in Decision 2's order, and an outer
      concept's is ignored when its inner one is present. Decision 7 spends none there, so on a
      nested frame `bko-draw` is not seed-paired with `bko-direct`.
    - *No pair.* A mapping left with no kept and no nested pair draws each concept at its share, so
      `bko-draw`'s fill there is `bko-draw-nohier`'s byte for byte. Where the mapping also holds no
      exclusive group (Decision 15), `bko-draw-nofloor`'s is `bko-coherent`'s, and
      `bko-draw-nocoherent`'s is `bko-direct`'s wherever the floor of Decision 14 changes no pick.
    - *Refusals.* Chained or multiple nesting, as `bko-direct` (Decision 2); a mapping whose pairs
      hold a cycle, as where an outer concept is its inner one's descendant; and the set count.

    No run exercises the draw over narrow concepts that share a descendant. Only NVD's frame holds
    that shape, `score` refuses a frame that names its own axes (ADR
    [`research/generalised-cell-axes`](generalised-cell-axes.md), Decision 9), and no NVD record is
    drawn. No confirmatory frame holds it.
14. **Donor floor, `bko-draw`.** `bko-draw` draws at `min_donors=DRAW_FLOOR`
    (`bko.evaluate.direct_arms`), the gap threshold `UNDERREPRESENTED_BELOW` by reference, 20, with
    no reuse cap. A unit of Decisions 5 and 6, the first axis's field, a field group or a free
    field, whose cell holds fewer than 20 records showing the drawn pattern is copied by one uniform
    draw from the label group's matching records, the cell's among them; a widened pick reads its
    widened pool the same way (ADR `research/sampler-donor-limits`, Decision 8). So:
    - The concept shares and the rules of presence, the closure and the cell's codes are as without
      the floor. The drawn concepts of a fill need not be: concept draws and picks read one random
      stream, and a redirected pick can use a different count of random words than the cell's own
      pick (a pool of one uses none), so later concept draws can move.
    - Each label-group pool holds each of the cell's records once, so a cell record weighs in it as
      any other record does. The pick rests on that premise without checking it.
    - The floor counts the cell's matching records, not the pool's: the pool may itself hold fewer
      than 20.
    - The floor refuses no pick the draw without it makes.
    - A pick whose cell shows the pattern in no record, or in 20 or more, is made as the unfloored
      draw makes it. A fill where the floor redirects no pick and no cell is redrawn apart is the
      unfloored fill byte for byte. An emptied cell beside a cell under the floor need not keep its
      bytes, since the sampler reads one generator across the quota.
    - The coherent change follows the draw. For a cell holding at least one and fewer than 20
      training records it fits its trees on the split less those records (ADR
      `research/free-field-synthesis`, Decision 7), so no free field it redraws there copies a
      record of the cell. A cell whose label no other training record holds is not redrawn apart. A
      pick counts the cell records that show the unit's pattern; the change counts every training
      record of the cell.

    `bko-draw-nohier`, `bko-draw-nocoherent`, `bko-draw-noexclusive`, `bko-draw-nomap` and
    `bko-draw-logic` carry the floor, so each still removes its own part. `bko-draw-base` is
    `bko-direct`'s draw and `bko-draw-kb` copies no record, so neither carries it.
    `bko-draw-nocoherent` redraws no free field, so it carries the floor in its picks alone.
    `bko-draw-nofloor` is `bko-draw` without it, in the picks and in the redraw.

15. **Exclusive draw, `bko-draw`.** At `exclusive=True` a field whose concepts exclude each other is
    drawn as one category (`bko.generate.exclusive`). `bko-draw`, `bko-draw-nohier`,
    `bko-draw-nocoherent` and `bko-draw-nofloor` set it.
    - *Group.* An exclusive group is two or more concepts that are each read from one field and no
      other, every row a single `Codes` clause, with no code showing two of them. The mapping rows
      decide it, not the records. One code that two of them share leaves the whole field with no
      group, so the field of a nested pair, whose inner codes lie inside its outer ones, never holds
      one. A concept that also reads a second field, or that a row reads by two clauses or by an
      `AtLeast` limit, is in no group and is drawn on its own: two limits on one field both hold
      above the higher one. A group that holds the broad concept of a kept pair is left whole to the
      draw of each concept, since that concept is drawn given its narrow ones. Nothing else leaves a
      group out, so `bko-draw-nohier`, which reads no `is_a` pair, draws every group as one
      category.
    - *Chance.* Concept `i` is drawn at its share `s_i`, and no concept of the group at what the
      shares leave, `1 - sum(s_i)`. Shares that sum above 1 are each divided by their sum, and `P`
      reads the divided ones. A record shows at most one concept of a group, so rounding alone can
      take fused shares there; a sum above 1 by more than `2**-50` (`ROUNDING`) is divided the same
      way, and the sampler logs a warning that names the field and the sum.
    - *Randomness.* Each concept still takes one `random()` in Decision 2's order. The group's first
      concept's places the category, and the others' are read by nothing. So within a record every
      concept outside the group reads the uniform it reads without the field, and
      `bko-draw-noexclusive`, which is `bko-draw` with the field off, is seed-paired with it. Later
      records of a fill can move, for a pick from another pool can use a different count of random
      words, as in Decision 14.
    - *`P`.* Concepts of one exclusive group read one uniform, so they are dependent though they
      share no descendant. The chance that all of some of them are absent is 1 less the sum of their
      shares, so `P` over narrow concepts of one group is that sum. In `Pabs` they, and the concepts
      over them, stay in one group of Decision 13. Where all of that group are of one category it is
      read at once and opens no further set; any other is opened as Decision 13 opens it. So the
      composition is exact: with one more, independent, narrow concept of marginal `t`, `P` is
      `1 - (1 - sum(s_i)) (1 - t)`.
    - *`P` at 1.* Where the narrow concepts of `B` fill a group, `P` is 1, but their float shares
      can sum to just under it. So where at least one narrow concept of `B` is drawn in a category
      and `B` has no nested inner concept, a `1 - P` of at most `ROUNDING` reads `P` as 1: `B` is
      drawn at `c` with no complement, as under *Cap* of Decision 13. Where no narrow concept of `B`
      is drawn in a category, Decision 13's own limits apply alone, so this rule changes nothing in
      `bko-draw-noexclusive`.
    - *No pair.* A draw that reads no kept and no nested pair, and `bko-draw-nohier`'s on any frame,
      decides presence in a plain loop over the concepts (`bko.generate.reduced_hierarchy`,
      `share_present`) and draws the same categories there.
    - *Refusals.* `DrawSpec` refuses the field without the mapping table, at any presence but
      shares, beside `tree`, and beside `hierarchy` or `closed` without `reduced`. `bko-draw-nomap`,
      `bko-draw-logic` and `bko-draw-kb` read no concept share, so none of them can set it;
      `bko-draw-base` is `bko-direct`'s draw.

    Mapping rows hold such a group on two frames: `support2`, in `dzgroup` (6 concepts), `temp` (2)
    and `wblc` (2), and `acs`, in `OCCP` (511). No group of theirs is left out. `uci`'s `restecg`,
    the field of its nested pair, is the one field of any frame that a shared code leaves with no
    group. On every dataset but the two, `bko-draw` and `bko-draw-noexclusive` draw the same bytes,
    every frame of E24 and E25 among them.

## Rationale

A weighted share is the one way a cell can draw a concept it never shows without discarding what
it does show: the cell's prior alone could never close its own gap, and the label group's alone
would erase the cell. Weighting the group as `UNDERREPRESENTED_BELOW` records reads the fused
BKB's two priors at the count the gap request already calls enough, so a cell at the threshold weighs its own records and
its group's equally, and an empty cell draws its group's shares. The label group, not every
record, keeps the label's share: the population pools both labels, so a target 0 cell would draw
target 1 findings at the pooled rate.

`bko-direct` draws concepts independently because its BKB supports nothing more: it reads the
priors of `dataset_fragment` only, which represent no co-occurrence, and no conditional S-node of
a mapped `is_a` pair (ADR `research/dataset-fragment-encoding`, Decision and Consequences). The
`bko-hier` arms read that conditional (Decision 12), so the data's pairing of a narrow and a broad
concept, and the ontology's weight against it, can be measured beside `bko-direct`. `restecg` is
the one exception the table forces: its two `restecg` rows nest, so independent draws would produce
LVH without an abnormal EKG, a pattern no record shows, and the conditional keeps both shares as
marginals.

`bko-draw` reads the reduced pairs because Decision 12's rule cannot draw a confirmatory frame.
Counted by `bko.generate.direct.plan_hierarchy` at each arm's spec, from each frame's mapping rows
and pinned releases with no draw, fit or score (2026-12-27; Enforcement names the release test):

| Frame | `is_a` pairs | Kept | Broad concepts over several narrow ones | `bko-direct-2` |
|---|---|---|---|---|
| `support2` | 2 | 2 | 1, `MONDO:0004992` | refused: several narrow concepts |
| `nhanes` | 0 | 0 | 0 | refused: no pair |
| `physionet2012` | 0 | 0 | 0 | refused: no pair |
| `nhamcs` | 29 | 26 | 5 | refused: several narrow concepts |
| `acs` | 247 | 0 | 0 | refused: several narrow concepts |

Every `acs` pair is dropped, and `nhamcs`'s other 3 are implied. `uci` holds 1 kept pair and the
only nested pair of any frame. `nvd` holds 1,100 kept pairs, 1,828 implied ones and 188 broad
concepts over several narrow ones, 12 of them over narrow concepts that share a descendant, and
1,038 sets. On no other frame do narrow concepts share a descendant, so there `P` is the product,
but on `support2`: the two narrow concepts under `MONDO:0004992` are codes of `dzgroup`, one
category, so `P` is their sum (Decision 15).

One conditional given the union keeps one chance per broad concept, as Decision 12 has. It gives a
record showing one narrow concept the chance it gives one showing another. The cap is the price of
the pseudo-count: shrinking toward 1 over-draws a rare broad concept under a common narrow one, and
there the share, which the data states, is kept over the shrunk conditional, which it does not.
What the draw misses is the data's any-narrow share: `P` follows from the draw's shares, not from
the records' joint counts.

`bko-draw` draws an exclusive field as one category because independent draws ask such a field for
what no value of it can show. On `diabetes-codes-auto-local` the draw leaves broad concepts below
their fused shares
([E24](../../EVIDENCE.md#e24-reduced-hierarchy-draw-on-the-diabetes-130-and-uci-removals), Share
reading). Run `e24-122` of E24's Runs, a redraw of those fills that scores nothing, places the loss
in Decision 5's `nearest` step: the draw asks a field group for a pattern no record shows, and the
widening overwrites it. Two parts of the draw ask for such patterns. One is the independent draw of
concepts that share a field group. The other is the pseudo-count of Decision 12, which draws a broad
concept with a narrow one where no record shows the two together. Decision 15 removes the first
where one field holds the concepts and the mapping rows alone say that no value shows two of them.
It leaves the several-column form as it was: on `diabetes-codes-auto-local` and `nhamcs` a diagnosis
concept is read from several columns, a record can show two of them, and the draw can still ask for
a set that no record shows. `bko-direct` and `bko-draw-base` keep the independent draw.

The floor is there because a thinned cell's few records otherwise donate the whole fill. Two
10-holdout pilots read removed-cell recall with and without it, `e25-187` under the floor's first
rule and `e25-190` under Decision 14's
([E25](../../EVIDENCE.md#e25-core-ablations-of-bko-draw-on-the-diabetes-130-and-synthea-removals),
Runs); `e25-187` also holds the thinned cells' record counts against the rows asked and the distinct
`age` values a Synthea fill takes. Both are development readings, with no interval. The choice rests
on recall, and no privacy reading entered it. A floor with no cap bounds no donor's reuse, and the
privacy readings of `bko-draw` beside `bko-draw-nofloor` come from E25's thinned runs. The floor on
the coherent change has its own rule and readings (ADR `research/free-field-synthesis`, Rationale).

The value is read, not tuned: 20 is the count below which a cell is a gap, and the floor applies the
same count to the cell records that show a unit's pattern. Floor 50 read the same figures as 20 on
every pilot holdout (`e25-187`), as both piloted cells hold fewer than 20 records, so the pilot does
not separate the two.

Copying a group's fields from one matching record, instead of drawing each value inside its side,
keeps every value a training value and every within-group combination one a record holds, so a
record passes validation by construction and the numeric fallback the unit asked for is the same
record draw at the label group. `bko-direct` records closure rather than reading it into fields
because the ontology fragments carry no prior: forcing an ancestor's row would assert values no
share supports. `bko-hier-closed` forces it as an ablation arm only, to bound what the `is_a`
S-node alone does to a fill.

Run `g2-4` over E1's 100 holdouts
([EVIDENCE.md](../../EVIDENCE.md#g2-direct-generation-from-the-fused-bkb), G2) measured validity
1.0000 with 0 drops and no attempt refused; 0 test copies; replica quality, column shapes and
column pair trends 0.9295, 0.9681 and 0.8910; and a privacy margin of +0.0375 [0.0154, 0.0597]
(the `unjudged criterion=privacy` line of `runs/g2-4/criteria.log`), added rows sitting closer to
the training rows than `bko`'s.

## Consequences

**Gained**: a free, seeded arm that sends nothing off the machine and isolates what the mapping
table and the data's concept shares contribute; candidates `bko.validate` and `bko.fusion` read
unchanged. The arm `bko-direct` of the named run `g2` (`bko.evaluate.direct`) runs the sampler on
each of E1's requests, seeded by the request's seed, through the attempt bookkeeping a BKO arm uses,
writing each record to the per-holdout candidates file with a null call. E9's runs add
`bko-logic` beside it on E6's frame (ADR `research/logic-only-ablation`), and `bko-nomap` draws
it without the mapping table (ADR `research/no-mapping-ablation`).
**Accepted**: `bko-direct` reads nothing the ontology fragments add beyond the closure it records,
so it cannot test the ontology's structure, which `bko-logic` reads instead; within-group values are
copies of training records, so the arm's privacy and test-copy readings matter; a draw whose pattern
no cell or label-group record shows copies another label's record or the label group's nearest
pattern, so its group holds concepts the share did not draw together (Decision 5); `bko-draw`'s
capped conditional is not the shrunk one the data and the pseudo-count give, and its draw over
dependent narrow concepts has no run behind it (Decision 13); a broad concept keeps its share in the
concept draw and can lose it in the row after widening (Decision 13); the exclusive draw has no
development run behind it, only planted tests and the plan of each frame's rows, as
[RESEARCH](../../RESEARCH.md#disclosure) discloses, so no development `privacy` reading covers it
either; `min_donors` counts the cell's records alone, so a code few records hold, such as a rare
`OCCP` code, can be copied from few donors (Decision 14); the exclusive draw does not reach concepts
read from several columns, so `diabetes-codes-auto-local` and `nhamcs` can still draw sets no record
shows (Decision 15); below the floor, `bko-draw` copies from a pool in which a thin cell's records
are among the label group's, so what they say about their own values reaches its fill through the
concept shares, their share of that pool and, in a cell of 20 training records or more, the coherent
change (Decision 14); no donor's reuse is bounded.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| Walking the fused BKB's states | Every class component has one state, so there is no absent state to choose | 2026-10-26 |
| The cell's prior alone | A concept the cell never shows has share 0, so no per-subgroup gap could close | 2026-10-26 |
| The population's prior as the second fragment | Pools both labels, so a target 0 cell draws target 1 findings at the pooled rate | 2026-10-26 |
| Each numeric value drawn inside its cutoff side from the field's own distribution | Breaks the within-group combinations records hold (`oldpeak` with `slope`, `cp` with `exang`) and needs a second fallback rule | 2026-10-26 |
| Forcing every closed ancestor's row | The ontology fragments carry no prior, so it asserts values no share supports; see Rationale | 2026-10-26 |
| Independent `restecg` concepts | Draws LVH without an abnormal EKG, a pattern no record shows | 2026-10-26 |
| A random generator inside `bko.bkb` | `bko.bkb` stays standard-library only (ADR `research/bkb-layer-source`) | 2026-10-26 |
| An `age` read from any label-group record when the cell holds none | The record would name another cell, and the join drops it as off-cell | 2026-10-27 |
| Refusing the attempt when no cell or label-group record shows a field group's drawn pattern | On `diabetes-codes`, a thin cell's rare diagnosis concept is drawn at its cell-weighted share beside common ones, and no training record shows the pair; every derived retry seed draws from the same shares, so `e15-thina` and `e15-thinb` stopped (`refused holdout=1` and `refused holdout=10`, `arm=bko-direct attempts=5`, at commit `481f910`) | 2026-12-01 |
| Widening to either label's records only | 4 of the 5 refused draws of `e15-thinb`'s holdout 10 drew a pair no training record of either label shows, so an exact match over every record still refuses | 2026-12-01 |
| Widening to a coarser `is_a` ancestor of the drawn concepts | A code maps to one concept and the closure is never read into a field (Decision 3), so no record shows an ancestor in place of the drawn concept; the ancestors of a refused pair are not concepts of its group | 2026-12-01 |
| Dropping the rarest drawn concept until a record matches | Needs an order over concepts the shares do not give, and can drop more than one concept where the nearest pattern differs by one | 2026-12-01 |
| Reading the closure into `bko-direct` | It would change every recorded run's draw, and the data shows each Diabetes 130 pair's narrow concept without its broad one in most records; the `bko-hier` arms measure the conditional and the forced closure beside it (Decision 12) | 2026-11-25 |
| Decision 12's refusals in the composite arm: several narrow concepts, no pair, a nested pair | They refuse every confirmatory frame (Rationale), so no confirmatory run could draw the candidate; Decision 13 replaces them for `bko-draw`, and `bko-direct-2` keeps them | 2026-12-28 |
| The uncapped conditional with a clamped complement in `bko-draw` | Where the complement clamps, the broad concept is not drawn at its fused share: a rare one under a common narrow one is drawn above it; [E24](../../EVIDENCE.md#e24-reduced-hierarchy-draw-on-the-diabetes-130-and-uci-removals) registers the reading of every broad concept's drawn share against its fused share, capped or not (Configuration, Share reading) | 2026-12-26 |
| The product `1 - prod(1 - share)` on dependent narrow concepts | Two narrow concepts over one descendant are not independent: with the descendant and both at 1/2 and both conditionals at 3/4, `P` is 11/16 and the product gives 3/4 | 2026-12-27 |
| A bound of 12 concepts on dependent narrow concepts | It would refuse `nvd`, whose sets number 1,038 | 2026-12-27 |
| The nested inner concept as one more narrow concept | The outer concept would be drawn at a chance below 1 where the inner is present, so the inner would appear without its outer, a pattern no record shows | 2026-12-27 |
| The `is_a` part joined to the nested inner concept by an OR | The outer concept's marginal is then above its share | 2026-12-27 |
| Dropping the nested pair | It draws the inner without its outer, as the independent `restecg` concepts do | 2026-12-27 |
| Testing `ak = a` exactly, after `ak = min(ak, a)` | Stored chances are floats, so two equal chances can differ by rounding in either direction: a residue of about 1e-17 below `a` reads as a narrow concept present without the inner one, and the part is stored capped at an any-narrow chance that is 0 before rounding | 2026-12-28 |
| A reuse cap in `bko-draw` | A capped pool can run out, which refuses the fill: `bko-capped` refused holdouts of E14, and in the pilot a floor of 2 with a cap of 1 refused every Synthea fill. A cap of 3 refused none of the pilot's fills and its recall stands beside floor 20's in `e25-187`; it keeps a refusal that depends on the fill's size against the pool's | 2026-12-30 |
| A floor that refuses when no record outside the cell shows the pattern | Fills meet such a pick (`e25-189` counts them), so a floor alone would refuse fills the unfloored draw makes | 2026-12-30 |
| A floor tuned above 20 | 20 is the gap threshold, read and not tuned; 50 gave equal pilot figures (`e25-187`) | 2026-12-30 |
| A floor on `age` alone | A thin cell's few records are copied for every unit, so the field groups would still repeat them | 2026-12-30 |
| `bko-draw` with no donor floor | A thinned cell's few records donate the whole fill (`e25-187`); `bko-draw-nofloor` keeps that draw as an ablation | 2026-12-30 |
| `bko-draw` with each concept of an exclusive field drawn on its own | It asks one field for two concepts at once, or for none more often than the shares leave, and the widening then overwrites the drawn concepts; `bko-draw-noexclusive` keeps that draw as an ablation | 2027-01-01 |
| The exclusive draw in `bko-direct` too | Recorded runs hold `bko-direct`'s draw, which `bko-draw-base` repeats, so the change stays in the one arm family changed in place, on the user's decision | 2027-01-01 |
| No pseudo-count where no record shows the pair | It changes the fills of development frames, and it weakens the ontology's pull on the conditional, which is what the pseudo-count is for | 2027-01-01 |
| Below the floor, the label group less the cell's records, and the cell's where that leaves none | It can concentrate copying on fewer donors than the cell holds (ADR `research/sampler-donor-limits`, Rationale) | 2026-12-30 |

## Enforcement

- Owner: `src/bko/generate/direct.py`, with the field groups in `src/bko/generate/fields.py`, the
  donor picks in `src/bko/generate/donors.py`, the field-group patterns and their widening in
  `src/bko/generate/patterns.py`, the shares in `src/bko/gaps/shares.py`, the conditional `is_a`
  draw in `src/bko/generate/hierarchy.py`, the reduced pairs in
  `src/bko/generate/reduced_hierarchy.py` with their exact chance in
  `src/bko/generate/absent_sets.py`, and the exclusive groups in `src/bko/generate/exclusive.py`
- Pinned by: `tests/test_generate_direct.py`, `tests/test_generate_candidates.py`,
  `tests/test_generate_cli.py`, `tests/test_fusion_pipeline.py`, `tests/test_evaluate_direct.py`,
  for the presence parameter `tests/test_generate_logic_only.py` and
  `tests/test_evaluate_logic_only.py`, for Decision 12 `tests/test_generate_hierarchy.py`,
  `tests/test_evaluate_hierarchy.py` and, against the pinned data,
  `tests/test_generate_hierarchy_pinned.py`, for Decision 13 `tests/test_generate_any_narrow.py`
  (the pairs, the part, the cap), `tests/test_generate_absent_sets.py` (`P` against planted cases
  and full enumeration, the nested draw, the set count), `tests/test_evaluate_draw_arm.py` (the arm,
  its log line, its bytes beside `bko-coherent`'s and `bko-direct-2`'s, and beside
  `bko-draw-nohier`'s on a no-pair mapping), for Decision 14 `tests/test_evaluate_draw_floor.py`
  (the pre-floor bytes pinned as `bko-draw-nofloor`'s, the cells the floor leaves alone, the pool
  below the floor and its premise, a tree pick among its units, the floored arms' thinned-cell
  digests, and the capped arms' refusals), for Decision 15 `tests/test_generate_exclusive.py` (the
  groups, the category's chances, the uniforms, `P` against full enumeration, both paths, no
  `nearest` widening on planted rows, the log lines, and the added rows of `bko-direct` and
  `bko-draw` on planted frames with a group), `tests/test_evaluate_draw_arm.py` (the trace of a
  category) and, with `--releases`, `tests/test_generate_draw_pinned.py` (every dataset's plan,
  Rationale's counts, each dataset's exclusive fields and the fields a shared code leaves with no
  group among them, and which arms of `DIRECT_ARMS` refuse SUPPORT2, PhysioNet 2012, NHAMCS or ACS,
  with their messages)

## Reversal Conditions

**`bko-direct`'s share and concept draw change when its draw reads a conditional S-node** (ADR
`research/dataset-fragment-encoding`, Decision), as the `bko-hier` arms' does: the check is that
`DEFAULT_SPEC` in `bko.generate.draw_spec` sets `hierarchy` to None and `closed` to false.
**`bko-direct` reads closure into fields if the ontology fragments gain priors** (ADR
`research/bko-fragment-encoding`, Decision). **`bko-draw`'s exact chance needs another method if a
mapped frame's set count passes `2**14`**: planning its draw then raises. **Decision 15 is reopened
if a mapping change leaves a group out**, as where two concepts of one field come to share a code;
the release test of each dataset's exclusive fields (Enforcement) then fails. It is reopened too if
the registered contrasts of `bko-draw` minus `bko-draw-noexclusive` read `below` on both SUPPORT2
and ACS.

## Related

- [A dataset becomes a fragment of one prior per mapped concept its records show](dataset-fragment-encoding.md)
- [`bko-draw` is the confirmatory candidate of the direct-method study, and E1's candidate stays `bko`](bko-direct-candidate.md)
- [The diabetes-groups frame adds three ICD-9 group indicators to exercise the hierarchy draw](diabetes-groups-frame.md)
- [The logic-only ablation draws each component of mapped concepts uniformly from the assignments the ontology allows](logic-only-ablation.md)
- [Ontology classes become single-state BKB components joined by is_a and exactMatch S-nodes](bko-fragment-encoding.md)
- [Validated records join the training records of their asked cell, and closure is read per gap definition](gap-closure-design.md)
- [The ontology mapping: pinned OBO releases read by pronto, and a typed table of sourced rows](ontology-mapping-design.md)
- [A record's explanation is the stored or re-derivable facts that determine it](record-explainability.md)
- [The no-mapping ablation draws bko-direct's records with an empty mapping table](no-mapping-ablation.md)
- [Each stage keeps a data contradiction and reports it; only an ablation arm forces the ontology onto the data](data-contradiction-handling.md)
