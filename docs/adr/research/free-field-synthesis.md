---
status: accepted
topic: research
created: 2026-11-25
updated: 2027-01-01
---
# The `bko-coherent` arm redraws `bko-direct`'s free fields by sequential CART conditioned on the cell, the label and the mapped fields

## Context

`bko-direct` copies each free field, a column no field row reads, from its own training record
(ADR `research/bkb-direct-generation`, Decision 6), so one added row's drug fields, `change` and
`diabetesMed` come from different patients. On E6's Diabetes 130 removal, E10's Result reads the
rows `bko-direct` draws under `bko-direct-pram` against three coherence rules: 0.279112 of them
break one at f = 0.985 and 0.298290 at f = 1.0
([E10](../../EVIDENCE.md#e10-identifier-perturbation)), where every real training row keeps all
three (`bko.evaluate.perturb.rule_breaks`). ADR `research/data-contradiction-handling`,
Decision 2, counts the same three rules in a fill's added rows through `contradictions --rows`.

Copying every free field from one record would keep them coherent, but it would copy every
unmapped field of one patient whole, which `privacy`'s field-group match attack reads (ADR
`research/membership-inference-reading`). A conditional model can keep the fields' joint
structure without a joint copy.

## Decision Drivers

* **Must leave `bko-direct`'s draw byte for byte**, so its runs re-read under identity checks.
* **Must keep `bko.generate` free of `bko.baselines`**, so the model runs outside the sampler.
* **Must keep each value a training value with a named donor**, so the trace and donor reuse
  read the arm as they read `bko-direct`.
* **Must draw the free fields given the cell, the label and the mapped fields**, so a row's
  drugs agree with its own diagnoses and with each other.

## Decision

1. **Arm.** `bko-coherent` draws exactly as `bko-direct` does, at the default draw spec. Its free
   fields are then redrawn by sequential CART, a `Change` passed through
   `DirectArm.fill(change=...)` (`bko.evaluate.direct`), as `bko-direct-pram`'s PRAM is. The same
   change follows the draw of every arm of `COHERENT_ARMS` (`bko.evaluate.direct_arms`), each at its
   own spec: `bko-direct-2`, `bko-draw`, `bko-draw-nohier`, `bko-draw-nomap`, `bko-draw-logic`,
   `bko-draw-nofloor` and `bko-draw-noexclusive` beside `bko-coherent`. Decisions 2 to 7 hold for
   each. The fields it redraws are those no mapping row of the frame reads, whatever the arm's spec,
   so `bko-draw-nomap`, whose draw reads no mapping, redraws the fields `bko-draw` does.
2. **Trees.** The trees are fit once per fill on the holdout's whole training split, and once more
   for each cell Decision 7 redraws apart, with `bko.baselines.classical.cart`'s settings and
   predictors. The fixed predictors are `age`, `sex`, the label and the mapped fields, in frame
   order. The free fields are visited in frame order, and each one's tree adds the free fields
   visited before it.
3. **Values.** Each free field of each drawn row takes the value of a training row drawn
   uniformly from the training rows in the drawn row's leaf; the donor is that training row's
   record id, one per field. On a frame with no free field, such as Synthea's, nothing is
   redrawn, every row is `unchanged` and no field names a leaf donor.
4. **Stream.** Every leaf draw reads `numpy.random.default_rng([request.seed, COHERENT_STREAM])`
   with `COHERENT_STREAM` 2, a stream apart from `bko-direct`'s draw at that seed and from PRAM's,
   stream 1 (`bko.evaluate.pram.PRAM_STREAM`). The rows are read in quota order, as the draw
   returns them. A cell Decision 7 redraws apart reads its own stream.
5. **Outcome.** Each row's candidates line's `perturb` is `changed` when a free field differs
   from its draw, else `unchanged`.
6. **Trace.** `trace` re-draws the fill, re-runs the change at the fill's seed and the arm's
   redraw floor, refuses unless the changed rows equal the stored ones, and names each free
   field's leaf donor as its source. Donor reuse reads the same leaf donors.
7. **Redraw floor.** The change reads the donor floor of its arm's spec (ADR
   `research/bkb-direct-generation`, Decision 14). `bko.evaluate.coherent.redraw_floor` is
   `min_donors` where the spec sets no reuse cap, and 1 otherwise, so of the coherent arms
   `bko-draw`, `bko-draw-nohier`, `bko-draw-noexclusive`, `bko-draw-nomap` and `bko-draw-logic`
   carry it, at 20, and `bko-coherent`, `bko-direct-2` and `bko-draw-nofloor` do not. The change
   first redraws the whole fill as Decisions 2 to 4 say. Then, for each quota cell holding at least
   one and fewer than 20 training records, it fits the trees on the training split less that cell's
   records, redraws the cell's rows from
   `numpy.random.default_rng([request.seed, COHERENT_STREAM, position + 1])`, `position` being the
   cell's place in the request's quota, and overwrites those rows. The third word is never 0, since
   NumPy seeds `[seed, 2, 0]` as `[seed, 2]`, the first redraw's stream. So no free field of such a
   row names a record of its own cell. The count is every training record of the cell, not those
   showing a drawn pattern. An emptied cell, and a cell of 20 records or more, keeps the first
   redraw's bytes. A cell whose label no other training record holds is not redrawn apart, for the
   rows left would all hold the other label, or be none. The arm's `perturb coherent` line ends with
   the floor and the rows it redrew apart.

## Rationale

Sequential CART synthesizes each field from a tree fit on the fields before it, and copies a
donor's value from the new row's leaf, which keeps each field's joint structure with its
predictors ([`nowok-2016`](../../literature.md#tabular-generators)). Reiter uses CART to replace
chosen values of released records while the others stay as collected
([`reiter-2005`](../../literature.md#tabular-generators)); that work is not fetched, so the
statement is this record's. Here the mapped fields, the cell and the label are the values kept,
so the drug fields are drawn given the diagnoses the BKB drew. The repository's CART
(`bko.baselines.classical`) already holds the trees and the leaf draw, so the arm reuses them
rather than a second model. A `Change` keeps the model in `bko.evaluate`, where `bko.baselines`
may be imported, and leaves the sampler and its digests untouched.

The donor floor spreads a thinned cell's picks over the label group (ADR
`research/bkb-direct-generation`, Rationale), and a redraw fit on the whole split can still copy a
free field from a record of the cell. The redraw floor stops that in the cells it redraws apart. A
free field is copied whatever pattern its donor shows, so the redraw floor counts all the cell's
training records. The change's bytes depend on the platform, so a fill is re-run where it was drawn
([`docs/DEVELOPMENT.md`](../../DEVELOPMENT.md#platforms), Platforms); unit
[`coherent-draw-platform-bytes`](../../../tasks/coherent-draw-platform-bytes.md) looks for the
operation.

The redraw floor's rule was fixed before its first look. It adopts if, on `e25-thin` and on
`e25-groups-thin` both, the mean over holdouts of the candidate minus the arm with the draw's floor
alone, on removed-cell recall under the boosting model (scope `flagged-subgroups`, source
`augmented`), is above twice its standard error, and the same mean under the regression is not below
-0.01. By its own terms it gave no adoption at that look, on holdouts 0 to 9. The extension to
holdouts 0 to 29, with the same thresholds and its outcome final, was added after the first look and
before the further 20 holdouts were scored, and the thresholds were met there. Adopting on it
departs from the rule as first written, with no correction for the two looks, on development
holdouts that the rescored runs also contain. No tracked artifact dates either rule's terms, and the
first rule first appears in a tracked file at `f0a7736fc`, after both looks; the order stated here
is the author's. Both looks also drew a one-cell fill's redraw apart on the first redraw's stream,
where the arm draws it on its own (Decision 7), so their candidate rows are not the arm's bytes.
They are development readings of the mechanism, and the rescored runs are the evidence for the arm.
[E25](../../EVIDENCE.md#e25-core-ablations-of-bko-draw-on-the-diabetes-130-and-synthea-removals)
holds their figures (Runs, `e25-190` and `e25-191`).

## Consequences

**Gained**: a free, seeded arm whose contrast with `bko-direct` on the same holdouts reads what a
conditional draw of the free fields does to the coherence counts, at the cost the variant rule
reads on removed-cell recall; each free field still names one training donor.
**Accepted**: a leaf donor may hold the other label, since the trees are fit on every training row,
or in a cell of Decision 7 on every row outside the cell; such a cell's free fields follow the rest
of the split, not the cell's own records; the rows of every other quota cell keep the first redraw,
fit on the whole split, so they can still take a free value from a small cell's records, as can a
small cell whose label no other record holds; donors are per field, so a row is still a mosaic of
records, and a field's leaf may hold few donors, which donor reuse reads.
**Measured**: on E17's runs `bko-coherent`'s added rows leak more than `bko-direct`'s
([E17](../../EVIDENCE.md#e17-coherent-free-fields-on-the-diabetes-130-removal)). Its
`match-auc-outside` against `bko-direct` reads `leaks_more=true` at both fractions, +0.003145
[+0.000608, +0.005683] at f = 0.985 and +0.002780 [+0.000102, +0.005458] at f = 1.0, and its
`dcr-p5`, `dcr-median`, `nndr-p5` and `nndr-median` each lie wholly below `bko-direct`'s at both,
so its rows sit nearer training records.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| A joint copy of one record's free fields | Copies every unmapped field of one patient whole, which the match attack reads | 2026-11-25 |
| Rule-based rejection of an incoherent row | Encodes three rules by hand, keeps no other joint structure, and can starve a thin cell | 2026-11-25 |
| Trees fit on the whole split for a cell of 1 to 19 records in a floored arm | A redrawn field can copy a record of the cell, which the draw's floor spreads its picks to avoid concentrating on; [E25](../../EVIDENCE.md#e25-core-ablations-of-bko-draw-on-the-diabetes-130-and-synthea-removals)'s `e25-191` counts those values | 2026-12-31 |
| A `DrawSpec` field holding a callable | Would put the model inside `bko.generate`, which may not import `bko.baselines`, and a callable cannot be logged | 2026-11-25 |

## Enforcement

- Owner: `src/bko/evaluate/coherent.py` with the draw in `src/bko/baselines/conditional.py` and
  `src/bko/baselines/classical.py`, `src/bko/evaluate/direct.py`,
  `src/bko/evaluate/direct_arms.py`, `src/bko/evaluate/trace_perturb.py`,
  `src/bko/evaluate/donor_attacks.py`, `src/bko/evaluate/attribution.py`,
  `src/bko/evaluate/runs_direct.py`, `src/bko/evaluate/runs_draw.py`
- Pinned by: `tests/test_generate_direct.py` (`DRAW_DIGEST`, `bko-direct`'s draw unchanged),
  `tests/test_generate_imports.py` (`bko.generate` imports no `bko.baselines`),
  `tests/test_baselines_cart_digest.py` (`cart`'s fills unchanged by the shared leaf draw),
  `tests/test_baselines_conditional.py` (same-leaf donors, given columns kept, determinism and
  the refusals), `tests/test_evaluate_coherent.py` (the arm's params and pinned fill, the mapped
  fields and label equal to `bko-direct`'s, its lines and log lines, the trace's leaf donors and
  its refusal, the attribution class, donor reuse and E17's runs),
  `tests/test_evaluate_coherent_floor.py` (Decision 7: the arms that carry the redraw floor, the
  cells redrawn apart, their trees, each cell's own stream, the arm's row-to-cell alignment, the
  label guard, a small cell with no drawn record, the log line and no leaf donor from the cell),
  `tests/test_evaluate_draw_floor.py` (`test_floored_thin_bytes_are_pinned`, each floored arm's
  bytes in a thinned cell),
  `tests/test_evaluate_draw_arm.py` (a floored arm's trace over a scored folder),
  `tests/test_evaluate_coherent_pinned.py` (a fill of E6's cell completes at both fractions on
  the pinned data, each coherence rule breaking in at most as many rows as under `bko-direct` at
  the same seed, run with `--releases`), `tests/test_evaluate_draw_ablations.py` (the change over
  each core ablation's draw)

## Reversal Conditions

**The coherence counts of `bko-coherent` do not fall below `bko-direct`'s** on E17's runs; the check
is E17's Result in `docs/EVIDENCE.md`. **A fill of E6's cell cannot complete**; the check is E17's
`scores.log`. **The redraw floor costs recall**: E25's `bko-draw` minus `bko-draw-nofloor` on
`recall-hgb` (scope `flagged-subgroups`, source `augmented`, `paired`'s unadjusted 0.95 interval)
lies wholly below 0 on the rescored `e25-groups-thin` or `e25-thin`, the thinned runs whose frame
has a free field; the check is E25's Result. The contrast switches off both floors together, and no
E25 contrast isolates this one.

## Related

- [Direct generation draws each mapped concept at its fused share and reads fields from matching records](bkb-direct-generation.md)
- [`bko-draw` is the confirmatory candidate of the direct-method study, and E1's candidate stays `bko`](bko-direct-candidate.md)
- [A perturbation arm rewrites the 19 unmapped Diabetes fields through the Messages API, beside a free PRAM arm, with per-call value quotas and a per-holdout reading of how far each moves the label-1 shapes](identifier-perturbation.md)
- [Each stage keeps a data contradiction and reports it; only an ablation arm forces the ontology onto the data](data-contradiction-handling.md)
- [A record's explanation is the stored or re-derivable facts that determine it](record-explainability.md)
- [Membership inference, verbatim matches and NNDR read an arm's added rows against a null arm, outside the removed cell](membership-inference-reading.md)
