---
id: draw-arm
title: Build bko-draw, the composite arm for frames whose is_a pairs bko-direct-2 refuses
status: blocked
depends_on: diabetes-groups-frame
blocks: draw-ablations, draw-results, concept-removal-arm
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/bkb-direct-generation, research/bko-direct-candidate, research/generalised-cell-axes, research/record-explainability, research/dataset-fragment-encoding
---

# Build bko-draw, the composite arm for frames whose is_a pairs bko-direct-2 refuses

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

`bko-direct-2` refuses to draw on every confirmatory frame, so no confirmatory run can start with
it as the candidate. `bko.generate.hierarchy.Hierarchy` raises when no `is_a` pair joins two drawn
concepts, or when a broad concept holds more than one narrow one (ADR
[`research/bkb-direct-generation`](../docs/adr/research/bkb-direct-generation.md), Decision 12).
Building the draw plan alone (`bko.generate.direct.plan_hierarchy` at `hierarchy=20.0` over the
frame's mapping rows and pinned releases), with no draw, fit or score, reads the pairs below. Kept
pairs and broad concepts are counted after the one-field drop and the transitive reduction of Scope:

| Frame | `is_a` pairs | Kept | Broad concepts over several narrow ones | `bko-direct-2` |
|---|---|---|---|---|
| `support2` | 2 | 2 | 1, `MONDO:0004992` | refused: several narrow concepts |
| `physionet2012` | 0 | 0 | 0 | refused: no pair |
| `nhamcs` | 29 | 26 | 5 | refused: several narrow concepts |
| `acs` | 247 | 0 | 0 | refused: several narrow concepts |

NHANES is not in the table. It holds no `is_a` pair, and it leaves the confirmatory set by the count
filter ([`evaluate-confirmatory-registration`](evaluate-confirmatory-registration.md), Findings from
planning).

## Scope

**In.**

- An arm `bko-draw`: `DrawSpec(hierarchy=20.0, reduced=True)` with `bko-coherent`'s free fields. The
  new field `reduced` defaults to off, so every existing spec keeps its value and its bytes.
- Its pairs, in this order:
  - a pair whose two concepts hold on disjoint codes of one field, and on no other field, is
    dropped, since no record holds both. Every `acs` pair is one. The mapping rows and the frame
    decide this, not the records;
  - the rest are reduced to their transitive reduction.
- The draw of a broad concept `B` with narrow set `K`, given whether any of `K` is present:
  - its two counts are `pair_weights`' with "any narrow present" in place of the narrow concept: the
    records showing any narrow one, and those of them that also show `B`, each record counted once.
    That is a new observation, since `bko.gaps.observe.Observed` counts pairs alone;
  - the part is computed as `Hierarchy.at` computes it: `conditional` shrinks the counts' ratio by
    the same pseudo-count, then the complement follows from that conditional, `B`'s fused share
    `s_B` and `P`, the chance that any concept of `K` is present;
  - `P` is the draw's own chance, computed in `Fraction`. Where the narrow concepts' descendant sets
    are disjoint, which holds on every mapped frame but `nvd`, it is `1 - prod(1 - share)` over the
    narrow concepts, a concept whose own part has no complement entering at its drawn marginal.
    Elsewhere it is exact, as below. So `B`'s marginal is kept at `s_B`. What the draw misses is the
    data's any-narrow share: `P` follows from the draw's shares, not from the records' joint counts;
  - **the cap**: only where the complement would clamp, the conditional becomes `s_B / P` with
    complement 0, or `1 - (1 - s_B) / P` with complement 1, so `B` keeps `s_B`. `bko-direct-2`'s
    pseudo-count over-draws a rare broad concept under a common narrow one there;
  - where `always_present(P)` holds, `B` is drawn at the conditional with no complement, as
    `Hierarchy.at` does, and does not keep `s_B`. At `P = 0` the complement is exactly `s_B`, with
    no branch of its own;
  - with one narrow concept and no clamp each quantity is `bko-direct-2`'s.
- **Narrow concepts that share a descendant**, the shape `nvd` holds. `Pabs(S)`, the chance that
  every concept of `S` is absent, is the product over the groups of `S`, two concepts sharing a
  group when their descendant sets, each holding the concept itself, overlap:
  - a one-concept group is `1 - marginal`. A larger group recurses on `X`, its last concept in the
    order the draw decides presence in:
    `Pabs(R ∪ K_X)(1 - q0_X) + max(0, Pabs(R) - Pabs(R ∪ K_X))(1 - q1_X)`, with
    `R = (S \ {X}) ∪ inner(X)` and `q1_X`, `q0_X` the stored chances of `X`'s part. Every difference
    of two `Pabs` values is clamped at 0;
  - a concept's marginal is its share; its conditional where its part has no complement; and for a
    nested outer concept, 1 where its inner is always present, else `1 - a(1 - m)`, with `a` as
    below and `m` its `r` where its part has a complement, its `t` where it has none;
  - the planning step counts the sets the recursion holds and refuses a graph above 2**14. The count
    is the memo's distinct keys over every broad concept's `K` and `{I} ∪ K`: each group of two or
    more concepts and each one-concept group. `nvd` holds 1,038 under that rule, read from its
    pinned graph on 2026-12-27, and no mapped frame reaches the bound.
- **A nested inner concept**, the shape `uci` holds, where one field's codes for the inner concept
  `I` lie inside the outer concept `B`'s. `B` is present whenever `I` is, and `I` leaves `K`:
  - with `a = Pabs({I})`, `k = Pabs(K)` and `ak = min(Pabs({I} ∪ K), a)`: `P = 1 - ak/a`,
    `r = max(0, 1 - (1 - s_B)/a)` and `t = max(0, 1 - (1 - c)(1 - k)/(a - ak))`, `c` the
    conditional. The part and its cap run on `r` for `s_B` and on `t` for `c`. `B` keeps `s_B` where
    `r > 0`, and `I` never appears without `B`;
  - three cases compute no `t`: where `I` is always present, `B` is present; where `K` is empty, `B`
    is drawn at `r`, the plain rule's chance; where `ak == a`, `P` is 0 and `B` is drawn at `r`;
  - the draw takes one uniform per concept up front and ignores the outer's when the inner is
    present, so on a nested frame `bko-draw` is not seed-paired with `bko-direct`.
- A frame left with no pair and no nested pair draws through the plain loop, `bko-coherent`'s bytes.
- `bko-draw` refuses three things: what `bko-direct` refuses, chained or multiple nesting; a mapping
  whose outer concept is its inner one's descendant; and the set count above 2**14.
- One log line per filled cell, logger `bko.generate.hierarchy`, INFO, written only when the spec is
  `reduced`, in place of the `hier` line:

  ```
  pairs arm=%s holdout=%d fill=%s key=%s kept=%d dropped=%d implied=%d several=%d nested=%d shared=%d no_pair=%s capped=%d
  ```

  It ends in ` several_concepts=A,B` when `several > 0`, then ` capped_concepts=A,B` when
  `capped > 0`:
  - `kept + dropped + implied` equals the `is_a_pairs` total. `several` counts the broad concepts
    over several narrow ones, `nested` the nested pairs, `shared` the broad concepts whose narrow
    concepts are dependent, and `capped` the parts capped;
  - `no_pair` is `kept == 0 and nested == 0`;
  - `arm=` is there because `bko-draw` and `bko-draw-nocoherent` share one spec and sit in one run
    in E25 ([`draw-ablations`](draw-ablations.md)). Without it their lines cannot be told apart.
- Support in every reader that names the direct arms, `trace`, `rows`, `attribution`, `privacy`'s
  donor reuse and `contradictions --rows` among them.
- What `trace` records for a part: `dataclasses.asdict` of it. A one-narrow unclamped part is a
  `PairPart`, as `bko-direct-2`'s are. Any other part is a `SeveralPart`:

  | Field | Holds |
  |---|---|
  | `given` | the tuple of narrow concepts |
  | `both`, `narrow` | the weighted counts |
  | `any_share` | the draw's `P` |
  | `pseudo`, `conditional` | as in a `PairPart` |
  | `complement` | as in a `PairPart`: None where the union is always present, and where a nested inner concept is |
  | `capped` | whether the cap fired |
  | `inner`, `inner_share` | the nested inner concept and its share |
  | `shared` | whether the narrow concepts are dependent |

  The branch a part took (always present, capped and at which end, nested with `r = 0`, a case with
  no `t`) is read from these fields, not from the log line.
- The development runs, as new `RUNS` entries with `REFERENCE` `bko-direct` per family, each over
  holdout seeds 0 to 99 in ten slices at the quota rule `expected-size`, candidate `bko-draw`,
  comparators `bko-direct` and `none`, no replica. `e24-uci` sets its own `fill_to` 32, cutoff
  0.4622 (110 of 238 training records at seed 0), threshold 20 and `decontaminate=False`.
  [E23](../docs/EVIDENCE.md#e23-composite-arm-on-the-diabetes-130-and-synthea-removals)'s other
  settings apply to the rest:

  | Run | Dataset | Removal | Arms |
  |---|---|---|---|
  | `e24-groups-thin`, `e24-groups-empty` | `diabetes-groups` | E6's cell `(6-7, male, 1)` at 0.985 and 1.0 | `none`, `real`, `bko-direct`, `bko-coherent`, `bko-draw` |
  | `e24-auto-thin`, `e24-auto-empty` | `diabetes-codes-auto-local` | the same | `none`, `real`, `bko-direct`, `bko-draw` |
  | `e24-uci` | `uci` | `(<55, male, 1)` at 1.0 | `none`, `real`, `bko-direct`, `bko-draw` |

  `diabetes-codes-auto-local` is the frame of
  [E22](../docs/EVIDENCE.md#e22-automatic-mappings-on-the-diabetes-130-removal)'s model-judged
  mapping, judged by a model and not by hand, and the entry says so. It holds one broad concept over
  several narrow ones, `MONDO:0005249`.
- Their `docs/EVIDENCE.md` entry, E24, Configuration written and status `not yet run`.
- The candidate rule, written into that Configuration, its home, before the first run. `bko-draw` is
  the confirmatory candidate if six 0.95 intervals on removed-cell recall under the regression, each
  over E6's 100 holdouts with `undefined=0`, lie wholly above -0.0480:
  1. `bko-draw` minus `bko-direct` on `diabetes-groups`, at 0.985 and at 1.0;
  2. `bko-draw` minus `bko-coherent`, the same arm without the hierarchy draw, on `diabetes-groups`
     at 0.985 and at 1.0, so the rule cannot pass on the coherent fields' gain alone;
  3. `bko-draw` minus `bko-direct` on `diabetes-codes-auto-local`, at 0.985 and at 1.0.

  All six must hold, so no correction is made. Conditions 1 and 2 are read first and condition 3
  after ([`draw-results`](draw-results.md)). Anything else: the user decides.
- What the entry and the ADR state about the runs' reach:
  - `e24-uci` exercises the capped nested branch in a scored run and decides nothing. The nested
    concept's cap binds in every cell the quota asks rows in, at every seed from 0 to 99, 200 cells
    in all, computed on 2026-12-27. It does not validate the nested draw, whose uncapped branch only
    the planted tests reach. Its `flagged-subgroups` scope pools three flagged cells, so its recall
    is a pooled reading: the removed cell, `<55/female/1` with 2 training records and
    `>=55/female/1` with 18 at seed 0 (`uv run --no-sync python -m bko.gaps uci`);
  - no run exercises the dependent-narrow draw. `score` refuses a frame that names its own axes, as
    `nvd` does (ADR
    [`research/generalised-cell-axes`](../docs/adr/research/generalised-cell-axes.md), Decision 9),
    and no NVD record is drawn. Planted cases, a check against full enumeration and a plan of
    `nvd`'s pinned graph cover it, and no confirmatory frame holds a dependent narrow concept;
  - at 1.0 the cap binds for the cardiovascular concept on all 100 `diabetes-groups` holdouts, so
    the rule's intervals there test that concept's capped branch. The frame's other parts are drawn
    uncapped in the same fills.
- ADR `research/bko-direct-candidate` revised to say why the rule stands beside the [variant
  inclusion rule](../docs/RESEARCH.md#variant-inclusion-rule), which its Ruled Out makes the only
  way for a composite to become the candidate. It links to E24 for the rule and does not restate it.
  `bko-draw` equals `bko-direct-2` on unclamped fills alone: E23's `hier` lines, one per fill, read
  `clamped=0` on 274 of its 300 `bko-direct-2` fills
  (`cat runs/e23-{{1..10},{12..21},{23..32}}/scores.log | rg -c 'clamped=0'`), so E23's reading is
  not `bko-draw`'s. The rule stands on E24's own runs, and E25 of
  [`draw-ablations`](draw-ablations.md) reads `bko-draw` again on E23's experiments. The added draw
  has no target measure to improve, only recall to keep.
- The disclosures, each in one home:
  - in that ADR, the design-time one: the arm was designed after the confirmatory frames' mappings
    and training counts were read and before any score on them, and the cap was added after
    `diabetes-codes-auto-local`'s counts were read;
  - in RESEARCH section 11's Disclosure, the selection ones, which E24 and the ADR link to:
    `diabetes-groups`' coding was chosen from record counts, and its clamp and cap rates were read
    on the holdouts the rule scores, with no draw and no score.
- ADR `research/bkb-direct-generation`: the new field, and a new Decision 13 for the pairs, the cap,
  the exact `P` and the nested draw, with these Ruled Out: the uncapped conditional, whose row
  carries E24's target against the drawn shares, the product on dependent narrow concepts, a bound
  of 12 concepts on them, the inner as one more narrow concept, the `is_a` part joined to the inner
  by an OR, and dropping the nested pair. Decision 12's refusals read as the `bko-hier` arms' and
  `bko-direct-2`'s alone.
- The docs that name what changes: [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md) (the `hier` line
  and its refusals, `trace`'s list of `DIRECT_ARMS` and its perturbation-arm paragraph), ADR
  [`research/record-explainability`](../docs/adr/research/record-explainability.md) (Mechanism) and
  the `generate`, `evaluate` and `gaps` READMEs. ADR
  [`research/dataset-fragment-encoding`](../docs/adr/research/dataset-fragment-encoding.md) gains
  the any-narrow counts that `src/bko/gaps/observe.py` holds.
- RESEARCH section 11's composite arm and Disclosure, for the added draw and the selection
  disclosures, with a register row for E24. Its candidate stays as it is until
  [`draw-results`](draw-results.md).

**Out.**

- Any score, rehearsal, fit or draw on a confirmatory dataset, and any draw of an NVD record.
- Any change to `bko-direct-2` or a `bko-hier` arm: their draws and refusals stand.
- Other changes to the draw. Each is a variant with its own development entry, under the variant
  inclusion rule. [`docs/IDEAS.md`](../docs/IDEAS.md) holds them.

## Acceptance

- The `bko-hier` arms' and `bko-direct-2`'s fills on planted rows are pinned by sha256 before any
  edit to `src/`, and the digests hold.
- Gate tests on planted rows with literal expected values cover:
  - the dropped one-field pair, and three kept pairs: on two fields, on one field with codes in
    common, and with one concept that also holds on a second field;
  - the transitive reduction, and the drop taken before it;
  - the no-pair draw equal to `bko-coherent`'s bytes; the one-narrow draw equal to
    `bko-direct-2`'s on an unclamped fill, and different from it on a clamped one;
  - the several-narrow conditional, with a record that shows two narrow concepts, and its
    complement;
  - the cap at each end, with the broad concept's marginal equal to its share, `P = 0`, and an
    always-present union;
  - the log line in full, its two suffixes and its `arm=` included, and no such line from an
    existing arm;
  - each reader over every entry of `DIRECT_ARMS`;
  - the two refusals it shares with `bko-direct`: chained or multiple nesting, and an outer concept
    that is its inner one's descendant.
- `trace` reads `matches=true` on planted rows holding a several-narrow part, a capped part and a
  nested part, and each recorded part equals literals.
- Gate tests of the exact `P` cover:
  - a diamond of narrow concepts, where `P` is 11/16 and the product gives 3/4, and its broad
    concept's part uncapped and capped;
  - `P` equal in `Fraction` to the product where the narrow concepts are independent;
  - the marginal above an always-present part, and of a nested outer concept;
  - seeded random graphs of 3 to 7 concepts, with nesting, sharing, capped and always-present parts,
    against full enumeration at 1e-12;
  - a difference of two chances that rounds below 0, held at 0;
  - the set count of a planted graph, and the refusal above 2**14.
- Gate tests of the nested draw cover its uncapped and capped parts, an inner concept that shares a
  descendant with a narrow one, the three cases with no `t`, the outer's uniform ignored when the
  inner is present, and no record with the inner and without the outer in a seeded draw.
- `--releases` tests, in the pattern of `tests/test_generate_hierarchy_pinned.py`, are run and pass:
  - on `support2`, `physionet2012`, `nhamcs`, `acs`, `diabetes-codes-auto-local`,
    `diabetes-groups`, `uci`, `nvd` and `vcdb`, the kept, dropped, implied and nested pairs, the
    broad concepts over several narrow ones and those with dependent narrow ones equal literals;
  - `test_every_dataset_plans` plans the arm on every member of `Dataset` with no refusal;
  - `P` equals the product exactly on `support2` and `nhamcs`;
  - `e24-uci`'s `fill_to` and cutoff equal what the seed-0 UCI split gives.
- A recorded comparison re-draws `bko-draw` on E23's Diabetes 130 and Synthea holdouts, one fill per
  `bko-direct-2` `arm` line of E23's runs. The 274 fills whose `hier` line reads `clamped=0` have
  equal sha256, at most 26 differ, and 0 are missing. The entry cites its files by sha256.
- A test holds each new `RUNS` entry's dataset, arms, candidate, comparators, holdouts, removal,
  `fill_to`, cutoff and quota rule to literals, each family's `REFERENCE` to `bko-direct`, and the
  queue's planned jobs per family, `privacy`, `truth`, `representativeness` and `contradictions`
  among them.
- The existing tests pass unchanged, but for:
  - the literals that list every arm, which gain `bko-draw`;
  - the `attribution spec=` literal, which gains `reduced` at its default;
  - `tests/_named_run_keys.py`, which lists every run name and gains the new ones;
  - `ADDED` in `tests/test_base_unchanged.py`, which gains this unit's keys and its layer's digest.
- The new run module is spliced before `**COMPARATOR_RUNS` in `bko.evaluate.named_runs`, so
  `test_run_names_precede_p1_id` holds.
- E24's Configuration holds the candidate rule, the link to the selection disclosures and what no
  run exercises, and the ADRs and RESEARCH section 11 hold what Scope gives them.
- `make check` passes.
