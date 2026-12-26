---
id: draw-arm
title: Build bko-draw, the composite arm for frames whose is_a pairs bko-direct-2 refuses
status: ready
depends_on: --
blocks: draw-ablations, draw-results, concept-removal-arm
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/bkb-direct-generation, research/bko-direct-candidate
---

# Build bko-draw, the composite arm for frames whose is_a pairs bko-direct-2 refuses

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

`bko-direct-2` refuses to draw on every confirmatory frame, so no confirmatory run can start with
it as the candidate. `bko.generate.hierarchy.Hierarchy` raises when no `is_a` pair joins two drawn
concepts, or when a broad concept holds more than one narrow one (ADR
[`research/bkb-direct-generation`](../docs/adr/research/bkb-direct-generation.md), Decision 12).
Building the draw plan alone (`bko.generate.direct.plan_hierarchy` at `hierarchy=20.0` over the
frame's mapping rows and pinned releases), with no draw, fit or score, reads:

| Frame | `is_a` pairs | `bko-direct-2` |
|---|---|---|
| `support2` | 2 | refused: `MONDO:0004992` holds two narrow concepts |
| `physionet2012` | 0 | refused: no pair |
| `nhamcs` | 29 | refused: 6 broad concepts hold several narrow ones |
| `acs` | 247 | refused: 39 broad concepts hold several narrow ones |

## Scope

**In.**

- An arm `bko-draw`: `bko-direct-2`'s spec, and
  - a pair whose two concepts hold on disjoint codes of one field, and on no other field, is
    dropped, since no record holds both. Every `acs` pair is one. The mapping rows and the frame
    decide this, not the records;
  - a frame left with no pair draws its concepts as `bko-direct` does, with `bko-coherent`'s free
    fields;
  - a broad concept with several narrow ones, over the transitive reduction of the pairs, is drawn
    given whether any of them is present. Its two counts are `pair_weights`' with "any narrow
    present" in place of the narrow concept: the records showing any narrow one, and those of them
    that also show the broad one, each record counted once. That is a new observation, since
    `bko.gaps.observe.Observed` counts pairs alone. `conditional` shrinks their ratio by the same
    pseudo-count. The complement keeps the broad concept's share and its clamp, reading the chance
    that any narrow one is present as `1 - prod(1 - share)` over the narrow concepts' drawn shares.
    With one narrow concept each quantity is `bko-direct-2`'s. The product treats the narrow
    concepts as independent, so the broad concept's marginal is approximate where they are not.
- One log line per holdout, fill and cell with the pairs kept, the pairs dropped, the broad concepts
  with several narrow ones and whether the draw fell back to no pair.
- Support in every reader that names the direct arms, `trace`, `rows`, `attribution` and
  `privacy`'s donor reuse among them.
- The development runs' `RUNS` entries and their `docs/EVIDENCE.md` entry, Configuration written
  and status `not yet run`: `none`, `real`, `bko-direct` and `bko-draw` at the quota rule
  `expected-size`, at E6's two removals and holdouts, on `diabetes-codes-auto-local`, the frame of
  [E22](../docs/EVIDENCE.md#e22-automatic-mappings-on-the-diabetes-130-removal)'s model-judged
  mapping. It is the one Diabetes 130 or Synthea frame with a broad concept over several narrow
  ones in the reduced pairs (`MONDO:0005249` alone), so it is the one that tests that draw;
  `diabetes-codes` holds none. Its
  mapping is judged by a model, not by hand, and the entry says so.
- The candidate rule, written into that Configuration before the run: `bko-draw` is the
  confirmatory candidate if its removed-cell recall under the regression is non-inferior to
  `bko-direct`'s, the interval wholly above -0.0480, at both removal fractions. Otherwise the user
  decides.
- ADR `research/bko-direct-candidate` revised to say why this rule stands beside the
  [variant inclusion rule](../docs/RESEARCH.md#variant-inclusion-rule), which its Ruled Out makes
  the only way for a composite to become the candidate: where `bko-direct-2` draws on a development
  frame, `bko-draw` draws the same records, so E23's reading under that rule is its own, and the
  added draw has no target measure to improve, only recall to keep. The ADR discloses that the arm
  was designed after the confirmatory frames' mappings and training counts were read, and before any
  score on them.
- ADR `research/bkb-direct-generation` and RESEARCH section 11's composite arm, for the added draw.
  Section 11's candidate stays as it is until [`draw-results`](draw-results.md).

**Out.**

- Any score, rehearsal, fit or draw on a confirmatory dataset.
- Any change to `bko-direct-2` or a `bko-hier` arm: their draws and refusals stand.
- Other changes to the draw. Each is a variant with its own development entry, under the variant
  inclusion rule. [`docs/IDEAS.md`](../docs/IDEAS.md) holds them.

## Acceptance

- Gate tests on planted rows with literal expected values cover:
  - the dropped one-field pair, and three kept pairs: on two fields, on one field with codes in
    common, and with one concept that also holds on a second field;
  - the no-pair draw equal to `bko-coherent`'s bytes, and the one-narrow draw equal to
    `bko-direct-2`'s;
  - the several-narrow conditional, with a record that shows two narrow concepts, its complement,
    and a case where the clamp fires;
  - the transitive reduction, the log line, and each reader.
- `--releases` tests, in the pattern of `tests/test_generate_hierarchy_pinned.py`, are run and pass:
  the arm plans on `support2`, `physionet2012`, `nhamcs`, `acs` and `diabetes-codes-auto-local`, and
  each frame's kept pairs, dropped pairs and broad concepts over several narrow ones equal literals.
- A recorded comparison re-draws `bko-draw` on E23's Diabetes 130 and Synthea holdouts and finds
  each fill's sha256 equal to the `bko-direct-2` `arm` line of E23's runs, one fill compared per
  such line. Its folder is cited in the entry.
- `bko-direct-2`'s and the `bko-hier` arms' existing tests pass unchanged.
- The entry's Configuration holds the candidate rule.
- `make check` passes.
