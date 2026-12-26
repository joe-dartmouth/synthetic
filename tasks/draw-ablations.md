---
id: draw-ablations
title: Register bko-draw's core ablations and restate the arms in three tiers
status: blocked
depends_on: draw-arm
blocks: draw-results
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/bko-direct-candidate, research/bkb-direct-generation, research/no-mapping-ablation, research/logic-only-ablation, research/matched-knowledge-controls
---

# Register bko-draw's core ablations and restate the arms in three tiers

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The variants are named settings of one sampler (`DrawSpec`, `src/bko/evaluate/direct_arms.py`),
each defined against `bko-direct`. A paper needs each part of `bko-draw` switched off alone, under
a name that says what is off.

## Scope

**In.**

- The core ablations, new arms, each `bko-draw`'s spec with one part off:

  | Arm | Off | Twin: the arm it equals where both draw |
  |---|---|---|
  | `bko-draw-base` | the hierarchy and the coherent free fields | `bko-direct` |
  | `bko-draw-nohier` | the `is_a` conditional draw | `bko-coherent` |
  | `bko-draw-nocoherent` | the coherent free fields | `bko-hier-w` |
  | `bko-draw-nomap` | the mapping table | none |
  | `bko-draw-logic` | the data prior on presence | none |
  | `bko-draw-kb` | donor records | none, or `bko-kb` as Findings from planning says |

  `bko-direct-2` gets no successor: where it draws, `bko-draw` draws its bytes, which
  [`draw-arm`](draw-arm.md)'s recorded comparison shows. Where a part cannot be switched off alone,
  the ADR of that ablation records why and what the arm does instead.
- RESEARCH section 11, Ablations and comparators, restated as three tiers, with one table of each
  new name and its twin:
  - core ablations: the table above;
  - matched controls: `bko-pool-random`, the permuted mapping, `label-bootstrap`, `prior-shift`,
    `eb-marginals` and `hb-marginals`;
  - appendix variants: `bko-capped`, `bko-micro`, `bko-tree`, `bko-hier-0`, `bko-hier-closed`,
    `bko-direct-pram`, `bko-donor`, `bko-pool-all`, `bko-logic`, `bko-kb` and `bko-nomap`. They
    keep their code, names and development entries.
- The runs, as new `RUNS` entries: the core ablations on `draw-arm`'s development runs, and runs of
  the BKO arms, `none` and `real` alone on
  [E23](../docs/EVIDENCE.md#e23-composite-arm-on-the-diabetes-130-and-synthea-removals)'s three
  experiments, with the same holdouts, removals and quota rule. Their `docs/EVIDENCE.md` entry
  holds the Configuration at status `not yet run`. [`draw-results`](draw-results.md) runs them.
- Reuse of what is recorded:
  - every existing entry is cited as it stands;
  - no comparator is fitted again. The comparators' runs hold `none`, `real`, `bko-direct`,
    `bko-direct-2` and the tool on E23's experiments (`src/bko/evaluate/runs_comparators.py`). Since
    `bko-draw` draws `bko-direct-2`'s bytes there, a tool's contrast with `bko-direct-2` is its
    contrast with `bko-draw`, and `bko-direct` is `bko-draw-base`. A new arm pairs with those runs'
    scores through `paired --against-run`;
  - where a twin's existing run has an equal experiment, that run serves and none is registered.

**Out.**

- Any change to an existing arm's name, spec or draw, or to an existing `RUNS` entry's name or
  value. Stored scores and fills carry these names under identity checks, and a queue tag, a merge
  or a reading of a run in flight looks them up by name.

**Findings from planning.**

- A fill is seeded by its request's seed, not its arm's name (`src/bko/evaluate/coherent.py`,
  `src/bko/evaluate/filling.py`), so an arm at its twin's spec draws its twin's bytes.
- `DrawSpec` refuses `hierarchy` without the mapping table and at any presence but shares, so
  `bko-draw-nomap`, `bko-draw-logic` and `bko-draw-kb` lose the `is_a` draw with their own part.
- `bko-draw-kb` copies no training value, and the coherent free fields are drawn from training
  records (ADR [`research/free-field-synthesis`](../docs/adr/research/free-field-synthesis.md)). If
  the arm drops them too, its spec is `bko-kb`'s and the table names that twin.

## Acceptance

- For each row of the table with a twin, a test holds the new arm's fill sha256 equal to the twin's
  on planted rows.
- Every reader that names the direct arms supports the new ones.
- Every arm name and `RUNS` entry of the base commit is present with an equal value, and the
  existing digest tests pass unchanged.
- `make check` passes.
