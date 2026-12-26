---
id: draw-ablations
title: Register bko-draw's core ablations and restate the arms in three tiers
status: blocked
depends_on: draw-arm
blocks: draw-results
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/bko-direct-candidate, research/bkb-direct-generation, research/no-mapping-ablation, research/logic-only-ablation, research/matched-knowledge-controls, research/free-field-synthesis
---

# Register bko-draw's core ablations and restate the arms in three tiers

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The variants are named settings of one sampler (`DrawSpec`, `src/bko/evaluate/direct_arms.py`),
each defined against `bko-direct`. A paper needs each part of `bko-draw` switched off alone, under
a name that says what is off.

## Scope

**In.**

- The core ablations, new arms, each `bko-draw`'s spec with the part named off:

  | Arm | Off | Twin: the arm it equals where both draw |
  |---|---|---|
  | `bko-draw-base` | the hierarchy and the coherent free fields | `bko-direct` |
  | `bko-draw-nohier` | the `is_a` conditional draw | `bko-coherent` |
  | `bko-draw-nocoherent` | the coherent free fields | `bko-hier-w` |
  | `bko-draw-nomap` | the mapping table | none |
  | `bko-draw-logic` | the data prior on presence | none |
  | `bko-draw-kb` | donor records | `bko-kb`, unless the unit gives it a draw of its own |

  `bko-direct-2` gets no successor: where it draws, `bko-draw` draws its bytes, which
  [`draw-arm`](draw-arm.md)'s recorded comparison shows. Where a part cannot be switched off alone,
  the unit records why, and what the arm does instead, in ADR
  [`research/bko-direct-candidate`](../docs/adr/research/bko-direct-candidate.md).
- RESEARCH section 11, Ablations and comparators, restated as three tiers, with one table of the
  old and new names, `bko-direct-2` beside `bko-draw` among them. The paper cites that table where
  it reads an old name's run:
  - core ablations: the table above;
  - matched controls: `bko-pool-random`, the permuted mapping, `label-bootstrap`, `prior-shift`,
    `eb-marginals` and `hb-marginals`. The first two are read on development data; the confirmatory
    registration holds the other four;
  - appendix variants: `bko-capped`, `bko-micro`, `bko-tree`, `bko-hier-0`, `bko-hier-closed`,
    `bko-direct-pram`, `bko-donor`, `bko-pool-all`, `bko-logic`, `bko-kb` and `bko-nomap`. They
    keep their code, names and development entries;
  - the section's other arms (`bko`, `bko-population`, `bko-frequency`, `bko-skeleton`,
    `row-resample`, `marginals`), the guidance levels and the comparators stay as it has them.
- The runs, as new `RUNS` entries: the core ablations on `draw-arm`'s development runs, and runs of
  `none`, `real`, `bko-direct`, `bko-draw` and the core ablations alone on
  [E23](../docs/EVIDENCE.md#e23-composite-arm-on-the-diabetes-130-and-synthea-removals)'s three
  experiments, with the same holdouts, removals and quota rule. Their `docs/EVIDENCE.md` entry
  holds the Configuration at status `not yet run`. [`draw-results`](draw-results.md) runs them.
- Reuse of what is recorded:
  - every existing entry is cited as it stands;
  - no comparator is fitted again. The comparators' runs hold `none`, `real`, `bko-direct`,
    `bko-direct-2` and the tool on E23's experiments (`src/bko/evaluate/runs_comparators.py`), or
    for TabPFN, a classifier, the four arms alone, so a new arm's TabPFN score is a new one. Since
    `bko-draw` draws `bko-direct-2`'s bytes there, a tool's contrast with `bko-direct-2` is its
    contrast with `bko-draw`, and `bko-direct` is `bko-draw-base`. A new arm pairs with those runs'
    scores through `paired --against-run`, which `draw-results` runs;
  - `truth`, `privacy`, `contradictions --rows`, `syntheval` and `panel` read a run's stored fills,
    so a later reading fits no generator again;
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
- `bko-draw-kb` cannot run on the frames above as `DrawSpec` stands. `donors=False` needs presence
  from logic, the coherent free fields are drawn from training records (ADR
  [`research/free-field-synthesis`](../docs/adr/research/free-field-synthesis.md)), and what is left
  is `bko-kb`'s spec, which refuses a frame with a free field (`bko.generate.knowledge_draw`). E19
  ran `bko-kb` on `diabetes-supported` alone for that reason. The unit either gives the arm a draw
  for a free field that copies no training value, or runs it on `diabetes-supported` alone, in a
  run of its own.

## Acceptance

- For each row of the table with a twin, a test holds the new arm's fill sha256 equal to the twin's
  on planted rows, and each new arm's differs from `bko-draw`'s on rows where its part matters.
- On planted rows with a broad concept over several narrow ones, where `bko-hier-w` refuses,
  `bko-draw-nocoherent` draws.
- Every reader that names the direct arms supports the new ones.
- A test holds each new `RUNS` entry's arms, holdouts, removal and quota rule to literals, and the
  E23 ones equal to the comparators' runs outside their arms.
- The rules of [What every unit relies on](direct-index.md#what-every-unit-relies-on) for recorded
  runs and for a new run family hold, and the existing digest tests pass unchanged.
- `make check` passes.
