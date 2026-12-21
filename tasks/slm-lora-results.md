---
id: slm-lora-results
title: Run the LoRA comparison of the arms on E6's frame
status: ready
depends_on: --
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Run the LoRA comparison of the arms on E6's frame

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

Whether the differences between generators survive in a fine-tuned language model is unknown.

## Scope

**In.**

- The run waits on the user's decision recorded in ADR
  [`research/slm-comparison-design`](../docs/adr/research/slm-comparison-design.md) Decision 8:
  no measured design fits one day of machine time.
- The run on E6's frame
  ([`docs/EVIDENCE.md`](../docs/EVIDENCE.md#e6-diabetes-130-subgroup-removal)), under the design
  of ADR [`research/slm-comparison-design`](../docs/adr/research/slm-comparison-design.md), in
  the environment ADR [`tooling/slm-extra`](../docs/adr/tooling/slm-extra.md) sets, with these
  arms:
  - the confirmatory candidate, `bko-direct-2`, that
    [E23](../docs/EVIDENCE.md#e23-composite-arm-on-the-diabetes-130-and-synthea-removals)'s
    Result names;
  - `bko-direct`, `label-bootstrap`, `ctgan`, `tabddpm` and `smote`;
  - `prior-shift`, which with `label-bootstrap` is a control E12 records in the `below` branch.
- Each arm's fills drawn on E6's frame by this unit, including `label-bootstrap`'s (ADR
  [`research/baseline-augmentation-design`](../docs/adr/research/baseline-augmentation-design.md))
  and `tabddpm`'s (ADR [`research/diffusion-baseline`](../docs/adr/research/diffusion-baseline.md)).
- The serializer's V1 text in `bko.slm.serialize` (ADR Decision 8): the drug dose legend once,
  before the first drug line.
- The scoring batch and merge per base model that ADR Decision 8 states, in place of scoring at
  the training micro-batch.
- `prior-shift` scored from `none`'s adapter with the shift's offset, with no fine-tune of its
  own (ADR Decision 4).
- The base model scored once per holdout.
- The cutoff the recall measures read: `_score` in `bko.slm.__main__` calls `utility()` at its
  default cutoff, `bko.evaluate.utility.THRESHOLD`, where E6 reads its prevalence cutoff
  ([`docs/EVIDENCE.md`](../docs/EVIDENCE.md#e6-diabetes-130-subgroup-removal)); this unit
  settles which one the comparison reads.
- Each test record's probability, in a sha-verified file.
- The reading beside the tabular classifiers' ranking.
- The [`docs/EVIDENCE.md`](../docs/EVIDENCE.md) entry's Runs, Result and Read against.

**Out.**

- A claim that the language model beats the tabular classifiers.

## Acceptance

- The entry is `complete`, with the controls and the power limit stated.
- `make check` passes.
