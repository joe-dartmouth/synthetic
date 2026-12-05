---
id: evaluate-composite-arm
title: Add the bko-direct-2 arm, composing the variants that passed and the supported quota rule
status: blocked
depends_on: evaluate-quota-sweep-results
blocks: evaluate-composite-dev-results
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/share-based-quota
---

# Add the bko-direct-2 arm, composing the variants that passed and the supported quota rule

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The variants were each read alone. The method is their composition.

## Scope

**In.**

- Arm `bko-direct-2`. It takes the `DrawSpec` fields and the `Change`
  (`bko.evaluate.perturb.Change`) of every variant whose
  [`docs/EVIDENCE.md`](../docs/EVIDENCE.md) entry, E14 to E17 or E20, records it as passing the
  variant inclusion rule, at the value that entry names: `bko-hier-w` at `hierarchy=20.0` (E16)
  and `bko-coherent` (E17).
- The quota rule that unit
  [`evaluate-quota-sweep-results`](evaluate-quota-sweep-results.md)'s reading supports: the
  rule ADR [`research/share-based-quota`](../docs/adr/research/share-based-quota.md) Decision 11
  selects; when none passes, the arm keeps `fill-to`.
- Development `RUNS` entries on E6's and E3's frames, against `bko-direct`, and the
  [`docs/EVIDENCE.md`](../docs/EVIDENCE.md) entry's Configuration with status `not yet run`.
- ADR [`research/bko-direct-candidate`](../docs/adr/research/bko-direct-candidate.md), revised in
  place with the composition.

**Out.**

- A variant or value that its [`docs/EVIDENCE.md`](../docs/EVIDENCE.md) entry does not record as
  passing.

**Findings from planning.**

- `bko-coherent` brings E17's privacy shift: its `match-auc-outside` against `bko-direct` reads
  `leaks_more=true` at both fractions, and its `dcr` and `nndr` readings lie below `bko-direct`'s
  ([`docs/EVIDENCE.md`](../docs/EVIDENCE.md#e17-coherent-free-fields-on-the-diabetes-130-removal)).
  The composite's development entry therefore registers `privacy`'s `match-auc-outside` of
  `bko-direct-2` against `bko-direct` as a reading, on purpose, so the shift is read in the
  composition rather than inherited unread.

## Acceptance

- A fixture draw of `bko-direct-2` satisfies each included variant's own fixture property.
- `bko-direct`'s digests are unchanged.
- `make check` passes.
