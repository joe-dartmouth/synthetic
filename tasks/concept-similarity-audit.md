---
id: concept-similarity-audit
title: Test whether a concept's siblings resemble its records before building a concept removal
status: ready
depends_on: --
blocks: concept-removal-arm
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: --
---

# Test whether a concept's siblings resemble its records before building a concept removal

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

[`concept-removal-arm`](concept-removal-arm.md) fills an unseen concept from the leaves beside it in
the ontology's tree. That can help only where the siblings' records resemble the concept's own more
than other records do. The counts in that unit's Findings from planning say they do not on the one
concept of `diabetes-codes-auto-local` with enough test records. This unit settles, per development
frame, whether the arm is worth building.

## Scope

**In.**

- The concepts: every mapped diagnosis concept of a development frame whose test split holds at
  least 52 label-1 records showing it on every one of E6's 100 holdouts.
- The measure, for a concept and a donor pool: the mean, over the frame's non-diagnosis features, of
  the total variation distance between the pool's and the concept's distribution of each feature in
  the frame's own bins, averaged over the 100 training splits. The concept's distribution is that of
  the training records showing it.
- Three donor pools per concept:
  - the siblings': the training records showing the concept's siblings in `code_tree`
    (`src/bko/generate/tree.py`), built over the union of the frame's diagnosis fields, with the
    leaves named `/self` left out;
  - the whole training split less the concept's records;
  - the permuted siblings', for each seed 0 to 299: the records showing the concepts that
    `numpy.random.default_rng(seed).permutation` of the tree's sorted leaf ids puts in the siblings'
    places, kept where the pool holds at least 1,000 records.
- The rule, for a frame to host a concept removal: it has a concept whose siblings' measure is below
  the whole split's, and below that of 95% of the kept permuted pools, the usual one-sided level.
- The label rate of each pool, reported beside the measure. It decides nothing.
- A `docs/EVIDENCE.md` entry whose Configuration holds the measure, the pools and the rule, written
  before the reading, then its Runs, Result and Read against.

**Out.**

- Any generation, any classifier and any score.
- Every confirmatory frame.
- The removal and its arm, which [`concept-removal-arm`](concept-removal-arm.md) holds.

## Acceptance

- The measure and the pools equal hand-computed values on a planted split, a leaf named `/self`
  adding no record and a permuted pool below 1,000 records left out.
- The entry is `complete`. Per frame and concept it holds the three measures, the count of kept
  permuted pools and the share of them the siblings' measure lies below, the label rates, and which
  frames may host a concept removal. It cites its output by sha256 and the command that derives it.
- [`concept-removal-arm`](concept-removal-arm.md) names the frames and concepts that pass, or is
  retired with the units that depend on it, the decision recorded in the entry.
- `make check` passes.
