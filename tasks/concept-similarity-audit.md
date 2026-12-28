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

- The frames: `diabetes-codes` and `diabetes-codes-auto-local`, the hand-mapped and the
  model-judged frame with a diagnosis-code tree. `diabetes-codes-permuted` is left out as a
  control whose mapping is shuffled, and `diabetes-codes-auto-lexical` because
  [`concept-removal-arm`](concept-removal-arm.md) plans no run on it.
- The concepts: every mapped diagnosis concept of a frame whose test split holds at least 52 label-1
  records with the concept in `diag_1` on every one of E6's 100 holdouts. That is the population the
  recall of [`concept-removal-arm`](concept-removal-arm.md) reads. Planning computed the floor of 52
  from E6's interval widths, under that unit's cell rule.
- The measure, for a concept and a donor pool: the mean, over the frame's non-diagnosis features, of
  the total variation distance between the pool's and the concept's distribution of each feature in
  the frame's own bins, averaged over the 100 training splits. The concept's distribution is that of
  the training records showing it.
- Three donor pools per concept, each without the training records that show the concept in any
  diagnosis field, since the removal at 1.0 takes them:
  - the siblings': the training records showing the concept's siblings in `code_tree`
    (`src/bko/generate/tree.py`), built over the union of the frame's diagnosis fields, with the
    leaves named `/self` left out;
  - the whole training split;
  - the permuted siblings', for each seed 0 to 299: the records showing the concepts that
    `numpy.random.default_rng(seed).permutation` of the tree's sorted leaf ids puts in the siblings'
    places. A permutation that puts the concept itself in a sibling's place is not kept.
- The comparison is at equal size, a choice made in planning, so that every pool's distance carries
  the same sampling noise. On each training split let `n` be the size of the siblings' pool:
  - a permuted pool is kept where it holds at least `n` records on every one of the 100 splits, and
    is read on a subsample of `n` records drawn by `numpy.random.default_rng(seed)`, the
    permutation's seed;
  - the whole split's pool is read as the mean over 300 subsamples of `n` records, seeds 0 to 299.
- The rule, for a frame to host a concept removal: it has a concept whose siblings' measure is below
  the whole split's, and below that of 95% of the kept permuted pools, the usual one-sided level. A
  concept with fewer than 20 kept permuted pools, since 95% cannot be read on fewer, or with an
  empty sibling pool on any split, does not pass, and the entry records which.
- The label rate of each pool, reported beside the measure. It decides nothing.
- A `docs/EVIDENCE.md` entry, E28, whose Configuration holds the measure, the pools and the rule,
  written before the reading, then its Runs, Result and Read against. It discloses that planning
  read a distance of this kind on heart failure in `diabetes-codes-auto-local`
  ([`concept-removal-arm`](concept-removal-arm.md), Findings from planning), so the Configuration is
  not blind to it.

**Out.**

- Any generation, any classifier and any score.
- Every confirmatory frame.
- The removal and its arm, which [`concept-removal-arm`](concept-removal-arm.md) holds.

### Retirement

If no frame passes, four units are retired: [`concept-removal-arm`](concept-removal-arm.md),
[`concept-removal-results`](concept-removal-results.md),
[`concept-confirmatory-registration`](concept-confirmatory-registration.md) and
[`concept-confirmatory-results`](concept-confirmatory-results.md). Their files, board rows and
diagram edges are deleted, and E28 records the decision. The
[retarget rule](direct-index.md#paper-readiness) then has no concept unit to read, and its link
to the last of the four is removed with them.

## Acceptance

- The measure and the pools equal hand-computed values on a planted split. A leaf named `/self` adds
  no record, no pool holds a record that shows the concept in any diagnosis field, a permutation
  that puts the concept in a sibling's place and a permuted pool of fewer than `n` records are left
  out, and every pool is read on `n` records.
- Planted cases cover the rule: a pass, a failure on the whole split, a failure on the permutations,
  fewer than 20 kept permuted pools, and an empty sibling pool. Others cover the floor: 52 label-1
  records with the concept in `diag_1` on every holdout, against 51 on one, and a concept that meets
  52 only when `diag_2` and `diag_3` are counted.
- E28 is `complete`. Per frame and concept it holds the three measures, the count of kept
  permuted pools and the share of them the siblings' measure lies below, the label rates, and which
  frames may host a concept removal. It cites its output by sha256 and the command that derives it.
- [`concept-removal-arm`](concept-removal-arm.md) names the frames that pass, or the four units are
  retired as [Retirement](#retirement) says.
- `make check` passes.
