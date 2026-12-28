---
id: concept-confirmatory-registration
title: Register the concept removals on NHAMCS, ACS and NVD and tag the commit
status: blocked
depends_on: concept-removal-results, evaluate-confirmatory-registration
blocks: concept-confirmatory-results
parallel_safe: false
milestone: direct-method-research
paid: false
adrs: research/confirmatory-dataset-selection, research/nhamcs-frame, research/acs-frame, research/nvd-frame, research/generalised-cell-axes
---

# Register the concept removals on NHAMCS, ACS and NVD and tag the commit

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The development frames are read many times, so an `above` on one confirms nothing.

## Scope

If [`concept-similarity-audit`](concept-similarity-audit.md) passes no development frame, this unit
is [retired](concept-similarity-audit.md#retirement).

**In.**

- Confirmatory `RUNS` entries of concept removals on NHAMCS, the health family, and on ACS and NVD,
  exploratory. The cells follow [`concept-removal-arm`](concept-removal-arm.md)'s cell rule, and the
  unit names the field and tree that stand for `diag_1`'s on each frame.
- The primary hypothesis: the hand mapping minus the permuted mapping is `above` at 1.0. Holm's
  correction runs across the health family's cells, and the exploratory datasets stay outside it, as
  [RESEARCH section 11](../docs/RESEARCH.md#data) keeps them. The thin fraction is secondary.
- The rule that makes one verdict of the health cells' contrasts, which the board's retarget rule
  reads.
- The holdout count, from the development run's interval widths.
- The comparators: the matched controls, and each comparator that adds rows which
  [`evaluate-confirmatory-registration`](evaluate-confirmatory-registration.md) registers. One that
  emits no row of an unseen concept scores as `none`, and its log says how many rows it emitted, so
  a failed fit is not read as an empty one.
- The `docs/EVIDENCE.md` Configurations, and RESEARCH section 11 and ADR
  `research/confirmatory-dataset-selection` revised for the hypothesis and the concept cells.
- An annotated tag pushed to origin, with the tag object's sha and its commit recorded.

**Out.**

- Any score, rehearsal, fit or draw on those cells before the tag, and any change after it.

**Findings from planning.**

- NHAMCS and ACS map enough `is_a` pairs to carry the contrast (ADRs `research/nhamcs-frame` and
  `research/acs-frame` hold the counts). SUPPORT2 and PhysioNet 2012 do not.
- It follows `evaluate-confirmatory-registration` so that no score on NHAMCS or ACS exists before
  that unit's tag.
- NVD joins only if scoring admits a frame that names its own axes, which ADR
  [`research/generalised-cell-axes`](../docs/adr/research/generalised-cell-axes.md), Decision 9,
  refuses.
- If [`concept-removal-results`](concept-removal-results.md) reports a second null, there is no
  superiority hypothesis to register, and this unit and its results unit wait on the user.
- If this unit lands after [`evaluate-confirmatory-results`](evaluate-confirmatory-results.md), its
  entry says that scores on these frames' cells of age and sex were read first.

## Acceptance

- A test holds each `NamedRun`'s cell, fraction, candidate, arms and holdout seeds equal to literal
  values.
- `git ls-remote origin 'refs/tags/<tag>' 'refs/tags/<tag>^{}'` prints two lines, and the `^{}` sha
  is the squash commit that a comment on the pull request records. Each Configuration names the tag.
- `make check` passes.
