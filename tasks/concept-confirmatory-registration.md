---
id: concept-confirmatory-registration
title: Register the concept removals on NHAMCS, ACS and NVD and tag the commit
status: blocked
depends_on: concept-removal-results
blocks: concept-confirmatory-results
parallel_safe: false
milestone: direct-method-research
paid: false
adrs: research/confirmatory-dataset-selection, research/nhamcs-frame, research/acs-frame, research/nvd-frame, research/generalised-cell-axes
---

# Register the concept removals on NHAMCS, ACS and NVD and tag the commit

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

`diabetes-codes` is a frame read many times, so an `above` on it confirms nothing.

## Scope

**In.**

- Concept removals on NHAMCS, the health family, and on ACS and NVD, exploratory. The cells follow
  the development rule of [`concept-removal-arm`](concept-removal-arm.md).
- The primary hypothesis: the hand mapping minus the permuted mapping is `above` at 1.0, with Holm's
  correction across the cells and datasets. The thin fraction is secondary.
- The holdout count, from the development run's interval widths.
- The comparators: the matched controls, and each registered comparator that adds rows. One that
  emits no row of an unseen concept scores as `none`.
- The `docs/EVIDENCE.md` Configurations and an annotated tag pushed to origin.

**Out.**

- Any score on those cells before the tag.

**Findings from planning.**

- NHAMCS holds 29 `is_a` pairs and ACS 247. SUPPORT2 holds 2 and PhysioNet 2012 none, so neither
  can carry the contrast.
- NVD joins only if scoring admits a frame that names its own axes, which ADR
  [`research/generalised-cell-axes`](../docs/adr/research/generalised-cell-axes.md), Decision 9,
  refuses.
- If [`concept-removal-results`](concept-removal-results.md) reports a second null, there is no
  superiority hypothesis to register, and this unit and its results unit wait on the user.
- If this unit lands after [`evaluate-confirmatory-results`](evaluate-confirmatory-results.md), its
  entry says that scores on these frames' cells of age and sex were read first.

## Acceptance

- A test holds each `NamedRun`'s cell, fraction and candidate equal to literal values.
- `git ls-remote origin 'refs/tags/<tag>' 'refs/tags/<tag>^{}'` prints two lines, and the `^{}` sha
  is the commit each Configuration names.
- `make check` passes.
