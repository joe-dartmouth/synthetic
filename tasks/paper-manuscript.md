---
id: paper-manuscript
title: Prepare the ICML manuscript and submission materials
status: blocked
depends_on: paper-novelty, paper-scarcity-results
blocks: --
parallel_safe: false
milestone: direct-method-research
paid: false
adrs: --
---

# Prepare the ICML manuscript and submission materials

The set's graph is [direct-index.md](direct-index.md).

## Why this unit exists

The contribution type and abstract depend on the measured result.

## Scope

Draft the eight-page main paper, impact statement, references and appendix. Tie each claim and
plotted point to an evidence entry and a reproduction command. State each experiment's held-out
split exclusion rule (`decontaminate=False` on removal and control runs, union exclusion on E1, and
`shared-split` on cross-run pairings) and report per-arm exact test-copy counts (`test-copies`)
beside utility. Review limitations, privacy, negative results and cross-domain scope with
coauthors. Consider the General contribution type for a supported methodological advance, and
Negative Results or Datasets, Evaluations and Benchmarks if the evidence fits.

**Findings from planning.**

- The official call's contribution types, page limit, AI disclosure and reciprocal-reviewer rule
  are on the board's [Paper readiness](direct-index.md#paper-readiness) section.

## Acceptance

Coauthors review the blinded file, reproductions, contribution type, substantive generative AI
disclosure, submission quotas and reciprocal reviewer eligibility against the official call.
Freeze supported abstract claims before the abstract deadline. Record readiness and outstanding
limitations. Submission belongs to the authors.
