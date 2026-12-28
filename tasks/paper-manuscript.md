---
id: paper-manuscript
title: Prepare the TMLR manuscript and submission materials
status: blocked
depends_on: paper-scarcity-results
blocks: --
parallel_safe: false
milestone: direct-method-research
paid: false
adrs: --
---

# Prepare the TMLR manuscript and submission materials

The set's graph is [direct-index.md](direct-index.md).

## Why this unit exists

The claims and the abstract depend on the measured result.

## Scope

Draft the main paper, references and appendix. The main text holds `bko-draw`, its core ablations,
the matched controls and the comparators; an appendix holds the other variants. Choose the paper's
name for the method, which may differ from the arm id `bko-draw`. Where the paper reads a run that
holds an older arm name, it cites the table of names in
[RESEARCH section 11](../docs/RESEARCH.md#ablations-and-comparators). Tie each claim and
plotted point to an evidence entry and a reproduction command. State each experiment's held-out
split exclusion rule (`decontaminate=False` on removal and control runs, union exclusion on E1, and
`shared-split` on cross-run pairings) and report per-arm exact test-copy counts (`test-copies`)
beside utility. Review limitations, privacy, negative results and cross-domain scope with
coauthors.

**Findings from planning.**

- What TMLR asks of a submission, and the rule for reconsidering the venue, are in the board's
  [Paper readiness](direct-index.md#paper-readiness) section.

## Acceptance

Coauthors review the anonymized file and supplement, with no link to the public repository or its
tags, the reproductions, and substantive generative AI disclosure
against TMLR's author guide, acceptance criteria and editorial policies. Record readiness and
outstanding limitations. Submission belongs to the authors.
