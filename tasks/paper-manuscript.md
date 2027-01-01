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
- **What the development readings support.** They are development data, unadjusted, and the
  confirmatory runs decide what the paper states. Each reading below is in
  [E25](../docs/EVIDENCE.md#e25-core-ablations-of-bko-draw-on-the-diabetes-130-and-synthea-removals),
  Result, unless another entry is named.
  - `bko-draw` reads inside the range of the modern generators on removed-cell recall, and is not
    the best of them (Comparator pairing). On Diabetes 130 it lies above CuTS and ForestDiffusion
    under both models and above ARF under boosting, and its interval against ARF under the
    regression includes 0. TabSyn's mean is above `bko-draw`'s on every pairing, and one of those
    intervals lies wholly below 0. On Synthea ARF lies above it under the regression. So the
    readings support a claim of comparable utility and do not support one of superiority over
    modern generators.
  - The ontology shapes each record and shows no measurable gain in recall. The mapping turns
    fields into concepts, the fused shares and the hierarchy set the concept pattern a record
    carries, and that pattern picks the donor records it copies. The contrasts of `bko-draw` with
    `bko-draw-nohier` and `bko-draw-nomap` still include 0 under the regression on every run, and
    `bko-draw-kb`, which copies no record, lies far below. Two facts explain it. The removed cell
    is an age, sex and label cell that a count threshold flags, so the ontology does not find the
    gap. The shares are fused from the same training split, so a donor picked by concept pattern
    and one picked uniformly from the cell or its label group, as `bko-draw-nomap` picks, come from
    about the same mix. So the manuscript calls the method knowledge-driven as a description of
    the draw, reports the ablations as a negative result, and makes no claim that the knowledge
    causes the recall. The experiment that can test that claim removes a concept's records, so
    that only the ontology says what they hold:
    [`concept-similarity-audit`](concept-similarity-audit.md) and the units behind it.
  - A generator given no knowledge refills an emptied cell to about `real`'s recall
    ([B4](../docs/EVIDENCE.md#b4-modern-synthesis-and-prediction-comparators-on-the-diabetes-130-and-synthea-removals)
    and Comparator pairing, TabSyn at 1.0). So the removal experiments do not show that knowledge
    is needed to fill a gap, and the manuscript does not say they do.
  - Synthea separates the arms poorly. Its removed cell is small, recall there rises with the
    fill's size, and arms read above `real`. The manuscript says so wherever it plots Synthea.
  - ForestDiffusion's fills fell short on both Diabetes frames
    ([B6](../docs/EVIDENCE.md#b6-tree-ensemble-generators-on-the-diabetes-130-and-synthea-removals),
    Short fills), so its contrasts there read a smaller fill against a full one.
  - `bko-draw` fits no model, and every comparator generator does. The fit times are each run's
    `fits.jsonl`, and [`paper-baselines-llm-rest`](paper-baselines-llm-rest.md) holds the check of
    them against the tools' papers. Fit cost beside utility is a reading the paper can state.
  - GReaT's and REaLTabFormer's readings are incomplete until
    [B5](../docs/EVIDENCE.md#b5-language-model-generators-on-the-diabetes-130-and-synthea-removals)
    holds every slice.
- **What `bko-draw` offers beside recall**, by how far each point is established.
  - Recorded: it fits no model and needs no GPU, where TabSyn, CuTS, GReaT and REaLTabFormer
    run on CUDA alone. `trace` writes the facts behind each record and `attribution` counts what each
    field comes from, which no comparator offers. A re-draw equals the stored fill by sha256
    ([E24](../docs/EVIDENCE.md#e24-reduced-hierarchy-draw-on-the-diabetes-130-and-uci-removals)
    and E25, Runs, the redraw checks), within one platform
    ([`coherent-draw-platform-bytes`](coherent-draw-platform-bytes.md) holds the difference
    between platforms). It draws every fill it is asked for, where ForestDiffusion's fell short
    (B6). Its recall on Diabetes 130 is about the same under both models, where CuTS,
    ForestDiffusion and ARF read lower under boosting (Comparator pairing). It makes no API call
    and reads no language model.
  - Recorded against `bko-direct`, not yet read against `bko-draw`: privacy. B4's and B6's
    Privacy readings put TabSyn's and ARF's rows closer to training records than `bko-direct`'s
    on Diabetes 130. `contradictions --rows` counts each arm's ontology and coherence breaks per
    fill, and no reading sets the tools' counts beside `bko-draw`'s. The manuscript needs both
    readings of `bko-draw` against each tool before it states either point.
  - Registered and not yet read: the scarcity sweep ([`paper-scarcity`](paper-scarcity.md)),
    where a draw with no fit is expected to hold up at small training sizes. That is an
    expectation, not a result.
  - True of the design and untested: the BKO's gap detection says where to generate, where a
    generator fills what it is pointed at; and a changed knowledge fact changes the draw with no
    retraining.
  - Against it: it copies values, so it holds no value that no donor holds, and its recall
    comes from donor records.
- **Arms recorded not runnable are limits of this repository's code on a frame, not of a tool.**
  `NOT_RUNNABLE` (`src/bko/evaluate/runs_confirmatory.py`) holds each reason, and
  [`confirmatory-arm-limits`](confirmatory-arm-limits.md) the four a change could lift. TabSyn on
  NHAMCS stops at this repository's `bench/tabsyn/fit.py`, whose selection split cannot leave every
  diagnosis code in the training rows. CuTS on ACS stops at the constraint program, where every
  `is_a` pair joins two codes of one single-valued field. The manuscript states each as that, and
  never as the tool failing on the data.
- **What the confirmatory runs can show.** The registration
  ([RESEARCH section 11](../docs/RESEARCH.md#confirmatory-registration)) names no primary endpoint,
  predicts that many contrasts read `inconclusive`, and lets a `below` stand unadjusted, so a
  `below` against TabSyn is a likely reading. The claim these runs can carry is that a draw with
  no fit, whose records are attributable, reaches the utility range of the modern generators, and
  that the ontology adds attribution at no measured cost in recall. They cannot carry a claim
  that the ontology improves prediction.
- **Disclosures the manuscript repeats** are in
  [RESEARCH section 11](../docs/RESEARCH.md#disclosure): among them, that the donor floor joined
  `bko-draw` after development scores were read against the comparator tools, and that the slow
  tools run at the 10-holdout tier.

## Acceptance

Coauthors review the anonymized file and supplement, with no link to the public repository or its
tags, the reproductions, and substantive generative AI disclosure
against TMLR's author guide, acceptance criteria and editorial policies. Record readiness and
outstanding limitations. Submission belongs to the authors.
