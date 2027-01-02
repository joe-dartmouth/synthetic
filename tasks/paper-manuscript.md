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
  Result, unless another home is named.
  - `bko-draw` reads inside the range of the modern generators on removed-cell recall, and is not
    the best of them (Comparator pairing). On Diabetes 130 it lies above CuTS and ForestDiffusion
    under both models and above ARF under boosting, and its interval against ARF under the
    regression includes 0. TabSyn's mean is above `bko-draw`'s on every pairing, and at 1.0 under
    boosting that interval lies wholly below 0. On Synthea ARF lies above it under the regression.
    No contrast with a tool lies inside the margin under both models, and E25 applies no branch
    to these pairings. So the readings support no claim of superiority over modern generators,
    and none of equivalence.
  - The ontology shapes each record, and the readings show no gain in recall from it. The
    mapping turns fields into concepts, the fused shares and the hierarchy set the concept
    pattern a record carries, and that pattern picks the donor records it copies. Under the
    regression the contrasts of `bko-draw` with `bko-draw-nohier` and `bko-draw-nomap` include 0
    on every run. Under boosting `bko-draw` lies wholly below `bko-draw-nomap` on `e25-thin` and
    `e25-empty` and wholly below `bko-draw-nohier` on `e25-empty` (Boosting model), so on the
    `diabetes` frame the mapped draw reads at a small cost there. `bko-draw-kb`, which copies no
    record, lies far below. The manuscript calls the method knowledge-driven as a description of
    the draw, reports these contrasts as a negative result, and makes no claim that the knowledge
    causes the recall or costs none.
  - Why the ablations read so is the author's inference, which no run tests. The removed cell is
    an age, sex and label cell that a count threshold flags, so the ontology does not find the
    gap. The shares are fused from the same training split, so a donor picked by concept pattern
    and fields picked one at a time from the cell or its label group, as `bko-draw-nomap` picks
    them, come from about the same mix. ADR `research/no-mapping-ablation`, Consequences, says
    what the contrast with `bko-draw-nomap` reads at full removal.
  - The experiment that can test whether the knowledge causes utility removes a concept's
    records, so that only the ontology says what they hold:
    [`concept-similarity-audit`](concept-similarity-audit.md) and the units behind it. They sit
    beside the paper chain, not in it ([Paper readiness](direct-index.md#paper-readiness)), and
    the authors decide whether the manuscript waits for them. Without them the paper holds no
    experiment that can show the ontology's effect on prediction, and
    [`concept-removal-arm`](concept-removal-arm.md) holds the planning counts that make a pass
    of the audit on Diabetes 130 uncertain.
  - A generator given no knowledge refills an emptied cell to about `real`'s recall: TabSyn's
    and `real`'s means in `b4-tabsyn-empty`'s scores
    ([B4](../docs/EVIDENCE.md#b4-modern-synthesis-and-prediction-comparators-on-the-diabetes-130-and-synthea-removals)),
    a comparison no entry states. So the removal experiments do not show that knowledge is
    needed to fill a gap, and the manuscript does not say they do.
  - Synthea separates the arms poorly. Its removed cell is small and arms read above `real`
    there. That recall rises with the fill's size is the author's inference. The manuscript says
    so wherever it plots Synthea.
  - ForestDiffusion's fills fell short on both Diabetes frames
    ([B6](../docs/EVIDENCE.md#b6-tree-ensemble-generators-on-the-diabetes-130-and-synthea-removals),
    Short fills), so its contrasts there read a smaller fill against a full one. Every other
    tool's fills, like `bko-draw`'s, are full.
  - `bko-draw` trains no generative network and needs no GPU. Its coherent redraw fits one tree
    per free field, once per fill, on the training split, and once more for each cell it redraws
    apart (ADR `research/free-field-synthesis`, Decision 2), so the manuscript never says it fits
    no model. Every out-of-lock tool fits a model of the whole table. The fit times are each
    run's `fits.jsonl`, and
    [`paper-baselines-llm-rest`](paper-baselines-llm-rest.md) holds the check of them against the
    tools' papers. Fit cost beside utility is a reading the paper can state, once `bko-draw`'s
    own draw time is read beside it.
  - GReaT's and REaLTabFormer's readings are incomplete until
    [B5](../docs/EVIDENCE.md#b5-language-model-generators-on-the-diabetes-130-and-synthea-removals)
    holds every slice.
- **What `bko-draw` offers beside recall**, by how far each point is established.
  - Recorded: it needs no GPU, where TabSyn, CuTS, GReaT and REaLTabFormer run on CUDA alone.
    `trace` writes the facts behind each record and `attribution` counts what each field comes
    from, which no comparator offers. A re-draw of the 1.0 runs' floored arms equals the stored
    fill by sha256
    ([E24](../docs/EVIDENCE.md#e24-reduced-hierarchy-draw-on-the-diabetes-130-and-uci-removals)
    and E25, Runs, the redraw checks), within one platform
    ([`coherent-draw-platform-bytes`](coherent-draw-platform-bytes.md) holds the difference
    between platforms). On the `diabetes` frame its recall is about the same under both models,
    where CuTS, ForestDiffusion and ARF read lower under boosting (Means and Comparator pairing);
    on `diabetes-groups` its boosting recall reads lower than its regression recall. It makes no
    API call and reads no language model.
  - Not an advantage, by a preliminary reading: privacy. The reading is unregistered, computed from
    the stored `privacy.csv` and `contradictions.csv` of the E25, B4, B5 and B6 runs on their shared
    holdouts (`scratchpad/prelim/draw-vs-tools/REPORT.md`, sha256
    `664720f02a62c73ad1aecf5a9bfb0c61111ab9affc9035a5b09293faa99b4d79`). On Diabetes 130 every arm's
    AUC under the distance attack, over all records outside the removed cell, is near 0.50, and no
    tool's interval against `bko-draw` excludes 0; over the label-1 records outside the cell ARF's
    does at the thin fraction, with ARF higher. Under the field-group match attack there, over all
    records outside the removed cell, `bko-draw` reads the higher side wherever an interval on the
    AUC or on the true-positive rate at a false-positive rate of 0.01 excludes 0: that rate against
    TabSyn at both fractions, CuTS at the thin one and ForestDiffusion at 1.0, and the AUC against
    TabSyn at 1.0. Over the label-1 records outside the cell its AUC is also higher than
    REaLTabFormer's at 1.0, on five holdouts. Inside the removed cell the one interval that excludes
    0 has ForestDiffusion's AUC higher, at the thin fraction, and so it does on Synthea. On most distance measures `bko-draw`'s rows sit
    closer to training records than CuTS's and ARF's, and on none farther than TabSyn's; GReaT's sit
    closer than `bko-draw`'s at 1.0, on five holdouts. On Synthea ForestDiffusion holds far more
    exact copies of training rows than `bko-draw`, and TabSyn and ARF sit closer than `bko-draw` on
    the median distance. On Diabetes 130 `bko-direct`'s rows sit farther from training records than
    `bko-draw`'s, as B4's and B6's Privacy readings show there for `bko-direct-2`; on Synthea most
    distance measures read the other way. ADR `research/membership-inference-reading` reads these
    measures as descriptive, with no pass or fail. So the manuscript claims no privacy advantage.
  - The same reading, on donor reuse: at the thin fraction one training record gives values to
    far fewer of `bko-draw`'s rows than of `bko-direct`'s, which is the donor floor's effect. No
    tool stores a donor, so no tool is read beside it.
  - The same reading, on contradictions: `bko-draw` breaks the three Diabetes coherence rules
    about as rarely as `real`, which breaks none. ARF breaks them far more often at both
    fractions and CuTS at 1.0; CuTS's interval at the thin fraction and TabSyn's at both contain
    0. On `narrow-without-broad` the removed `real`
    records show the pattern in about 6 of 100, TabSyn and ARF draw it at about that rate, and
    `bko-draw` draws it far less often. So `bko-draw` under-draws a pattern the real records
    hold, and its low count of the ontology's kinds is partly by construction (the author's
    inference): it draws under the ontology that defines them. The manuscript states the
    coherence rules and the ontology's kinds apart.
  - No part of the preliminary reading is cited by the manuscript until a registered reading
    holds it.
    No command reads a `privacy` or `contradictions` measure across two runs' arms today, and
    [`draw-tool-privacy-readings`](draw-tool-privacy-readings.md) holds that as owed.
  - Planned and not registered: the scarcity sweep ([`paper-scarcity`](paper-scarcity.md)),
    where a draw that trains no network is expected to hold up at small training sizes. That is
    an expectation, not a result.
  - True of the design: the BKO's gap detection says where to generate, where a generator fills
    what it is pointed at, and a changed knowledge fact changes the draw with no retraining. No
    reading tests gap detection as a guide for generation against count gaps.
  - Against it: it copies values, so it holds no value that no donor holds, and its recall
    comes from donor records.
- **The limits a change could lift are limits of this repository's code on a frame, not of a
  tool.** `NOT_RUNNABLE` (`src/bko/evaluate/runs_confirmatory.py`) holds each reason, the arms
  that refuse a frame by design among them, and
  [`confirmatory-arm-limits`](confirmatory-arm-limits.md) the four a change could lift. TabSyn on
  NHAMCS stops at this repository's `bench/tabsyn/fit.py`, whose selection split cannot leave every
  diagnosis code in the training rows. CuTS on ACS stops at the constraint program, where every
  `is_a` pair joins two codes of one single-valued field. The manuscript states each as that, and
  never as the tool failing on the data.
- **What the confirmatory runs can show.** The registration
  ([RESEARCH section 11](../docs/RESEARCH.md#confirmatory-registration)) names no primary endpoint,
  gives no point prediction, expects many contrasts to read `inconclusive`, and lets a `below`
  stand unadjusted. That a `below` against TabSyn is likely is the author's inference from the
  development pairings. The claim these runs can carry is that a draw that trains no generative
  network reaches the utility range of the modern generators on frames it was not tuned on.
  `attribution` is registered as a reading beside, with no claim. The runs cannot carry a claim
  that the ontology improves prediction.
- **Disclosures the manuscript repeats** are in
  [RESEARCH section 11](../docs/RESEARCH.md#disclosure), among them that the donor floor joined
  `bko-draw` after development scores were read against the comparator tools. The slow tools'
  10-holdout tier is in the registration's Holdouts.

## Acceptance

Coauthors review the anonymized file and supplement, with no link to the public repository or its
tags, the reproductions, and substantive generative AI disclosure
against TMLR's author guide, acceptance criteria and editorial policies. Record readiness and
outstanding limitations. Submission belongs to the authors.
