---
id: draw-tool-privacy-readings
title: Read privacy and contradictions of bko-draw beside each comparator tool
status: blocked
depends_on: paper-baselines-llm-rest
blocks: --
parallel_safe: true
milestone: direct-method-research
paid: false
adrs: research/membership-inference-reading
---

# Read privacy and contradictions of bko-draw beside each comparator tool

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

A `privacy` reading sets an arm beside its own run's reference arm, and a contrast of
`contradictions --rows` counts (`paired --kind`) reads two arms of one run. Neither reads across
runs.
`bko-draw` is in
[E25](../docs/EVIDENCE.md#e25-core-ablations-of-bko-draw-on-the-diabetes-130-and-synthea-removals)'s
runs, and each comparator tool is in a run of
[B4](../docs/EVIDENCE.md#b4-modern-synthesis-and-prediction-comparators-on-the-diabetes-130-and-synthea-removals),
[B5](../docs/EVIDENCE.md#b5-language-model-generators-on-the-diabetes-130-and-synthea-removals)
or
[B6](../docs/EVIDENCE.md#b6-tree-ensemble-generators-on-the-diabetes-130-and-synthea-removals).
So no registered reading sets `bko-draw` beside a tool on either measure, and the manuscript cannot
state how they compare without one.

## Scope

**In.**

- A reading of any `privacy.csv` measure and any `contradictions.csv` kind between an arm of one run
  and an arm of another, across their paired holdouts, with `paired`'s corrected interval and no
  verdict. Whether `paired --against-run` gains the two sources or a sibling command reads them is
  this unit's choice.
- A check, before a pairing is read, that `bko-direct`'s and `real`'s values agree between the two
  runs' files. The unit sets the tolerance before it reads a contrast (Findings from planning).
- `contradictions --rows` over each whole B5 run's `rows` stores. B5 holds no such file, and
  [`paper-baselines-llm-rest`](paper-baselines-llm-rest.md) does not list one.
- The readings of `bko-draw` beside each tool on each frame the tool ran on, recorded in E25's Runs
  and Result. The coherence rules and the ontology's kinds are reported apart. Where a tool's fills
  are short, its rate per added row stands beside its count.

**Out.**

- Rerunning any `privacy` or `rows` stage.
- A verdict. ADR
  [`research/membership-inference-reading`](../docs/adr/research/membership-inference-reading.md)
  passes and fails no arm.

## Findings from planning

- A preliminary, unregistered reading is `scratchpad/prelim/draw-vs-tools/REPORT.md`, sha256
  `664720f02a62c73ad1aecf5a9bfb0c61111ab9affc9035a5b09293faa99b4d79`, on the runner's machine
  (gitignored). It calls `bko.evaluate.paired.read` in process, and
  [`paper-manuscript`](paper-manuscript.md) summarises what it read.
- The two runs' files do not hold equal bytes for the shared arms. Their true-positive rates were
  seen to differ in the last bit alone, and a check for exact equality would refuse every Diabetes
  130 pairing the preliminary reading made. That the cause is rounding that differs by platform is
  an inference: E25's files were written on another platform than the tools'.
- B5 holds `privacy` for slice `a` alone and no `contradictions` file.
- Donor reuse is stored for the direct arms alone, so no tool has a value to read beside
  `bko-draw`'s.

## Acceptance

- E25 holds the readings with their commands and sha256s, and B5's Runs holds its `contradictions`
  files with theirs.
- A test holds the reading across two runs' files, its check of the shared arms included.
- [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md#evaluation) and `AGENTS.md` hold the reading's
  command, and ADR
  [`research/paired-contrast-reading`](../docs/adr/research/paired-contrast-reading.md) is updated
  if `paired` changes.
- `make check` passes.
