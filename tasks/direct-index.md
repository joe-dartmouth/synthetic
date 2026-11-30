# Direct method: work-unit index

**What this set is.** The units that study `bko-direct` as the candidate of the direct-method study,
each one pull request. The plan is [`docs/RESEARCH.md`](../docs/RESEARCH.md); a unit that changes a
criterion, a definition or a decision an ADR records edits that document in its own PR. Each
unit's `milestone` is `direct-method-research`, the
[ROADMAP milestone](../docs/ROADMAP.md#direct-method-research) this set serves.

## Order of work

1. Free runs:
   [`evaluate-diabetes-control-results`](evaluate-diabetes-control-results.md) gates the
   registration, [`evaluate-variant-dev-results`](evaluate-variant-dev-results.md) runs the
   E14 to E17 and E20 families,
   [`evaluate-tableshift-results`](evaluate-tableshift-results.md) runs `p1-id-partial` and
   `p1-ood-partial`, and [`ontology-auto-mapping-results`](ontology-auto-mapping-results.md)
   runs E22's families; then [`evaluate-quota-sweep-results`](evaluate-quota-sweep-results.md) runs
   E21's once E12 lands, and [`paper-control-results`](paper-control-results.md) runs E19's once
   E12 lands; every one of these families is in `RUNS`.
2. After this batch: [`datasets-generalised-cell-axes`](datasets-generalised-cell-axes.md) lands
   alone; then [`evaluate-crc-acs-benchmark`](evaluate-crc-acs-benchmark.md),
   [`slm-lora-day-budget`](slm-lora-day-budget.md),
   [`evaluate-covariate-bias-results`](evaluate-covariate-bias-results.md) and
   [`evaluate-synthetic-share-results`](evaluate-synthetic-share-results.md).
3. The comparators: [`paper-baselines`](paper-baselines.md),
   [`paper-baselines-llm`](paper-baselines-llm.md),
   [`paper-baselines-trees`](paper-baselines-trees.md) and
   [`paper-baselines-recent`](paper-baselines-recent.md) each follow `paper-control-results`;
   `evaluate-confirmatory-registration` and `paper-scarcity` wait for all four.
4. After the results and `paper-baselines-recent`: [`paper-novelty`](paper-novelty.md), whose
   edges in the graph name the units it waits for.

Landing-order constraints that are not dependencies:

- A unit that adds `RUNS` entries inserts them before `p1-id`.
- `bko.gaps.quota.expected_size` reads the second cell axis by position, which
  `datasets-generalised-cell-axes` must keep.

## Graph and status

### Controls

| Unit | Status | Depends on | Milestone |
|---|---|---|---|
| [`evaluate-diabetes-control-results`](evaluate-diabetes-control-results.md) | ready | -- | direct-method-research |

### Method and measurement

| Unit | Status | Depends on | Milestone |
|---|---|---|---|
| [`evaluate-variant-dev-results`](evaluate-variant-dev-results.md) | ready | -- | direct-method-research |
| [`evaluate-quota-sweep-results`](evaluate-quota-sweep-results.md) | blocked | evaluate-diabetes-control-results | direct-method-research |

### Datasets

| Unit | Status | Depends on | Milestone |
|---|---|---|---|
| [`datasets-generalised-cell-axes`](datasets-generalised-cell-axes.md) | ready | -- | direct-method-research |
| [`datasets-nvd-frame`](datasets-nvd-frame.md) | blocked | datasets-generalised-cell-axes | direct-method-research |
| [`datasets-vcdb-frame`](datasets-vcdb-frame.md) | blocked | datasets-generalised-cell-axes | direct-method-research |

### Published comparisons

| Unit | Status | Depends on | Milestone |
|---|---|---|---|
| [`evaluate-covariate-bias-results`](evaluate-covariate-bias-results.md) | ready | -- | direct-method-research |
| [`evaluate-tableshift-results`](evaluate-tableshift-results.md) | ready | -- | direct-method-research |
| [`evaluate-crc-acs-benchmark`](evaluate-crc-acs-benchmark.md) | ready | -- | direct-method-research |
| [`evaluate-crc-acs-results`](evaluate-crc-acs-results.md) | blocked | evaluate-crc-acs-benchmark, evaluate-confirmatory-results | direct-method-research |
| [`evaluate-synthetic-share-results`](evaluate-synthetic-share-results.md) | ready | -- | direct-method-research |

### Composite and confirmation

| Unit | Status | Depends on | Milestone |
|---|---|---|---|
| [`evaluate-composite-arm`](evaluate-composite-arm.md) | blocked | evaluate-variant-dev-results, evaluate-quota-sweep-results | direct-method-research |
| [`evaluate-composite-dev-results`](evaluate-composite-dev-results.md) | blocked | evaluate-composite-arm | direct-method-research |
| [`evaluate-confirmatory-registration`](evaluate-confirmatory-registration.md) | blocked | evaluate-composite-dev-results, evaluate-diabetes-control-results, paper-baselines, paper-baselines-llm, paper-baselines-recent, paper-baselines-trees, paper-control-results | direct-method-research |
| [`evaluate-confirmatory-results`](evaluate-confirmatory-results.md) | blocked | evaluate-confirmatory-registration | direct-method-research |

### Follow-ups

| Unit | Status | Depends on | Milestone |
|---|---|---|---|
| [`ontology-auto-mapping-results`](ontology-auto-mapping-results.md) | ready | -- | direct-method-research |
| [`slm-lora-day-budget`](slm-lora-day-budget.md) | ready | -- | direct-method-research |
| [`slm-lora-results`](slm-lora-results.md) | blocked | evaluate-composite-dev-results, slm-lora-day-budget | direct-method-research |


### Paper readiness

Proposed ICML 2027 work windows: matched controls by Dec 4, broader comparisons Dec 5-18,
robustness and theory Dec 19-Jan 3, writing, novelty and coauthor review Jan 4-13, and final
checks Jan 14-22. Submission opens Jan 8, abstract due Jan 14, paper due Jan 22.
First-stage decisions are due Feb 23 and final decisions May 3. Conference July 31-Aug 6.
Check the [official call](https://icml.cc/Conferences/2027/CallForPapers) before submission. As
read on 2026-11-26, the call lists contribution types, not tracks, "Datasets, Evaluations and
Benchmarks" among them; limits the main paper to 8 pages; gives a "Suggested OpenReview account
creation deadline: December 31, 2026 AOE"; states "All submissions must include an AI Disclosure
Statement."; and has each submission designate one author as a reciprocal reviewer.

The graph below holds the chain to `paper-manuscript`, from `paper-control-results` and from the
composite chain.

| Unit | Status | Depends on | Milestone |
|---|---|---|---|
| [`paper-novelty`](paper-novelty.md) | blocked | evaluate-diabetes-control-results, evaluate-quota-sweep-results, evaluate-tableshift-results, evaluate-variant-dev-results, ontology-auto-mapping-results, paper-baselines-recent, paper-control-results | direct-method-research |
| [`paper-control-results`](paper-control-results.md) | blocked | evaluate-diabetes-control-results | direct-method-research |
| [`paper-baselines`](paper-baselines.md) | blocked | paper-control-results | direct-method-research |
| [`paper-baselines-llm`](paper-baselines-llm.md) | blocked | paper-control-results | direct-method-research |
| [`paper-baselines-trees`](paper-baselines-trees.md) | blocked | paper-control-results | direct-method-research |
| [`paper-baselines-recent`](paper-baselines-recent.md) | blocked | paper-control-results | direct-method-research |
| [`paper-scarcity`](paper-scarcity.md) | blocked | evaluate-confirmatory-registration, paper-baselines, paper-baselines-llm, paper-baselines-recent, paper-baselines-trees | direct-method-research |
| [`paper-scarcity-results`](paper-scarcity-results.md) | blocked | paper-scarcity, evaluate-confirmatory-results | direct-method-research |
| [`paper-manuscript`](paper-manuscript.md) | blocked | paper-novelty, paper-scarcity-results | direct-method-research |

```mermaid
flowchart LR
    p2[paper-control-results] --> p3[paper-baselines]
    p2 --> p3l[paper-baselines-llm]
    p2 --> p3t[paper-baselines-trees]
    p2 --> p3r[paper-baselines-recent]
    u30[evaluate-confirmatory-registration] --> p4[paper-scarcity]
    u31[evaluate-confirmatory-results] --> p5[paper-scarcity-results]
    p3[paper-baselines] --> p4[paper-scarcity]
    p3l --> p4
    p3t --> p4
    p3r --> p4
    p3 --> u30
    p3l --> u30
    p3t --> u30
    p3r --> u30
    p3r --> p0[paper-novelty]
    p4[paper-scarcity] --> p5[paper-scarcity-results]
    p0[paper-novelty] --> p6[paper-manuscript]
    p5[paper-scarcity-results] --> p6[paper-manuscript]
    u50[datasets-generalised-cell-axes] --> u52[datasets-nvd-frame]
    u50 --> u53[datasets-vcdb-frame]
    u19[evaluate-variant-dev-results] --> u28[evaluate-composite-arm]
    u21[evaluate-quota-sweep-results] --> u28
    u28 --> u29[evaluate-composite-dev-results]
    u7[evaluate-diabetes-control-results] --> u30[evaluate-confirmatory-registration]
    u29 --> u30
    u30 --> u31[evaluate-confirmatory-results]
    u41[evaluate-crc-acs-benchmark] --> u42[evaluate-crc-acs-results]
    u31 --> u42
    u29 --> u36[slm-lora-results]
    u51[slm-lora-day-budget] --> u36
    u7[evaluate-diabetes-control-results] --> u21[evaluate-quota-sweep-results]
    p2[paper-control-results] --> u30[evaluate-confirmatory-registration]
    p2[paper-control-results] --> p0[paper-novelty]
    u7[evaluate-diabetes-control-results] --> p0[paper-novelty]
    u19[evaluate-variant-dev-results] --> p0[paper-novelty]
    u21[evaluate-quota-sweep-results] --> p0[paper-novelty]
    u55[evaluate-tableshift-results] --> p0[paper-novelty]
    u33[ontology-auto-mapping-results] --> p0[paper-novelty]
    u7[evaluate-diabetes-control-results] --> p2[paper-control-results]
```

## What every unit relies on

- Everything the experiments set relies on
  ([`experiments-index.md`](experiments-index.md#what-every-unit-relies-on)).
- **No unit edits an existing `RUNS` entry, an existing dataset's field rows or `bko-direct`'s
  draw.** Old run folders are re-read under identity checks, and the draw is pinned by digests,
  so a sampler change is a new arm name and a mapping change is a new dataset name, unless no
  `RUNS` entry reads the dataset: a frame no run folder reads changes under its own name.
  `tests/test_unrun_frames.py` fails when a `RUNS` entry reads a dataset a unit edits under
  that exception.
- **A code unit lands its runs' names and Configuration; a results unit runs them.** A code unit
  adds the arm or reading, its named `RUNS` entries and the
  [`docs/EVIDENCE.md`](../docs/EVIDENCE.md) entry's Configuration with status `not yet run`. A
  results unit runs it and records Runs, Result and Read against. A free reading over stores that
  already exist lands with its code unit, recorded as a Runs row in the code unit's PR; a
  reading that runs for hours is recorded by a results unit instead.
- **Every comparator fit records its provenance.** Each fit of an arm that
  [`paper-baselines`](paper-baselines.md), [`paper-baselines-llm`](paper-baselines-llm.md),
  [`paper-baselines-trees`](paper-baselines-trees.md) or
  [`paper-baselines-recent`](paper-baselines-recent.md) adds records its seed; its pinned
  implementation, a version or a commit; for downloaded weights, their revision and each file's
  sha256, safetensors preferred and no pickle loaded unhashed; the hardware, thread settings and
  power state; the fit's wall time; and the `versions` line. The record goes in a named run-folder
  role that the unit adds to `bko.app.runs.ROLES`, with its row in the
  [`docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md#runs) table and in `tests/test_run_folders.py`. A
  fit that runs for hours starts the way a paid run does, kept awake and refused on battery power,
  or the unit states why not. A comparator outside the lock runs as a subprocess under ADR
  [`tooling/benchmark-tools-outside-the-lock`](../docs/adr/tooling/benchmark-tools-outside-the-lock.md),
  so no credential reaches it, and its version is logged from its own environment.
- **Which data is development and which is confirmatory is the plan's to say**
  ([`docs/RESEARCH.md`](../docs/RESEARCH.md)).

## Where results go

[`docs/EVIDENCE.md`](../docs/EVIDENCE.md): a new entry per question.

## Spend

As the experiments set's ([`experiments-index.md`](experiments-index.md#spend)).

## Conventions

As the experiments set's ([`experiments-index.md`](experiments-index.md#conventions)).
