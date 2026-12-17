# Direct method: work-unit index

**What this set is.** The units that study `bko-direct` as the candidate of the direct-method study,
each one pull request. The plan is [`docs/RESEARCH.md`](../docs/RESEARCH.md); a unit that changes a
criterion, a definition or a decision an ADR records edits that document in its own PR. Each
unit's `milestone` is `direct-method-research`, the
[ROADMAP milestone](../docs/ROADMAP.md#direct-method-research) this set serves.

## Order of work

1. The runtime units: [`evaluate-fast-distances`](evaluate-fast-distances.md), then
   [`evaluate-parallel-privacy`](evaluate-parallel-privacy.md);
   [`evaluate-panel-forest-jobs`](evaluate-panel-forest-jobs.md),
   [`evaluate-run-queue`](evaluate-run-queue.md),
   [`evaluate-parallel-retries`](evaluate-parallel-retries.md),
   [`generate-direct-pattern-cache`](generate-direct-pattern-cache.md),
   [`ontology-parse-cache`](ontology-parse-cache.md),
   [`baselines-bayes-net-speed`](baselines-bayes-net-speed.md) and
   [`baselines-torch-speed`](baselines-torch-speed.md) beside them;
   [`evaluate-cross-run-reuse`](evaluate-cross-run-reuse.md) and
   [`evaluate-fit-memo`](evaluate-fit-memo.md) last, as the smallest gains. Every unit but the
   queue keeps the bytes of every CSV and fill it writes; some add log lines of their own. A
   reading checks no commit, so a reading run at their commit can read a folder scored before
   them, but `merge` refuses slices whose `versions` lines differ, so a family's slices are scored
   at one commit. The units block no unit; the GPU fits of
   [`paper-baselines-results`](paper-baselines-results.md) start without them. Each unit's
   Validation before a run says what a big run waits for once it lands.
2. E18's share 1: [`evaluate-share-one-undefined`](evaluate-share-one-undefined.md) is ready,
   then [`evaluate-share-one-results`](evaluate-share-one-results.md) runs share 1 at a commit
   with the runtime units landed. They block no unit.
3. The composite chain:
   [`evaluate-composite-dev-results`](evaluate-composite-dev-results.md) is ready, with
   [E21](../docs/EVIDENCE.md#e21-share-based-quota-sweep-on-the-diabetes-130-removal)'s
   supported rule recorded.
4. The comparators: [`paper-baselines-results`](paper-baselines-results.md) is ready, with
   [E19](../docs/EVIDENCE.md#e19-matched-knowledge-controls-on-the-diabetes-130-removal)'s
   decision recorded, and runs the comparators' registered runs, B5's slice `a` of `empty` and
   `synthea` alone; `evaluate-confirmatory-registration` waits for it and the composite chain.
   [`paper-baselines-llm-rest`](paper-baselines-llm-rest.md) runs the rest of B5 after it and
   blocks no unit.
5. [`paper-novelty`](paper-novelty.md) is ready.

Landing-order constraints that are not dependencies:

- `evaluate-run-queue` reads the thread and process settings of the other runtime units from
  code, whichever lands first.
- A unit that adds `RUNS` entries inserts them before `p1-id`.

## Graph and status

### Runtime

| Unit | Status | Depends on | Milestone |
|---|---|---|---|
| [`evaluate-fast-distances`](evaluate-fast-distances.md) | ready | -- | direct-method-research |
| [`evaluate-parallel-privacy`](evaluate-parallel-privacy.md) | blocked | evaluate-fast-distances | direct-method-research |
| [`evaluate-panel-forest-jobs`](evaluate-panel-forest-jobs.md) | ready | -- | direct-method-research |
| [`evaluate-run-queue`](evaluate-run-queue.md) | ready | -- | direct-method-research |
| [`evaluate-parallel-retries`](evaluate-parallel-retries.md) | ready | -- | direct-method-research |
| [`generate-direct-pattern-cache`](generate-direct-pattern-cache.md) | ready | -- | direct-method-research |
| [`ontology-parse-cache`](ontology-parse-cache.md) | ready | -- | direct-method-research |
| [`baselines-bayes-net-speed`](baselines-bayes-net-speed.md) | ready | -- | direct-method-research |
| [`baselines-torch-speed`](baselines-torch-speed.md) | ready | -- | direct-method-research |
| [`evaluate-cross-run-reuse`](evaluate-cross-run-reuse.md) | ready | -- | direct-method-research |
| [`evaluate-fit-memo`](evaluate-fit-memo.md) | ready | -- | direct-method-research |

### Published comparisons

| Unit | Status | Depends on | Milestone |
|---|---|---|---|
| [`evaluate-crc-acs-results`](evaluate-crc-acs-results.md) | blocked | evaluate-confirmatory-results | direct-method-research |

### Composite and confirmation

| Unit | Status | Depends on | Milestone |
|---|---|---|---|
| [`evaluate-composite-dev-results`](evaluate-composite-dev-results.md) | ready | -- | direct-method-research |
| [`evaluate-confirmatory-registration`](evaluate-confirmatory-registration.md) | blocked | evaluate-composite-dev-results, paper-baselines-results | direct-method-research |
| [`evaluate-confirmatory-results`](evaluate-confirmatory-results.md) | blocked | evaluate-confirmatory-registration | direct-method-research |

### Follow-ups

| Unit | Status | Depends on | Milestone |
|---|---|---|---|
| [`slm-lora-results`](slm-lora-results.md) | blocked | evaluate-composite-dev-results | direct-method-research |
| [`paper-baselines-llm-rest`](paper-baselines-llm-rest.md) | blocked | paper-baselines-results | direct-method-research |
| [`evaluate-share-one-undefined`](evaluate-share-one-undefined.md) | ready | -- | direct-method-research |
| [`evaluate-share-one-results`](evaluate-share-one-results.md) | blocked | evaluate-share-one-undefined | direct-method-research |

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

The graph below holds the chain to `paper-manuscript`, from the comparators' results unit and
from the composite chain.

| Unit | Status | Depends on | Milestone |
|---|---|---|---|
| [`paper-novelty`](paper-novelty.md) | ready | -- | direct-method-research |
| [`paper-baselines-results`](paper-baselines-results.md) | ready | -- | direct-method-research |
| [`paper-scarcity`](paper-scarcity.md) | blocked | evaluate-confirmatory-registration | direct-method-research |
| [`paper-scarcity-results`](paper-scarcity-results.md) | blocked | paper-scarcity, evaluate-confirmatory-results | direct-method-research |
| [`paper-manuscript`](paper-manuscript.md) | blocked | paper-novelty, paper-scarcity-results | direct-method-research |

```mermaid
flowchart LR
    u30[evaluate-confirmatory-registration] --> p4[paper-scarcity]
    u31[evaluate-confirmatory-results] --> p5[paper-scarcity-results]
    p3x[paper-baselines-results] --> u30
    p3x --> p3y[paper-baselines-llm-rest]
    r1[evaluate-fast-distances] --> r2[evaluate-parallel-privacy]
    p4[paper-scarcity] --> p5[paper-scarcity-results]
    p0[paper-novelty] --> p6[paper-manuscript]
    p5[paper-scarcity-results] --> p6[paper-manuscript]
    u29[evaluate-composite-dev-results] --> u30
    u30 --> u31[evaluate-confirmatory-results]
    u31 --> u42[evaluate-crc-acs-results]
    u29 --> u36[slm-lora-results]
    s1[evaluate-share-one-undefined] --> s2[evaluate-share-one-results]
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
- **Every comparator fit records its provenance.** Each fit of an arm that ADR
  [`research/tree-ensemble-comparators`](../docs/adr/research/tree-ensemble-comparators.md), ADR
  [`research/modern-comparators`](../docs/adr/research/modern-comparators.md) or ADR
  [`research/language-model-comparators`](../docs/adr/research/language-model-comparators.md)
  holds, TabPFN's included, records its seed; its pinned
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
