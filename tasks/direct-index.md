# Direct method: work-unit index

**What this set is.** The units of the direct-method study, whose development candidate is
`bko-direct-2`, each one pull request. The plan is [`docs/RESEARCH.md`](../docs/RESEARCH.md); a unit that changes a
criterion, a definition or a decision an ADR records edits that document in its own PR. Each
unit's `milestone` is `direct-method-research`, the
[ROADMAP milestone](../docs/ROADMAP.md#direct-method-research) this set serves.

## Order of work

1. The comparators: [`paper-baselines-results`](paper-baselines-results.md) is ready, with
   [E19](../docs/EVIDENCE.md#e19-matched-knowledge-controls-on-the-diabetes-130-removal)'s
   decision recorded, and runs the comparators' registered runs, B5's slice `a` of `empty` and
   `synthea` alone.
   [`paper-baselines-llm-rest`](paper-baselines-llm-rest.md) runs the rest of B5 after it,
   and `paper-scarcity-results` reuses its fits.
2. The confirmatory candidate: `bko-direct-2` refuses every confirmatory frame, so `bko-draw` is
   read for it under the rule of
   [E24](../docs/EVIDENCE.md#e24-reduced-hierarchy-draw-on-the-diabetes-130-and-uci-removals).
   [`draw-results`](draw-results.md) is ready and runs E24 and the core ablations of
   [E25](../docs/EVIDENCE.md#e25-core-ablations-of-bko-draw-on-the-diabetes-130-and-synthea-removals);
   `evaluate-confirmatory-registration` waits for it.
   [`confirmatory-arm-limits`](confirmatory-arm-limits.md) blocks no unit.
3. The LoRA comparison: [`slm-lora-results`](slm-lora-results.md) is ready, and its run waits on
   the user's decision recorded in ADR
   [`research/slm-comparison-design`](../docs/adr/research/slm-comparison-design.md) Decision 8.
4. The concept removals: [`concept-similarity-audit`](concept-similarity-audit.md) comes first and
   says whether a development frame can host one. [`concept-removal-arm`](concept-removal-arm.md)
   follows it, and its chain tests whether the ontology adds anything where a whole
   concept is missing. The audit's unit says when the chain is
   [retired](concept-similarity-audit.md#retirement). The manuscript does not wait for it, and the
   [retarget rule](#paper-readiness) reads its last unit.

Landing-order constraints that are not dependencies:

- A unit that adds `RUNS` entries splices them before `**COMPARATOR_RUNS`
  (`bko.evaluate.named_runs`), whose block sits directly before `p1-id`:
  `test_run_names_precede_p1_id` holds that place.

## Graph and status

### Published comparisons

| Unit | Status | Depends on | Milestone |
|---|---|---|---|
| [`evaluate-crc-acs-results`](evaluate-crc-acs-results.md) | blocked | evaluate-confirmatory-results | direct-method-research |

### Composite and confirmation

| Unit | Status | Depends on | Milestone |
|---|---|---|---|
| [`draw-results`](draw-results.md) | ready | -- | direct-method-research |
| [`evaluate-confirmatory-registration`](evaluate-confirmatory-registration.md) | blocked | draw-results | direct-method-research |
| [`evaluate-confirmatory-results`](evaluate-confirmatory-results.md) | blocked | evaluate-confirmatory-registration | direct-method-research |

### Concept removal

| Unit | Status | Depends on | Milestone |
|---|---|---|---|
| [`concept-similarity-audit`](concept-similarity-audit.md) | ready | -- | direct-method-research |
| [`concept-removal-arm`](concept-removal-arm.md) | blocked | concept-similarity-audit | direct-method-research |
| [`concept-removal-results`](concept-removal-results.md) | blocked | concept-removal-arm | direct-method-research |
| [`concept-confirmatory-registration`](concept-confirmatory-registration.md) | blocked | concept-removal-results, evaluate-confirmatory-registration | direct-method-research |
| [`concept-confirmatory-results`](concept-confirmatory-results.md) | blocked | concept-confirmatory-registration | direct-method-research |

### Follow-ups

| Unit | Status | Depends on | Milestone |
|---|---|---|---|
| [`slm-lora-results`](slm-lora-results.md) | ready | -- | direct-method-research |
| [`confirmatory-arm-limits`](confirmatory-arm-limits.md) | ready | -- | direct-method-research |
| [`paper-baselines-llm-rest`](paper-baselines-llm-rest.md) | blocked | paper-baselines-results | direct-method-research |

### Paper readiness

The paper is an evaluation study of the direct arms against matched controls. Its target is
Transactions on Machine Learning Research (TMLR), which takes submissions at any time, so the chain
below sets the date. The arm id is `bko-draw`; the paper's name for the method is chosen when the
manuscript is written.

As read on 2026-12-26, TMLR's [author guide](https://jmlr.org/tmlr/author-guide.html),
[acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html) and
[editorial policies](https://jmlr.org/tmlr/editorial-policies.html):

- review double blind, so the submission and its supplement are anonymized;
- ask every author for a complete, active OpenReview profile;
- set no page limit, but the content must justify the length, and an unusually long paper is likely
  to be reviewed late; an appendix follows the references, read at the reviewers' discretion;
- need a broader impact statement only where the work carries a significant risk of harm;
- accept on two questions: whether accurate, convincing evidence supports the claims, and whether
  some of TMLR's audience would be interested in findings the paper communicates clearly. Novelty
  of the method is not required;
- hold the authors responsible for all content, a language model's included, and admit no language
  model as an author;
- refuse an expanded version of a conference paper, and any text, figure or result shared with a
  paper published, accepted or under review at another archival venue.

**Retarget rule.** The authors reconsider the main track of NeurIPS 2027 if
[`concept-confirmatory-results`](concept-confirmatory-results.md) reads its registered primary
contrast `above`. TMLR's last point means one paper goes to one of the two venues, so the choice
comes before the submission. If the manuscript is ready before that unit lands, the authors decide
whether to wait for it. NeurIPS 2027's call is unpublished as read on 2026-12-26, so no date
is given.

The graph below holds the chain to `paper-manuscript`, from the unit that runs `bko-draw` and its
core ablations and from the comparators' results unit, with the concept removals and the optional
`paper-freeze-rerun` beside it.

| Unit | Status | Depends on | Milestone |
|---|---|---|---|
| [`paper-baselines-results`](paper-baselines-results.md) | ready | -- | direct-method-research |
| [`paper-scarcity`](paper-scarcity.md) | blocked | evaluate-confirmatory-registration | direct-method-research |
| [`paper-scarcity-results`](paper-scarcity-results.md) | blocked | paper-scarcity, evaluate-confirmatory-results, paper-baselines-results, paper-baselines-llm-rest | direct-method-research |
| [`paper-manuscript`](paper-manuscript.md) | blocked | paper-scarcity-results | direct-method-research |
| [`paper-freeze-rerun`](paper-freeze-rerun.md) | blocked | paper-scarcity-results | direct-method-research |

```mermaid
flowchart LR
    u30[evaluate-confirmatory-registration] --> p4[paper-scarcity]
    u31[evaluate-confirmatory-results] --> p5[paper-scarcity-results]
    c0[concept-similarity-audit] --> c1[concept-removal-arm]
    c1 --> c2[concept-removal-results]
    c2 --> c3[concept-confirmatory-registration]
    u30 --> c3
    c3 --> c4[concept-confirmatory-results]
    d3r[draw-results] --> u30
    p3x[paper-baselines-results] --> p3y[paper-baselines-llm-rest]
    p3x --> p5[paper-scarcity-results]
    p3y --> p5
    p4[paper-scarcity] --> p5[paper-scarcity-results]
    p5[paper-scarcity-results] --> p6[paper-manuscript]
    p5 --> p7[paper-freeze-rerun]
    u30 --> u31[evaluate-confirmatory-results]
    u31 --> u42[evaluate-crc-acs-results]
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
- **`bko-draw` and its ablations are the one arm family changed in place.** `bko-draw` is the
  study's flagship arm, so an improvement changes it and not a copy under a new name. Such a change,
  to their specs and the `RUNS` entries that hold them, lands before the registration tag, is
  disclosed in RESEARCH's [Disclosure](../docs/RESEARCH.md#disclosure), and every folder it affects
  is rescored or proven byte-equal before the arm's results are recorded (for the donor floor, unit
  [`draw-results`](draw-results.md)). Every other arm keeps the rule above and the one below.
- **A new arm, run or kind of removal leaves every recorded run readable.** Queue tags, merges and
  readings look arms and runs up by name, those of a run in flight included. The unit's pull
  request holds a test that every arm spec and `RUNS` entry of its base commit is present with an
  equal value, against a digest taken before the change. A reader's test runs over every entry of
  `DIRECT_ARMS`, so a new arm cannot miss one.
- **A new run family registers what its readings look up.** Its reference arm goes in `REFERENCE`
  (`bko.evaluate.reference`), and a family TabPFN scores goes in `EXTRA` (`bko.evaluate.panel`).
  Without the entry the queue plans no `privacy` and `panel` scores no TabPFN, and neither says so.
  A test holds the queue's planned jobs for the family.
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
