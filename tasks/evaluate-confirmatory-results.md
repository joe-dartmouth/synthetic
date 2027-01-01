---
id: evaluate-confirmatory-results
title: Run every confirmatory run at the tag and report every registered contrast
status: ready
depends_on: --
blocks: evaluate-crc-acs-results, paper-scarcity-results
parallel_safe: true
milestone: direct-method-research
paid: true
adrs: research/data-contradiction-handling, research/record-explainability, research/membership-inference-reading
---

# Run every confirmatory run at the tag and report every registered contrast

The set's graph is [`direct-index.md`](direct-index.md).

## Why this unit exists

The study's claim rests on these runs.

## Scope

**In.**

- Before the first run, a check of the tag `registration/confirmatory`.
  `git ls-remote origin 'refs/tags/registration/confirmatory' 'refs/tags/registration/confirmatory^{}'`
  prints two lines, which an annotated tag alone does. The first sha is the tag object's and the
  `^{}` sha the registration pull request's squash commit, both as that pull request's comment
  records them. No run starts without the tag and the comment.
- Every confirmatory run that
  [E26](../docs/EVIDENCE.md#e26-confirmatory-removals-on-support2-physionet-2012-and-nhamcs) and
  [E27](../docs/EVIDENCE.md#e27-confirmatory-removal-on-acs-pums) register, at that tag, in the
  registered order: 1.0 runs first and is read first.
- The `bko` ablation at both fractions through `launch`, each run under its registered ceiling, with
  the estimate in its Runs row first. These are the only paid calls, and each launch waits for the
  user's word. Each launch request states what the run sends: no whole record, but each numeric
  field's training minimum and maximum, which are single patients' values, with quartiles, counts
  and concept shares. At the thin fraction it also sends the findings read from the removed cell's 5
  to 19 kept records; at 1.0 the cell holds none.
- `rows`, `panel`, `truth`, `representativeness`, `privacy` and `contradictions --rows` (ADR
  [`research/data-contradiction-handling`](../docs/adr/research/data-contradiction-handling.md),
  Decision 2), `attribution` over a `trace` of `bko-draw`'s fill at holdout 0 of each main run (ADR
  [`research/record-explainability`](../docs/adr/research/record-explainability.md), Decision 7),
  and `privacy`'s match attack and donor reuse (ADR
  [`research/membership-inference-reading`](../docs/adr/research/membership-inference-reading.md)).
- Every registered contrast reported, null or not, with its family's `p_holm` at the registered size
  and its branch by the registered decision table. The `p_holm` is read in the registration's two
  passes ([RESEARCH section 11](../docs/RESEARCH.md#confirmatory-registration), Families).
- The registration's rule for a run that stops. Before any resume the queue runner's log is kept and
  the failed job's stage logs are copied out, since a resume deletes the stage
  (`src/bko/evaluate/queue_runner.py:170-181`). The entry lists each stop, its cause and each
  resume, and cites the runner log by sha256.
- What a refused, unfinished or never-launched run records: its status, the refusal or error line
  quoted, the log's sha256, the holdouts finished and the resumes. A run never launched has no log,
  and the entry says so. The run's contrasts are named as counted at p = 1.
- A deviations paragraph.

**Out.**

- Any contrast not registered, except one labelled exploratory.

## Acceptance

- Each [`docs/EVIDENCE.md`](../docs/EVIDENCE.md) entry is `complete`, with its verdict and its
  runs' sha256s.
- Each entry records the sha of the tag object `registration/confirmatory` and its commit, equal to
  those the registration's pull request comment holds. Every `versions` line of every run, resumed
  folders included, reads `commit=` equal to that commit and `dirty=false`.
- Each family's `paired` log shows the registered size (`paired holm-size size=%d defined=%d`), and
  the entry names each contrast padded at p = 1 and why.
- `make check` passes.
