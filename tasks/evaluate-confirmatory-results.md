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
  registered order, across the registration: every 1.0 run is queued or launched before any thin
  run, and no thin run's scores are read until every 1.0 family is read.
- Before each paid launch and each queue tag's first start, a check of the checkout it starts from:
  `git status --porcelain` prints nothing, and `git rev-parse HEAD` prints the same sha as
  `git rev-parse 'registration/confirmatory^{commit}'`. `launch` checks neither. The queue, which
  runs the free runs, refuses a dirty tree and any commit but the one its queue tag started on, and
  does not compare that commit with the registration's.
- The `bko` ablation at both fractions through `launch`, each run under its registered ceiling, with
  the estimate in its Runs row first. These are the only paid calls. The user's word for the
  launches, and what it covers, is in
  [E26](../docs/EVIDENCE.md#e26-confirmatory-removals-on-support2-physionet-2012-and-nhamcs)'s
  Configuration, Paid runs.
  [RESEARCH section 11](../docs/RESEARCH.md#confirmatory-registration), Runs that stop, says which
  resumes need the word again and where it is recorded. A request for a raised ceiling asks for
  clear headroom above the projection, since a resume that stops again on its projection while it
  replays cannot be resumed
  (`cleanup:generate/resume-refuses-damaged-or-replaying-log`). Each launch request restates the
  estimate at the prices of its day (ADR
  [`research/e1-evaluation-protocol`](../docs/adr/research/e1-evaluation-protocol.md), The
  confirmatory registration) and states what the run sends: no whole record, but each numeric
  field's training minimum and maximum, which are single patients' values, with quartiles, counts
  and concept shares. At the thin fraction it also sends the findings read from the removed cell's
  19 kept records; at 1.0 the cell holds none. A SUPPORT2 request also states that ICPSR's terms for
  the dataset were not opened (ADR
  [`research/confirmatory-dataset-selection`](../docs/adr/research/confirmatory-dataset-selection.md),
  Decision and Reversal Conditions).
- `rows`, `panel`, `truth`, `representativeness`, `privacy` and `contradictions --rows` (ADR
  [`research/data-contradiction-handling`](../docs/adr/research/data-contradiction-handling.md),
  Decision 2), `attribution` over a `trace` of `bko-draw`'s fill at holdout 0 of each main run (ADR
  [`research/record-explainability`](../docs/adr/research/record-explainability.md), Decision 7),
  and `privacy`'s match attack and donor reuse (ADR
  [`research/membership-inference-reading`](../docs/adr/research/membership-inference-reading.md)).
- Every registered contrast reported, null or not, with its family's `p_holm` at the registered size
  and its branch by the registered decision table. The `p_holm` is read in the registration's two
  passes, the second with `--holm-family <name>`, which checks each contrast's run and arms and not
  its measure ([RESEARCH section 11](../docs/RESEARCH.md#confirmatory-registration), Families).
- The registration's rule for a run that stops (RESEARCH section 11, Runs that stop): what counts as
  a cause outside the code, the logs kept and the cause recorded before scores are opened, which
  stops are resumed and which are final, and when a family may be read.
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
- Each family's second-pass `paired` logs hold one same line
  `paired holm-family name=%s size=%d defined=%d absent=%s undefined=%s`, each was read on the
  registered measure, and the entry names each contrast padded at p = 1, the line's `absent` and
  `undefined`, and why.
- `make check` passes.
