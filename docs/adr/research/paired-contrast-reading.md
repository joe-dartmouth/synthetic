---
status: accepted
topic: research
created: 2026-11-29
updated: 2026-11-29
---
# One paired reading for any contrast of a run's scores or contradiction counts

## Context

`compare` reads the contrasts E1's criteria name: the candidate against each comparator, in
`recall` and `auc-pr`, in scopes `all` and `flagged-subgroups`, from the `augmented` source, at the
run's confidence (ADR [`research/e1-evaluation-protocol`](e1-evaluation-protocol.md)). A run that
judges no criterion logs the same intervals as `unjudged` lines. The direct set's results units
register contrasts outside that set: another pair of arms, a calibration measure, a replica or
added-rows source, a confidence other than the run's, and contradiction counts per kind from
`contradictions --rows` (ADR [`research/data-contradiction-handling`](data-contradiction-handling.md)),
whose CSV holds no held-out ratio. A unit that reads several such contrasts reads them as one
family.

## Decision Drivers

* **Must read any pair, measure, scope and source of a scores CSV**, and any kind of a counts
  CSV, with a tested command rather than an inline computation.
* **Must give the interval `compare` gives** for the same pair, measure and scope.
* **Must correct for the contrasts a unit reads together**, across invocations when one unit
  reads scores and counts.
* **Must state no verdict**: the registered criteria are `compare`'s.

## Decision

1. **The reader.** `python -m bko.evaluate paired` reads one run's scores CSV, by pair, measure,
   scope and source, or one run's `contradictions --rows` CSV, by kind or by the sum of kinds
   (`--total`), and writes one row per contrast.
2. **The interval.** The corrected resampled t interval `compare` uses
   (`bko.evaluate.criteria.corrected_interval`), family 1, at the run's confidence unless
   `--confidence` names another; a scores CSV's held-out ratio is read as `compare` reads it
   (`held_out_ratio_of`).
3. **The p value.** Two-sided, from the same t scale: `2 * sf(|mean| / scale, J - 1)`, so the
   interval at confidence `1 - p` touches zero. When every contrast is equal, or the scale
   underflows to 0, the p reads 1 when the mean is 0 and 0 otherwise, so a constant nonzero
   contrast reads p = 0 whatever the holdout count.
4. **Holm.** Holm's step-down adjustment over the defined contrasts of one invocation and the
   defined `p` values of each `paired.csv` named by `--holm-with`. A family may span runs, such as
   E19's two frames; each file names its run in its sibling log, whose closing line must hold the
   file's sha256, and the same pair read on two runs is two contrasts. Each row carries its `p`
   and its `p_holm`. The join runs one way: a file's `p_holm` is family-wide only when its
   invocation's `--holm-with` named every other file of the family, so an earlier file is read
   again, into a new folder, with `--holm-with` naming the later ones.
5. **Undefined holdouts.** A holdout where either score is absent or blank, or a count is blank,
   is left out of the contrast and counted in `undefined`. A contrast with fewer than 2 defined
   holdouts has no interval and no p, and is left out of the Holm family.
6. **Counts.** The held-out ratio of a counts contrast comes from a scores file of the same run,
   named by `--ratio-from`. A counts row is written with source `added` and scope `all`. Counts
   are contrasted raw, not as rates, because a variant's target is the count per fill (EVIDENCE
   E16 and E17, Configuration); a nonzero `differing=` on a `paired sizes` line means the two
   fills' sizes differ, and the reading names it.
7. **No verdict.** The reader writes intervals and p values; a unit's Read against interprets
   them.

## Rationale

Reusing `corrected_interval` and `held_out_ratio_of` makes `paired`'s interval `compare`'s by
construction, so a reading outside E1's criteria cannot drift from the one inside them. A p value
from the same scale is the interval's dual, which Holm's adjustment needs. Holm controls the
family-wise error rate without assuming independence and is uniformly more powerful than
Bonferroni's, which `compare` uses for its refuting bound. Joining earlier invocations' files lets
a unit read scores and counts as one family while each invocation stays one command. Applying
the run's n2/n1 ratio to a contradiction count is a heuristic, not a derivation: the correction
is derived for a score of a model trained on n1 records and tested on n2, and a count describes
a fill's rows, not a test split. The heuristic takes the ratio from the run's scores file
because the fills come from the same training splits.

## Consequences

**Gained**: every registered contrast outside E1's criteria is one guarded command, with its
interval equal to `compare`'s where both read it, and a family-wise correction a unit can span
across scores and counts.
**Accepted**: a `--holm-with` family is as wide as the files a unit names, so the unit's Runs
must list every file, and an earlier file is read again to carry the family-wide `p_holm`; a
Holm family may span runs, which widens it; a counts reading needs the run's scores file as well
as its counts; and since the ratio applied to counts is a heuristic, the count intervals may be
too narrow.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| Extending `compare` | Its table is E1's criteria with verdicts; another pair or source would change what its CSV means | 2026-11-27 |
| A reading inside `contradictions --rows` | That command counts; a contrast needs a held-out ratio from the scores, which it does not read | 2026-11-27 |
| Refusing a `--holm-with` file of another run | RESEARCH section 11's E19 family spans two runs, so a same-run rule would split it | 2026-11-29 |
| Inline `python -c` in a unit's Result | An untested computation cannot be checked against `compare`'s interval | 2026-11-27 |

## Enforcement

- Owner: `src/bko/evaluate/paired.py`, its counts, ratio and `--holm-with` files read in
  `src/bko/evaluate/paired_inputs.py`, reusing `corrected_interval` and `held_out_ratio_of` of
  `src/bko/evaluate/criteria.py`
- Pinned by: `tests/test_evaluate_paired.py`

## Reversal Conditions

`compare` gains a mode that writes contrasts of any pair, measure, scope and source with no
verdict, or a results unit registers a correction other than Holm's for its family.

## Related

- [E1 evaluation protocol](e1-evaluation-protocol.md)
- [Data contradiction handling](data-contradiction-handling.md)
