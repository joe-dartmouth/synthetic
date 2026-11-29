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
   interval at confidence `1 - p` touches zero. A contrast whose scale is 0 reads 1 when its mean
   is 0 and 0 otherwise.
4. **Holm.** Holm's step-down adjustment over the defined contrasts of one invocation and the
   defined `p` values of each `paired.csv` named by `--holm-with`, which must come from the same
   run. Each row carries its `p` and its `p_holm`.
5. **Undefined holdouts.** A holdout where either score is absent or blank, or a count is blank,
   is left out of the contrast and counted in `undefined`. A contrast with fewer than 2 defined
   holdouts has no interval and no p, and is left out of the Holm family.
6. **Counts.** The held-out ratio of a counts contrast comes from a scores file of the same run,
   named by `--ratio-from`. A counts row is written with source `added` and scope `all`.
7. **No verdict.** The reader writes intervals and p values; a unit's Read against interprets
   them.

## Rationale

Reusing `corrected_interval` and `held_out_ratio_of` makes `paired`'s interval `compare`'s by
construction, so a reading outside E1's criteria cannot drift from the one inside them. A p value
from the same scale is the interval's dual, which Holm's adjustment needs. Holm controls the
family-wise error rate without assuming independence and is uniformly more powerful than
Bonferroni's, which `compare` uses for its refuting bound. Joining earlier invocations' files lets
a unit read scores and counts as one family while each invocation stays one command. A
contradiction count describes a fill's rows, and the fills' classifiers were tested on the same
split, so the scores file of the run gives the ratio the corrected variance needs.

## Consequences

**Gained**: every registered contrast outside E1's criteria is one guarded command, with its
interval equal to `compare`'s where both read it, and a family-wise correction a unit can span
across scores and counts.
**Accepted**: a `--holm-with` family is as wide as the files a unit names, so the unit's Runs
must list every file; a counts reading needs the run's scores file as well as its counts.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| Extending `compare` | Its table is E1's criteria with verdicts; another pair or source would change what its CSV means | 2026-11-27 |
| A reading inside `contradictions --rows` | That command counts; a contrast needs a held-out ratio from the scores, which it does not read | 2026-11-27 |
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
