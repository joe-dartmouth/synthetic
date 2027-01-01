---
status: accepted
topic: research
created: 2026-11-29
updated: 2027-01-01
---
# One paired reading for any contrast of a run's scores, counts or truth fidelity, or across runs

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

* **Must read any pair, measure, scope and source of a scores CSV**, any kind of a counts
  CSV, and either aggregate fidelity measure of a `truth` CSV (ADR
  [`research/removed-truth-reading`](removed-truth-reading.md)), with a tested command rather
  than an inline computation.
* **Must give the interval `compare` gives** for the same pair, measure and scope.
* **Must correct for the contrasts a unit reads together**, across invocations when one unit
  reads scores and counts.
* **Must hold a registered family at its registered size** when one of its runs stops or is
  refused and leaves no `p`.
* **Must state no verdict**: the registered criteria are `compare`'s.
* **Must read one arm across two runs**, such as the same arm on two frames' variants, with
  `paired`'s p and Holm, pairing holdouts by the rule `compare --beside` reads.

## Decision

1. **The reader.** `python -m bko.evaluate paired` reads one run's scores CSV, by pair, measure,
   scope and source, or one run's `contradictions --rows` CSV, by kind or by the sum of kinds
   (`--total`), or one run's `truth` CSV by fidelity measure (Decision 8), or a pair across two
   runs' scores CSVs (Decision 9), and writes one row per contrast.
2. **The interval.** The corrected resampled t interval `compare` uses
   (`bko.evaluate.criteria.corrected_interval`), family 1, at the run's confidence unless
   `--confidence` names another; a scores CSV's held-out ratio is read as `compare` reads it
   (`held_out_ratio_of`).
3. **The p value.** Two-sided, from the same t scale: `2 * sf(|mean| / scale, J - 1)`, so the
   interval at confidence `1 - p` touches zero. When every contrast is equal, or the scale
   underflows to 0, the p reads 1 when the mean is 0 and 0 otherwise, so a constant nonzero
   contrast reads p = 0 whatever the holdout count.
4. **Holm.** Holm's step-down adjustment
   ([`holm-1979`](../../literature.md#evaluation-and-failure-modes)) over the defined contrasts
   of one invocation and the defined `p` values of each `paired.csv` named by `--holm-with`. A
   family may span runs, such as E19's two frames; each file names its run in its sibling log, whose
   closing line must hold the file's sha256 and, for a reading across two files, names the second
   file's run (`against=`). A contrast is its run, its second file's run (none in one file), pair,
   source, measure and scope, so the same pair read on two runs, in one file and across files, or
   across files against two runs is two contrasts. Each row carries its `p` and its `p_holm`. The
   join runs one way: a file's `p_holm` is family-wide only when its invocation's `--holm-with`
   named every other file of the family, so an earlier file is read again, into a new folder, with
   `--holm-with` naming the later ones. `--holm-size N` sets the family's size: the k-th smallest
   defined `p` is multiplied by `N - k + 1`, which is Holm's adjustment over a family of N whose
   absent contrasts sit at p = 1. An N below the count of defined `p` values, the `--holm-with`
   files' included, is refused. The log gives the size beside that count on every invocation, and
   `family=` is the size. Without a flag the size is that count. `--holm-family NAME`, never given
   with `--holm-size`, reads a registered family of `HOLM` (`bko.evaluate.runs_confirmatory`; ADR
   [`research/e1-evaluation-protocol`](e1-evaluation-protocol.md), The confirmatory registration).
   Its size is the number of contrasts `HOLM` holds for it. Every contrast given, the `--holm-with`
   files' included, must be a member by its run and two arms, and given once, so one read across two
   runs is refused. The log names the members that are absent and those with no `p`.
5. **Undefined holdouts.** A holdout where either score is absent or blank, or a count is blank, is
   left out of the contrast and counted in `undefined`. A contrast with fewer than 2 defined
   holdouts has no interval and no p, and is left out of the Holm family, unless `--holm-family` or
   `--holm-size` sets the family's size: it then counts at p = 1 (Decision 4).
6. **Counts.** The held-out ratio of a counts contrast comes from a scores file of the same run,
   named by `--ratio-from`. A counts row is written with source `added` and scope `all`. Counts
   are contrasted raw, not as rates, because a variant's target is the count per fill (EVIDENCE
   E16 and E17, Configuration); a nonzero `differing=` on a `paired sizes` line means the two
   fills' sizes differ, and the reading names it.
7. **No verdict.** The reader writes intervals and p values; a unit's Read against interprets
   them.
8. **Fidelity.** `--fidelity` names a measure of a `truth` CSV whose rows have an empty
   `column`, `column-shapes` or `column-pair-trends`, repeatable, in place of `--measure` or
   `--kind`. Each is a series keyed by arm, source `added`, the measure and scope
   `removed-cell`; a blank value is an undefined holdout under Decision 5; the held-out ratio
   comes from `--ratio-from` as Decision 6 has it for counts; and it takes no `--scope`,
   `--source` or `--total`. A per-column `column-shape` row is not read.
9. **Across two scores files.** `--against-run` and `--against-scores`, given together, read each
   pair's `ARM` from the run's scores file and its `AGAINST` from the named run's, so one arm
   name may stand on both sides. A holdout is read when both files hold it and
   `bko.evaluate.beside.pairable` pairs it, the one home of the rule `compare --beside` reads,
   with copies allowed where the run keeps them (`Experiment.decontaminate` false); `undefined`
   counts among those holdouts, the run line's `holdouts` counts them, a log line gives
   `beside`'s counts of shared, paired, copied and mismatched holdouts, and a warning names the
   shared holdouts that do not pair. The held-out ratio is the run's file's, and the interval, p
   and Holm are Decisions 2 to 4's. It refuses either flag without the other, the form beside
   `--kind`, `--fidelity` or `--ratio-from`, an `--against-run` that names no run, two runs whose
   frame, removal, training fraction, cutoff, quota rule or `decontaminate` differ, fewer than 2
   paired holdouts, and an arm with no scores of the reading's source in its file. Read across
   itself, a file gives the in-file reading's bytes.

## Rationale

Reusing `corrected_interval` and `held_out_ratio_of` makes `paired`'s interval `compare`'s by
construction, so a reading outside E1's criteria cannot drift from the one inside them. A p value
from the same scale is the interval's dual, which Holm's adjustment needs. Holm controls the
family-wise error rate without assuming independence and is uniformly more powerful than
Bonferroni's, which `compare` uses for its refuting bound. Joining earlier invocations' files lets
a unit read scores and counts as one family while each invocation stays one command. A contrast
left out of its family lowers every other contrast's multiplier, so a stopped run would make the
remaining ones easier to claim; an absent contrast at p = 1 is never claimed and keeps the
multipliers of the family as registered. Applying
the run's n2/n1 ratio to a contradiction count is a heuristic, not a derivation: the correction
is derived for a score of a model trained on n1 records and tested on n2, and a count describes
a fill's rows, not a test split. The heuristic takes the ratio from the run's scores file
because the fills come from the same training splits. A `truth` fidelity score compares a
fill's rows in the removed cell with the records the removal took, not a model's test records,
so its ratio is the same heuristic, taken the same way. Pairing two files' holdouts through
`pairable` keeps one home for the evidence that two runs scored the same held-out records, and
refusing runs of another configuration keeps a contrast across files from reading a design
difference as an arm's.

## Consequences

**Gained**: every registered contrast outside E1's criteria is one guarded command, with its
interval equal to `compare`'s where both read it, and a family-wise correction a unit can span
across scores and counts.
**Accepted**: a `--holm-with` family is as wide as the files a unit names, so the unit's Runs must
list every file, and an earlier file is read again to carry the family-wide `p_holm`; `--holm-size`
is the caller's figure, checked against the defined count alone, so the unit's Runs must state it;
`--holm-family` checks the run, the arms and repeats but not the measure, so the reader checks that
each file was read on the registered one; a Holm family may span runs, which widens it; a counts or
fidelity reading needs the run's scores file as well as its counts or `truth` CSV; and since the
ratio applied to counts and to fidelity scores is a heuristic, their intervals may be too narrow.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| Extending `compare` | Its table is E1's criteria with verdicts; another pair or source would change what its CSV means | 2026-11-27 |
| A reading inside `contradictions --rows` | That command counts; a contrast needs a held-out ratio from the scores, which it does not read | 2026-11-27 |
| Leaving a family's absent contrast out of its size | A stopped or refused run would shrink the family and loosen its other contrasts' correction | 2026-12-28 |
| Refusing a `--holm-with` file of another run | RESEARCH section 11's E19 family spans two runs, so a same-run rule would split it | 2026-11-29 |
| A separate command for `truth`'s fidelity | It would restate the interval, p and Holm code `paired` holds | 2026-12-21 |
| Reading `truth`'s per-column `column-shape` rows | One contrast per column widens the Holm family by the frame's width | 2026-12-21 |
| Copying `pairable`'s rule into `paired` | Two homes for one rule drift; `compare --beside` and `paired` would pair different holdouts | 2026-12-21 |
| `compare --beside` for a cross-run contrast | It reads a fixed series set at the run's confidence with no p or Holm | 2026-12-21 |
| Inline `python -c` in a unit's Result | An untested computation cannot be checked against `compare`'s interval | 2026-11-27 |

## Enforcement

- Owner: `src/bko/evaluate/paired.py`, its counts, truth, ratio and `--holm-with` files read in
  `src/bko/evaluate/paired_inputs.py`, its across form in `src/bko/evaluate/paired_across.py`
  through `pairable` and `check` of `src/bko/evaluate/beside.py`, Holm's adjustment and the family's
  checks in `src/bko/evaluate/holm.py`, reusing `corrected_interval` and `held_out_ratio_of` of
  `src/bko/evaluate/criteria.py` and `TRUTH_COLUMNS` of `src/bko/evaluate/truth.py`
- Pinned by: `tests/test_evaluate_paired.py`; `--holm-size` by
  `tests/test_evaluate_paired_holm_size.py`; `--holm-family` by
  `tests/test_evaluate_paired_holm_family.py`; the fidelity form by
  `tests/test_evaluate_paired_truth.py`; the across form by
  `tests/test_evaluate_paired_across.py`

## Reversal Conditions

`compare` gains a mode that writes contrasts of any pair, measure, scope and source with no
verdict, or a results unit registers a correction other than Holm's for its family.

## Related

- [E1 evaluation protocol](e1-evaluation-protocol.md)
- [Data contradiction handling](data-contradiction-handling.md)
