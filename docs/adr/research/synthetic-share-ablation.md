---
status: accepted
topic: research
created: 2026-11-25
updated: 2026-12-24
---
# The synthetic-share ablation on E6's frame

## Context

[`docs/RESEARCH.md`](../../RESEARCH.md#synthetic-share-ablation) rebuilds each row-adding arm's
training set with a share of its rows synthetic, the total held at the training split's size and
the test set unchanged. It asks whether `bko-direct`'s utility at each share is non-inferior to
`real` within the recall margin of the control reading rule, and whether its privacy readings are
no worse than each comparator's.

E6 ([`docs/EVIDENCE.md`](../../EVIDENCE.md#e6-diabetes-130-subgroup-removal)) removes a share of
one cell's training rows, `E6_CELL`, `(6-7, male, 1)`, and reads the margin's recall on that
cell's test rows. A sweep that replaces rows in every cell has no removed cell, so the request,
the arm that cannot fill a cell and the recall the margin reads all need a rule.

`bko.datasets.split` already ranks records per cell by sha256 under a tag: the split itself and
`subsampled`, whose `kept_count` keeps at least two rows of every cell.

## Decision Drivers

* **Must hold the total at the training split's size** at every share.
* **Must leave the test split untouched**, so every share scores the same test rows.
* **Must read the margin on the test rows it was calibrated on.**
* **Must add no score row to any other run**: `rows` refuses a key only the rescore holds.
* **Must spend no money.**

## Decision

1. **The shares.** 1/50, 1/10, 1/4, 1/2 and 1, one named run each (`e18-two`, `e18-ten`,
   `e18-quarter`, `e18-half`, `e18-all`), each on E6's holdouts in ten slices.
2. **The dropped rows.** Per cell of `n` training rows, `floor(n * share + 1/2)` real rows are
   dropped, with no floor: the lowest under `bko.datasets.split`'s ranking with the tag
   `synthetic-share:`. The count rises with the share and the ranking is one order per holdout,
   so the dropped sets nest across shares. Share 1 drops every row.
3. **The request.** Each arm is asked for exactly the dropped count per cell, a replica of those
   cells, leaving out each cell that drops none, so the kept rows plus a full fill hold the
   training split's size. The request is a gap request, so its reader rebuilds it from the whole
   training split.
4. **What a generator fits on.** Every generator fits on the whole training split at every share,
   so a fill can carry values of the rows it replaces. Membership inference counts the whole split
   as members, so it reads how far a fill memorises the training split as a whole, not the
   dropped rows apart from the kept ones.
5. **The training set.** The classifier trains on the kept rows plus the fill. `real` adds the
   dropped rows back, so it trains on the whole split at every share. The test split is untouched.
6. **A short arm.** An arm short of a cell's count scores the partial fill, and its `rows` measure
   shows the realised count. A fill that leaves the training set of one label, as a short
   fill at share 1 may, scores that arm's classifier measures as undefined at that holdout, with the
   WARNING, and the run goes on; an empty training set stops the run.
7. **The recall the margin reads.** Recall on E6's cell, flagged by name
   (`Experiment.flagged_cell`), the same test rows the margin was calibrated on. All-rows recall
   is reported beside it with no margin. Since the run names its flagged cell, it also writes
   `auc-roc` on both scopes.
8. **The arms.** `real`, `bko-direct`, `ctgan`, `tvae`, `cart`, `bayes-net`, `tabddpm` and
   `label-bootstrap`; `bko-direct` the candidate, every other arm but `real` a comparator, no
   replica and no criterion. `prior-shift` and `class-weight` are refused under a share: their
   offsets and weights read the whole training split, not the kept rows. So is `bko-tree`: its
   code-share error reads the removed rows, and a share removes none. A replica arm is refused
   too: its replica scores read the whole training split.
9. **Privacy.** The readings are over the synthetic rows against the whole split, with
   `bko-direct` the reference arm, so each comparator's reading is its contrast with
   `bko-direct`, and E6's cell the cell scope. `real`'s added rows are the dropped rows, members
   of the split, so its DCR is 0 by construction; its privacy rows are read beside `bko-direct`'s,
   not as a comparator's.

## Rationale

Dropping by sha256 rank under its own tag reuses the split's ranking, so a share's dropped rows
are fixed per holdout and need no stored list, and nesting makes each share's real rows a subset
of a smaller share's. Asking each cell for its dropped count makes the synthetic rows a replica
of the cells they replace, so the label and age-sex mix of the training set is the same at every
share. Fitting each generator on the whole split keeps one fit per holdout and share comparable
across arms, at the cost of letting a fill carry values of the rows it replaces; membership
inference reads that leak as memorisation of the whole training split, with no attack that singles
out the dropped rows. Reading the margin on E6's cell keeps it on the rows its
half-width was measured on, which an all-rows recall would not. Scoring a one-label training set
as undefined (Decision 6) means one arm's undefined fit no longer stops every other arm's reading,
and stopping would not help, since fills are seeded and a rerun stops the same way.

## Consequences

**Gained**: every share, 1/50 to 1, reads on a real frame against `real`, with every privacy
reading contrasted with `bko-direct`, at no API spend; share 1 reads under Decision 6, `tvae` blank
at each holdout where its fill holds one label, in
[E18](../../EVIDENCE.md#e18-synthetic-share-sweep-on-the-diabetes-130-frame).
**Accepted**: five runs fit each generator once per share and holdout, so each generator's fit on
the whole split, TabDDPM's and CTGAN's the longest, repeats at every share (ADR
[`research/diffusion-baseline`](diffusion-baseline.md)); the runs run as parallel slices.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| One run with nested shares | The scores carry no share key, so the shares' rows could not be told apart | 2026-11-25 |
| `kept_count`'s floor of two rows per cell | At share 1 it would keep real rows | 2026-11-25 |
| The LoRA classifier at each share | ADR [`research/slm-comparison-design`](slm-comparison-design.md) rules E18's mixes out of E11 (its Decision 8 and Ruled Out) | 2026-11-25 |
| A replica request, which stops the run on a shortfall | An arm that cannot fill a cell would stop every share; a gap request scores its partial fill | 2026-11-25 |
| Stopping the run on a one-label training set | One arm's undefined fit stopped every other arm's reading; fills are seeded, so a rerun stops the same way | 2026-12-17 |

## Enforcement

- Owner: `src/bko/datasets/split.py`, `src/bko/evaluate/requests.py`,
  `src/bko/evaluate/experiment.py`, `src/bko/evaluate/prepare.py`, `src/bko/evaluate/run.py`,
  `src/bko/evaluate/run_scores.py`, `src/bko/evaluate/runs_direct.py`,
  `src/bko/evaluate/named_runs.py`, `src/bko/evaluate/reference.py`,
  `src/bko/evaluate/provenance.py`, `src/bko/evaluate/run_folder.py`,
  `src/bko/evaluate/membership.py`, `src/bko/evaluate/shared.py`,
  `src/bko/evaluate/utility.py`, `src/bko/baselines/records.py`
- Pinned by: `tests/test_datasets_share.py` (the dropped count's rounding with no floor, the
  nesting, the hash ranking, share 1 dropping every row), `tests/test_evaluate_share.py` (a share
  refused beside a removal or with no flagged cell, the test split untouched at every share, the
  request's quota, the training size at every share, `real` on the whole split, a partial fill,
  an empty fill at share 1 stopping the run
  (`test_an_empty_share_1_fill_names_its_holdout_and_arm`), `prior-shift`, `class-weight`,
  `bko-tree` and replica arms refused, the `experiment` line's key and its assumed value),
  `tests/test_evaluate_share_undefined.py` (a one-label training set's blank arm under a fit's
  keys, its added rows and both WARNINGs, in `score`, `rows` and `panel`, and a both-labels run's
  bytes), `tests/test_evaluate_share_runs.py` (the
  shares, the arms, no paid arm, each run's slices, the reference arm and cell),
  `tests/test_evaluate_share_readers.py` (`rows`, `panel`, `shared`, `merge`, `trace`, `privacy`
  and `contradictions` on a share run's folder), `tests/test_named_runs_slices.py` (each run's ten
  slices), `tests/test_baselines_records.py` (a training set of a subset of the rows its weights
  cover, empty included), `tests/test_datasets_diabetes_pinned.py` (with `--releases`, each run's
  dropped rows and request on the pinned Diabetes frame)

## Reversal Conditions

**A share key joins the scores**: one run could then hold every share. **An arm cannot fit on the
whole split at a share**: each generator would fit on the kept rows instead, and membership
inference would read only the kept rows as members. **`paired` on a share run reads fewer than two
holdouts for `bko-direct` against `real`**: an undefined training would then leave too few
contrasts to read.

## Related

- [The Diabetes 130 subgroup-removal design](diabetes-subgroup-removal-design.md)
- [Membership inference, NNDR and DCR](membership-inference-reading.md)
- [The TabDDPM baseline](diffusion-baseline.md)
- [The LoRA classifier comparison](slm-comparison-design.md)
