---
status: accepted
topic: research
created: 2026-10-15
updated: 2026-12-18
---
# The baselines: each method fills a given quota of added rows, stratum by stratum

## Context

E1 compares BKO-guided augmentation against no augmentation, class weighting, SMOTE, ADASYN, CTGAN
and TVAE at equal row counts (`docs/RESEARCH.md` section 4). B1 reads two classical synthesizers
beside them, SDV's Gaussian copula and sequential CART as synthpop runs it (`docs/EVIDENCE.md`,
B1); they join the harness alone, never E1's or E3's comparison set (ADR
`research/e1-evaluation-protocol`). The label bootstrap is a no-model control outside
`METHOD_ARMS`. The 2-pager says neither what an equal
row count is for a method that adds no rows, nor which records added rows are drawn for, nor how a
seed reaches a generator.

On the pinned archive's training split (measured 2026-10-15), the label is close to balance, 128
records without disease against 110 with, while the two underrepresented cells hold 2 and 18 records.
SMOTE and ADASYN need at least two records in a stratum, and imbalanced-learn's ADASYN rounds each
record's share, so it misses a requested count. SDV's CTGAN and TVAE cannot condition on an age band,
seed their sampling after every fit, and seed no fit.

The torch arms' speed is a planning measurement, by a script kept outside the repository; the
script, loop and full output are in PR #196's description. Measured 2026-12-18 at commit
`9badbe09a` on an Apple M5 Max (arm64), torch 2.14.1, under
`VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1` unless a row says otherwise, on `e12-thina` holdout
0's training set (54,177 rows, 34 columns) and gap request. Each figure is one fit and draw in a
fresh process at cut sizes (TVAE 30 epochs, CTGAN 10 epochs, draws capped at 100,000 rows), at the
request's seed unless a row names a second one. Seconds are fit plus draw; for a thread count
above one, seconds per core used (seconds times threads) follow in parentheses. A row's rows are
equal when a hash of every drawn row matches the CPU one-thread setting's at the same seed.
TabDDPM's figures are in ADR [`research/diffusion-baseline`](diffusion-baseline.md).

| Setting | TVAE | CTGAN |
|---|---|---|
| CPU, 1 torch thread, run twice | 18.0 and 18.0, rows repeat | 22.1 and 22.1, rows repeat |
| Drawing under `torch.inference_mode()`, two seeds | 18.3 and 18.0, equal | 22.0 and 22.2, equal |
| `torch.set_flush_denormal(True)` | 18.0, equal | 22.0, equal |
| 1 inter-op thread | 17.9, equal | 22.0, equal |
| Transform without joblib processes | 17.8, equal | 21.8, equal |
| Transform on joblib threads | 22.5, differ | 26.5, differ |
| `VECLIB_MAXIMUM_THREADS` and `OMP_NUM_THREADS` 6, or unset | 18.1 and 18.2, equal | 22.3 and 22.3, equal |
| 2 torch threads | 23.1 (46.2), equal | 27.3 (54.6), differ |
| 6 torch threads | 29.5 (177.0), equal | 33.2 (199.2), differ |
| MPS (`enable_gpu=True`), run twice | 40.2 and 40.0, repeat, differ from CPU | 41.7 and 41.7, repeat, differ from CPU |

At full size (300 epochs, 1,000,000 rows drawn, quota refused), one TVAE attempt took 112.6
seconds: transform 6.9, training 97.8, draws 7.8; under `torch.inference_mode()` it took 111.5
with equal rows. Two planning figures come from the same machine on 2026-12-17 at commit
`cf26f5c2f`. Thirty-epoch TVAE fits at one thread, started at the same moment, took 17.7 seconds
alone and 21.3, 27.7 and 35.3 seconds each at 6, 12 and 18 together. A profile put the
repository's own code at 0.1% of a TVAE attempt and under 0.1% of a CTGAN fit and draw.

## Decision Drivers

* **Must let E1 compare like with like**: any method can be given the same added rows per stratum as
  any other arm, on the same real training rows.
* **Must read the training split only** (ADR `research/uci-evaluation-frame`).
* **Must emit records the evaluation frame could hold**: codebook codes, whole numbers where the
  archive has whole numbers.
* **Must reproduce from a seed on one machine**, and record what it cannot promise.
* **Must leave the open readings, and so the allocation E1 compares at, to E1's configuration.**

## Decision

- **Rows means rows added.** A request names the rows each stratum gains. A method fills exactly the
  request it is given or is refused; it is never topped up from another method. The real training
  rows are unchanged.
- **A stratum is a cell or a label.** The command's default request water-fills its row count over
  the cells: each row goes to the non-empty stratum holding the fewest records so far, ties in the grid
  order of `bko.datasets.cells`. E1's configuration fixes the strata and rows it compares at.
- **The controls add nothing.** No augmentation returns the training split as it is. Class weighting
  weights each record n / (k * n_c) over the labels, scikit-learn's balanced heuristic, computed in
  the stage.
- **SMOTE is SMOTE-NC**, run once per stratum against the rest of the split with
  k = min(5, records - 1). A stratum of fewer than 2 records is a 0-row shortfall: the method adds
  no row to it, fills the other strata, and raises a shortfall holding their rows and naming the
  stratum's quota as short, which the harness scores as a partial fill on the attempt that meets
  it (ADR [`research/e1-evaluation-protocol`](e1-evaluation-protocol.md)).
- **ADASYN runs the same way on one-hot coded predictors**, each block decoded to its largest entry.
  It is asked for ceil(records / 2) more rows than the quota, and the quota is kept by sha256 rank.
- **SMOTE and ADASYN z-score the measured predictors** with the training split's mean and standard
  deviation for the neighbour search; restored values round to the archive's precision.
- **CTGAN and TVAE are SDV's synthesizers at SDV's defaults** on explicit metadata, on the CPU. Each
  draws unconditioned batches and keeps the rows whose own values fall in a stratum still short, until
  every quota is met or a cap on drawn rows is reached; at the cap the method raises a shortfall
  holding the rows it kept, and the evaluation harness scores a gap fill's last attempt as those
  rows (ADR [`research/e1-evaluation-protocol`](e1-evaluation-protocol.md)). The Gaussian copula,
  sequential CART and the Bayesian network draw and keep rows the same way and hold their kept rows
  the same way.
- **The Gaussian copula is SDV's `GaussianCopulaSynthesizer` at its defaults**
  ([`patki-2016`](../../literature.md#tabular-generators)), fit on the
  training split and drawn unconditioned, rows kept by their own values as CTGAN's and TVAE's are.
- **Sequential CART is synthpop's `syn.cart` (CRAN 1.9-3) on scikit-learn**
  ([`nowok-2016`](../../literature.md#tabular-generators)). The columns are
  visited in the frame's order; the first is drawn from its training values with replacement, and
  each later one from a tree fit once on the columns before it: a classifier (Gini) for a coded
  field or the label, a regressor (squared error) for a measured one. Predictors are the earlier
  columns, a code with 3 or more values one-hot, so a tree splits such a code one value against the
  rest where rpart may split it on any subset of its values; scikit-learn's trees have no subset
  split. The trees take rpart's settings as synthpop sets
  them: `min_samples_leaf` 5, `min_samples_split` 15, `max_depth` 30 and `min_impurity_decrease`
  1e-8 times the root's impurity. A new row's value is copied from a uniformly chosen training row
  in its leaf. Rows are kept by their own values until each quota is met.
- **The Bayesian network is an in-house GreedyBayes learner** (`bayes-net`), PrivBayes' structure
  without its noise, drawn and filled as the other generators are; ADR
  [`research/bayesian-network-baseline`](bayesian-network-baseline.md) holds its decisions.
- **TabDDPM is an in-house diffusion model on the locked torch** (`tabddpm`), drawn and filled as
  CTGAN and TVAE are; ADR [`research/diffusion-baseline`](diffusion-baseline.md) holds its
  decisions.
- **The label bootstrap copies whole records** (`label-bootstrap`). Each row is one training record
  of the stratum's label whose age is in the stratum's band, drawn uniformly with replacement,
  its `sex` set to the cell's. A label stratum draws any record of the label unchanged. An empty
  pool raises `BaselineError` naming the stratum. Every other field stays as the record holds it,
  so every within-record association survives.
- **Seeds**: imbalanced-learn takes one seed per stratum, derived from the run's seed. CTGAN and TVAE
  fit with numpy's and torch's global generators seeded from it and one torch thread, all restored
  afterwards; SDV seeds sampling itself after every fit. The Gaussian copula's fit draws nothing
  at random and SDV fixes its sampling seed (`FIXED_RNG_SEED`), so the copula's rows do not move
  with the seed, as the classifier's fit does not. Sequential CART seeds each tree with
  `derived_seed(seed, "cart", column)` and every draw from `default_rng(derived_seed(seed, "cart"))`,
  touching no global generator; the Bayesian network draws from
  `default_rng(derived_seed(seed, "bayes-net"))` the same way. TabDDPM builds its model under
  torch's global generator seeded from the run's seed, one thread, restored afterwards, and takes
  every other draw from one `torch.Generator` seeded with `derived_seed(seed, "tabddpm")`. The label
  bootstrap draws each stratum from `default_rng(derived_seed(seed, "label-bootstrap", *stratum))`.
- **Frame**: the request carries the frame (`bko.datasets.frames.FrameSpec`) as `Request.frame`,
  a required keyword; the row checks, the drop rule and the synthesizers'
  metadata read its columns, codes and precision.
- **Output**: in process, the added rows (the frame's columns and dtypes, indexed -1, -2, ...) and
  one weight per training record. The command writes the training set they make to stdout
  as CSV and writes nothing under `data/` but the snapshot `bko.datasets` fetches.

`bko.baselines.request`, `bko.baselines.oversample`, `bko.baselines.synthesizers`,
`bko.baselines.classical`, `bko.baselines.diffusion` and `bko.baselines.bootstrap` hold the values.

## Rationale

A request that every method fills exactly makes "equal row counts" a property of the code rather than
of each run's bookkeeping, at whatever allocation E1 chooses. Cells are the command's default because
the underrepresented cells are what the project sets out to fill; the label is one flag away, since
RESEARCH section 4 leaves the reading open.

Running each oversampler on one stratum against the rest keeps its neighbours, and so every
interpolated row, inside the stratum: a cell's sex and label are constant, and its ages lie between
two of its own. SMOTE-NC takes each coded predictor from the neighbours, so codes stay in the
codebook. ADASYN has no such variant; one-hot decoding gives each row one parent's code, where
rounding a code would invent a third. Without z-scoring, cholesterol's spread decides every
neighbour.

SDV's defaults are the cited form of CTGAN and TVAE; on about 240 records they give 300 optimizer
steps. SDV's own conditional sampling is rejection sampling too, cannot name an age band, and reports
a shortfall as a warning; drawing and classifying rows by their own values is the same method with a
hard failure. Seeding the global generators is the only way to reach the fit without SDV's private
methods, and one thread on the CPU removes the device and the reduction order from the result.

The copula at SDV's defaults is the cited form, as CTGAN's and TVAE's are; its native conditioning
cannot name an age band either. Sequential CART follows synthpop because synthpop is CART
synthesis's reference implementation; rpart's complexity parameter is a split threshold, which
`min_impurity_decrease` is and scikit-learn's cost-complexity pruning is not. Drawing every column
in the frame's order and keeping rows by their values keeps the visit sequence synthpop uses;
fixing a cell's columns first would reorder it.

The label bootstrap is the control that has no model. Resampling whole records of the label group in
the cell's band keeps every within-record association, so any gain over it comes from a generator's
model rather than from adding more real-looking rows. Sex is set to the cell's because the stratum
names the cell's sex; the label and band are already the stratum's.

Writing files under `data/` would give the harness nothing it lacks: it calls `augment` per split.

## Consequences

**Gained**: exact rows per stratum for any request; one contract the harness reads for every arm;
refusals that name the method and the stratum.
**Accepted**: the label bootstrap's added rows are real training records (sex rewritten for a cell
stratum), and the privacy readings read them as such; they are never released as synthetic output.
SMOTE on the 2-record cell interpolates between its two records only; ADASYN's
per-stratum density counts same-label records of other cells as the majority; SDV's defaults train
for few steps on this split; cross-platform identity of CTGAN and TVAE output is not promised, so the
command logs its output's sha256; `make setup` downloads `torch` on every machine; importing SDV
creates SDV's user data directory; the Gaussian copula gives the same rows at every seed, so its
holdout-to-holdout spread comes from the split alone. SDV and the libraries it brings are
BUSL-1.1 (ADR `tooling/gpl-3-license`).

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| Allocation inside each method (SMOTE's `auto`) | The request says where rows go, so an allocation E1 picks applies to every method alike | 2026-10-15 |
| Plain SMOTE on the coded predictors | Interpolates codes into values outside the codebook | 2026-10-15 |
| Rounding ADASYN's interpolated codes to the nearest code | Invents a third category between two parents | 2026-10-15 |
| SDV's `sample_from_conditions` | Rejection sampling that cannot name an age band and only warns on a shortfall | 2026-10-15 |
| SDV's private `_set_random_state` for a per-run sampling seed | A private method; the fit seed already varies the rows | 2026-10-15 |
| Cell-level balanced class weights | Weights the 2-record cell 238 / (8 * 2); not the class weighting the 2-pager names | 2026-10-15 |
| scikit-learn's `compute_class_weight` | A one-line formula; the stage computes it rather than call a library for it | 2026-10-29 |
| A `Request.frame` defaulting to `UCI_FRAME` | A caller holding another frame that omits it gets UCI's columns and codes with no error | 2026-11-09 |
| Writing baseline datasets under `data/` | No consumer reads them; the harness calls `augment` per split | 2026-10-15 |
| Tuning CTGAN and TVAE inside the stage | An inner split of 238 records leaves the 2-record cell nothing to validate on | 2026-10-15 |
| Cross-platform byte identity | torch does not promise it across platforms | 2026-10-15 |
| The synthpop R package for CART | An R runtime in the lock for one baseline; its algorithm is ported on scikit-learn instead | 2026-10-29 |
| scikit-learn's `ccp_alpha` for rpart's `cp` | Cost-complexity post-pruning, not rpart's split threshold | 2026-10-29 |
| The copula's native conditioning | Cannot name an age band, which is not a column | 2026-10-29 |
| The `copulas` library or a scipy copula directly | Not the cited synthesizer; SDV's wraps `copulas` with the metadata the other synthesizers read | 2026-10-29 |
| Label bootstrap from records of the cell's own sex only | The pool is empty at an emptied cell, which is the cell a fill is asked for | 2026-11-24 |
| Label bootstrap from the whole label group regardless of band | The rows leave the cell's age band, so the request's strata are not met | 2026-11-24 |
| Refusing label strata for the label bootstrap | Every other method fills them; the pool is the label group | 2026-11-24 |
| Joining `METHOD_ARMS` (`bko.evaluate.experiment`) | E1 and E3 keep their arms; the bootstrap is a control read beside `bko-direct` | 2026-11-24 |
| More torch threads per fit | Slower per fit for CTGAN and TVAE, and the drawn rows change at some thread counts (Context); a thread change also changes the `torch_threads` param on the `arm` line | 2026-12-18 |
| The MPS device | Slower than the CPU at these model sizes, and its rows differ from the CPU's (Context); the synthesizers are built with `enable_gpu=False`, so a device switch is a code change too | 2026-12-18 |
| Drawing under `torch.inference_mode()` | Equal rows and no measurable gain (Context) | 2026-12-18 |
| Speeding up the repository's own code around the fit | The planning profile found it a small share of an attempt (Context) | 2026-12-18 |

## Enforcement

- Owner: `src/bko/baselines/`
- Pinned by: `tests/test_baselines_request.py`, `tests/test_baselines_records.py`,
  `tests/test_baselines_methods.py`, `tests/test_baselines_cli.py`,
  `tests/test_baselines_synthesizers.py`, `tests/test_baselines_oversample.py`,
  `tests/test_baselines_classical.py`, `tests/test_baselines_bayes_net.py`,
  `tests/test_baselines_diffusion.py`, `tests/test_baselines_ddpm.py`,
  `tests/test_baselines_bootstrap.py`

## Reversal Conditions

**The command's default strata become the label if E1's configuration fixes the strata at the
label**; this record is then edited.

**CTGAN and TVAE leave SDV's defaults if E1's configuration fixes other training parameters**; this
record and `bko.baselines.synthesizers` change together.

**The fit stops being seeded through the global generators if SDV's synthesizers accept a fit seed.**

**CTGAN, TVAE and TabDDPM leave the CPU at one torch thread if a rerun of the speed study
(Context) finds a setting that keeps the rows and costs less per core, or a faster device**; this
record and ADR `research/diffusion-baseline` are then edited. A rerun fits and draws each arm once
in a fresh process on the training set and at the sizes Context names, and its figure is fit plus
draw seconds times the torch threads used (seconds per core used). A setting keeps the rows when
its drawn rows' hash equals the CPU one-thread setting's at the same seed; it qualifies when its
seconds per core used are at least 10% below the one-thread figure. A device qualifies when a seed
gives equal rows run to run on it and the CPU's one-thread figure is at least 1.5 times its fit
plus draw seconds times the CPU cores the device run occupies. Before the GB10 machine's in-lock
torch fits are scheduled, the study is rerun there with the CUDA device for each arm that runs on
CUDA without code changes; an arm that needs code changes there is recorded in Context.

## Related

- [The Bayesian network baseline](bayesian-network-baseline.md)
- [The TabDDPM baseline](diffusion-baseline.md)
- [The UCI evaluation frame](uci-evaluation-frame.md)
- [Python 3.14, without synthcity](../tooling/python-314-without-synthcity.md)
- [uv, ruff and ty](../tooling/uv-ruff-ty.md)
- [GPL-3.0-only for the repository's code](../tooling/gpl-3-license.md)
- [src layout](../tooling/src-layout.md)
