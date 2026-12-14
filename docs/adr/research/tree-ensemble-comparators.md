---
status: accepted
topic: research
created: 2026-12-14
updated: 2026-12-14
---
# ARF and ForestDiffusion are comparator arms outside the lock, at their authors' defaults, on E6 at both fractions and E3

## Context

B1 runs sequential CART, the simplest tree-based synthesizer, beside `bko`
([`docs/EVIDENCE.md`](../../EVIDENCE.md#b1-classical-baselines)). Two published generators build
on tree ensembles. Adversarial random forests ([`watson-2023`](../../literature.md#tabular-generators),
AISTATS 2023, PMLR 206:5357-5375) alternate a forest that tells real rows from synthetic ones with
drawing from the forest's leaves. ForestDiffusion
([`jolicoeur-martineau-2023`](../../literature.md#tabular-generators), AISTATS 2024, PMLR
238:1288-1296) trains gradient-boosted trees as the model of a diffusion or flow.

Read 2026-12-14 at their sources:

- **ARF.** The PyPI release `arfpy` 0.1.1 calls `np.in1d` (`arfpy/arf.py`, line 177), which the
  locked NumPy lacks. The repository `bips-hb/arfpy` at commit
  `8b63c1b3999981125b4af2828ff52cba8e29169d` calls `np.isin` there, and its `LICENSE` opens "MIT
  License". Its `arf` constructor defaults are `num_trees = 30`, `delta = 0`, `max_iters =10`,
  `early_stop = True` and `min_node_size = 5`; `forde` defaults to `dist = "truncnorm"`, `oob =
  False` and `alpha = 0`; `forge(n)` draws `n` rows and takes no condition.
- **ForestDiffusion.** The wheel `ForestDiffusion-1.0.6-py3-none-any.whl` carries a
  `LICENSE.txt` that opens "MIT License". Its source repository,
  `SamsungSAILMontreal/ForestDiffusion`, is archived, and GitHub finds no licence file at its root.
  The constructor (`ForestDiffusion/diffusion_with_trees_class.py`) defaults to `n_t=50`,
  `model='xgboost'`, `diffusion_type='flow'`, `max_depth = 7`, `n_estimators = 100`, `eta=0.3`,
  `duplicate_K=100`, `n_batch=1` and `seed=666`, and calls `np.random.seed(seed)` on the global
  generator. With `label_y` given, it fits one XGBoost model per noise level, label class and
  encoded column, each over the training rows repeated `duplicate_K` times. It conditions only on
  covariates fixed at training.

Neither joins the lock (ADR
[`tooling/out-of-lock-comparator-arms`](../tooling/out-of-lock-comparator-arms.md), Ruled Out).

**Pilot measurements.** The tier rule in the Decision reads each tool's seconds `s`, fit plus the
draws that fill, on E6 thin holdout 0 (`e12-thin`), under a 2-hour cap per pilot fit. None is
taken:

| Tool | Frame | Date | Machine | Threads | Peer load | Fit seconds | Draw seconds | Rows drawn | Rows kept | Short strata | Tier |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `arf` | `e12-thin` | not taken | | | | | | | | | |
| `arf` | `e13-controls` | not taken | | | | | | | | | |
| `forest-diffusion` | `e12-thin` | not taken | | | | | | | | | |
| `forest-diffusion` | `e13-controls` | not taken | | | | | | | | | |

No `b6` run is registered, and no frame is recorded unsupported or short for either tool.

## Decision Drivers

* **Must run each published method as its authors configured it**, with no tuning of ours.
* **Must keep test outcomes out of model selection and preprocessing.**
* **Must fit only on the retained real rows of each holdout's cell removal**, as every other arm
  of E12 and E13 does.
* **Must record each fit's provenance**, training time and compute included.
* **Must spend no cost cut on a frame, an epoch count or a holdout below the tier rule.**

## Decision

We will run **`arf` and `forest-diffusion` as comparator arms outside the lock**, each a
`bench/<tool>/` script under ADR
[`tooling/out-of-lock-comparator-arms`](../tooling/out-of-lock-comparator-arms.md), with
`Method.ARF` and `Method.FOREST_DIFFUSION` and their `BenchSpec` in `bko.baselines.bench`:

1. **ARF** from `bips-hb/arfpy` at `8b63c1b3999981125b4af2828ff52cba8e29169d`, cloned by
   `make arf-env` at the commit `bench/arf/upstream.lock` names, at its constructor's and
   `forde`'s defaults, drawn by `forge`. Device `cpu`, one thread, draw timeout 600 s, batches of
   10,000 rows, at most `MAX_DRAWN_ROWS` drawn per fill. An outer leaf's bound is infinite, so
   `forge` can draw a continuous value past the data's extremes; the runner rejects such a row
   in the lock (ADR
   [`tooling/out-of-lock-comparator-arms`](../tooling/out-of-lock-comparator-arms.md), Decision).
2. **ForestDiffusion** as `ForestDiffusion==1.0.6`, at the constructor's defaults but for `seed`,
   which takes the arm's seed, `n_jobs`, which takes the spec's 8 threads, and `label_y`, which
   takes the frame's label; the parameters `n_t` 50, `duplicate_K` 100, `max_depth` 7,
   `n_estimators` 100 and `eta` 0.3 are written into its `BenchSpec`. The data iterator keeps its
   default `n_batch=1`. Device `cpu`, draw timeout 3600 s, batches of 10,000 rows, at most
   `MAX_DRAWN_ROWS` drawn per fill. Categorical columns are factorized to codes 0 to k-1, as the
   package asks. The package's `clean_onehot_data` groups a column's dummies by the substring
   `"<i>_"`, so column 2's group takes column 12's dummies; `fit.py` replaces that one method with
   one that groups by the whole prefix, the grouping the package's own comment describes, and
   returns a writable array, since under pandas 3 the package's `to_numpy()` view is read-only
   and its next step rounds in place.
3. **No tuning.** Each tool runs at the configuration above; no search over its parameters runs,
   and no test split is read to choose one.
4. **Unconditional draws.** Neither tool is asked for a stratum: arfpy offers only `forge(n)`, and
   ForestDiffusion conditions only on covariates fixed at training. Every row is kept by its own
   values in the lock, as CTGAN's are.
5. **Environments.** Each is Python 3.12 from a hashed `requirements.txt` (`arf`: `numpy`,
   `pandas`, `scikit-learn`, `scipy`; `forest-diffusion`: `ForestDiffusion==1.0.6`).
6. **Frames.** E6's Diabetes 130 frame at both removal fractions, 0.985 and 1.0, from `e12-thin`
   and `e12-empty`, and E3's Synthea frame at 0.9, from `e13-controls`, each with its settings and
   dataset as those entries hold them. Arms `none`, `real`, `bko-direct` and the tool; candidate
   `bko-direct`; comparators the tool and `none`; no replica; `attempts=1`.
7. **Holdouts by tier.** From the pilot's `s` on E6 thin holdout 0: `100*s <= 48 h` gives 100
   holdouts in 10 slices; otherwise 10 holdouts, `holdout_seeds=tuple(range(10))`, in 5 slices. A
   pilot fit past its 2-hour cap is in the 10-holdout tier. Each fit's timeout is the shared
   604800 s ceiling; a fit past it is recorded did-not-finish at the authors' settings on that
   frame, with the progress its log shows.
8. **Readings.** Removed-cell recall, the prediction reading, and `truth`'s fidelity measures over
   the removed cell, the correlation-fidelity reading, each read separately, with `privacy`.

## Rationale

The authors' defaults keep each baseline theirs, as ADR
[`research/diffusion-baseline`](diffusion-baseline.md) keeps TabDDPM the authors'; a search on
our splits would be a tuning of ours read against our own results. ARF comes from the repository
commit because the release breaks on the locked NumPy and the commit fixes the one call. Asking
neither tool for a stratum is the strongest form each public API offers. The tier rule spends 100
holdouts where a tool's fit allows it within two days of compute per run and 10 otherwise, and
every contrast reports its own n and interval, so a slow tool is read at a wider interval rather
than cut. `attempts=1` follows from the contract's no-retry rule and loses no `bko-direct` fill,
since `bko-direct` never retried in E12, E13 or E21. Prediction and correlation fidelity are read
apart because a fill can help the classifier while its joint structure in the removed cell is
poor, and the unit asks for both.

## Consequences

**Gained**: two modern tree-ensemble generators beside `bko-direct` on the frames E12 and E13
read, with each fit's provenance in `fits.jsonl`.
**Accepted**: a tool in the 10-holdout tier is read at an interval about 1.3 times as wide as
one over 100; ForestDiffusion's fit grows with the encoded columns, the label classes and
`duplicate_K`, and its time on E6 is unmeasured; the source repository of ForestDiffusion carries
no licence file of its own, so the wheel's MIT `LICENSE.txt` is the licence this project relies
on.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| ARF and ForestDiffusion in the lock | ADR `tooling/out-of-lock-comparator-arms`, Ruled Out | 2026-12-14 |
| `arfpy` 0.1.1 from PyPI | Calls `np.in1d`, absent from NumPy 2.5; the pinned commit calls `np.isin` | 2026-12-14 |
| A tuning grid on holdout 0 | A tuning of ours, read against our own results; the authors' defaults are the baseline | 2026-12-14 |
| One holdout count for every tool | A fixed 100 makes a slow tool's run take weeks; a fixed 10 widens every fast tool's interval for no reason | 2026-12-14 |
| Cutting ForestDiffusion's `n_t` or `duplicate_K` for time | A cost cut changes the method; a slow fit is measured, not avoided | 2026-12-14 |
| Asking ForestDiffusion for the cell through `X_covs` | Its covariates are fixed at training, so the cell would become a covariate of our choosing, not the published model | 2026-12-14 |

## Enforcement

- Owner: `src/bko/baselines/bench.py` (`BENCH`), `bench/arf/fit.py`, `bench/arf/upstream.lock`,
  `bench/forest-diffusion/fit.py`, `bench/forest-diffusion/requirements.in`
- Pinned by: `tests/test_baselines_methods.py` (each tool's runner fills the common split's
  quota through a fake child), `tests/test_repo_gate_bench.py` (each tool's files, Make pair and
  `ruff.toml` entry); outside the gate, `bench/arf/tests/test_fit.py` and
  `bench/forest-diffusion/tests/test_fit.py` (a real fit returns the asked rows with the frame's
  columns, and one seed twice gives equal bytes) under `make arf-test` and
  `make forest-diffusion-test`

## Reversal Conditions

A release of `arfpy` on PyPI calls `np.isin` where 0.1.1 calls `np.in1d`: the release can replace
the commit. Or a pilot fit, rerun at the same commit on the same machine, lands on the other side
of `100*s <= 48 h`: the tool's tier changes.

## Related

- [Comparator arms outside the lock](../tooling/out-of-lock-comparator-arms.md)
- [TabDDPM baseline](diffusion-baseline.md)
- [Baseline augmentation design](baseline-augmentation-design.md)
