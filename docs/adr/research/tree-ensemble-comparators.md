---
status: accepted
topic: research
created: 2026-12-14
updated: 2027-01-01
---
# ARF and ForestDiffusion are comparator arms outside the lock, at their authors' defaults, on E6 at both fractions and E3

## Context

B1 runs sequential CART, the simplest tree-based synthesizer, beside `bko`
([`docs/EVIDENCE.md`](../../EVIDENCE.md#b1-classical-baselines)). Two published generators build
on tree ensembles. Adversarial random forests ([`watson-2023`](../../literature.md#tabular-generators),
AISTATS 2023, PMLR 206:5357-5375) alternate a forest that tells real rows from synthetic ones with
drawing from the forest's leaves. ForestDiffusion
([`jolicoeur-martineau-2023`](../../literature.md#tabular-generators), AISTATS 2024, PMLR
238:1288-1296) trains gradient-boosted trees as the score function of a diffusion or the
vector field of a flow.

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

**Pilot measurements.** The tier rule in the Decision reads each tool's seconds `s`, the pilot's
elapsed seconds (startup, fit and the draws that fill), on E6 thin holdout 0 (`e12-thin`). Each
pilot started the tool's `bench/<tool>/fit.py` through the runner on holdout 0's retained rows,
drew that holdout's fill and timed it from start to exit; the script that drove the pilots is not
in the repository. Each ran at the branch's commit `da93840`, kept at `refs/pull/180/head` after
its squash merge, on 2026-12-14, on a second machine, Linux on aarch64 with an NVIDIA GB10, on the
CPU, one pilot at a time, each fit capped at 7200 s. The preflight at
17:39:40Z read 20 cores; load average 4.45, 3.93, 2.46; 121 GB of memory, 100 GB available; and
one other project's GPU process holding 15,369 MiB. Peer load is the load average and that
process when each pilot started:

| Tool | Frame | Threads | Peer load | Fit seconds | Draw seconds | Rows drawn | Rows kept | Short strata | Elapsed seconds | Tier |
|---|---|---|---|---|---|---|---|---|---|---|
| `arf` | `e12-thin` | 1 | 4.25, 3.89, 2.46; 15,369 MiB | 316.45 | 126.16 | 200,000 | 1,250 | none | 444.5 | 100 holdouts, 10 slices |
| `arf` | `e13-controls` | 1 | 2.04, 2.48, 2.32; 15,369 MiB | 0.75 | 1.82 | 10,000 | 15 | none | 3.4 | ARF's |
| `forest-diffusion` | `e12-thin` | 8 | 2.03, 2.47, 2.32; 15,369 MiB | over 2 h | | | | | 7200.6 | 10 holdouts, 5 slices |
| `forest-diffusion` | `e13-controls` | 8 | 38.73, 39.99, 39.98; 29,287 MiB | 306.36 | 1.44 | 10,000 | 15 | none | 309.7 | ForestDiffusion's |

ARF on `e12-thin` trained on 54,177 rows for a quota of 1,250 in `6-7/male/1`, with peak
resident memory of 1,231 MB in the pilot and 1,510 MB in its children. Its `s` of 444.5 s gives
`100*s` of 12.3 h, within 48 h, so ARF takes 100 holdouts in 10 slices. ForestDiffusion's fit on
`e12-thin` reached the cap and the runner stopped it with a tool error (exit 3); its tool log is
empty, so no step count is recorded, and it takes 10 holdouts in 5 slices. Each tool's tier holds
on all three of its frames, `e12-thin`'s, `e12-empty`'s and `e13-controls`', since the rule
reads the E6 thin pilot alone; the `e13-controls` pilots show each tool fits and fills on
Synthea. No pilot found a frame unsupported or a fill short. ForestDiffusion's registered runs fall
short on both Diabetes frames
([B6](../../EVIDENCE.md#b6-tree-ensemble-generators-on-the-diabetes-130-and-synthea-removals)).

**Quiet-machine measurements.** Each comparator's fit ceiling reads the pilots run on 2026-12-21
on the second machine, Linux on aarch64 with an NVIDIA GB10, with no other project's process on
it; a pilot ran beside another only where its row or a ratio says so. A rate is the steady seconds
between a tool's log lines or a duration the tool
prints itself; a load ratio is a rate beside one ForestDiffusion fit over its rate alone. This
record's tools:

| Tool | Frame | Measured | Projected fit | Draw |
|---|---|---|---|---|
| `arf` | `e12-thin` | the pilot's 316.45 s fit (Pilot measurements) | 316.45 s | 126.16 s, 1,250 kept of 200,000 |
| `arf` | `e12-empty` | one fit beside other work, one core busy | 276.1 s | 114.6 s, 1,269 kept of 210,000, about 5.5 s a draw of 10,000 rows |
| `arf` | `e13-controls` | one fit | 0.7 s | 1.5 s, 15 kept of 10,000 |
| `forest-diffusion` | `e12-thin` | 100 noise-level models, 1,258 s a model at the balanced mean, 18.7 of 20 cores busy | 16,354 s, 4.54 h (13 waves of 8 models) | not measured at the registered settings |
| `forest-diffusion` | `e12-empty` | as `e12-thin`: the same frame and model count | 4.54 h | about 17 s a draw of 10,000 rows, extrapolated by `n_t` and trees from a cut fit |
| `forest-diffusion` | `e13-controls` | one fit, 17.0 cores busy | 301.1 s | 0.9 s, 15 kept of 10,000 |

A ForestDiffusion fit runs 8 workers, each under a thread cap of 8, so it uses about 19 of the
machine's 20 cores whatever the queue's `--cpus` admits. Beside one ForestDiffusion fit, CuTS's
base model ran 1.44 times its rate alone and REaLTabFormer's training 1.73 times (ADRs
[`research/modern-comparators`](modern-comparators.md) and
[`research/language-model-comparators`](language-model-comparators.md)); under that load no
ForestDiffusion model finished within 600 s, against the first at 579 s alone, so its own fit ran
at least 1.04 times as long.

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
`Method.ARF` and `Method.FOREST_DIFFUSION` and their `BenchSpec` in `bko.baselines.bench_spec`:

1. **ARF** from `bips-hb/arfpy` at `8b63c1b3999981125b4af2828ff52cba8e29169d`, cloned by
   `make arf-env` at the commit `bench/arf/upstream.lock` names, at its constructor's and
   `forde`'s defaults, drawn by `forge`. Device `cpu`, one thread, draw timeout 600 s, batches of
   10,000 rows, at most `MAX_DRAWN_ROWS` drawn per fill. An outer leaf's bound is infinite, so
   `forge` can draw a continuous value past the data's extremes; the runner rejects such a row
   in the lock (ADR
   [`tooling/out-of-lock-comparator-arms`](../tooling/out-of-lock-comparator-arms.md), Decision).
   A leaf whose numeric column has zero or undefined spread draws its value, as arfpy's comment
   beside its `truncnorm` call intends; `fit.py` gives `forge` a `truncnorm` that draws each leaf
   the pinned SciPy refuses, a one-record leaf's NaN spread or a zero spread whose mean sits on
   its bound, as its mean, in the same one call, so every leaf SciPy accepts keeps its bytes.
   Each call with such a leaf writes one stderr line, `arf: point-mass leaves=<k> of <n>` with
   its counts by cause, to the fit's log, whose tail `fits.jsonl` keeps as `log_tail`.
   `b6-arf-empty`'s holdout 87 met such a leaf, and SciPy's refusal stopped that run.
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
6. **Frames.** E6's Diabetes 130 frame at both removal fractions, 0.985 and 1.0, from `e23-thin`
   and `e23-empty`, and E3's Synthea frame at 0.9, from `e23-synthea`, each with its settings,
   dataset and quota rule as those entries hold them. Arms `none`, `real`, `bko-direct`,
   `bko-direct-2` and the tool; candidate `bko-direct-2`, the study's development candidate (ADR
   [`research/bko-direct-candidate`](bko-direct-candidate.md), which names `bko-draw` the
   confirmatory candidate); comparators the tool and `none`;
   quota rule `expected-size` run-wide; no replica; `attempts=1`.
7. **Holdouts by tier.** From the pilot's `s` on E6 thin holdout 0: `100*s <= 48 h` gives 100
   holdouts in 10 slices; otherwise 10 holdouts, `holdout_seeds=tuple(range(10))`, in 5 slices. A
   pilot fit past its 2-hour cap is in the 10-holdout tier. Each tool's fit timeout is its own
   ceiling: twice its largest projected fit on a quiet machine, rounded up to a whole hour, held
   in its `BenchSpec`. `arf`'s is 3600 s, from its 316.45 s fit, and `forest-diffusion`'s 36000 s,
   from its 4.54 h fit (Quiet-machine measurements). A fit past its ceiling, or a draw past its
   draw timeout, ends that tool's work on that frame: its `tool` error stops the run, and the
   run's EVIDENCE record names it did-not-finish at the authors' settings, with the progress its log shows and the pilot's projection. Every
   comparator ADR's tools follow this rule. By the pilots, `arf` takes 100 holdouts in 10
   slices and `forest-diffusion` 10 in 5, on each of its three frames, as
   `bko.evaluate.runs_comparators.COMPARATOR_RUNS` registers them (`b6-<tool>-thin`,
   `b6-<tool>-empty` and `b6-<tool>-synthea`, each sliced), with `bko-direct` as their privacy
   reference arm. `b6-forest-diffusion-empty` runs on the third machine and every other family on
   the second. One run departs from the did-not-finish rule, by the user's choice of 2026-12-24: two
   fits of `b6-forest-diffusion-empty` that ran at once passed the ceiling, and its run of record is
   a whole rerun at one slice at a time, at the same commit, seeds and ceiling
   ([B6](../../EVIDENCE.md#b6-tree-ensemble-generators-on-the-diabetes-130-and-synthea-removals),
   Runs). A second pass of the ceiling would have been recorded did-not-finish.
8. **Readings.** Removed-cell recall, the prediction reading, and `truth`'s fidelity measures over
   the removed cell, the correlation-fidelity reading, each read separately, with `privacy`.

## Rationale

The authors' defaults keep each baseline theirs, as ADR
[`research/diffusion-baseline`](diffusion-baseline.md) keeps TabDDPM the authors'; a search on our
splits would be a tuning of ours read against our own results. ARF comes from the repository commit
because the release breaks on the locked NumPy and the commit fixes the one call. The point-mass
`truncnorm` is a second change beside that commit's `np.isin`: it keeps the intent arfpy states
beside its `truncnorm` call, leaves every accepted leaf's bytes as they were, and changes no
setting, so it is not a tuning. Asking neither tool for a stratum is the strongest form each public
API offers. The tier rule spends 100 holdouts where a tool's fit allows it within two days of
compute per run and 10 otherwise, and every contrast reports its own n and interval, so a slow tool
is read at a wider interval rather than cut. A ceiling at twice the quiet-machine projection leaves
room for the load a fit meets beside other work, 1.44 to 1.73 times by the measurements, and stops a
fit that has gone wrong within a day or two rather than a week; every registered run is committed,
so the ceiling bounds a fit, not a budget. That room is for other tools' work, not for a second
ForestDiffusion fit, which wants the same 18.7 of 20 cores; so `b6-forest-diffusion-empty`'s two
fits at once most likely passed the ceiling for want of cores, and the rerun gives each fit the
machine its projection assumed. The shared arms and quota rule are E23's because
`bko-direct-2` is the development candidate and `expected-size` the only rule it has run under:
every arm of a run is asked the same count per flagged cell, read from the data rather than a
hand-set target, so each contrast reads the method, and `none`'s, `real`'s and `bko-direct`'s fills
equal E23's. `attempts=1` follows from the contract's no-retry rule and loses no `bko-direct` fill,
since `bko-direct` never retried in E12, E13 or E21. Prediction and correlation fidelity are read
apart because a fill can help the classifier while its joint structure in the removed cell is poor,
and the unit asks for both.

## Consequences

**Gained**: two modern tree-ensemble generators beside `bko-direct` on the frames E12 and E13
read, with each fit's provenance in `fits.jsonl`.
**Accepted**: a tool in the 10-holdout tier is read at a wider interval than one over 100. At
equal contrast variance the corrected interval's half-width scales with t at n - 1 degrees of
freedom times the square root of 1/n plus the held-out ratio, about 0.25 under the one-in-five
test split, so 2.262 times the square root of 0.35 against 1.984 times the square root of 0.26,
about 1.3 times as wide. ForestDiffusion's fit grows with the encoded columns, the label classes
and `duplicate_K`, and its fit on E6 was projected from the pilot at 4.54 h of the whole machine;
[B6](../../EVIDENCE.md#b6-tree-ensemble-generators-on-the-diabetes-130-and-synthea-removals),
Result, Fit time, holds the registered fits' seconds, which are longer. The source
repository of ForestDiffusion carries no licence file of its own, so the wheel's MIT
`LICENSE.txt` is the licence this project relies on.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| ARF and ForestDiffusion in the lock | ADR `tooling/out-of-lock-comparator-arms`, Ruled Out | 2026-12-14 |
| `arfpy` 0.1.1 from PyPI | Calls `np.in1d`, absent from NumPy 2.5; the pinned commit calls `np.isin` | 2026-12-14 |
| A tuning grid on holdout 0 | A tuning of ours, read against our own results; the authors' defaults are the baseline | 2026-12-14 |
| One holdout count for every tool | A fixed 100 makes a slow tool's run take weeks; a fixed 10 widens every fast tool's interval for no reason | 2026-12-14 |
| Cutting ForestDiffusion's `n_t` or `duplicate_K` for time | A cost cut changes the method; a slow fit is measured, not avoided | 2026-12-14 |
| Asking ForestDiffusion for the cell through `X_covs` | Its covariates are fixed at training, so the cell would become a covariate of our choosing, not the published model | 2026-12-14 |
| One shared 7-day fit ceiling, 604,800 s, for every tool | Seven days lets a stalled fit hold its machine for a week before the run stops; each tool's quiet-machine pilot gives its own ceiling (Rationale) | 2026-12-21 |
| `bko-direct` the candidate at `fill-to` | `bko-direct-2` is the development candidate, and ADR `research/bko-direct-candidate` rules out a contrast that mixes quota rules | 2026-12-21 |
| Patching `truncnorm` in `upstream/` | The pinned clone stays the authors' bytes, which `make arf-env` and `fit.py` check; `fit.py` holds the change | 2026-12-22 |
| Recording `b6-arf-empty` did-not-finish | A crash in a leaf arfpy's own comment says to draw as its value is a bug against the authors' intent, not the method's limit; the user chose the point mass and a whole rerun | 2026-12-22 |
| Recording `b6-forest-diffusion-empty` did-not-finish at its first two fits past the ceiling | The two fits ran at once, each wanting the whole machine (Rationale); the user chose a whole rerun, one slice at a time | 2026-12-24 |
| Retrying holdout 87 at another seed | Every arm of a holdout shares its seed; another seed would read `arf` on a different draw than the arms it is compared with | 2026-12-22 |

## Enforcement

- Owner: `src/bko/baselines/bench_spec.py` (`BENCH`), `bench/arf/fit.py`, `bench/arf/upstream.lock`,
  `bench/forest-diffusion/fit.py`, `bench/forest-diffusion/requirements.in`,
  `src/bko/evaluate/runs_comparators.py` (`COMPARATOR_RUNS`)
- Pinned by: `tests/test_baselines_methods.py` (each tool's runner fills the common split's
  quota through a fake `fit.py` in its own interpreter), `tests/test_repo_gate_bench.py` (each
  tool's files, Make pair and `ruff.toml` entry), `tests/test_bench_fit_scripts.py`
  (ForestDiffusion's dummy grouping, ARF's point-mass leaf, its install guard and `main`'s
  wiring, and the clean-checkout check ARF's script calls),
  `tests/test_evaluate_comparator_runs.py` (each run's arms, attempts, holdouts, slices and
  reference arm, and every earlier run unchanged); outside the gate, `bench/arf/tests/test_fit.py`
  and `bench/forest-diffusion/tests/test_fit.py` (a real fit returns the asked rows with the
  frame's columns, and one seed twice gives equal bytes) under `make arf-test` and
  `make forest-diffusion-test`

## Reversal Conditions

A release of `arfpy` on PyPI calls `np.isin` where 0.1.1 calls `np.in1d`: the release can replace
the commit. Or a run's own `fits.jsonl` line for holdout 0 of its thin frame, its fit plus draw
seconds at the run's commit, lands on the other side of `100*s <= 48 h`: the tool's tier
changes.

## Related

- [Comparator arms outside the lock](../tooling/out-of-lock-comparator-arms.md)
- [TabDDPM baseline](diffusion-baseline.md)
- [Baseline augmentation design](baseline-augmentation-design.md)
- [The direct-method study's candidates](bko-direct-candidate.md)
