---
status: accepted
topic: research
created: 2026-12-14
updated: 2027-01-01
---
# TabSyn and CuTS are comparator arms outside the lock, TabPFN a classifier for its run families, and ReTabSyn does not run

## Context

The paper compares `bko-direct` with modern synthesis and prediction methods. TabDDPM
([`kotelnikov-2023`](../../literature.md#tabular-generators)) is already the arm `tabddpm` that
[E12](../../EVIDENCE.md#e12-control-arms-on-the-diabetes-130-removal) and
[E13](../../EVIDENCE.md#e13-control-arms-on-the-synthea-removal) score (ADR
[`research/diffusion-baseline`](diffusion-baseline.md)). Four more were read at their sources on
2026-12-14:

- **TabSyn** ([`zhang-2024`](../../literature.md#tabular-generators), ICLR 2024). The repository
  `amazon-science/tabsyn` at commit `cb5ac0f74ec36ee88e7a974a393dfbef50d42da7`, the head of its
  default branch, carries the Apache-2.0 licence. Its VAE (`tabsyn/vae/main.py`) trains 4000
  epochs and keeps the model with the lowest loss on `data/<name>/`'s test arrays; its diffusion
  model (`tabsyn/main.py`) trains up to 10001 epochs, stopping after 500 without improvement; its
  sampler takes 50 steps by default. Upstream's `src` imports `libzero` for four calls,
  `random.get_state`, `random.set_state`, `iter_batches` and `hardware.get_gpus_info`, and
  `libzero` needs Python below 3.12; both `ReduceLROnPlateau` calls pass `verbose`, which torch no
  longer takes. Its scripts read `data/<name>/` relative to the working directory and write their
  checkpoints beside their own sources. The paper's Table 8 reports TabSyn's training on Adult as
  1758 s plus 664 s, the VAE's and the diffusion's, on an Nvidia RTX 4090 with 24G memory.
- **ReTabSyn** ([`lin-2026`](../../literature.md#tabular-generators), ICML 2026, PMLR
  306:74460-74478; Xiaofeng Lin, Seungbae Kim, Zhuoya Li, Zachary DeSoto, Charles Fleming and
  Guang Cheng). GReaT pre-trained on augmented rows, then fine-tuned by direct preference
  optimisation, trained on 32 to 512 rows with a fixed 80/20 split. Its Table 9 reports 1 hour of
  training, 3 minutes of fine-tuning and 7 minutes of sampling on the full Wilt dataset. Its
  authors state five limits: gains largest in low-data, imbalanced and shifted regimes;
  stronger on classification than regression; slightly lower authenticity after fine-tuning;
  target-aware rather than task-agnostic; and modest added compute. The repository
  `Bernardo1998/ReTabSyn` at commit `80bfe730c46c1bc63697d4678fefb65057912945` has no licence file,
  and its `pretrain.py` imports `custom_begreat`, which the repository does not hold.
- **CuTS** ([`vero-2024`](../../literature.md#knowledge-guided-generation), ICML 2024, PMLR
  235:49408-49433). The repository `eth-sri/cuts` at commit
  `56e1cd869f171a5c8a2395dc75f1fc0c6b10c657` carries the MIT licence; its `environment.yml` names
  Python 3.8 and pytorch 1.6, and declares jax, which no module imports. `CuTS.__init__` takes its
  dataset by name from a table of four built-in ones. A dataset holds each categorical feature's
  domain as strings and buckets each continuous one in 32 over its range; a binary label is one
  bit. Its program language states row constraints and implications over feature values, among
  other kinds; a constraint with no `PARAM` takes the default weight 0.01.
  `generate_data_with_rejection_sampling(size, rejection_program, max_trials=1000)` redraws, for
  at most `max_trials` rounds, until each row meets the program's row constraints and implications. Its denoiser's defaults are 2000
  base-model epochs and 200 fine-tuning epochs.
- **TabPFN** ([`hollmann-2025`](../../literature.md#evaluation-and-failure-modes), Nature
  637:319-326). The PyPI package `tabpfn==10.3.0` (Apache-2.0) runs the v3.5 checkpoint
  `tabpfn-v3.5-20260909.safetensors` from `Prior-Labs/tabpfn_3_5` at revision
  `06bf2ba35c80a92a3b9abb436b99cf49e7a0365e`, 876,027,932 bytes, sha256
  `ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3`. The package reads the model
  version from the file name, and `TabPFNClassifier(model_path=...)` with a local file makes no
  download. The checkpoint is under the TABPFN-3.5 License v1.0 (`tabpfn-3-5-license-v1.0`, last
  revised September 9, 2026), which grants use solely for a Non-Commercial Purpose, defined as
  "means use for testing, evaluation, or research not tied to commercial gain, production
  deployment, or revenue generation. This includes internal benchmarking, academic research, and
  experimentation on private or public datasets as well as Data Science Competitions as defined
  below, provided the results are not used in commercial decision-making, client deliverables, or
  paid products/services. For clarity, use (a) for any revenue-generating activity, (b) in direct
  or indirect interactions with end users or production systems, or (c) to train, fine-tune, or
  distill other models for commercial use, in each case is not a Non-Commercial Purpose." Its
  section 2a says "The foregoing license is personal to you". Joe Laws accepted it on 2026-12-14.

None joins the lock (ADR
[`tooling/out-of-lock-comparator-arms`](../tooling/out-of-lock-comparator-arms.md), Ruled Out).
Each runs on CUDA, which this project's Mac lacks; the second and third machines, each Linux on
aarch64 with an NVIDIA GB10, run them.

**Pilot measurements.** The tier rule of ADR
[`research/tree-ensemble-comparators`](tree-ensemble-comparators.md), Decision 7, reads each
tool's seconds `s`, the pilot's elapsed seconds, on E6 thin holdout 0 (`e12-thin`). A generator's
pilot started its `bench/<tool>/fit.py` through the runner on holdout 0's retained rows and drew
that holdout's fill; TabPFN's was one `bench/tabpfn/predict.py` run conditioned on holdout 0's
`none` training set, the kept rows with unit weights, scoring its test split. The script that
drove the pilots is not in the repository. They ran on 2026-12-15 (UTC) on a second machine,
Linux on aarch64 with an NVIDIA GB10, one pilot at a time, each fit capped at 7200 s. The
preflight read the machine's driver 580.196.07, CUDA 13.0, 20 cores and 121 GB of memory, the
device facts this paragraph gives TabSyn's and CuTS's pilots, whose capped fits' records hold no
torch, GPU or driver; TabPFN's fit records name its torch build, `2.14.1+cu130`. TabSyn's pilot
ran at the branch's commit `3571140`, the rest at `f3d9a85`, each kept at `refs/pull/181/head`
after its squash merge; the two differ only in TabPFN's environment. The environments' builds
and their bench tests, `make tabsyn-test`, `make cuts-test` and `make tabpfn-test`, each passed
there first. Peer load is the load average and another project's GPU process, with the GPU's
utilisation, when each pilot started:

| Tool | Frame | Peer load | Fit seconds | Elapsed seconds | Result | Tier |
|---|---|---|---|---|---|---|
| `tabsyn` | `e12-thin` | 1.72, 1.94, 1.77; 18,307 MiB, 96 % | over 2 h | 7202.1 | capped in the VAE at epoch 3142 of 4000 | 10 holdouts, 5 slices |
| `cuts` | `e12-thin` | 1.59, 1.92, 1.97; 18,655 MiB, 96 % | over 2 h | 7202.5 | capped during the fit; no phase is recorded | 10 holdouts, 5 slices |
| `tabpfn` | `e12-thin` | 2.08, 2.04, 2.01; 18,655 MiB, 96 % | 165.93 | 169.1 | 13,856 probabilities, AUC-ROC 0.5649 | 100 holdouts, 10 slices |
| `tabpfn` | `e13-controls` | 2.09, 2.04, 2.01; 18,655 MiB, 96 % | 11.01 | 13.4 | 197 probabilities, AUC-ROC 0.8599 | TabPFN's |

TabSyn trained on 54,177 rows for a quota of 1,250 in `6-7/male/1`; its tool log's last line is
VAE epoch 3142, so its diffusion had not started at the cap. CuTS's tool log holds one line,
"cuts: fitting the base model, then fine-tuning on K's program", so no step count is recorded.
Each capped fit's runner stopped it with a tool error (exit 3). Neither generator's
`e13-controls` pilot ran, since its E6 thin fit did not finish. Each holdout fits TabPFN four
times, on `none`'s, `real`'s, `bko-direct`'s and `bko-direct-2`'s training sets, so its `s` is
about four times the pilot's 169.1 s and `100*s` about 19 h, within 48 h; two more runs on the same
training set at
seed 0, at 167.9 s and 168.6 s, wrote probabilities with the same sha256,
`e872235c374ecb808c127ca23a967cdaadc02869e65d43031a6be3446293822d`; TabSyn's and CuTS's same-seed
tests (`test_the_same_seed_gives_equal_rows_on_this_device`) passed on the bench fixture. Each
tool's tier holds on all of its frames, since the rule reads the E6 thin pilot alone. No frame is
recorded unsupported for any of the three.

The scripts the pilots ran differ from the branch's in what they write to stderr, where they keep
shared code, one refusal, and TF32, which the branch's `deterministic` turns on: it changes the
numbers each fit and prediction computes, so the pilot's sha256 is not the branch's; nothing else
of a fit, draw or prediction of a valid input changes. `bench/common/fit_script.py`
holds the upstream commit check the three cloned tools' scripts held (`upstream_commit`), takes
NumPy as a parameter of `deterministic`, writes why `nvidia-smi` or CUDA could not be read
(`driver`, `cuda_seen`), and writes progress lines (`progress`). `bench/tabsyn/fit.py` reads its
inputs and resolves its provenance path before it changes directory, writes a line as each model
starts and the diffusion's loss every 100 epochs, compares a selection split's codes without
missing values, which a loaded frame's coded columns never hold (its codebook check refuses them),
and names every departure in `CHANGES`, so its provenance's `implementation` reads longer than
the pilot's. `bench/cuts/fit.py` passes upstream's `verbose`, which only prints, writes a line as
each phase starts and on a short rejection draw, and refuses a categorical code that is not a
whole number. `bench/tabpfn/predict.py` writes its provenance file before the fit rather than
after it, and a line as it loads, fits and predicts.

**Idle-GPU measurements.** The pilots shared the GPU with another project's process at 96 %
utilisation. On the same second machine with nothing else on the GPU, each fit started as the
runner starts it on holdout 0's `e12-thin` training split, TabSyn's VAE ran 0.889 s an epoch
against the pilot's 2.29, and the GPU sharing was the main slowdown, 2.3 to 2.6 times across the
tools measured. TabSyn's whole fit at its 4000 VAE epochs and 10,001 diffusion epochs, a ceiling
since its diffusion stops after 500 epochs without improvement, projects to 2.0 h in float32 and
1.56 h under TF32 (VAE 0.778 s and diffusion 0.251 s an epoch, against 0.889 s and 0.364 s). CuTS's
base model ran 15.66 s an epoch, 8.7 h for its 2000 epochs, and TF32 gave no gain (15.75 s): its
epoch runs one small query and loss per marginal in Python, so launches, not arithmetic, bound
it. Every torch tool here runs under TF32 (Decision 8). Neither tier changes: Decision 7 reads the
pilot, and a capped pilot is in the 10-holdout tier.

**Quiet-machine measurements.** Each tool's fit ceiling reads the pilots of 2026-12-21 on the
second machine, under the conditions ADR
[`research/tree-ensemble-comparators`](tree-ensemble-comparators.md), Context, gives them, each
fit run as the runner runs it on holdout 0's training split:

| Tool | Frame | Measured | Projected fit | Draw |
|---|---|---|---|---|
| `tabsyn` | `e12-thin` | VAE 0.772 s an epoch, diffusion 0.294 s an epoch, GPU 70 % busy | at most 6,032 s, 1.68 h, at 4000 VAE and 10,001 diffusion epochs | 12.7 s, from a cut fit |
| `tabsyn` | `e12-empty` | VAE 0.774 s an epoch, diffusion 0.320 s an epoch | at most 6,296 s, 1.75 h | 21.9 s, from a cut fit |
| `tabsyn` | `e13-controls` | one whole fit, its diffusion stopped at epoch 2000 | 68.4 s | 0.8 s, 15 kept of 10,000 |
| `cuts` | `e12-thin`, `e12-empty` | base model 15.47 s an epoch; fine-tuning 14.2 s an epoch, read over only 5 epochs; GPU 84.5 % busy | 33,780 s, 9.38 h, at 2000 base and 200 fine-tuning epochs | 9.9 s and 9.7 s, from cut fits |
| `tabpfn` | `e12-thin` | 73.4 s, 76.1 s and 76.8 s a fit on an idle GPU | about 75 s a fit; a holdout of three fits and the CPU panel read 272 s to 299 s, so at four fits about 399 s a holdout, at most 11 h a Diabetes frame's 100 holdouts | none |

No TabPFN reading ran on `e12-empty` or `e13-controls`: `e12-empty`'s arms' training sets are
within about 20 rows of `e12-thin`'s, and `e13-controls`' are far smaller. On one GPU beside
another tool, CuTS's epoch ran 4.53 times its rate alone beside GReaT, 2.82 times beside
REaLTabFormer and 1.89 times beside TabSyn, and TabSyn's fit 1.80 times its rate alone beside
CuTS. Beside one ForestDiffusion fit on the same machine's CPU, CuTS's base model ran 1.44 times
its rate alone. No load ratio was read for TabSyn or TabPFN.

## Decision Drivers

* **Must run each published method as its authors configured it**, with no tuning of ours.
* **Must keep test outcomes out of model selection, constraint specification and
  preprocessing.**
* **Must give CuTS no knowledge `bko-direct` lacks**: K, the mapping table and its pinned
  releases (ADR [`research/matched-knowledge-controls`](matched-knowledge-controls.md), Decision
  1), and nothing read from a record.
* **Must record each fit's provenance**, training time and compute included.
* **Must keep a model under a non-commercial, personal licence out of every path but the runs
  its licensee starts.**

## Decision

We will run **`tabsyn` and `cuts` as comparator arms outside the lock** under ADR
[`tooling/out-of-lock-comparator-arms`](../tooling/out-of-lock-comparator-arms.md), with
`Method.TABSYN` and `Method.CUTS` and their `BenchSpec` in `bko.baselines.bench_spec`, **`tabpfn`
as a classifier** for the run families `bko.evaluate.panel.EXTRA` names, and **no ReTabSyn run**:

1. **TabSyn** from `amazon-science/tabsyn` at `cb5ac0f74ec36ee88e7a974a393dfbef50d42da7`, cloned
   by `make tabsyn-env`, trained from scratch at its published epochs, written into its spec as
   `vae_epochs` 4000, `diffusion_epochs` 10001 and `steps` 50, the diffusion keeping its patience
   of 500. Device `cuda`, draw timeout 3600 s, batches of 10,000 rows, drawn unconditionally.
   `bench/tabsyn/fit.py` departs from the published code in these ways, each named in the
   provenance file's `implementation`: the four `libzero` calls come from `bench/tabsyn/zero/`;
   both `ReduceLROnPlateau` calls lose `verbose`; each `DataLoader` runs with no worker
   processes; the progress bars are silent, the diffusion's loss written every 100 epochs; the
   epoch loops stop at the spec's epochs; and the selection split the VAE reads as its test
   arrays is a seeded tenth carved from the retained training rows, drawn again until the rest
   holds every category, as upstream's `process_dataset.py` draws again, so no test row is read.
   It copies upstream's sources into the fit's work directory, so the checkout stays clean.
2. **CuTS** from `eth-sri/cuts` at `56e1cd869f171a5c8a2395dc75f1fc0c6b10c657`, cloned by
   `make cuts-env`, at its denoiser's defaults with the epochs written into its spec,
   `base_model_epochs` 2000 and `finetuning_epochs` 200. `bench/cuts/fit.py` builds the frame as
   a dataset of upstream's `BaseDataset` from `schema.json`, as the built-in ones are built, and
   sets what `CuTS.__init__` sets but for the table look-up. Device `cuda`, draw timeout 3600 s,
   on E6's Diabetes 130 frame alone. A draw past the draw timeout stops the run with a tool error
   under `attempts=1`, its fit's line in the run's `fits.jsonl` holding the error; no draw of the
   runs of record passed it. A draw that spends its trials inside the timeout returns what it
   accepted, which may be no row (Decision 4). Upstream's decoder raises on such an empty batch, as
   it did on holdout 5 of `b4-cuts-empty`'s first attempt, so `fit.py` returns an empty draw there,
   and that family ran again whole at the fixed commit
   ([B4](../../EVIDENCE.md#b4-modern-synthesis-and-prediction-comparators-on-the-diabetes-130-and-synthea-removals),
   Runs).
3. **CuTS's program is K.** `bko.baselines.cuts_constraints.constraints` writes, into the spec's
   parameters, one row constraint per field a mapping row names, holding it to its codebook or
   plausible range, and one implication per `is_a` pair of mapped concepts in the pinned releases,
   the narrow concept's rows implying the broad one's. On E6 the pairs are
   `bko.baselines.cuts_constraints.DIABETES_PAIRS`: diabetic kidney disease under chronic kidney
   disease, and chronic bronchitis under chronic obstructive pulmonary disease. Each constraint
   takes CuTS's default weight. `fit.py` refuses parameters without them or for another frame.
   What K holds that the language does not state: the mapping's grouping of fields into one
   concept, which direct generation draws together, is a grouping, not a constraint; each row's
   source and limits are text; the releases' hierarchy above the mapped concepts names no field;
   and an `at least` clause on a measured field holds only at CuTS's bucket resolution.
4. **Conditioning.** CuTS is asked for each stratum through its rejection sampler, under the
   stratum's conditions as row constraints beside K's. The sampler stops at 1000 trials, so a draw
   may hold fewer rows than asked, or none; `fit.py` returns what it accepted, and the runner asks
   again for the rest until the rows asked reach the spec's `limit`, when the fill is a shortfall
   (`bko.baselines.bench_given.fill_given`). No time bounds a fill; a WARNING names a stratum
   whose asks keep nothing. TabSyn has no conditional sampler and
   draws unconditionally. Every returned row is keyed in the lock and kept only if it is in the
   stratum.
5. **TabPFN** as `tabpfn==10.3.0` with `bko.baselines.bench_weights.TABPFN_3_5`, fetched from the
   public pinned revision into `data/` under its published file name and verified by size and
   sha256, then passed to `bench/tabpfn/predict.py` as a local path; each time the file is made
   present, an INFO line names its licence (`bench_weights.present`). It is conditioned on every
   row of each arm's training set with unit weights, with no subsample, and refuses unequal
   weights. One configuration departs from the package's defaults: `--categorical` passes the
   coded features' positions, from the frame's codebook, as `categorical_features_indices`, in
   place of the package's own type inference. It is the `Model` `tabpfn` behind
   `bko.evaluate.bench_classifier.BenchClassifier`, never in the default `PANEL` and never in the
   app: `panel` adds it for the runs `panel.EXTRA` names and their slices. Those are B4's
   (`runs_comparators.CLASSIFIER_FAMILIES`), with arms `none`, `real`, `bko-direct` and
   `bko-direct-2`, and the confirmatory ones (`runs_confirmatory.CONFIRMATORY_CLASSIFIERS`), with
   arms `none`, `real` and `bko-draw`. Each run, whole or a slice, runs `score`, `rows` and
   `panel --fits` on the third machine.
6. **ReTabSyn does not run.** Its repository grants no licence, and its pre-training script imports
   a module the repository lacks; a reimplementation would be this project's reading of the
   method.
7. **No tuning, and the tier rule.** Each tool runs at the configuration above, with no search and
   no test split read. Holdouts follow the tier rule of ADR
   [`research/tree-ensemble-comparators`](tree-ensemble-comparators.md), Decision 7, from each
   tool's pilot, with `attempts=1` and its own fit ceiling under that Decision's rule: `tabsyn`
   14400 s, from its 1.75 h fit, `cuts` 68400 s, from its 9.38 h fit, and `tabpfn` 3600 s
   (`bench_classifier.TIMEOUT_SECONDS`) for one fit and prediction, from its fit of about 75 s
   (Quiet-machine measurements). A fit past its ceiling, or a draw past its timeout, is recorded
   did-not-finish under the same rule. By the pilots, `tabsyn` and
   `cuts` take holdouts 0 to 9 in 5 slices and `tabpfn` 100 holdouts in 10, as
   `bko.evaluate.runs_comparators.COMPARATOR_RUNS` registers them: `b4-tabsyn-thin`,
   `b4-tabsyn-empty` and `b4-tabsyn-synthea`, `b4-cuts-thin` and `b4-cuts-empty`, and
   `b4-tabpfn-thin`, `b4-tabpfn-empty` and `b4-tabpfn-synthea` (`classifier_runs`), each
   sliced, with `bko-direct` as their privacy reference arm. Each generator run holds the arms,
   candidate `bko-direct-2` and quota rule `expected-size` of ADR
   [`research/tree-ensemble-comparators`](tree-ensemble-comparators.md), Decision 6, for the
   reasons its Rationale gives, and each `tabpfn` run the same without the tool.
   `b4-cuts-thin` and slices `a` to `c` of `b4-cuts-empty` run on the second machine, and slices
   `d` and `e` of `b4-cuts-empty` and the `b4-tabsyn-*` and `b4-tabpfn-*` runs on the third. CuTS
   shares a GPU with no other fit. The split of `b4-cuts-empty` departs from running a family whole
   on one machine, at the user's request of 2026-12-26; its slices merge because the two machines
   write the same `versions` line (ADR [`tooling/run-queue`](../tooling/run-queue.md)).
8. **Environments and device.** Each is uv's managed Python 3.12 from a hashed
   `requirements.txt` pinning `torch==2.14.1`, whose Linux wheels are CUDA 13 builds. Each fit
   seeds torch, NumPy and `random`, turns deterministic algorithms on and cuDNN's benchmark off,
   turns TF32 on for matrix products and cuDNN, and records the GPU,
   driver, CUDA and torch versions in its provenance.
9. **Readings.** Removed-cell recall and, read separately, `truth`'s fidelity measures over the
   removed cell for `tabsyn` and `cuts`, with `privacy`; `tabpfn`'s measures from `panel`
   ([`docs/EVIDENCE.md`](../../EVIDENCE.md#b4-modern-synthesis-and-prediction-comparators-on-the-diabetes-130-and-synthea-removals)).

## Rationale

The published epochs and defaults keep each baseline its authors', as ADR
[`research/diffusion-baseline`](diffusion-baseline.md) keeps TabDDPM's; writing them into the
spec puts them in every fit's record. TabSyn's departures each leave the method unchanged: the
`libzero` calls are utilities neither model nor sampler calls, `verbose` only prints, worker
processes only parallelise loading, and the selection split takes from the retained rows what
upstream takes from its own test split, which here would be the test outcomes. CuTS's constraints
are K's because the question CuTS answers here is whether constraint-guided fine-tuning on
observed support reaches a cell the data lacks with the same knowledge `bko-direct` has; a
constraint read from the records would answer a different question. The codebook row constraints
hold by construction of CuTS's domains, so the implications are the constraints that bind.
Conditioning through each tool's own sampler, where one exists, is the strongest form its public
API offers. TabPFN predicts rather than synthesizes, so it reads the arms' training sets as a
classifier would; a family table keeps a GPU-only model and its licence off every reading that
does not name it, as `reference.REFERENCE` keeps a run family's reference arm. TF32 changes
precision, not the method: it keeps every model, epoch and setting, and cut TabSyn's measured fit
by about a fifth. CuTS runs alone on its GPU because every pair measured slowed a side past 1.3
times: beside GReaT its fit would take about 42.5 h in place of 9.38 h. `b4-cuts-empty` could be
split because its two machines have the same platform, GPU and `versions` line, and draw equal bytes
for this project's own arms (B4, Result, Platform). Returning an empty draw changes no setting and
no drawn row: it hands the runner the shortfall Decision 4 already defines.

## Consequences

**Gained**: two modern generators beside `bko-direct` and `bko-direct-2` on E6, and TabSyn on E3,
and a foundation model's reading of `none`, `real`, `bko-direct` and `bko-direct-2`, with each
fit's provenance in a fits file.
**Accepted**: every run of these tools needs a CUDA machine, the second or the third. CuTS's
implications can
contradict the records (ADR
[`research/data-contradiction-handling`](data-contradiction-handling.md)), and its rows meet
them where the retained data does not. TabSyn's VAE trains on nine tenths of the retained rows.
TabPFN's readings are personal to its licensee and stay out of any commercial use and the app.
The ReTabSyn row of the comparator set is a record, not a result.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| These tools in the lock | ADR `tooling/out-of-lock-comparator-arms`, Ruled Out | 2026-12-14 |
| Reimplementing ReTabSyn's missing `custom_begreat` | This project's reading of the method, not the authors'; the repository grants no licence | 2026-12-14 |
| Cloning ReTabSyn's unlicensed code | No licence grants its use | 2026-12-14 |
| TabPFN in the default panel | A GPU-only model fails every `panel` reading on this Mac, and its licence is personal to its licensee | 2026-12-14 |
| A `NamedRun.panel` field for TabPFN | A family table changes no slice builder, as `reference.REFERENCE` shows | 2026-12-14 |
| Subsampling TabPFN's training rows | A preprocessing choice; v3.5 takes the whole retained split on a GPU | 2026-12-14 |
| CuTS constraints read from the records | Knowledge `bko-direct` lacks; the question is K's reach | 2026-12-14 |
| TabSyn's selection on the test split | Puts test outcomes into model selection | 2026-12-14 |
| CuTS on E3's Synthea frame | The unit runs it on E6, the frame its constraints state | 2026-12-14 |
| The host's own Python 3.12 for each environment | One rule for every comparator, uv's managed Python (ADR `tooling/out-of-lock-comparator-arms`, Environments) | 2026-12-15 |
| One shared 7-day fit ceiling, 604,800 s, for every tool | ADR `research/tree-ensemble-comparators`, Ruled Out; TabPFN's one fit takes about 75 s | 2026-12-21 |
| `b4-cuts-empty` whole on one machine | The user asked for the split on 2026-12-26; slices `d` and `e` ran on the third machine while the second ran the others | 2026-12-26 |
| Recording `b4-cuts-empty` did-not-finish at holdout 5 | The crash was in decoding an empty batch, a case Decision 4 admits, not the method's limit | 2026-12-25 |
| CuTS beside another tool on one GPU | Every pair slowed a side past 1.3 times, CuTS 4.53 times beside GReaT (Quiet-machine measurements) | 2026-12-21 |
| Float32 with TF32 off | TabSyn's whole fit projects to 2.0 h in float32 against 1.56 h under TF32, which is as fixed per seed (Context) | 2026-12-15 |

## Enforcement

- Owner: `src/bko/baselines/bench_spec.py` (`BENCH`), `src/bko/baselines/cuts_constraints.py`,
  `src/bko/baselines/bench_weights.py`, `src/bko/evaluate/bench_classifier.py`,
  `src/bko/evaluate/panel.py` (`EXTRA`), `bench/tabsyn/fit.py`, `bench/tabsyn/upstream.lock`,
  `bench/cuts/fit.py`, `bench/cuts/upstream.lock`, `bench/tabpfn/predict.py`,
  `src/bko/evaluate/runs_comparators.py` (`COMPARATOR_RUNS`),
  `src/bko/evaluate/runs_confirmatory.py` (`CONFIRMATORY_CLASSIFIERS`)
- Pinned by: `tests/test_baselines_methods.py` (each tool's spec, and CuTS's spec carrying K's
  constraints on the Diabetes frame), `tests/test_baselines_cuts_constraints.py` (the constraints
  name only mapped fields and the pinned pairs, read no record, and match the releases under
  `--releases`), `tests/test_bench_fit_scripts.py` (the clean-checkout check TabSyn's and
  CuTS's scripts call, and CuTS's script refusing its spec on another frame and
  returning a draw with no accepted row), `tests/test_baselines_bench_weights.py` (each weights pin's revision URL, size and
  sha256), `tests/test_evaluate_bench_classifier.py` (TabPFN outside the default panel, unit
  weights, the child's environment, the fits line and its 3600 s fit ceiling), `tests/test_evaluate_panel.py` (a family's
  slice scored under `tabpfn`, `--fits` required), `tests/test_repo_gate_bench.py` (each tool's
  files, Make pair and `ruff.toml` entry), `tests/test_evaluate_comparator_runs.py` (each run's
  arms, attempts, holdouts, slices and reference arm, and `panel.EXTRA`'s keys B4's `tabpfn` runs
  and the confirmatory ones), `tests/test_evaluate_confirmatory_runs.py` (the confirmatory `tabpfn`
  runs' arms and holdouts); outside the gate, `bench/tabsyn/tests/test_fit.py`,
  `bench/cuts/tests/test_fit.py` and `bench/tabpfn/tests/test_predict.py` under
  `make tabsyn-test`, `make cuts-test` and `make tabpfn-test` on a CUDA host

## Reversal Conditions

ReTabSyn's repository gains a licence file and the module `custom_begreat`: it can run as an arm.
Or Prior Labs relicenses the v3.5 checkpoint for commercial use: TabPFN can join the default
panel once a CPU reading runs on this project's Mac. Or a run's own `fits.jsonl` line for holdout
0 of `e12-thin` lands on the other side of `100*s <= 48 h`: the tool's tier changes.

## Related

- [Comparator arms outside the lock](../tooling/out-of-lock-comparator-arms.md)
- [Tree-ensemble comparators](tree-ensemble-comparators.md)
- [TabDDPM baseline](diffusion-baseline.md)
- [Matched knowledge controls](matched-knowledge-controls.md)
- [Classifier panel](classifier-panel.md)
