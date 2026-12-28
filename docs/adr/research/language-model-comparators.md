---
status: accepted
topic: research
created: 2026-12-14
updated: 2027-01-01
---
# GReaT and REaLTabFormer are comparator arms outside the lock, each asked for a stratum through its own conditioning

## Context

The paper's comparator set holds the fine-tuned language-model family beside the CLLM arms, which
prompt a model without fine-tuning it (ADR [`research/cllm-arm-design`](cllm-arm-design.md)). Two
of its methods were read at their sources on 2026-12-14:

- **GReaT** ([`borisov-2023`](../../literature.md#tabular-generators), ICLR 2023). It writes each
  row as `column is value` pairs in a random order and fine-tunes a pretrained language model on
  them. GReaT proper is GPT-2 with 355M parameters, 24 layers and 16 heads (its Table 8); its
  Appendix C fine-tunes it for 85 epochs on Diabetes, 101,766 rows (its Table 7), the row count
  of UCI Diabetes 130, with AdamW at learning rate 5e-5, a batch size it varies from 8 to 124 with
  GPU memory, and sampling temperature 0.7, on two NVIDIA 2080RTX GPUs with 12 GB each. Its
  Table 6 reports GReaT's fine-tuning time as 9:10 h and the sampling of 1000 rows as 17 sec,
  names no dataset, and gives two epoch counts: its caption says 100 epochs and the text beside it
  200. The PyPI release `be-great==0.0.14` (MIT) fine-tunes through the Hugging Face Trainer, whose
  default saves a checkpoint every 500 steps and seeds itself with 42; its `great_sample` continues
  one text prompt per row, and loads its base model by name with `from_pretrained`. The model
  `openai-community/gpt2-medium` at revision `6dcaa7a952f72f9298047fd5137cd6e4f05f41da`, under the
  MIT licence its model card gives, holds `model.safetensors`, 1,519,984,962 bytes, sha256
  `fc5a354a19255ad494f3d71549390baca1ccf61d1d822b9408971705c687c9cd`, beside the six small files
  its load reads, each size and sha256 recomputed from the revision's bytes on 2026-12-14.
- **REaLTabFormer** ([`solatorio-2023`](../../literature.md#tabular-generators), arXiv 2023). Its
  non-relational model is a GPT-2 with 768-dimensional embeddings, 6 layers and 12 heads over a
  vocabulary of each column's values, trained from scratch; training stops early by a statistic
  over distances to closest records, comparing synthetic rows with training rows against rows held
  out of the same training data. It reports no training time. The PyPI release
  `realtabformer==0.2.4` (MIT) matches `worldbank/REaLTabFormer` at its tag `v0.2.4`, commit
  `73f239643f9ea5abc877f685ce927e986302ac2d`, in every file of its sdist and wheel but an empty
  `rtf_tokenizer.py` no module imports. Its defaults train up to 1000 epochs at batch 8 and run
  the critic every 5 epochs, stopping after 2 rounds past its threshold; with `train_size=1`, its
  default, no row is held out. Its `sample(seed_input=...)` conditions on a prefix of the
  training frame's columns. Three defects of the release meet this project's environment: its
  training arguments pass `overwrite_output_dir`, which transformers 5 no longer takes; its
  `fit` passes `**gen_kwargs` with `gen_kwargs` defaulting to None, which raises; and its seed
  encoding zero-fills each column's index to the digits of the seed's own column count, so on a
  frame of ten columns or more a seed of fewer encodes under other column names, every one an
  unknown token.

Neither joins the lock (ADR
[`tooling/out-of-lock-comparator-arms`](../tooling/out-of-lock-comparator-arms.md), Ruled Out).
Each runs on CUDA, which this project's Mac lacks; the second and third machines, each Linux on
aarch64 with an NVIDIA GB10, run them.

**Pilot measurements.** The tier rule of ADR
[`research/tree-ensemble-comparators`](tree-ensemble-comparators.md), Decision 7, reads each
tool's seconds `s`, the pilot's elapsed seconds, on E6 thin holdout 0 (`e12-thin`): each pilot
started its `bench/<tool>/fit.py` through the runner on holdout 0's 54,177 retained rows, for a
quota of 1,250 in `6-7/male/1`. The script that drove the pilots is not in the repository. They
ran on 2026-12-15 on a second machine, Linux on aarch64 with an NVIDIA GB10 (driver 580.196.07,
CUDA 13.0, 20 cores, 121 GB of memory), each environment's torch the build `2.14.1+cu130`, at the
branch's commit `5913731`, kept at `refs/pull/182/head` after its squash merge, one pilot at a
time, each fit capped at 7200 s. The environments' builds and bench tests passed there first:
each test of `make great-test` passed, once GReaT's model load
set `use_kernels=False` (without it, transformers 5 asked the hub for a GELU kernel and the fit
failed: "ValueError: Version 2 of 'kernels-community/activation' is not available in the local
cache and Hugging Face Hub is in offline mode.") and its test fine-tuned for ten epochs (at one,
GPT-2 medium wrote no row that parsed), and each test of `make realtabformer-test` passed. Each
tool's
`test_the_same_seed_gives_equal_rows_on_this_device` passed on the bench fixture. Peer load is the
load average and another project's GPU process, with the GPU's utilisation, when each pilot
started:

| Tool | Frame | Peer load | Fit seconds | Elapsed seconds | Result | Paper's figure | Tier |
|---|---|---|---|---|---|---|---|
| `great` | `e12-thin` | 1.31, 1.81, 1.99; 22,409 MiB, 96 % | over 2 h | 7204.4 | capped at training step 1350 of 143,990, epoch 0.59 of 85 | 9:10 h (Table 6) | 10 holdouts, 2 slices (Decision 6) |
| `realtabformer` | `e12-thin` | 2.00, 2.02, 2.03; 22,409 MiB, 96 % | over 2 h | 7202.6 | capped after 10 epochs and the critic round at epoch 5, in the critic's draw at epoch 10 | none reported | 10 holdouts, 2 slices (Decision 6) |

GReaT's tool log's last training line reads step 1350 of 143,990 at 1:59:35; at that rate, about
5.3 s a step, its 85 epochs would take about 765,000 s at this load; the quiet-machine rate sets
its ceiling (Decision 6).
REaLTabFormer's critic round at epoch 5 read a validation sensitivity of 0.0036 against its
threshold of 0.0021. Each capped fit's runner stopped it with a tool error (exit 3). Neither
tool's `e13-controls` pilot ran, since its E6 thin fit did not finish. Each tool's tier holds on
all of its frames, since the rule reads the E6 thin pilot alone. No frame is recorded
unsupported for either.

The scripts the pilots ran differ from the branch's in what they write to stderr, where they keep
shared code, and precision: the branch turns TF32 on for both tools and trains GReaT under bf16
autocast and `torch.compile` (Decision 7), which changes the numbers each fit computes, and
GReaT generates each prompt's rows together (Decision 4), which draws other rows for one seed;
nothing else of a fit or draw of a valid input changes. Each script's `--probe` answers through
`bench/common/fit_script.py`'s `cuda_seen`, which writes why torch sees no CUDA device; each passes
NumPy to `deterministic`, which seeds the same generators it seeded through its own import; each
writes its progress lines through `progress`, as the same `<tool>: <line>` stderr line; and
`driver` writes why `nvidia-smi` could not be read.

**Idle-GPU measurements.** Each pilot shared the GPU with another project's process at 96 %
utilisation, and that sharing was the main slowdown. On the same second machine with nothing
else on the GPU, each fit started as the runner starts it on holdout 0's `e12-thin` training
split, GReaT ran 2.328 s a step in float32 against the pilot's 5.3, and REaLTabFormer 0.075 s a
training step against the pilot's 0.194, 2.3 and 2.6 times faster. GReaT's model trained on
`cuda:0` in float32 with `sdpa` attention; every row is 255 tokens, so padding wastes none, and
its 85 epochs are 143,990 steps. Its rates by setting, each a steady state over at least 60 steps:

| Setting | s/step | Peak memory | 85 epochs |
|---|---|---|---|
| float32, deterministic algorithms | 2.328 | 30.4 GB | 93.1 h |
| TF32 | 1.660 | 30.4 GB | 66.4 h |
| TF32 and bf16 autocast | 1.489 | 25.7 GB | 59.6 h |
| `torch.compile`, TF32 and bf16 autocast | 0.589 | 18.1 GB | 23.6 h |

Eight threads in place of one changed either tool's rate by under 3 %, and deterministic algorithms cost
GReaT 3 % and REaLTabFormer 4 %. REaLTabFormer already trains under fp16 autocast on CUDA, the
package's default there, so bf16 is not a separate setting for it. Neither tier changes: Decision
6's rule reads the pilot, a capped pilot is in the 10-holdout tier, and GReaT's 23.6 h a fit is
still past `100*s <= 48 h`.

**Quiet-machine measurements.** Each tool's fit ceiling reads the pilots of 2026-12-21 on the
second machine, under the conditions ADR
[`research/tree-ensemble-comparators`](tree-ensemble-comparators.md), Context, gives them, each
fit run as the runner runs it on holdout 0's training split:

| Tool | Frame | Measured | Projected fit | Draw |
|---|---|---|---|---|
| `great` | `e12-empty` | 0.602 s a step, GPU 92 % busy | 86,630 s, 24.1 h, at 143,905 steps | not measured; about 160 s by Decision 1's rate |
| `great` | `e12-thin` | no pilot; `e12-empty`'s rate on the same frame | 86,680 s, 24.1 h, at 143,990 steps | not measured; about 160 s by Decision 1's rate |
| `great` | `e13-controls` | one whole fit, 2,040 steps at 0.219 s a step | 508.1 s | 14.1 s, 15 kept of 15 |
| `realtabformer` | `e12-empty` | one whole fit, stopped by its critic after epoch 25: 127.1 s an epoch, a critic round about 101 s, its threshold bootstrap 212 s | 3,861.9 s, 1.07 h; 147,500 s, 41.0 h, at 1000 epochs if a seed's critic never stops it | 4.7 s, 1,269 kept of 1,270 |
| `realtabformer` | `e12-thin` | no pilot | from 1.07 h, if its critic stops it as on `e12-empty`, to 41.0 h at 1000 epochs | not measured |
| `realtabformer` | `e13-controls` | one whole fit, stopped by its critic | 118.7 s | 2.3 s, 15 kept of 15 |

On one GPU beside CuTS, GReaT's step ran 1.42 times its rate alone and REaLTabFormer's 1.73
times. Beside one ForestDiffusion fit on the same machine's CPU, REaLTabFormer's training step ran
1.73 times its rate alone and its threshold bootstrap 1.22 times. No load ratio was read for
GReaT.

## Decision Drivers

* **Must run each published method as its authors configured it**, with no tuning of ours and no
  cut of base model or epochs for cost.
* **Must keep test outcomes out of model selection and preprocessing.**
* **Must load only pinned weights**, from local files, with no request to a model hub.
* **Must ask each tool for a stratum in the strongest form its public API offers.**
* **Must record each fit's provenance**, training time and compute included, beside the training
  time the primary source reports.

## Decision

We will run **`great` and `realtabformer` as comparator arms outside the lock** under ADR
[`tooling/out-of-lock-comparator-arms`](../tooling/out-of-lock-comparator-arms.md), with
`Method.GREAT` and `Method.REALTABFORMER` and their `BenchSpec` in `bko.baselines.bench_spec`, on
E6's Diabetes 130 frame at both removal fractions and E3's Synthea frame at 0.9, each trained on
the retained rows of its cell removal alone:

1. **GReaT** as `be-great==0.0.14` on GPT-2 medium, the paper's GReaT, from
   `bko.baselines.bench_weights.GPT2_MEDIUM`: the seven files its load reads, each a `Source` at
   revision `6dcaa7a952f72f9298047fd5137cd6e4f05f41da`, fetched and verified by size and sha256
   into `data/` by the parent and passed as local paths. `bench/great/fit.py` links them into one
   model directory and loads the tokenizer and model from it with `local_files_only=True`, the
   model with `use_safetensors=True` and `use_kernels=False`, so GPT-2 keeps its own layers
   where transformers 5 would swap its activation for a kernel fetched from the hub. It fine-tunes
   at the paper's Diabetes settings, written into the spec: `epochs` 85, `learning_rate` 5e-5
   and `temperature` 0.7, with `batch_size` 32, within the paper's range, which gives no batch
   size per dataset. It passes no `eval_data`. Device
   `cuda`, draw timeout 14400 s, at most 200,000 rows asked per fill. The timeout holds at the
   measured draw rate: on the second machine with nothing else on the GPU, a fit of one epoch at
   the spec's other settings (bf16, TF32, `torch.compile`) on `e12-thin` holdout 0 filled its
   quota of 1,250 in `6-7/male/1` in two draws, 1,252 rows asked in 159.6 s, 0.1274 s an asked
   row, 2 dropped, so 14,400 s holds about 113,000 rows. One draw asks for a stratum's remaining
   quota, and at `expected-size` the largest of B5's runs on holdouts 0 to 9 is 1,242 rows (the
   empty Diabetes frame's `6-7/male/1`; the thinned frame 1,223, Synthea 174, each the same on
   every holdout by E23's `quota-rule` lines), under 1.1 % of that.
2. **REaLTabFormer** as `realtabformer==0.2.4`, trained from scratch, so it loads no weights, at
   its defaults written into the spec: `epochs` 1000, `batch_size` 8, `n_critic` 5 and
   `n_critic_stop` 2, with `train_size=1`, so the critic draws from the model and compares it with
   training rows alone. Its environment pins `transformers<5`. `bench/realtabformer/fit.py` passes
   each coded column as its codes as strings, so the package treats them as categories, and maps
   them back after each draw. Device `cuda`, draw timeout 7200 s, at most `MAX_DRAWN_ROWS` rows
   asked per fill.
3. **Departures from each release's defaults, none changing a weight.** Both Trainers take the
   arm's seed rather than their default of 42, so each holdout's seed reaches the fit. GReaT's
   saves no checkpoint (`save_strategy="no"`): at its default, 85 epochs over E6's retained rows
   would write a checkpoint of GPT-2 medium every 500 steps. REaLTabFormer's periodic full saves
   are off (`save_full_every_epoch=0`), every directory it writes is under the fit's work
   directory, its `fit` gets `gen_kwargs={}`, and its sampler's `process_data` is replaced by
   `widened`, which pads a seed with empty columns to the frame's width before the package's own
   encoding and drops them after, so each seed column is encoded as the training frame encodes it.
   Each provenance file's `implementation` names the fit's own steps.
4. **Conditioning.** Each tool is asked for each stratum through its own conditioning call. GReaT
   gets one prompt per asked row, as `great_sample` takes them, naming each field the stratum's
   `given` holds as its training text does, `column is value` joined by `, `, ending in `,` so the
   last value is whole; each distinct prompt's rows are generated together, 100 at a time, by
   the sampling call `great_sample` makes once per prompt, and decoded by GReaT's own parser. REaLTabFormer's training frame puts the `given` fields first, in their order, since it
   conditions on a prefix, and each asked row's prefix is passed as `seed_input`, one `sample` call
   per distinct prefix. In both, a coded condition's value is its code, and a band's value, or a
   code set's, is drawn among the training values the condition admits by their training
   frequency, from one generator seeded with the arm's seed; a condition that admits no training
   value gives no prompt and no row. Every returned row is keyed in the lock and kept only if it
   is in the stratum.
5. **Unreadable rows are dropped and counted.** A row that does not parse, holds a missing value,
   or holds a code outside its column's codes is dropped before the drawn file is written, and the
   count goes into the `drawn` event as `dropped`, as ADR
   [`tooling/out-of-lock-comparator-arms`](../tooling/out-of-lock-comparator-arms.md) defines it;
   each script writes one stderr line per draw with the rows asked, never asked for want of a
   prompt or prefix, generated, parsed, outside the codes, written and clipped. GReaT generates up
   to the longest training record's tokens plus one per column. A REaLTabFormer prefix whose
   batches all come back invalid gives no row.
6. **No tuning, and the tier rule.** Each tool runs at the configuration above, with no search and
   no test split read. Holdouts follow the tier rule of ADR
   [`research/tree-ensemble-comparators`](tree-ensemble-comparators.md), Decision 7, from each
   tool's pilot, with `attempts=1` and its own fit ceiling under that Decision's rule: `great`
   176400 s, from its 24.1 h fit, and `realtabformer` 295200 s, from its 41.0 h fit at 1000
   epochs, the longest its critic allows (Quiet-machine measurements). A fit past its ceiling,
   or a draw past its timeout, is recorded did-not-finish at the authors' settings on that frame
   under the same rule. By the pilots, both take
   holdouts 0 to 9, as `bko.evaluate.runs_comparators.COMPARATOR_RUNS` registers them:
   `b5-great-thin`, `b5-great-empty` and `b5-great-synthea`, and `b5-realtabformer-thin`,
   `b5-realtabformer-empty` and `b5-realtabformer-synthea`, with `bko-direct` as their privacy
   reference arm, each with the arms, candidate `bko-direct-2` and quota rule `expected-size` of
   ADR [`research/tree-ensemble-comparators`](tree-ensemble-comparators.md), Decision 6, for the
   reasons its Rationale gives. `b5-great-thin` runs on the second machine, after CuTS; the other
   five B5 families run on the third. Each is cut into 2 slices rather than the rule's 5:
   `<run>a`, holdouts 0 to 4,
   and `<run>b`, holdouts 5 to 9. Slice `a` of `empty` and `synthea` is read first, as an
   interim reading with no verdict, and `thin` and every slice `b` follow; `merge` joins a run's
   two slices into its whole run, whose readings replace the interim ones. Both slices of a run run
   on one machine; ADR [`tooling/run-queue`](../tooling/run-queue.md) holds what `merge` asks of two
   slices. The confirmatory runs take both tools at the same tier and slices, at full removal alone
   ([`docs/RESEARCH.md`](../../RESEARCH.md#confirmatory-registration)), and their registration waits
   for no B5 reading.
7. **Environments, device and precision.** Each is uv's managed Python 3.12 from a hashed
   `requirements.txt` pinning `torch==2.14.1`. Each fit seeds torch, NumPy and `random`, turns
   deterministic algorithms on and cuDNN's benchmark off, turns TF32 on for matrix products and
   cuDNN, and records the GPU, driver, CUDA and torch versions in its provenance; GReaT's record
   names each weights file's revision and sha256. GReaT's Trainer also takes `bf16=True` and
   `torch_compile=True`: it trains under bf16 autocast with float32 weights, and compiles the
   model with inductor, which builds against Python's headers, so its environment is uv's managed
   Python rather than a host's. This departs from the paper, which trained in float32; the model,
   text, epochs, batch size and learning rate stay the paper's. REaLTabFormer keeps its package's
   own fp16 autocast on CUDA.
8. **Readings.** Removed-cell recall from `score` (prediction) and, read separately, `truth`'s
   fidelity measures over the removed cell (correlation fidelity), each contrast with its own n
   and interval, with `privacy`
   ([`docs/EVIDENCE.md`](../../EVIDENCE.md#b5-language-model-generators-on-the-diabetes-130-and-synthea-removals)).
   Each fit's training seconds are read beside the figure its paper reports: GReaT's 9:10 h, and
   none for REaLTabFormer.

## Rationale

The paper's GReaT is GPT-2 medium at its Diabetes epochs, so a smaller base model or fewer epochs
would compare against a method the paper does not report; the training cost is what the family
costs, and is measured. Pinning each loaded file at a revision, safetensors only, and loading from
local paths keeps the weights' bytes fixed and runs no pickle. The Trainer's seed, its saving and
REaLTabFormer's full saves change where bytes go and which seed the arm's holdout passes, not the
training a fit runs; the three REaLTabFormer defects stop its published defaults from running at
all here, and each fix makes the package do what its own documentation says. GReaT's bf16
autocast, TF32 and compilation change precision and kernels, not the method: the base model, its
text, epochs, batch size and learning rate stay the paper's, and the weights stay float32. In
float32 a fit takes 93.1 h on an idle GB10, so 10 holdouts on each of three frames would hold
one GPU for about 116 days; compiled under bf16 and TF32, about 30 days.
Compilation is kept only because one seed still gives one set of bytes under it: `make great-test`'s
`test_the_same_seed_gives_equal_rows_on_this_device` compares two fits, each compiling cold in
its own work directory, and asserts that torch compiled at least one graph, which each fit's
provenance `settings` record as `compiled_graphs` and its log as `fitted; torch compiled N
graphs`. Conditioning through
each tool's own call is the strongest form of each baseline: GReaT's paper samples by
preconditioning on feature values, and REaLTabFormer's `seed_input` is its documented
conditional call. A band is a range, while both tools take a value, so a value the training data
holds, drawn by its frequency, asks for the band without inventing a value the tool never read.
Dropping and counting unreadable rows keeps the output contract, which refuses a missing value or
a code outside the codebook, from ending a fill over rows the tool itself failed to write, and the
count shows how often it fails.

GReaT's thirty fits take about 30 days, and REaLTabFormer's, which its capped pilot bounds only
from below, may take longer; both outlast the comparators' first reading, so each B5 run is cut into two slices of
five. Slice `a` of `empty` and `synthea` is ten fits of each tool: `empty` is the cell with no
support, the case the study asks about, and `synthea` is the second domain, while `thin` repeats
`empty`'s frame at a partial removal and slice `b` narrows each interval. Two slices of five keep
the whole registered run, so the rest adds holdouts to the same runs rather than new ones. The
slice-`a` readings are interim, with no verdict, as no criterion applies to B5; the merged
runs' readings replace them, so reading `a` first stops nothing early.

## Consequences

**Gained**: the fine-tuned language-model family beside `bko-direct` and `bko-direct-2` on E6 and
E3, GReaT at the
paper's scale, with each fit's training time beside the paper's figure and each draw's dropped
count in the log. **Accepted**: every run of these tools needs a CUDA machine, the second or the
third. GReaT's draw
time still grows with its rows, a batch of one prompt's rows at a time; a fill that reaches its
row limit first is a shortfall, recorded. REaLTabFormer's environment carries an older
transformers than GReaT's. The prefix values of a band are drawn from its training marginal, not
from the joint with the stratum's other fields.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| These tools in the lock | ADR `tooling/out-of-lock-comparator-arms`, Ruled Out | 2026-12-14 |
| Each B5 run in the tier rule's 5 slices of two holdouts | Thirty fits a tool on one GPU outlast the comparators' first reading, and 5 slices give no subset of whole slices that covers holdouts 0 to 4 | 2026-12-16 |
| One shared 7-day fit ceiling, 604,800 s, for every tool | ADR `research/tree-ensemble-comparators`, Ruled Out | 2026-12-21 |
| GReaT in float32, as the paper trained it | 93.1 h a fit on an idle GB10 against 23.6 h compiled under bf16 and TF32, for a precision change that leaves the method the paper's | 2026-12-15 |
| GReaT under TF32 and bf16 without `torch.compile` | 59.6 h a fit, against 23.6 h compiled, and one seed gives one set of bytes under compilation (Rationale) | 2026-12-15 |
| DistilGPT-2 as GReaT's base model, or fewer epochs | Distill-GReaT is the paper's smaller variant, not GReaT; a cut for cost compares against an unreported method | 2026-12-14 |
| GReaT's `great_sample` as published, one `generate` call per prompt | Each row is sampled the same way when one prompt's rows are generated together, and one call a row leaves the GPU idle between calls | 2026-12-15 |
| GReaT's guided `sample(conditions=...)` | It enumerates a column's valid values from its own statistics and constrains each token; `great_sample`'s prompt is the paper's preconditioning | 2026-12-14 |
| Unconditioned draws kept by rejection | Weaker than each tool's own conditioning (Rationale) | 2026-12-14 |
| A held-out evaluation split for either tool | Reads rows the fit would otherwise train on, and GReaT's live evaluation is a quality display, not a selection | 2026-12-14 |
| Patching REaLTabFormer to run under transformers 5 | A pin on its environment leaves its code as published | 2026-12-14 |
| A band's midpoint as its prompt value | A value the training data may not hold; a training value drawn by frequency stays in what the tool read | 2026-12-14 |

## Enforcement

- Owner: `src/bko/evaluate/runs_comparators.py` (`GENERATORS`, B5's holdouts and slices),
  `src/bko/baselines/bench_spec.py` (`BENCH`), `src/bko/baselines/bench_weights.py`
  (`GPT2_MEDIUM`), `src/bko/baselines/bench_given.py` (`given_fields`), `bench/great/fit.py`,
  `bench/realtabformer/fit.py`
- Pinned by: `tests/test_evaluate_comparator_runs.py` (B5's runs, slices and slice holdouts),
  `tests/test_baselines_methods.py` (each tool's spec, and GReaT the one tool with
  weights), `tests/test_baselines_bench_weights.py` (GPT-2 medium's seven files at one revision,
  each size and sha256), `tests/test_baselines_bench_given.py` (the `given` fields in order),
  `tests/test_bench_session.py` (a draw's `dropped` in its event),
  `tests/test_baselines_bench_records.py` (each draw's `dropped` logged),
  `tests/test_repo_gate_bench.py` (each tool's files, Make pair and `ruff.toml` entry),
  `tests/test_bench_fit_scripts.py` (GReaT's Trainer arguments, load flags, model directory,
  prompts and batched generation; REaLTabFormer's column order, seed encoding and empty-sample
  fallback; the shared row filter, draw counts and given values; TF32 in `deterministic`); outside
  the gate, `bench/great/tests/test_fit.py` and `bench/realtabformer/tests/test_fit.py` under
  `make great-test` and `make realtabformer-test` on a CUDA host

## Reversal Conditions

A release of REaLTabFormer runs under transformers 5 and encodes a seed under the training
frame's column names: its pin and `widened` go. Or a run's own `fits.jsonl` line for holdout 0 of
`e12-thin` lands on the other side of `100*s <= 48 h`: the tool's tier changes. Or GReaT's fills
fall short on most strata at the generation length chosen here: the length is revisited with the
pilot's dropped counts. Or two fits of one seed under `torch.compile` give different bytes on
one device: GReaT drops compilation and keeps bf16 and TF32. Or slice `a`'s fits show both
tools' remaining fits finishing before B4 and B6 are read: B5 is read whole, and its slice-`a`
readings are not recorded on their own.

## Related

- [Comparator arms outside the lock](../tooling/out-of-lock-comparator-arms.md)
- [Tree-ensemble comparators](tree-ensemble-comparators.md)
- [Modern comparators](modern-comparators.md)
- [CLLM arm design](cllm-arm-design.md)
