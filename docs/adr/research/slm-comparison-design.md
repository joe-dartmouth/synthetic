---
status: accepted
topic: research
created: 2026-11-24
updated: 2026-12-18
---
# One serializer and one LoRA recipe fine-tune a language model per arm, scored on P(yes)

## Context

The arms' records are scored by tabular classifiers
([EVIDENCE.md](../../EVIDENCE.md#e6-diabetes-130-subgroup-removal)). Whether the differences
between generators survive in a fine-tuned language model is unknown. A comparison of the arms
through a language model is fair only if every arm shares one serializer, one base model and one
training budget. ADR [`tooling/slm-extra`](../tooling/slm-extra.md) holds the stack and the base
model, OLMo 3 7B, and measures one fine-tune over E6 holdout 0's full training split at 17 to 28
hours on this machine.

The nearest prior study is HARMONIC's LLM Efficacy
([`harmonic-2024`](../../literature.md#tabular-generators)), which fine-tunes a language model on
synthetic records and scores it on the real test set. This design differs in three ways: it
trains on the training split plus an arm's fill, where HARMONIC trains on synthetic records alone;
its budget is fixed in machine time, where HARMONIC's is 5 epochs; and its base model is OLMo 3 7B,
whose training data is published, where HARMONIC's is LLaMA-2-7b-chat.

**Determinism, 2026-11-24.** At commit `4f28c416ffa40d835f904e8683ee4114aae23bd0` (`dirty=false`),
on the Apple M5 Max on AC power under `caffeinate -i -s`, a scratch script called
`bko.slm.train.train` twice at `LORA` (seed 0) on MPS in BF16, each time on a fresh load of the
pinned base model, over the same first 400 rows of E6 holdout 0's `none` training split
(`runs/e6-25`, run `e6-thina`; 27 positive), 100 steps each. The two adapters' tensors were
`torch.equal` throughout (largest absolute difference 0.0), both `adapter_model.safetensors` files
had sha256 `c8085661aebd030009daa1a222412ae83d77435e63a467625ab67c91adc0b4b0`, both final losses
were 0.059293, and P(yes) over the holdout's first 200 test records differed by at most 0.0
(mean 0.0584). Training took 409.7 s and 434.4 s (1.024 and 1.086 s per row). The adapters were
deleted after the comparison.

**Design rule.** The rule a measurement is read under; its terms are choices, not measurements.

- Total time. With `T = 13,856` test records (E6's test split), `N = rho * 55,427` training rows
  per fine-tune, `F` fine-tunes and `H` holdouts:
  `D = H * [F * (N * r_tr + O_tr) + F * (T * r_sc + O_sc) + (T * r_sc0 + O_sc)]`, against
  `0.85 * 86,400 = 73,440` s, one day less a 15% reserve. 55,427 is E6's training split at
  f = 0.985, 54,177 rows (ADR [`tooling/slm-extra`](../tooling/slm-extra.md)), plus the 1,250
  rows a full fill adds to restore the removed cell's size
  ([`research/diabetes-subgroup-removal-design`](diabetes-subgroup-removal-design.md)), the size
  of `real`'s un-ablated split.
- Arms. `F = 8` is `none`, `real`, the candidate, `bko-direct`, `label-bootstrap`, `ctgan`,
  `tabddpm` and `smote`; `F = 6` drops `smote` and `tabddpm`.
- Subsample. A `rho` below 1 keeps every row of the flagged band and sex and the whole fill and
  subsamples the rest by record id, so a fine-tune trains on more than `rho * 55,427` rows.
- Quality probe Q. A fine-tune on one record-keyed 2,000-row subset of `none`'s training set,
  scored on 2,000 test rows, passes when its AUC-PR's bootstrap 0.95 interval lies above the
  rows' prevalence.
- Scoring batch and merge. Per model, the largest batch whose largest change in P(yes) against
  batch 4 unmerged is at most 1e-3, merged if merging stays within that tolerance.
- Order. The rule tries `rho` 1, then 0.5, then 0.25, and at each `F = 8`, then `F = 6`, taking
  the largest model that passes Q with `H >= 10`; if none does, it repeats with `H >= 5`.

**Measurement, 2026-12-05.** At commit `23115c4` (`dirty=false` in every record), on the Apple M5
Max (128 GB) in BF16 on MPS, with transformers 5.24.1, peft 0.22.0, tokenizers 0.23.3 and
accelerate 1.16.0 (`uv.lock` at that commit), short probes ran from 18:14 to 20:38 -0500 and
timed each lever twice. Each rate below is the slower of the two repeats, taken per cell, so one
row's cells can come from different repeats. Every probe started and ended on AC power at memory
pressure level 1, with no thermal or performance warning recorded; swap in use read 1654.38M to
15232.12M (`vm.swapusage`). The probes ran without `caffeinate`. Instead, each timed window
compared its wall-clock time with `perf_counter`, with 2 s of slack, and would have repeated on a
mismatch; the check held on the first attempt of every timing. Every timing was taken beside
another run's 18 CPU workers, whose synthesizers run on the CPU (`bko.baselines.synthesizers`
builds them with `enable_gpu=False`, `bko.baselines.diffusion` fits under
`torch.device("cpu")`); the record holds no GPU reading. The 1-minute load average from
`uptime`, read before and after each probe, ranged from 42.60 to 190.05.

- Serializer text. V0 is the text Decision 1 describes; V1 states the drug dose legend once,
  before the first drug line, in place of on every drug's line, and keeps every field's name and
  value. Over 2,000 training rows V0 averages 672.29 tokens per row and V1 525.29, fewer on every
  row. The two models below share one tokenizer, so the counts hold for both.
- Rates on V1, in seconds, with the scoring batch Decision 8 takes:

  | Base model | Train per row | Train overhead | Adapter scoring per record | Base scoring per record | Scoring overhead | Peak driver memory |
  |---|---|---|---|---|---|---|
  | OLMo 3 7B | 1.1453 | 34.2 | 0.5678 (batch 4) | 0.3787 (batch 32) | 26.3 | 64.7 GB |
  | `allenai/OLMo-2-0425-1B` at revision `a1847dff35000b4271fa70afc5db10fd29fedbdf` | 0.2424 | 14.2 | 0.0918 (batch 32) | 0.0722 (batch 32) | 13.5 | 19.7 GB |

  OLMo 3 7B's two V1 training repeats read 1.1453 s per row at load averages 102.35 before and
  112.86 after, and 1.0747 s per row at 48.00 and 74.27. On V0, OLMo 3 7B trained at 2.0874 and
  2.4025 s per row (peak 73.3 GB) and OLMo 2 1B at 0.3142 and 0.3149 (peak 20.7 GB).
- Scoring batch and merge. OLMo 3 7B: the adapter at batch 16 and 32 changes P(yes) by 1.28e-3,
  merged by 1.79e-3 at every batch; the base at batch 16 and 32 by 0. OLMo 2 1B: the adapter at
  batch 16 and 32 by 3.26e-4, merged by 1.82e-3; its adapter at batch 32 is slower per record
  than at batch 4 (0.0918 against 0.0847 s). Merging exceeds the tolerance on both models.
- Q. OLMo 2 1B scored AUC-PR 0.0860, interval [0.0724, 0.1054], against prevalence 0.091,
  identical on both repeats, so it fails. Q was not run on OLMo 3 7B, which fits no design at any
  H >= 1, so its result could not change the outcome.
- Gates. `HuggingFaceTB/SmolLM2-360M`'s model card at revision
  `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` (read 2026-12-05) describes some of its training
  data as data "we curated and will release soon", so it fails ADR `tooling/slm-extra`'s
  published-training-data driver and was not probed. OLMo 2 1B's card names OLMo-mix-1124 and
  Dolmino-mix-1124, and its tokenizer gives ` yes` and ` no` one token each (10035 and 912).
- Total time per holdout under the design rule (`H_max` is the most holdouts within 73,440 s).
  At `rho` below 1 each figure is a lower bound, since a fine-tune trains on more than
  `rho * 55,427` rows:

  | F | rho | OLMo 3 7B s | OLMo 2 1B s | OLMo 3 7B `H_max` | OLMo 2 1B `H_max` |
  |---|---|---|---|---|---|
  | 8 | 1 | 576,516 | 118,911 | 0 | 0 |
  | 6 | 1 | 433,706 | 89,437 | 0 | 0 |
  | 8 | 0.5 | 322,605 | 65,161 | 0 | 1 |
  | 6 | 0.5 | 243,272 | 49,124 | 0 | 1 |
  | 8 | 0.25 | 195,649 | 38,286 | 0 | 1 |
  | 6 | 0.25 | 148,056 | 28,968 | 0 | 2 |

  At `F = 6` and `rho = 1`, OLMo 3 7B takes 602.37 h at `H = 5` and OLMo 2 1B 124.22 h. No
  combination reaches `H >= 10` or `H >= 5` for either model.
- Minimum hours, at the cheapest levers (`F = 6`, `rho = 0.25`), lower bounds for the same
  reason:

  | Base model | Per holdout | `H = 5` | `H = 10` |
  |---|---|---|---|
  | OLMo 3 7B | 41.13 h | 205.63 h | 411.27 h |
  | OLMo 2 1B | 8.05 h | 40.23 h | 80.47 h |

- Power limit. The corrected half-width `t(0.975, H-1) * S * sqrt(1/H + n2 / (rho * n1))`, with
  `S = 0.0469`, an assumed standard deviation with no measured source, read with
  `n2 = T = 13,856` and `n1 = 55,427`; this reading of `n1` and `n2` is also an assumption:

  | H | rho 1 | rho 0.5 | rho 0.25 |
  |---|---|---|---|
  | 10 | 0.0628 | 0.0822 | 0.1113 |
  | 5 | 0.0873 | 0.1089 | 0.1426 |

  Every cell exceeds the recall margin of the
  [control reading rule](../../RESEARCH.md#control-reading-rule).

## Decision Drivers

* **Must give every arm the same serializer, base model and recipe**, so an arm difference is the
  records' difference.
* **Must score a probability that `bko.evaluate.utility` reads**, so the language model's measures
  sit beside the tabular classifiers'.
* **Must keep a fitted adapter on this machine**, since it is fitted on patient-derived records.
* **Must fit the whole comparison in under one day of machine time.**

## Decision

1. **Serializer** (`bko.slm.serialize`). One prompt template serves training and scoring: one
   line per feature in the frame's feature order, the feature's description, a colon and its
   value (a coded value as its codebook meaning, a whole value without a decimal point, a
   fractional value at the frame's decimal places), then the frame's question. The answer is
   ` yes` or ` no`, one token each. A training text minus its answer is the scoring prompt.
   For unit `slm-lora-results`, Decision 8's serializer text V1 supersedes this text.
2. **Loss.** The loss falls on the answer token alone, over records of both labels.
3. **Probability.** P(yes) is the softmax over the two answer tokens' logits at the last prompt
   position.
4. **Training set per arm.** The training split plus the arm's stored fill. **Controls:** the base
   model with no fine-tune, `none` (the training split alone) and `real` (the un-ablated split).
   `prior-shift` adds no rows, so it reads `none`'s adapter with the shift's offset and has no
   fine-tune of its own; the base model is scored once per holdout. The test split is scored
   whole, so a run whose experiment decontaminates is refused. A run with a synthetic share is
   refused too: its training split still holds the rows each fill replaces, so the split plus the
   fill would train on both.
5. **LoRA settings** (`bko.slm.train.LORA`). Rank 16, alpha 32, dropout 0.05, every linear
   layer; AdamW at torch's defaults and learning rate 2e-4, linear warmup over 3% of the steps
   then linear decay; micro-batch 4; one epoch; seed 0. `python -m bko.slm score` scores at the
   same batch; for unit `slm-lora-results`, Decision 8's scoring batch per model supersedes it.
6. **Adapter path.** `data/models/slm-adapters/<run-id>/<holdout>-<arm>/`, under the gitignored
   `data/`. An adapter never leaves the machine: one fitted on patient-derived records can
   reproduce training rows. The directory holds the adapter's configuration, its safetensors
   weights and `adapter_meta.json`, which names the run, folder, `rows` store sha256, holdout, arm
   and base revision; scoring refuses a directory holding any other file or a meta that differs
   from its arguments.
7. **Reproducibility.** A fine-tune is reproducible at one seed on this machine: two fits give
   bitwise-equal adapters (Context, Determinism), so one fine-tune per arm and seed stands for
   that arm, and a stored adapter's sha256 can be re-derived by fitting again.
8. **Budget: no measured design fits one day.** Under the rule of Context (Design rule), no
   combination of `F`, `rho` and base model reaches `H >= 10` or `H >= 5` within the budget.
   Context (Measurement) holds each design's time and the minimum hours, which are lower bounds
   at `rho` below 1, since the subsample keeps the whole flagged band and sex and the whole fill.
   OLMo 2 1B fails Q, so it is not chosen even where it fits. E11 waits on the user's decision.
   That decision could change the machine time allowed, the number of holdouts or the base model;
   this record chooses none of them. The choices below hold for any design, and unit
   `slm-lora-results` changes the code where they differ from Decisions 1, 3 and 4 and from
   `python -m bko.slm score`:
   - **Serializer text V1** (Context, Measurement), where Decision 1 describes V0.
   - **Scoring batch per model, unmerged**: the largest batch within the tolerance of Context
     (Design rule), since merging exceeds the tolerance on both models (Context,
     Measurement). OLMo 3 7B scores adapters at batch 4 and the base model at batch 32; OLMo 2 1B
     scores both at batch 32, though its adapters score slower per record there than at batch 4
     (Context, Measurement), which leaves the outcome unchanged because OLMo 2 1B fails Q.
   - **`prior-shift` reads `none`'s adapter**, and the base model is scored once per holdout
     (Decision 4).
   - **One seed**, seed 0 (Decision 5).

## Rationale

One template for both passes means the scoring prompt is exactly the prefix the model was trained
to complete, so the answer position is the same in both. Loss on the answer alone trains the
classifier and not a model of the records' text. Reading two logits rather than the whole
vocabulary gives a probability that sums to one over the two answers, so it feeds the cutoff and
the Brier score as a tabular classifier's does. Adding the fill to the training split matches how
the arms are scored by the tabular classifiers, so the two readings compare.

## Consequences

**Gained**: a language-model reading of each arm on the same footing as the tabular classifiers;
an adapter path that keeps fitted weights out of the repository and off the network.
**Accepted**: no measured design fits the one-day budget, so E11 waits on the user's decision
(Decision 8); under Context's reading of the power limit, every cell of its grid (`H` 5 and 10,
`rho` 1, 0.5 and 0.25) has a half-width above the recall margin of the
[control reading rule](../../RESEARCH.md#control-reading-rule), so the `equivalent` branch is out
of reach and a reading would be descriptive; P(yes) ignores probability mass on other tokens.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| The full-split design, eight fine-tunes per holdout | 6 to 10 days of machine time per holdout | 2026-11-24 |
| Placing the trainer in `bko.evaluate` | `bko.evaluate` imports the `eval` extra only; the trainer brings its own extra and stage | 2026-11-24 |
| P(yes) over the full vocabulary | Mass on tokens other than the two answers would leave the two probabilities summing below one | 2026-11-24 |
| A `Source` pin per weight file | A base model is a set of files at one revision; one pin of the set keeps the revision and the files together | 2026-11-24 |
| E6's 100 holdouts | No design fits 5 holdouts in one day (Context, Measurement), so 100 cannot | 2026-12-05 |
| A second seed | Doubles the fine-tunes (Context, Measurement), where one seed fits no design; a fine-tune is bitwise reproducible at one seed (Decision 7) | 2026-12-05 |
| E18's share mixes in E11 | A mix trains each fine-tune on the training split's size, `rho = 1`'s rows less the fill's (Context, Design rule), and no design near `rho = 1` fits (Context, Measurement); and `bko.slm` refuses a synthetic-share run | 2026-12-05 |
| OLMo 3 7B at any `F` and `rho` | No combination fits one holdout in the budget (Context, Measurement) | 2026-12-05 |
| OLMo 2 1B | Fails Q (Context, Measurement); where it fits, too few holdouts for the rule | 2026-12-05 |
| SmolLM2-360M | Fails ADR `tooling/slm-extra`'s published-training-data driver (Context, Measurement); not probed | 2026-12-05 |
| Serializer text V0 for the comparison | More tokens than V1 on every row, with the same fields (Context, Measurement) | 2026-12-05 |
| Merged adapters for scoring | Exceed the scoring tolerance on both models (Context, Measurement) | 2026-12-05 |
| Scoring OLMo 3 7B's adapters at batch 16 or 32 | Exceeds the scoring tolerance (Context, Measurement) | 2026-12-05 |

## Enforcement

- Owner: `docs/adr/tooling/slm-extra.md`
- Pinned by: `tests/test_repo_gate.py`; `tests/test_slm_serialize.py` for the serializer's
  golden prompt and its training text; `tests/test_slm_train.py` for the answer-only loss, the
  two-logit P(yes) at each prompt's last token, the settings reaching the fit, and the adapter's
  safetensors file, and `test_the_comparison_lora_settings_are_pinned` for `LORA`'s values;
  `tests/test_slm_holdout.py` for each arm's training set and the refused decontaminating and
  synthetic-share runs;
  `tests/test_slm_cli.py` for the adapter directory's files and meta
- Code: `src/bko/slm/serialize.py`, `src/bko/slm/train.py`, `src/bko/slm/__main__.py`

## Reversal Conditions

The serializer stops giving ` yes` and ` no` one token each under the base model's tokenizer; or
the user's decision on machine time, holdouts or base model is recorded in Decision 8; or a design
measured under the rule of Context (Design rule) fits within its budget.

## Related

- [The `slm` extra](../tooling/slm-extra.md)
- [Diabetes 130 subgroup removal](diabetes-subgroup-removal-design.md)
- [Classifier panel](classifier-panel.md)
