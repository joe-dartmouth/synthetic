---
status: accepted
topic: research
created: 2026-12-14
updated: 2026-12-14
---
# AugMask, Cai and Ye's temporal method and RoVTL do not run as arms on the development frames

## Context

The paper compares BKO against old and new methods. Three recent works sit nearest its claim:
AugMask ([`kim-2026`](../../literature.md#tabular-generators)), Cai and Ye's method for deep
tabular models under temporal shift ([`cai-2025`](../../literature.md#evaluation-and-failure-modes))
and RoVTL, Hasny et al.'s vision-tabular learner for missing values
([`hasny-2026`](../../literature.md#missing-data-and-imputation)). Each runs as a comparison arm
where its method applies to a development frame: E6's Diabetes 130 frame at both removal
fractions, or E3's Synthea frame at 0.9 (ADR
[`research/diabetes-subgroup-removal-design`](diabetes-subgroup-removal-design.md); `E3` in
`bko.evaluate.named_run`). A removed cell removes training rows; it leaves no entry of a kept
row blank.

## Decision Drivers

* **One test for every work.** A method applies when it produces records or predictions for a
  removed cell of E6's frame at either fraction or of E3's frame at 0.9. A method that addresses
  missing values, not missing cells, runs no arm; its base generator runs as its own arm where
  the comparator set holds it.
* **The reason comes from the primary source.** Each reason rests on what the work's own pages
  say, read 2026-12-14 and registered in [`docs/literature.md`](../../literature.md).
* **A method that addresses missing values, not missing cells, is recorded as such.**
* **No comparator is added to make a work run.** An arm that only re-runs another method is that
  method's arm.

## Decision

1. **The test.** A work applies to a frame when its method, given that frame's retained rows,
   produces records or predictions for the removed cell. A work that applies runs as an arm; a
   work that does not is recorded here with its reason beside each frame. A method that addresses
   missing values, not missing cells, is recorded as such and runs no arm; its base generator
   runs as its own arm where the comparator set holds it.
2. **AugMask addresses missing values.** It is a training framework that lets a diffusion
   generator built for complete rows learn from a table with missing entries: it fills each
   missing entry by conditional stochastic augmentation and supervises denoising on observed
   entries only. Its base generators are TabDDPM, CDTD and TabDiff. TabSyn takes its augmentation
   only, without the masking: the paper's Table 3 lists `+AugMask` rows for TabDDPM, CDTD and
   TabDiff and `+AugFull` rows alone for TVAE, CTGAN, ARF and TabSyn, and its Scope and
   limitations paragraph says "Extending AugMask to latent diffusion pipelines (Zhang et al.,
   2023) is nontrivial", Zhang et al. being TabSyn. The README of the authors' repository
   ([`normal-kim/AugMask`](https://github.com/normal-kim/AugMask/tree/26185e0dfdfb187818bd9493426848fcc5780f9b),
   commit `26185e0`) says "AugMask needs no change to the model itself. This repository applies
   it to three diffusion models", naming TabDDPM, CDTD and TabDiff. On a table with no missing entry, nothing is augmented and
   every entry is supervised, so AugMask is its base generator. Of those, only TabDDPM runs here
   as an arm (`tabddpm` in `bko.baselines.methods`); CDTD and TabDiff are not comparators.
3. **Cai and Ye's method needs a timestamp per record.** It is a training protocol, how a
   temporal dataset is split for training and validation, and a temporal embedding, a
   Fourier-series expansion of a timestamp, for deep tabular predictors. Its setup takes
   instances "each attached with its timestamp" (PMLR PDF, problem setup). Neither frame has one:
   `bko.datasets.diabetes` orders the Diabetes 130 cohort by `encounter_id`, an identifier that
   never enters a record, and the frame holds no date; the Synthea frame is the patients alive on
   one snapshot date (`bko.datasets.synthea`, `load_population`).
4. **RoVTL needs an image per record.** It classifies from an image with any share of tabular
   attributes; its PMLR abstract calls it "a framework designed to handle any level of tabular
   data availability, from 0% to 100%", and every evaluation set is an image set. Neither frame
   has an image.
5. **No arm.** `bko.baselines.methods` gains no `augmask`, `cai` or `hasny` key, and no `RUNS`
   entry names one. AugMask's base generator TabDDPM runs as
   its own arm, `tabddpm`.

| Work | E6's Diabetes 130 frame, both fractions | E3's Synthea frame at 0.9 |
|------|-----------------------------------------|---------------------------|
| AugMask (`kim-2026`) | Addresses missing values; the frame has none (`?` and `None` are states, not blanks), so it is its base generator; TabDDPM runs as `tabddpm` | Addresses missing values; `bko.datasets.synthea`'s `frame_records` returns every column as int64 and holds no blank, so it is its base generator; TabDDPM runs as `tabddpm` |
| Cai and Ye (`cai-2025`) | No timestamp per record | No timestamp per record: one snapshot date |
| RoVTL (`hasny-2026`) | No image per record | No image per record |

## Rationale

A removed cell is absent rows, so a method for missing entries has nothing to fill on either
frame. AugMask still generates records, and on a complete table its training rule reduces to its
backbone's: the augmenter draws no entry and the loss mask covers every coordinate. An AugMask arm
would so be a TabDDPM, CDTD or TabDiff arm under another name. TabDDPM already runs; adding CDTD
or TabDiff would be a new comparator chosen for a reason the paper does not test, which belongs to
the comparator units' selection, not to this record. Removing entries to give AugMask work would
change both frames and every run that reads them.

Cai and Ye's embedding and split read the time each instance was collected. `encounter_id` orders
encounters but is not a time, and the Diabetes 130 cohort keeps one encounter per patient, so
there is no sequence to split on. A Synthea patient's condition onsets have dates, but a record
is a patient at one snapshot date, so the records share one time.

RoVTL's encoder reads an image for every instance; its tabular branch is optional, its image
branch is not.

## Consequences

**Gained**: the paper names each recent work and says why it is not an arm, with the source's
own words; the comparator set stays the one the comparator units select.
**Accepted**: no measurement of AugMask, Cai and Ye or RoVTL on these frames exists; a reader who
wants AugMask's effect reads `tabddpm`, its base generator here; AugMask's CDTD and TabDiff
backbones stay unmeasured.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| An AugMask arm on each frame | With no missing entry it is its base generator; TabDDPM already runs (see Rationale) | 2026-12-14 |
| CDTD and TabDiff as new comparators to cover AugMask's backbones | Adds comparators for a method that does not apply; comparator selection belongs to the comparator units | 2026-12-14 |
| Blanking entries so AugMask has work | Changes both frames and every run that reads them, and tests missing entries, not a removed cell | 2026-12-14 |
| `encounter_id` as Cai and Ye's timestamp | An identifier, not a collection time, and one encounter per patient leaves no sequence | 2026-12-14 |
| Synthea condition onsets as a timestamp per record | A record is a patient on one snapshot date; onsets are fields, not the record's time | 2026-12-14 |
| RoVTL with no image | Its image branch is required; only the tabular share varies | 2026-12-14 |

## Enforcement

- Owner: `src/bko/baselines/methods.py` (no `augmask`, `cai` or `hasny` key)
- Pinned by: nothing -- convention only

## Reversal Conditions

**A development frame gains a timestamp per record**; the check is whether
`bko.datasets.diabetes` or `bko.datasets.synthea` emits a time column in a frame record, and if
so Cai and Ye's method is tested on that frame. **A development frame gains missing entries**;
the check is a blank in a frame record of either loader, and if so AugMask is tested on that
frame. **A development frame gains an image per record**; then RoVTL is tested on it. **CDTD or
TabDiff joins the comparator set**; then AugMask's training rule on a complete table is read
against that comparator's arm.

## Related

- [TabDDPM is an in-repo baseline on the locked torch, at the authors' base configuration with its steps fixed by validation loss](diffusion-baseline.md)
- [The Diabetes 130 subgroup-removal design: the full adult frame, one thinned cell at the prevalence cutoff, every arm](diabetes-subgroup-removal-design.md)
