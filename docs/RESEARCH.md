# Research plan

Sources: the team's proposal 2-pager (sections 1 to 6) and research brief (TL;DR, A1, B5, D10, D11, F15), both kept outside the repository, of which this document is the plan of record; Santos et al. [`santos-2024`][santos-2024]; facts verified outside those sources (pybkb, synthcity resolution); for [section 10](#10-related-work), the works in [literature.md](literature.md#ontologies-reasoners-and-knowledge-graphs), each entry saying how far it was read; for [section 11](#11-direct-method-study), the works its published comparisons cite and the identification and information-theory works its [Support deficiency](#support-deficiency) subsection cites, each entry in [literature.md](literature.md) saying how far it was read.

This is the plan of record. The 2-pager governs; the brief is background, explained in
[BACKGROUND.md](BACKGROUND.md). [Section 9](#9-source-reconciliation) records each point where the
two disagree and which one governs. The pipeline and its packages are in
[ARCHITECTURE.md](ARCHITECTURE.md), the dates in [ROADMAP.md](ROADMAP.md), and results in
[EVIDENCE.md](EVIDENCE.md).

## 1. Problem and organizational context

Clinical machine-learning systems fail at long-tail populations. A disease-detection model receives
thousands of records for common presentations and almost none for rare subtypes or underserved
subgroups, and the result is costly missed diagnoses.

The existing paths to more data are slow or lossy:

- Data-use agreements take weeks.
- HIPAA Safe Harbor strips the quasi-identifiers that make rare cases findable.
- SMOTE only interpolates between existing examples.

Commercial synthetic-data platforms (the 2-pager names Gretel, MDClone and MOSTLY AI) optimize for
statistical fidelity to the distribution they are given. When that distribution is incomplete,
fidelity reproduces the very gaps that cause the failure. [MARKET.md](MARKET.md) holds the vendor
facts.

The project builds the platform around knowledge instead, using Bayesian Knowledge-driven
Ontologies (BKOs), developed at Dartmouth's Thayer School of Engineering by Santos, Jurmain and
Ragazzi [`santos-2024`][santos-2024]. A BKO integrates description logic with Bayesian Knowledge
Bases (BKBs), and in contrast to a Bayesian network it treats incompleteness as a property of the
representation. [BACKGROUND.md](BACKGROUND.md#bayesian-knowledge-driven-ontologies) explains both.

## 2. Intended users and evaluation setting

The primary users are machine-learning engineers or clinical data scientists at a digital-health
startup or an academic laboratory. Clinicians are secondary users.

The initial evaluation setting is heart-disease prediction on the UCI Heart Disease dataset:

- **Task**: predict the presence of heart disease.
- **Underrepresentation**: fewer than 20 training records per age–sex subgroup-label combination.
- **Status of that threshold**: a prototype convenience criterion. It does not claim to define
  clinical rarity.

The archive's site, the label coding, the age bands, the handling of missing values and the
train/test split are set by ADR
[`research/uci-evaluation-frame`](adr/research/uci-evaluation-frame.md); `bko.datasets` holds the
values, and an experiment's configuration may fix other split seeds.

A complementary Synthea experiment assesses gap detection by deliberately ablating selected cases
from the generated population, which gives the detector a known set of removed cases to find.
ADR [`research/synthea-ablation-design`](adr/research/synthea-ablation-design.md) fixes how the
population is generated and what a removed case is.

A downstream Synthea experiment runs E1's arms on a frame of that population's patients alive on
the snapshot date and aged 40 and over. In each holdout, 0.9 of one cell's cases leave the training
rows, and the recall each method recovers on that cell's held-out cases measures the augmentation.
That recall is read at scope `flagged-subgroups`: recall counts only cases, and the removed cell's
subgroup is the only flagged one, so it is the recall on the removed cell's test cases; AUC-PR at
that scope covers the subgroup's test records of both labels. It is read with no criterion, each
arm paired in-run against `real`, the un-ablated training split, and `none`, the ablated split
unaugmented. ADR
[`research/synthea-downstream-design`](adr/research/synthea-downstream-design.md) fixes the frame,
the removal and the reference.

The three experiments are register entries
[E1](EVIDENCE.md#e1-uci-heart-disease-augmentation),
[E2](EVIDENCE.md#e2-synthea-gap-detection-ablation) and
[E3](EVIDENCE.md#e3-synthea-downstream-augmentation).

## 3. Approach

The approach has four steps. [ARCHITECTURE.md](ARCHITECTURE.md#pipeline) draws the pipeline and
names the package for each.

### Represent

- Load MONDO and HPO as BKO fragments.
- Add the user's dataset as a second kind of fragment, weighted by observed frequency: one per cell
  and one of every record ([Detect](#detect)).
- Map ontology concepts to dataset fields, starting with the disease label and chest-pain type.
  Document each mapping's source, encoding and limits, with clinician review where available.
- Govern numeric fields by separately specified range constraints.
- Exclude from scope any concept without a defensible corresponding field.

ADR [`research/ontology-mapping-design`](adr/research/ontology-mapping-design.md) sets how the
ontologies are loaded and how the mapping table is sourced, scoped and checked;
`bko.ontology.mapping` holds the rows.

### Detect

Apply the BKO instantiation algorithm to find statements the ontology implies but the data does not
support. Santos et al. state, as their Proposition 5.1.1, that such ungrounded statements
contribute nothing to the model's distribution, so the plan uses them as the formal definition of a
dataset gap rather than a heuristic. The decision and its reversal conditions are in ADR
[research/bko-formal-gap-definition](adr/research/bko-formal-gap-definition.md).

Gaps are read per cell of the evaluation setting. The primary definition grounds each cell's
records as a dataset fragment of their own, at the age-sex-label granularity of
[section 2](#2-intended-users-and-evaluation-setting) (age and sex on Synthea, whose label is the
ablated condition). Two definitions run beside it as ablations: one population-level fragment of
every record, and a frequency-aware score that flags a concept a cell shows credibly less often
than the rest of its label group, a coverage-style score in place of the brief's Dirichlet one (ADR [research/frequency-aware-gap-score](adr/research/frequency-aware-gap-score.md)).
E2 scores all three against its ablation's truth, and E1 runs one BKO arm per definition, judging
only the primary one.

Before gap detection rests on that formalism, `bko.ontology.santos` rebuilds, with `bko.bkb`, the
paper's MONDO/DO fusion example (its section 7), recorded as [R1](EVIDENCE.md#r1-mondo-and-do-fusion-reproduction). The
reproduction holds when `python -m bko.ontology reproduce` reports no `differs` row over the pinned
releases: each of the paper's 11 terms and 17 PTAs is found, its misprints aside; instantiation
from its anchor, as its algorithm states, holds the same 8 PTAs after two passes and all 17 at its
fixpoint; each of its two contradictory inferences has probability 0.33 to two decimals; and its
chain from sciatic neuropathy to inflammatory disease exists in the fused BKB and in neither the
MONDO nor the DO fragment, nor in the whole MONDO release.

### Generate and validate

Generation is guided by the ontology relationships relevant to each gap, and records are generated
through the Anthropic Messages API (2-pager section 4). A second generator draws records from the
fused BKB alone, with no API call: each mapped concept present at its share, field values read
from training records that show the drawn concepts (ADR
[research/bkb-direct-generation](adr/research/bkb-direct-generation.md)); it isolates what the
mapping table and the data's concept shares contribute. No section 4 criterion reads it, and the
direct-method study ([section 11](#11-direct-method-study)) builds its candidate on it. Each candidate
record is validated before augmentation. The validity criterion counts the records that pass the
model's consistency checks, and the completeness criterion counts the detected gaps that close
after fusion ([section 4](#4-success-criteria)). ADR
[research/record-validation-design](adr/research/record-validation-design.md) sets what the
consistency checks are and how a candidate is counted, and ADR
[research/record-generation-design](adr/research/record-generation-design.md) sets what a
generation request carries and how its replies become candidates.

### Two kinds of gap, evaluated separately

Count-based gaps and BKO-detected gaps are evaluated separately. The ADR fixes count-based gaps as
the age–sex subgroup-label combinations under the
[section 2](#2-intended-users-and-evaluation-setting) threshold, kept as the comparison the formal definition
is measured against. BKO-detected gaps are read three ways ([Detect](#detect)), each evaluated
separately from the count-based ones.

## 4. Success criteria

Verbatim from 2-pager section 5:

| Criterion | Statement |
|---|---|
| Primary | "BKO-guided augmentation improves rare-class recall and AUC-PR by at least 10% over an unaugmented baseline, and matches or outperforms CTGAN, TVAE, and SMOTE at equal row counts." |
| Completeness | "At least half the detected gaps close after fusion." |
| Validity | "At least 95% of generated records pass the model's consistency checks." |
| Privacy | "Distance-to-closest-record remains above the real-data baseline." |

The controls and the null-result commitment, also verbatim: "Because evidence on whether generative
augmentation outperforms SMOTE is mixed, no-augmentation and class-weighting controls will be
included, and results will be reported transparently if knowledge guidance provides no benefit."

The comparison set is therefore: no augmentation, class weighting, SMOTE, ADASYN, CTGAN and TVAE
[`xu-2019`][xu-2019]. A result where knowledge guidance gives no benefit is reported, not dropped.
ADR [`research/baseline-augmentation-design`](adr/research/baseline-augmentation-design.md) records
how each method fills a requested quota of rows.

The 2-pager leaves these readings open. Each experiment fixes them in its configuration in
[EVIDENCE.md](EVIDENCE.md) before it runs:

- Whether "at least 10%" is a relative improvement or a difference in percentage points.
- Which class "rare-class recall" measures: the positive label overall, or the label within the
  underrepresented subgroup-label combinations of
  [section 2](#2-intended-users-and-evaluation-setting).
- ADASYN is a baseline in 2-pager section 4 but is not named in the primary criterion.
- 2-pager section 4 joins its four baselines (CTGAN, TVAE, SMOTE, ADASYN) with "or". The plan runs
  all four, and E1's configuration records that choice.
- What "matches or outperforms" counts as a match once results carry intervals.
- Which comparison "real-data baseline" names for distance to closest record
  ([section 5](#5-evaluation-contract)).
- What the completeness criterion counts: which gap definition's (cell, statement) pairs are the
  detected gaps, which generated records join before detection runs again, and whether exactly
  half of them closing meets the criterion.
- What the validity criterion counts: which candidates enter the rate (every one validation sees,
  those a later rule drops and those of refused attempts included), and whether exactly 95% meets
  it.

E1 departs from the primary and privacy criteria as worded; [section 9](#9-source-reconciliation)
records how.

## 5. Evaluation contract

The brief (B5) sorts synthetic-data metrics into three buckets. The plan's criteria draw on two of
them; fidelity is reported, with no pass threshold, for every generator that fills a replica of the
training split's cells. In E1 every row-adding arm fills one
([EVIDENCE.md](EVIDENCE.md#e1-uci-heart-disease-augmentation)).

| Bucket | Metrics the brief lists | Criterion it serves |
|---|---|---|
| Fidelity | Kolmogorov–Smirnov statistic (numerical marginals); Total Variation Distance (categorical); pairwise correlation difference; Hellinger distance; Jensen–Shannon / KL divergence; Wasserstein distance; propensity-score MSE (pMSE, range [0, 0.25)); discriminator/detection AUC (how well a classifier separates real from synthetic; lower is better) | None; reported |
| Utility | Train-on-Synthetic-Test-on-Real (TSTR) against Train-on-Real-Test-on-Real (TRTR); downstream classifier accuracy, AUC and F1. For imbalanced tasks, AUC-PR and macro-F1 rather than accuracy | Primary: rare-class recall and AUC-PR |
| Privacy | Distance to Closest Record (DCR); Nearest-Neighbor Distance Ratio (NNDR); membership-inference risk; differential-privacy guarantees if ambitious (CTAB-GAN+ and DP-SGD support them) | Privacy: DCR above the real-data baseline |

The validity and completeness criteria are not synthetic-data metrics: validity is the pass rate of
the consistency checks, and completeness is the share of detected gaps that close.

**Libraries.** The brief recommends SDMetrics and synthcity as the safest stack, and also lists
SynthEval, TableEvaluator and Anonymeter. The repository uses:

- scikit-learn for utility;
- SDMetrics for fidelity;
- SDMetrics' `calculate_dcr` for distance to closest record, read against the test rows (ADR
  [`research/e1-evaluation-protocol`](adr/research/e1-evaluation-protocol.md)).

synthcity is not a dependency; it does not resolve on this repository's interpreter (ADR
[tooling/python-314-without-synthcity](adr/tooling/python-314-without-synthcity.md)). SynthEval,
TableEvaluator and Anonymeter are not dependencies either. The brief warns that SDMetrics aggregates
metrics into single scores, which limits per-metric comparison, and that SynthEval is more granular.

**Reference point.** The brief offers a colorectal-cancer study [`colorectal-nd`][colorectal-nd],
reporting TSTR/TRTS AUC of 0.99/0.98 and pMSE 0.223, as a benchmark for "what good looks like".

The brief calls this evaluation well standardized and very doable in 10 weeks; it assumed three
students and 10 weeks ([section 8](#8-scope-assessment)).

## 6. Datasets

The plan uses UCI Heart Disease and Synthea, both openly available (2-pager sections 2 and 4), and
UCI Diabetes 130-US Hospitals for subgroup removal on real patients
([below](#limits-of-uci-heart-disease-as-the-evaluation-frame)). The direct-method study
([section 11](#11-direct-method-study)) adds three confirmatory datasets, SUPPORT2, the
PhysioNet/CinC Challenge 2012 set and NHAMCS 2022 ED, as the health family, and ACS PUMS as its own
exploratory family. ADR
[`research/confirmatory-dataset-selection`](adr/research/confirmatory-dataset-selection.md) records
the rule that chose them, the ranking of every candidate, and each one's terms quoted from its
primary page. The rule also chose NHANES, which its count filter then excludes. Two non-health
datasets whose record is not a person, NVD CVE records with the KEV label and the VERIS Community
Database, are each an exploratory family of their own; ADR
[`research/non-health-dataset-selection`](adr/research/non-health-dataset-selection.md) records
their rule, ranking and quoted terms. The other rows are the brief's registry (D10), kept for
reference, and so is each description except those of SUPPORT2, the PhysioNet/CinC Challenge 2012
set, NHAMCS 2022 ED and ACS PUMS, which come from the pages that ADR cites, and those of the two
non-health datasets, which come from the pages the non-health ADR cites.

| Dataset | Access | Description | In the plan |
|---|---|---|---|
| UCI Heart Disease (Cleveland) | Open | Classic 303-record binary/multiclass detection task; naturally small, which suits a low-data story; the evaluation frame is ADR [`research/uci-evaluation-frame`](adr/research/uci-evaluation-frame.md) | Evaluation setting ([section 2](#2-intended-users-and-evaluation-setting)) |
| Pima Indians Diabetes | Open | Classic small imbalanced binary task | No |
| UCI Diabetes 130-US Hospitals | Open, CC BY 4.0 [`clore-2014`][clore-2014]; de-identified under HIPAA [`strack-2014`][strack-2014] | Larger; used in recent synthetic-data audit benchmarks | Subgroup removal on real encounters, E6 ([EVIDENCE.md](EVIDENCE.md#e6-diabetes-130-subgroup-removal)) (below); pinned as `uci-diabetes-130` in `bko.datasets.sources`, its frame in [`DEVELOPMENT.md`](DEVELOPMENT.md#data); the `diabetes-codes` frame keeps each diagnosis code (ADR [`research/diabetes-diagnosis-codes`](adr/research/diabetes-diagnosis-codes.md)); the `diabetes-groups` frame adds three diagnosis groups (ADR [`research/diabetes-groups-frame`](adr/research/diabetes-groups-frame.md)) |
| NHANES August 2021 to August 2023 | Public-use, NCHS terms [`nchs-nd`][nchs-nd]; documentation [`nhanes-2024`][nhanes-2024] | Openly available national survey data | No named run: excluded from the confirmatory set by the count filter of ADR [`research/confirmatory-dataset-selection`](adr/research/confirmatory-dataset-selection.md), Decision 2. Cardiovascular composite label over adults 20 and over, the target of its medical-conditions items; the frame is ADR [`research/nhanes-frame`](adr/research/nhanes-frame.md) |
| SUPPORT2 | Open, Vanderbilt permission line [`vanderbilt-2026`][vanderbilt-2026] | 9,105 seriously ill hospitalized adults with physiology and diagnosis groups | Confirmatory, in-hospital death label ([section 11](#11-direct-method-study)); the frame is ADR [`research/support2-frame`](adr/research/support2-frame.md) |
| PhysioNet/CinC Challenge 2012 | Open, ODC Attribution [`silva-2012a`][silva-2012a] | 12,000 adult ICU stays, first 48 hours [`silva-2012b`][silva-2012b] | Confirmatory, in-hospital death label ([section 11](#11-direct-method-study)); the frame is ADR [`research/physionet2012-frame`](adr/research/physionet2012-frame.md) |
| NHAMCS 2022 ED | Public-use, NCHS terms [`nhamcs-nd`][nhamcs-nd] | 16,025 sampled emergency-department visits with coded diagnoses | Confirmatory, hospital admission label ([section 11](#11-direct-method-study)); the frame is ADR [`research/nhamcs-frame`](adr/research/nhamcs-frame.md) |
| ACS PUMS | Public, Census terms [`acs-nd`][acs-nd] | Census person records with coded occupation | Exploratory non-health family, income label ([section 11](#11-direct-method-study)); the frame is ADR [`research/acs-frame`](adr/research/acs-frame.md) |
| NVD CVE records with the KEV label | Public, NVD API terms [`nvd-nd`][nvd-nd]; KEV under CC0 [`kev-nd`][kev-nd]; CWE royalty-free [`cwe-nd`][cwe-nd] | CVE records with CVSS metrics and CWE weaknesses | Exploratory non-health family, KEV label, cells CVSS base severity by attack vector, CWE as the hierarchy ([section 11](#11-direct-method-study)); the frame is ADR [`research/nvd-frame`](adr/research/nvd-frame.md) |
| VERIS Community Database | Open, CC BY-SA 4.0 [`vcdb-nd`][vcdb-nd] | Publicly reported security incidents coded in VERIS | Exploratory non-health family, breach label, cells NAICS sector by victim size, the VERIS enumerations as the hierarchy ([section 11](#11-direct-method-study)); the frame is ADR [`research/vcdb-frame`](adr/research/vcdb-frame.md) |
| Synthea / SyntheticMass | Open, no restrictions | ~1M synthetic patients, SNOMED-CT/RxNorm/LOINC-coded; models the 10 most common primary-care reasons and 10 highest-morbidity chronic conditions | Gap-detection ablation and downstream augmentation ([section 2](#2-intended-users-and-evaluation-setting)) |
| MIMIC-IV demo, eICU demo | Open; no credentialing or CITI training [`johnson-2023`][johnson-2023] [`johnson-2021`][johnson-2021] | Demo subsets of the credentialed datasets | No: too few records, excluded by ADR [`research/confirmatory-dataset-selection`](adr/research/confirmatory-dataset-selection.md) |
| Full MIMIC-IV, MIMIC-IV-Note, MIMIC-IV-ED | Credentialed, on PhysioNet | Real EHR data | No |

**Synthea's caveats.** Synthea has documented fidelity flaws: per the JAMIA 2018 paper it
"incorrectly generated 20% of patients in the infant age group" and "failed to note diabetes onset
after age 52". The brief therefore treats it as a development and prototyping substrate, not a
gold-standard evaluation set. The plan uses it for the gap-detection ablation and the downstream
experiment, where the ground truth is the set of deliberately removed cases rather than clinical
fidelity. The caveat applies to the downstream experiment's recall: it measures how well a method
recovers Synthea's generated cases, not real patients.

**Credentialed access.** The 2-pager plans no credentialed data. If a member wants real EHR data,
full MIMIC-IV, MIMIC-IV-Note and MIMIC-IV-ED on PhysioNet require:

1. A PhysioNet account.
2. A credentialed-user application, which requires a reference.
3. CITI "Data or Specimens Only Research" training.
4. A signed dataset-specific DUA. Each dataset needs its own.

Approval normally takes a few days to 1–2 weeks, but PhysioNet has warned of delays "up to 45 days"
during high-volume periods. The brief's advice is to build the whole pipeline on open data so the
project never blocks on credentialing, and to start credentialing on day one as a parallel,
non-blocking track.

**Credentialed data stays local.** The pipeline sends each cell's description, each numeric
field's training-split minimum and maximum (age within the cell's band), the 25th, 50th and 75th
percentiles of each numeric field over the same-label records of the other cells (the `summary`
level), that reference group's record count and each mapped concept's share of it in percent (the
`profile` block, which `summary` includes), and ontology guidance to the Anthropic Messages API.
Every run at `SETTINGS`' level, `summary`, sends them. A `bko-skeleton` call also sends each asked
record's drawn concept names: ontology labels drawn at the fused BKB's aggregate shares, never a
record's values. Of the BKO arms, only `bko-direct-perturbed` sends record values, the 19
unmapped fields of rows of open Diabetes 130 data with each count field's training range and the
call's per-field value counts, each a count over a value or range of the cell's label-group
training rows (ADR
[`research/identifier-perturbation`](adr/research/identifier-perturbation.md)); every other BKO
call carries none, but every bound and percentile is a real training value: two per numeric field
leave on each call, three more per field at `summary`. A perturbed call also sends each range's
ends, real label-group training values, up to about 100 ranges per measured field (each range holds
at least 1% of the label group's rows), and a label group under 100 rows can expose a single row's
value. Their exposure grows as the split or a reference group shrinks, since
a group of one record sends that record's values and a split of identical records sends a whole
record. The CLLM arms, a comparison baseline, send training records whole (ADR
[`research/cllm-arm-design`](adr/research/cllm-arm-design.md)). Data held under a DUA must not
reach that API or any other third-party service unless the DUA permits it, bounds and percentiles
included: every Messages arm refuses data whose source's `Agreement` (`bko.datasets.sources`)
records no `sending` permission; check the DUA's current terms before recording one. E3's Synthea
frame sends the same kinds of quantity, but its rows are generated, so none describes a
person ([`DEVELOPMENT.md`](DEVELOPMENT.md#generation), What leaves the machine).
[E26](EVIDENCE.md#e26-confirmatory-removals-on-support2-physionet-2012-and-nhamcs)'s paid `bko` runs
send them for SUPPORT2 and PhysioNet 2012, open data under no agreement; the same list has their
entry.

### Limits of UCI Heart Disease as the evaluation frame

UCI Heart Disease cannot tell the arms apart, so a null result on it says little about knowledge
guidance:

- **Too few test records move a reading.** Each holdout holds out 59 of its 297 records, so the
  flagged subgroups' recall changes on a handful of holdouts: in the judged run it differs from
  the non-generative comparators' on a few of 100 holdouts, and every primary and secondary
  interval contains zero ([E1](EVIDENCE.md#e1-uci-heart-disease-augmentation), Result, holds the
  counts and the bounds). An effect smaller than those intervals' half-widths cannot be read.
- **Its thin cells carry no missing signal.** The flagged cells are thin by count, but a
  classifier learns the label from 13 strong features over the whole split, so added rows that
  follow the training rows change little: every guidance level, from the cell and its bounds alone
  to the ontology chains and the reference group's summary, gives the logistic regression a mean
  recall and AUC-PR over all records, and a flagged-subgroup recall, close to each other's
  ([G3](EVIDENCE.md#g3-guidance-level), Result, holds the per-level means).
- **The generators know it.** The archive is public and old. Sonnet 5.5's replica fills copied
  held-out test records word for word in every holdout, where Haiku 5.5's copied almost
  none, so decontamination shrinks each holdout's test split and a cross-run pairing loses its
  holdouts ([G6](EVIDENCE.md#g6-generator-model), Result, holds the counts); a generator's
  knowledge here is partly recall of this dataset.

A frame that can read a difference needs a subgroup with enough test positives per holdout to
move an interval, a gap that leaves count-based methods little or nothing to copy (a subgroup's
training positives removed, as E3 does on Synthea), coded features the ontology can inform, and
records the generators have not memorized under terms that permit sending them. E3 tests the
removal on generated patients; E6
([EVIDENCE.md](EVIDENCE.md#e6-diabetes-130-subgroup-removal)) runs it on UCI Diabetes 130-US
Hospitals' real encounters, with a power calculation fixing its design before the first paid run. UCI stays the judged frame for E1's criteria.

## 7. Augmentation versus resampling

Whether synthetic augmentation beats SMOTE, ADASYN or class weighting is genuinely mixed (brief
D11): no method dominates, and sometimes no resampling at all is optimal. The brief treats this as
an asset, since it makes the head-to-head comparison a real question rather than a foregone
conclusion. It also says the proposal must include SMOTE, ADASYN, class weighting and a
no-augmentation baseline, because omitting them is "the most common reviewer criticism". The plan
includes all four ([section 4](#4-success-criteria)). The studies behind the conclusion are in
[BACKGROUND.md](BACKGROUND.md#augmentation-versus-resampling).

Most row-adding arms trade ranking for recall on the group they fill, as the rebalancing
literature leads one to expect; `bko-direct` at f = 1.0 is the exception E6 records (below). That
literature reports that resampling a training split moves a classifier's predicted risk more than
its ranking, which the classifier panel tests. Over 24 simulated scenarios, random undersampling,
random oversampling and SMOTE left logistic regression's median AUROC no higher than no correction
and overestimated the minority class's risk, and shifting an uncorrected model's threshold gave a
similar balance of sensitivity and specificity [`vandengoorbergh-2022`][vandengoorbergh-2022].
Carriero et al.'s abstract reports that, over a variety of machine learning algorithms, models built
without a correction calibrated equal to or better than corrected ones in every simulated scenario
[`carriero-2025`][carriero-2025]. The plan's literature review cites Dal Pozzolo et al. for
undersampling biasing posterior probabilities while leaving the ranking largely intact
[`dalpozzolo-2015`][dalpozzolo-2015]. Across seven sampling methods, eight classifiers and 31
datasets, sampling changed AUC-PR significantly in 211 of 1,736 cases, 166 of them losses, and AUROC
in 173, 106 of them losses, and no sampling method was best on more datasets than no sampling
[`kim-2022`][kim-2022]. AUC-PR, like AUROC, reads only the order of the scores; Saito and
Rehmsmeier's abstract reports that on imbalanced data the precision-recall plot is the more
informative one [`saito-2015`][saito-2015].

E6 shows the pattern on one subgroup, with SMOTE [`chawla-2002`][chawla-2002] and ADASYN
[`he-2008`][he-2008] among its arms; [EVIDENCE.md](EVIDENCE.md#e6-diabetes-130-subgroup-removal)
holds every figure. At f = 0.985, `real` raises removed-cell recall over `none` by +0.4878 yet moves
AUC-PR on the cell's age-sex subgroup by 0.0025
([EVIDENCE.md](EVIDENCE.md#e6-diabetes-130-subgroup-removal)), so recall and ranking come apart.
`class-weight`, which scores nearly every test record positive at the cutoff, reads AUC-PR level
with `none` at both scopes. Every generator or resampler arm that adds rows of the cell recovers
some of its recall, and all but the Bayesian network read lower subgroup AUC-PR than `none`. At
f = 1.0, `bko-direct` is level with `none` on subgroup AUC-PR, the Bayesian network, which adds a
few rows on most holdouts, scores as `none`, and the other generator and resampler arms that add the
cell's rows read below `none`. Over the whole test
split the sign depends on the fill: at f = 1.0 `bko-direct` raises AUC-PR against `none` and `bko`
lowers it. On UCI, E4's larger fill targets raise every row-adding arm's recall and lower its
whole-split AUC-PR, while SMOTE's, ADASYN's and CTGAN's flagged-subgroup AUC-PR stays nearly level
([EVIDENCE.md](EVIDENCE.md#e4-fill-above-the-threshold)).

AUROC splits into each group's own AUROC and cross-group terms that rank one group's positives
against another group's negatives, and a monotone change to one group's scores keeps that group's
AUROC while it moves the cross-group terms [`kallus-2019`][kallus-2019]. Carrying that onto AUC-PR
is this project's inference, since the paper reads AUROC alone: raising one subgroup's scores alike
leaves its own AUC-PR unchanged but moves its records against every other subgroup's. On this
project's reading, whole-split AUC-PR then tracks how well a fill sets the subgroup's risk level,
and subgroup AUC-PR tracks whether the added rows reorder its records. The cited studies rebalance a
whole class and mostly read AUROC, so reading them onto one filled subgroup is also this project's
inference. Welvaars et al.'s abstract reports that, in one readmission study, resampling raised AUC
and precision for most algorithms and recall for all, while calibration overestimated positives
[`welvaars-2023`][welvaars-2023]. The classifier panel (ADR
[`research/classifier-panel`](adr/research/classifier-panel.md)) reads E6's arms under four more
models and their calibration.

## 8. Scope assessment

The brief (F15) assessed five bullets from the original project description. Its verdicts, and what
the 2-pager adopted:

| # | Bullet (verbatim) | Brief's verdict | In the plan |
|---|---|---|---|
| 1 | "Ontology-guided gap detection + LLM fills gaps to fit ontology" | Achievable; should be the core: OLS/BioPortal, a coverage/gap score, CLLM/GReaT generation, SHACL/ontology validation | Adopted with the 2-pager's methods: BKO gap detection, Messages API generation, validation against consistency checks ([section 3](#3-approach)) |
| 2 | "Ontology identifies gaps → go back to human expert for real data; generate questions for an LLM to fill gaps" | Achievable as a lightweight human-in-the-loop UI feature that doubles as the plausibility and model-collapse safeguard | Not adopted; [IDEAS.md](IDEAS.md#human-in-the-loop-expert-questions) |
| 3 | "Generate data to train a traditional ML model (disease detection)" | Achievable; should be the evaluation backbone (TSTR on UCI/Pima/Synthea) | Adopted: heart-disease prediction on UCI Heart Disease ([section 2](#2-intended-users-and-evaluation-setting)) |
| 4 | "Use synthetic data to distill an SLM that beats the original SOTA LLM on a narrow benchmark" | High risk; defer to a stretch goal or Track B | Not adopted; [IDEAS.md](IDEAS.md#slm-distillation-stretch-goal) |
| 5 | "Compare LLM synthesis vs autoencoders (VAE) vs GANs" | Achievable; should be the headline comparison, scored with SDMetrics/synthcity | Adopted: CTGAN, TVAE, SMOTE and ADASYN baselines with no-augmentation and class-weighting controls ([section 4](#4-success-criteria)), scored without synthcity ([section 5](#5-evaluation-contract)) |

The brief's recommended primary thrust is bullets 1, 2, 3 and 5; the 2-pager adopts 1, 3 and 5. The
verdicts assume three students and 10 weeks. The plan has four members and the [ROADMAP](ROADMAP.md)
schedule, so read each verdict as relative feasibility, not as a schedule.

## 9. Source reconciliation

Where the brief and the 2-pager disagree:

| Topic | Brief | 2-pager / repository | Governs |
|---|---|---|---|
| Formalism | BKO "not a standard term"; reframe as a coverage score; do not implement MEBN | Santos et al. BKOs; ungrounded statements are the formal gap definition, and a coverage-style score runs only as an ablation | 2-pager (the paper read; [R1](EVIDENCE.md#r1-mondo-and-do-fusion-reproduction) reproduces its fusion example); ADR [research/bko-formal-gap-definition](adr/research/bko-formal-gap-definition.md) |
| BKB library | Not discussed | "no public BKB library exists" | A public library, [pybkb](ARCHITECTURE.md#pybkb), exists; `bko.bkb` ports its core, ADR [research/bkb-layer-source](adr/research/bkb-layer-source.md) |
| Team and time | Three students, 10 weeks | Four members, the [ROADMAP](ROADMAP.md) schedule | 2-pager |
| Generator | CLLM [`seedat-2024`][seedat-2024] or fine-tuned GReaT [`borisov-2023`][borisov-2023] | Anthropic Messages API | 2-pager; alternatives in [IDEAS.md](IDEAS.md#cllm-and-great-as-alternative-generators) |
| Evaluation stack | SDMetrics + synthcity | scikit-learn, SDMetrics, synthcity | Repository drops synthcity (ADR [tooling/python-314-without-synthcity](adr/tooling/python-314-without-synthcity.md)) |
| Ontology access | OLS/BioPortal APIs (brief A2, F16) | owlready2, pronto, OLS4 | Repository reads pinned OBO releases with pronto and drops owlready2 and OLS4 (ADR [research/ontology-mapping-design](adr/research/ontology-mapping-design.md)) |
| Datasets | UCI, Pima, Synthea; MIMIC optional | 2-pager: UCI Heart Disease + Synthea; repository: also UCI Diabetes 130-US Hospitals [`clore-2014`][clore-2014], open and larger | 2-pager for E1's criteria; the repository adds Diabetes 130 for subgroup removal on real patients ([section 6](#limits-of-uci-heart-disease-as-the-evaluation-frame)) |
| SLM distillation | Stretch goal or Track B | Absent | [IDEAS.md](IDEAS.md#slm-distillation-stretch-goal) |
| Primary criterion | Not discussed | 2-pager: at least 10% over no augmentation, and matching CTGAN, TVAE and SMOTE; repository: separation from every comparison method, however small, judged on paired intervals ([section 4](#4-success-criteria)) | Repository; ADR [research/e1-evaluation-protocol](adr/research/e1-evaluation-protocol.md) |
| Privacy criterion | Not discussed | 2-pager: distance to closest record remains above the real-data baseline; repository: the added rows' 5th-percentile distance reaches a share `E1` fixes of the test rows', judged on paired intervals | Repository; ADR [research/e1-evaluation-protocol](adr/research/e1-evaluation-protocol.md) |
| Validity checks | Ontology or SHACL validation rejects implausible rows | 2-pager: at least 95% of generated records pass the model's consistency checks, which it does not list; repository: each field's number, codebook or range, and decimals, with no check from an ontology relationship | Repository; ADR [research/record-validation-design](adr/research/record-validation-design.md) |

## 10. Related work

**ELK.** ELK classifies ontologies in the EL family of description logics, on which OWL's EL
profile is based: from an ontology's axioms its calculus derives every entailed subsumption
between named classes and only those, in polynomial time, and reduces them to a taxonomy of direct
links [`kazakov-2014`][kazakov-2014]. A derived link is entailed or it is not; ELK weighs no source
and reads no frequency. The release the paper describes supports EL+bottom (EL with the bottom
concept), a fragment of OWL EL, not every OWL EL feature. A BKO keeps each source's statements and
gives conflicting inferences probabilities [`santos-2024`][santos-2024], and this pipeline adds
dataset fragments whose priors are concept shares (ADR
[`research/dataset-fragment-encoding`](adr/research/dataset-fragment-encoding.md)); ELK has no
counterpart to either. The two compose rather than compete. MONDO's release build classifies the
editors' source with ELK through ROBOT, relaxes and reduces the result, and builds `mondo.owl` and
`mondo.obo` from it [`mondo-2026`][mondo-2026], the `reason`, `relax` and `reduce` chain ROBOT's
paper describes for a release [`jackson-2019`][jackson-2019], so the MONDO hierarchy
`bko.ontology` loads is ELK's classification reduced to direct links. HPO's build configuration,
an Ontology Development Kit file [`matentzoglu-2022`][matentzoglu-2022], sets its release to use
no reasoner, and `hp.obo` is built from the unclassified primary release, while `hp.owl` is a
merge of the editors' file [`hpo-2026`][hpo-2026]. On this project's reading of those build
files, a link that follows from an HPO logical definition and that HPO's editors have not asserted
is absent from what `bko.ontology` loads. E9's hierarchy comparison classifies both pinned OWL
releases with ELK and lists each ancestor pair among the mapped concepts and their ancestors that
one hierarchy holds and the other lacks; an HPO pair can also come from the two files' different
builds (ADR [`research/logic-only-ablation`](adr/research/logic-only-ablation.md) defines E9;
[DEVELOPMENT.md](DEVELOPMENT.md#elk-comparison)).

**BioGPT.** Luo et al.'s abstract reports BioGPT as a generative Transformer language model
pre-trained on large-scale biomedical literature and evaluated on six biomedical language tasks,
among them end-to-end relation extraction and PubMedQA, with a case study generating descriptions
of biomedical terms [`luo-2022`][luo-2022]. It is trained to write literature text, not records
under a schema. To stand in as a generator it would need fine-tuning on the training records, as
the brief's fine-tuned GReaT would ([section 9](#9-source-reconciliation)); GReaT's abstract
reports sampling realistic tabular records from an auto-regressive generative language model
[`borisov-2023`][borisov-2023]. Fine-tuning moves records into model weights, whereas no BKO arm's
call carries a training record, though each sends training bounds and percentiles
([section 6](#6-datasets)). Nori et al.'s abstract reports that a
general model steered by prompting alone, GPT-4 with Medprompt, reached state-of-the-art results
on all nine MultiMedQA benchmarks, ahead of specialist models such as Med-PaLM 2
[`nori-2023`][nori-2023]. Those benchmarks measure medical question answering, not record
generation.

**Translator.** The Biomedical Data Translator Consortium set out to build a universal biomedical
data translator [`translator-2019`][translator-2019]. Its reports' abstracts describe a
federated knowledge-graph system that integrates clinical, genomic, pharmacological and other
sources under the Biolink Model's classes and predicates, and answers a user's query by retrieval
and inference, revealing evidence, provenance and confidence [`fecho-2022`][fecho-2022],
[`unni-2022`][unni-2022], [`fecho-2025`][fecho-2025]. BKO fusion also joins sources and keeps each
statement's source, but it fuses them into one BKB whose conflicting inferences carry
probabilities [`santos-2024`][santos-2024]. This pipeline also fuses in a dataset's records, so its
output is the ontology statements those records do not ground (ADR
[`research/bko-formal-gap-definition`](adr/research/bko-formal-gap-definition.md)). Translator
answers questions about biomedical entities; this pipeline asks what a training split lacks.

## 11. Direct-method study

The team's own milestone, beyond the 2-pager
([ROADMAP.md](ROADMAP.md#direct-method-research)), asks how far the direct arm `bko-direct` goes as
a method in its own right. Section 4's criteria still judge E1's `bko`, and this section changes
none of them. In this document "criterion" means a row of section 4; what follows adds readings,
not criteria.

### Question

Does a generator that draws records from the fused BKB, with no API call and no fitted model,
recover a removed subgroup's signal better than resampling, model-based synthesis and its own
controls, while leaking no more about the training records than those methods do?

### Support deficiency

This subsection states what `bko-direct` assumes about a removed cell, what the training law
identifies without that assumption, and how far a reading can move when the assumption fails.
Logarithms are natural, so relative entropies are in nats.

**Setting.** A record holds features $`X`$, label $`Y`$ and group $`G`$, the age band $`b`$ and
sex. K is the mapping table plus the pinned releases its rows name (ADR
[`research/matched-knowledge-controls`](adr/research/matched-knowledge-controls.md), Decision 1).
$`Q`$ is the target law, from which the test split is drawn, and $`P`$ is the training law. The
cell $`c = (g, 1)`$ is one group's label-1 records
([section 2](#2-intended-users-and-evaluation-setting) defines the cells), and $`f`$ is the
fraction of its training records the removal takes (ADR
[`research/diabetes-subgroup-removal-design`](adr/research/diabetes-subgroup-removal-design.md),
Removal). A classifier is $`h`$, a map from $`X`$ to 0 or 1 at its run's cutoff. Selection (A0):
at $`f = 1`$, $`P`$ is $`Q`$ conditioned on not being in $`c`$; at $`f`$ below 1, $`P`$ is $`Q`$
with $`c`$ thinned uniformly at rate $`f`$. The test split is never thinned. So $`f = 1`$ is a
missing cell, a question of identification, and $`f`$ below 1 is a scarce one, a question of
estimation.

```math
\text{(A0)}\qquad P(x, g', y) \;\propto\; Q(x, g', y)\,\bigl(1 - f\,\mathbf{1}\{(g', y) = c\}\bigr)
```

**Two laws.** Let $`Q_1`$ and $`Q_2`$ share $`Q(G, Y)`$ and every conditional law of $`X`$
outside $`c`$, and differ only in the law of $`X`$ given $`c`$. Under (A0) at $`f = 1`$ they give
one training law $`P`$, so no method that reads $`P`$ can tell them apart. The target is
removed-cell recall, the recall [section 2](#2-intended-users-and-evaluation-setting) reads at
scope `flagged-subgroups`, which is the expectation of $`h`$ under the cell's law
$`Q_c = Q(X \mid c)`$ and holds no cell mass:

```math
R(h) = \mathbb{E}_{Q}\bigl[h(X) \mid c\bigr] = \mathbb{E}_{Q_c}\, h
```

Without assumptions its identified set is the range of $`h`$ over the cell's feasible set
$`\mathcal{X}_c`$, the values the frame's codebook allows with the cell's band and sex fixed. Every
point between the two ends is attained by a mixture, so for an $`h`$ that is not constant on
$`\mathcal{X}_c`$ the identified set is the whole unit interval. This is the no-assumption bound in
Manski's sense ([`manski-2003`][manski-2003]), when the whole cell's records are missing. The
codebook belongs to the frame, not to K. Imposing K's `is_a` pairs as constraints, each narrow
concept present forcing its broad one, leaves a smaller set, but that set rests on an assumption the
data can break: Diabetes 130 breaks `is_a` closure (ADR
[`research/bkb-direct-generation`](adr/research/bkb-direct-generation.md), Decision 3).

```math
R(h) \in \Bigl[\, \inf_{x \in \mathcal{X}_c} h(x),\; \sup_{x \in \mathcal{X}_c} h(x) \,\Bigr]
```

Flagged AUC-PR reads both labels of the group, so it also needs the cell's share within its group,
$`Q(Y = 1 \mid G = g)`$, and overall risk needs the cell's mass, $`Q(g)`$ times that share. $`P`$
at $`f = 1`$ holds neither, so each needs its own assumption. The
[share-based quota](#share-based-quota)'s `expected-size` rule is one for the share: it reads the
cell's label odds from its band's other sex.

**Assumptions that identify.** Write $`a`$ for age, $`z_k`$ for concept factor $`k`$, $`x_B`$ for
the fields of block $`B`$, $`z_B`$ for the indicators of the concepts that read $`B`$'s fields,
and $`x_j`$ for a free field, and read each factor's right side under (A0) at $`f = 1`$, where
$`P`$ given $`Y = 1`$ is the label group. A concept factor is one concept's indicator, with two
exceptions: a label-only concept, which the label fixes, has none (Decision 4), and Decision 2's
nested pair is one factor, its inner indicator $`z_i`$ and its outer $`z_o`$ together, since the
inner's codes lie inside the outer's and no record shows the inner without the outer.
`bko-direct` draws each factor from one source (ADR
[`research/bkb-direct-generation`](adr/research/bkb-direct-generation.md), Decisions 1 to 7):

- **(T) Transport across G given Y, factor by factor.** Age follows the band's label-1 records;
  each concept factor follows the label group's, so a single concept's share is
  $`s_k = P(z_k = 1 \mid Y = 1)`$ at $`f = 1`$, the label group's share outside the cell and
  the population value of the ADR's $`p_g`$ there; each block given its concepts, and each free
  field, follows the label group. Positivity is part of (T): the band holds label-1 records, and
  every concept pattern of a block that the concept factors give positive probability has
  label-group records, so every conditional on the right is defined and no draw widens
  (Decision 5).
- **(D) Dependence.** Under the cell's law, age, the concept factors, the blocks given their
  concepts and the free fields are mutually independent (Decisions 2 and 7). The right side of (D)
  is then a law, so the factors give no probability to a concept pattern no $`x_B`$ can show,
  such as the nested pair's inner present with its outer absent. A block holding two concepts
  that cannot co-occur, each of positive share, breaks (D) and (T)'s positivity by the frame's
  structure alone, so the sampler widens there whatever the cell holds;
  [E22](EVIDENCE.md#e22-automatic-mappings-on-the-diabetes-130-removal) counts its runs' widened
  draws and reads its one `above` branch as confounded by them; the widening split of ADR
  [`research/automatic-mapping`](adr/research/automatic-mapping.md), Decision 10, is the reading
  that separates the two, and E22 records it.
- **(K) Knowledge.** Each concept indicator is the function of its block that its mapping rows
  state, the blocks are Decision 5's field groups, and a field K leaves out is a singleton
  block, a free field of Decision 6.

```math
\begin{aligned}
\text{(T)}\quad & Q(a \mid c) = P(a \mid b, 1), \qquad Q(z_k \mid c) = P(z_k \mid 1),\\
                & Q(x_B \mid z_B, c) = P(x_B \mid z_B, 1), \qquad Q(x_j \mid c) = P(x_j \mid 1)\\
\text{(D)}\quad & Q_c(x) = Q(a \mid c)\, \prod_k Q\bigl(z_k(x) \mid c\bigr)\,
                  \prod_B Q\bigl(x_B \mid z_B(x_B), c\bigr)\, \prod_j Q(x_j \mid c)
\end{aligned}
```

```math
\begin{aligned}
\tilde Q(x) &= P(a \mid b, 1)\, \prod_k P\bigl(z_k(x) \mid 1\bigr)\,
               \prod_B P\bigl(x_B \mid z_B(x_B), 1\bigr)\, \prod_j P(x_j \mid 1),\\
P(z_i, z_o \mid 1) &= P(z_i \mid 1)\, P(z_o \mid z_i, 1), \qquad
P(z_o = 1 \mid z_i = 1, 1) = 1, \qquad
P(z_o = 1 \mid z_i = 0, 1) = \frac{s_o - s_i}{1 - s_i}
\end{aligned}
```

$`\tilde Q`$ is the constructed law: the law of one `bko-direct` record of the cell at $`f = 1`$
when the sampler reads $`P`$ in place of the training split, with Decision 5's widening wherever a
block's drawn pattern has no label-group record. Where no draw widens it is the product above, and
the nested pair's factor is Decision 2's draw: the inner at its share $`s_i`$, and the outer, of
share $`s_o`$, present with the inner, else at $`(s_o - s_i) / (1 - s_i)`$. Substituting (T) into
(D), with (K) fixing the factors and (T)'s positivity ruling out widening, gives $`Q_c = \tilde Q`$:
under (A0), (T), (D) and (K) the constructed law equals the cell's law. At $`f`$ below 1, (A0)
leaves the cell's own records a uniform sample of $`Q_c`$, so $`Q_c`$ is identified and the question
is estimation. Decision 1's share, written $`\hat s_k`$ here for the ADR's $`s(c)`$, is then a
shrinkage estimator. With $`n_c`$ cell records and weight $`w`$, and $`\lambda`$ the cell's share of
the label group under $`P`$, the ADR's $`p_g`$ has population value
$`(1 - \lambda) s_k + \lambda q_k`$, since the label group holds the cell's remaining records; so
the bias toward the label group is the transport gap scaled by $`w (1 - \lambda) / (n_c + w)`$.

```math
\mathbb{E}\, \hat s_k - q_k = \frac{w}{n_c + w}\,(1 - \lambda)\,\bigl(s_k - q_k\bigr),
\qquad q_k = Q(z_k = 1 \mid c)
```

**Sensitivity bound.** Let $`\varepsilon`$ be the total variation distance between the cell's law
and the constructed law. For any $`\varphi`$ with values between 0 and 1, the two expectations
differ by at most $`\varepsilon`$, and the indicator of the set where $`Q_c`$ exceeds
$`\tilde Q`$ attains it. A contrast of two classifiers moves by at most $`2\varepsilon`$, since
their difference takes values between -1 and 1; the pair of that indicator and its complement
attains it ([`polyanskiy-2024`][polyanskiy-2024], Theorem 7.7).

```math
\varepsilon = \mathrm{TV}(Q_c, \tilde Q) = \sup_{A} \bigl|Q_c(A) - \tilde Q(A)\bigr|,
\qquad
\bigl|\mathbb{E}_{Q_c}\varphi - \mathbb{E}_{\tilde Q}\varphi\bigr| \le \varepsilon,
\qquad
\bigl|(\mathbb{E}_{Q_c} - \mathbb{E}_{\tilde Q})(h_1 - h_2)\bigr| \le 2\varepsilon
```

Let $`Q_c^K`$ be the cell's law factored in K's structure, each factor the cell's own: the right
side of (D), drawn factor by factor. Where the cell's law gives a block's concept pattern
probability 0, as it does every pattern no $`x_B`$ can show, the block's conditional is undefined,
and $`Q_c^K`$ draws the block given that pattern as $`\tilde Q`$ does. Under (D), $`Q_c^K = Q_c`$.
By the triangle inequality and the telescoping bound ([`polyanskiy-2024`][polyanskiy-2024], Exercise
I.43), $`\varepsilon`$ is at most the distance from the cell's law to $`Q_c^K`$ (dependence) plus
the per-factor distances (transport). Each block's distance is averaged over its concept pattern
under $`Q_c^K`$ and taken against $`\tilde Q(x_B \mid z_B)`$, $`\tilde Q`$'s draw of the block given
its pattern, which is $`P(x_B \mid z_B, 1)`$ wherever the label group shows the pattern. A single
concept's distance is $`|q_k - s_k|`$.

```math
\begin{aligned}
\varepsilon \le{}& \underbrace{\mathrm{TV}(Q_c, Q_c^K)}_{\text{dependence}}
+ \underbrace{\mathrm{TV}\bigl(Q(a \mid c), P(a \mid b, 1)\bigr)
+ \sum_k \mathrm{TV}\bigl(Q(z_k \mid c), P(z_k \mid 1)\bigr)}_{
  \text{transport: age and concepts}}\\
& + \underbrace{\sum_B \mathbb{E}_{Q_c^K}\,
\mathrm{TV}\bigl(Q(x_B \mid z_B, c), \tilde Q(x_B \mid z_B)\bigr)
+ \sum_j \mathrm{TV}\bigl(Q(x_j \mid c), P(x_j \mid 1)\bigr)}_{
  \text{transport: blocks and free fields}}
\end{aligned}
```

When no draw of $`\tilde Q`$ widens, the split is exact in relative entropy by the chain rule
([`polyanskiy-2024`][polyanskiy-2024], Theorem 2.16), each block's term averaged over its concept
pattern under $`Q_c`$. Its dependence term is the total correlation
([`watanabe-1960`][watanabe-1960]) across age, K's blocks and the free fields, plus each block's
total correlation among its own concept factors. A single concept's term is $`d(q_k \,\|\, s_k)`$,
the binary relative entropy $`q \log(q / s) + (1 - q) \log((1 - q) / (1 - s))`$. Pinsker's
inequality ([`pinsker-1964`](literature.md#identification-and-information-bounds); in the form
below, [`polyanskiy-2024`][polyanskiy-2024], Theorem 7.10) bounds $`\varepsilon`$ by the whole:

```math
\begin{aligned}
D(Q_c \,\|\, \tilde Q) ={}& \underbrace{\mathrm{TC}_{Q_c}\bigl(a, (x_B)_B, (x_j)_j\bigr)
+ \sum_B \mathrm{TC}_{Q_c}(z_B)}_{\text{dependence}}
+ D\bigl(Q(a \mid c) \,\|\, P(a \mid b, 1)\bigr)
+ \sum_k D\bigl(Q(z_k \mid c) \,\|\, P(z_k \mid 1)\bigr)\\
& + \sum_B \mathbb{E}_{Q_c}\, D\bigl(Q(x_B \mid z_B, c) \,\|\, P(x_B \mid z_B, 1)\bigr)
+ \sum_j D\bigl(Q(x_j \mid c) \,\|\, P(x_j \mid 1)\bigr),
\qquad \varepsilon \le \sqrt{D(Q_c \,\|\, \tilde Q) / 2}
\end{aligned}
```

Total variation is the primary form: the relative entropy is infinite when the cell holds a
block pattern no label-group donor shows, while $`\varepsilon`$ stays at most 1. Neither
$`\varepsilon`$ nor its terms is identified from $`P`$ at $`f = 1`$, so the bound is a
sensitivity analysis.

A reading draws from the sampler run on the training split, whose law $`\hat Q`$ is $`\tilde Q`$
with the split's shares and donor pools in place of the population's, its widened draws included.
The reading's sensitivity parameter is $`\bar\varepsilon`$. With $`h`$ fixed, recall on $`m`$ fresh
draws of $`\hat Q`$, widened by $`\bar\varepsilon`$ and the Hoeffding term $`t`$
([`hoeffding-1963`][hoeffding-1963]) and clipped to the unit interval, covers $`R(h)`$ with
probability at least $`1 - \alpha`$ given the split whenever
$`\bar\varepsilon \ge \varepsilon + \delta`$, where
$`\delta = |\mathbb{E}_{\tilde Q} h - \mathbb{E}_{\hat Q} h|`$ is the sampler's estimation error for
$`h`$. A contrast against `none`, the ablated split
([section 2](#2-intended-users-and-evaluation-setting)), uses the same draws, a
$`2\bar\varepsilon`$ widening and the Hoeffding term $`t_2`$ for a range of 2, and covers when
$`2\bar\varepsilon`$ is at least $`2\varepsilon`$ plus the same error for
$`h_{\text{direct}} - h_{\text{none}}`$. Each interval holds at $`1 - \alpha`$ on its own, not
jointly with the other. The contrast is read as a curve over $`\bar\varepsilon`$, and its
tipping point $`\bar\varepsilon^{*}`$ is the $`\bar\varepsilon`$ at which its lower end
reaches 0, or 0 when it starts at or below 0. That lower end uses the two-sided $`t_2`$, so the
tipping point is conservative against a one-sided reading at the same $`\alpha`$.

```math
\begin{aligned}
\hat R &= \frac{1}{m} \sum_{i=1}^{m} h(\hat X_i),\quad \hat X_i \overset{\text{iid}}{\sim} \hat Q,
\qquad R(h) \in \bigl[\max(0, \hat R - \bar\varepsilon - t),\
\min(1, \hat R + \bar\varepsilon + t)\bigr],
\qquad t = \sqrt{\log(2/\alpha) / (2m)}\\
\hat\Delta &= \frac{1}{m} \sum_{i=1}^{m}
\bigl(h_{\text{direct}}(\hat X_i) - h_{\text{none}}(\hat X_i)\bigr),
\qquad \bar\varepsilon^{*} = \max\Bigl(0,\ \frac{\hat\Delta - t_2}{2}\Bigr),
\qquad t_2 = \sqrt{2 \log(2/\alpha) / m}
\end{aligned}
```

Which arm acts on which term is an inference from each arm's draw, not a measured result.
`bko-hier-0`, `bko-hier-w` and `bko-hier-closed` (ADR
[`research/bkb-direct-generation`](adr/research/bkb-direct-generation.md), Decision 12) draw an
`is_a` pair's broad concept given its narrow one, so they act on the dependence between the pair's
indicators: a block's total correlation among its concept factors when both concepts read one
block, the cross-block total correlation when the pair spans two blocks. The conditional they draw
is itself transported: at $`f = 1`$ it is the label group's, shrunk toward 1 at `bko-hier-w`'s
pseudo-count, and `bko-hier-closed` sets it to 1. `bko-coherent` (ADR
[`research/free-field-synthesis`](adr/research/free-field-synthesis.md)) redraws the free fields
conditioned on the cell, the label and the mapped fields, so it acts on the free fields' part of
the dependence term, through a conditional that is itself transported. `bko-pool-all` (ADR
[`research/matched-knowledge-controls`](adr/research/matched-knowledge-controls.md)) draws each
field but age and sex alone from its own donor, the label group's at $`f = 1`$, so each field is
its own block: it drops all within-record dependence and keeps one transport term for age, drawn
from the banded label group as `bko-nomap` draws it, and one per field. The
label bootstrap (ADR
[`research/baseline-augmentation-design`](adr/research/baseline-augmentation-design.md)) copies a
whole record of the band's label-1 records with its sex set to the cell's, so it has no dependence
term and one transport term, the joint law of the copied fields.

**Failure examples.** Dependence: let two fields lie in different blocks, each on $`r`$ values. In
the label group they are independent and uniform; in the cell they are equal, on the diagonal,
and so are the cell's group's label-0 records. Every factor's transport holds, since each field
is uniform in both, every other factor is equal in both, and (D) fails. A classifier that reads
$`G`$ and can fit the interaction, trained on the fill, learns the group's rule when the label-0
records outnumber the fill's diagonal draws: 0 on the diagonal, 1 off it. Its recall in the cell
is 0, while its recall on the constructed law is $`1 - 1/r`$, which is $`\varepsilon`$, so the
bound is attained; $`r = 2`$ is XOR.

```math
\varepsilon = \sum_{x:\, Q_c(x) > \tilde Q(x)} \bigl(Q_c(x) - \tilde Q(x)\bigr)
= r \Bigl(\frac{1}{r} - \frac{1}{r^2}\Bigr) = 1 - \frac{1}{r}
= \bigl|\mathbb{E}_{Q_c} h - \mathbb{E}_{\tilde Q} h\bigr|
```

Transport: where no draw widens, a concept whose share in the cell differs from the label group's
gives $`\varepsilon`$ at least the gap between $`q_k`$ and $`s_k`$, since marginalizing cannot raise
total variation ([`polyanskiy-2024`][polyanskiy-2024], Theorem 7.4), and the concept's own indicator
attains that gap. A covariate outside $`G`$: in [P1](EVIDENCE.md#p1-tableshift-readmission-split)
the out-of-domain records differ by admission source, which $`G`$ does not name, so the shift
removes no cell and (A0) and (T) do not describe it; P1 holds what its runs show.
[E19](EVIDENCE.md#e19-matched-knowledge-controls-on-the-diabetes-130-removal) reads K's choice of
blocks against a random choice under the [matched-control reading](#matched-control-reading), and
[E21](EVIDENCE.md#e21-share-based-quota-sweep-on-the-diabetes-130-removal) runs the `expected-size`
rule beside the other counts; each entry holds its own decision and runs.

### Candidate

`bko-draw` is the confirmatory candidate (ADR
[`research/bko-direct-candidate`](adr/research/bko-direct-candidate.md)), on the rule that
[E24](EVIDENCE.md#e24-reduced-hierarchy-draw-on-the-diabetes-130-and-uci-removals)'s Configuration
fixes and whose outcome its Result holds. `bko-direct-2`, the [composite arm](#composite-arm), is the
development candidate: E23 reads its removed-cell recall non-inferior to `bko-direct`'s on all three
development runs, so the [variant inclusion rule](#variant-inclusion-rule) names it (ADR
[`research/bkb-direct-generation`](adr/research/bkb-direct-generation.md) defines the draw it builds
on). `bko-direct` is an ablation arm beside it. E1's registered `candidate` stays `bko`.

### Ablations and comparators

The arms around `bko-draw` ([Composite arm](#composite-arm)) fall in three tiers:

- **Core ablations**: `bko-draw-base`, `bko-draw-nohier`, `bko-draw-nocoherent`,
  `bko-draw-nofloor`, `bko-draw-nomap`, `bko-draw-logic` and `bko-draw-kb`. Each is `bko-draw` with
  what the table below names switched off. ADR
  [`research/bko-direct-candidate`](adr/research/bko-direct-candidate.md), Core ablations, says
  which parts cannot be switched off alone and what else goes with each, and
  [E25](EVIDENCE.md#e25-core-ablations-of-bko-draw-on-the-diabetes-130-and-synthea-removals)
  registers the runs and their readings.
- **Matched controls**: `bko-pool-random`, the permuted mapping (ADR
  [`research/automatic-mapping`](adr/research/automatic-mapping.md)), `label-bootstrap`,
  `prior-shift`, `eb-marginals`, which pools at one weight per cell fitted by empirical Bayes
  [`efron-1975`][efron-1975], and `hb-marginals`, a multilevel model of each column
  [`gelman-2006`][gelman-2006]. The first two are read on development data; the confirmatory
  registration holds the other four.
- **Appendix variants**: `bko-capped`, `bko-micro`, `bko-tree`, `bko-hier-0`, `bko-hier-closed`,
  `bko-direct-pram`, `bko-donor`, `bko-pool-all`, `bko-logic`, `bko-kb` and `bko-nomap`. Each
  is a variant of `bko-direct`'s draw, and is descriptive beside the core ablations.

A core ablation has a name of its own even where it draws a development arm's records. The
development arm keeps its name, its draw and its register entries. This table pairs `bko-draw` and
its core ablations with those names, for a reader of an entry that holds the older one:

| Name | Part switched off | Development name | Their records at one seed, drawn on one platform |
|---|---|---|---|
| `bko-draw` | none | `bko-direct-2` | Equal where no complement clamps, `bko-draw` drops no pair, the floor changes no pick and no cell is redrawn apart; `bko-draw` also draws the mappings `bko-direct-2` refuses |
| `bko-draw-base` | the hierarchy draw, the coherent free fields and the donor floor | `bko-direct` | Equal |
| `bko-draw-nohier` | the hierarchy draw | `bko-coherent` | Equal where the floor changes no pick and no cell is redrawn apart |
| `bko-draw-nocoherent` | the coherent free fields | `bko-hier-w` | Equal where no complement clamps, `bko-draw-nocoherent` drops no pair and the floor changes no pick; `bko-draw-nocoherent` also draws the mappings `bko-hier-w` refuses |
| `bko-draw-nofloor` | the donor floor | `bko-direct-2` | Equal where no complement clamps and `bko-draw-nofloor` drops no pair; `bko-draw-nofloor` also draws the mappings `bko-direct-2` refuses |
| `bko-draw-nomap` | the mapping table | `bko-nomap` | Not equal on a frame with a free field, which `bko-draw-nomap` then redraws, or where the floor changes a pick |
| `bko-draw-logic` | the data prior on presence | `bko-logic` | Not equal on a frame with a free field, which `bko-draw-logic` then redraws, or where the floor changes a pick |
| `bko-draw-kb` | the donor records | `bko-kb` | Equal |

The floor changes a pick only where 1 to 19 of the cell's records show the drawn pattern. In an arm
that redraws the free fields, it also redraws apart a cell of 1 to 19 training records (ADR
[`research/free-field-synthesis`](adr/research/free-field-synthesis.md), Decision 7). It does
neither in an emptied cell, and it redraws no cell apart whose label no other training record holds.

Of the development arms, `bko-nomap`, `bko-logic` and `bko-kb` are appendix variants. The other four
are in no tier: `bko-direct-2` is the development candidate, `bko-direct` is the ablation arm beside
it, and `bko-hier-w` and `bko-coherent` are the development candidate's two parts, each run alone.

`bko-direct-2` composes `bko-hier-w` and `bko-coherent` under the
[variant inclusion rule](#variant-inclusion-rule) and is read against `bko-direct`. The BKO arms
`bko`, `bko-population`, `bko-frequency` and `bko-skeleton`, and the guidance levels, are ablations
outside the tiers: each changes one part of how the BKB guides generation. The retained-data
methods `row-resample` and `marginals` are ablations of the pooling itself, the two steps between
the matched controls `label-bootstrap` and `eb-marginals` (ADR
[`research/matched-knowledge-controls`](adr/research/matched-knowledge-controls.md)). The other
row-adding methods (the comparison set, the classical synthesizers, TabDDPM and the Bayesian
network) are comparators, and so are the tree-ensemble generators ARF
[`watson-2023`][watson-2023] and ForestDiffusion
[`jolicoeur-martineau-2023`][jolicoeur-martineau-2023], which run outside the lock at their
authors' defaults and are read on removed-cell recall and, separately, on the fidelity of their
rows in the removed cell (ADR
[`research/tree-ensemble-comparators`](adr/research/tree-ensemble-comparators.md)). TabSyn
[`zhang-2024`][zhang-2024] and CuTS [`vero-2024`][vero-2024] are comparators outside the lock too,
read the same two ways, CuTS fine-tuned under constraints that state K and nothing else; TabPFN
[`hollmann-2025`][hollmann-2025] is a classifier that scores the arms of the run families it is
named for, beside the panel; and ReTabSyn [`lin-2026`][lin-2026] does not run (ADR
[`research/modern-comparators`](adr/research/modern-comparators.md) holds each choice). GReaT
[`borisov-2023`][borisov-2023], fine-tuning GPT-2 medium, and REaLTabFormer
[`solatorio-2023`][solatorio-2023], trained from scratch, are comparators outside the lock read
the same two ways, each asked for a stratum through its own conditioning (ADR
[`research/language-model-comparators`](adr/research/language-model-comparators.md)). The control
`prior-shift` adds no rows: it scores `none`'s fit with each requested subgroup's test logits moved to the
subgroup's prevalence after the gap request's fill (ADR
[`research/prior-shift-comparator`](adr/research/prior-shift-comparator.md)). AugMask
[`kim-2026`][kim-2026], Cai and Ye's temporal method [`cai-2025`][cai-2025] and RoVTL
[`hasny-2026`][hasny-2026] do not run as arms (ADR
[`research/recent-method-applicability`](adr/research/recent-method-applicability.md) holds each
reason).

### Data

UCI Heart Disease, the Synthea population and Diabetes 130 are development data. So is
`diabetes-groups`, Diabetes 130's cohort under three more mapped diagnosis groups, built to exercise
the hierarchy draw (ADR [`research/diabetes-groups-frame`](adr/research/diabetes-groups-frame.md)).
SUPPORT2, the PhysioNet/CinC Challenge 2012 set and NHAMCS 2022 ED are confirmatory data. ACS PUMS
runs beside them as a separate non-health family, read as exploratory and outside the health
datasets' multiplicity family. NHANES is neither: the removed-cell count filter excludes it, and no
named run reads it. [Confirmatory registration](#confirmatory-registration) describes the runs'
contrasts and holds their readings. NVD CVE records with the KEV label and the VERIS Community
Database are two more exploratory non-health families, each outside the health family and apart from
ACS PUMS. ADR
[`research/confirmatory-dataset-selection`](adr/research/confirmatory-dataset-selection.md) records
the selection rule, the removed-cell rule and the re-read of each choice from its primary page, ADR
[`research/non-health-dataset-selection`](adr/research/non-health-dataset-selection.md) the rule for
a frame whose record is not a person, and [section 6](#6-datasets) lists the datasets.

### Disclosure

The development candidate was chosen after E6's results were read, so E6 is development data for
this study, not a test of it.

The donor floor (ADR [`research/bkb-direct-generation`](adr/research/bkb-direct-generation.md),
Decision 14) joined `bko-draw` after the arm's development scores had been read beside the
comparator tools' on Diabetes 130 and Synthea, on the evidence of `e25-187`, a 10-holdout pilot
([E25](EVIDENCE.md#e25-core-ablations-of-bko-draw-on-the-diabetes-130-and-synthea-removals), Runs).
It joined before the registration tag and before any score, fit or draw on a confirmatory dataset.
All of E25's registered contrasts had also been read at 100 holdouts without the floor, on
2026-12-28 at commit `f319050fe` (`runs/e25-86` to `e25-95`, the secondary readings from
`runs/e25-96` on), and so had conditions 1 and 2 of E24's rule (`runs/e24-67` and `e24-68`, their
boosting readings in `e24-70` and `e24-71`); E24's and E25's Runs record those folders. Condition
3's readings at the arm without the floor, `bko-draw` minus `bko-direct` on `e24-auto-thin` and
`e24-auto-empty` at code `6912d4a00` (`runs/e24-58` and `e24-59`, the boosting readings `e24-73` and
`e24-74`), were written and read on 2026-12-30 at 23:32 EST, after the union floor was committed
(`798ea7d84`) and before the redraw floor was adopted (`9ba49ab11`, 2026-12-31). E24's Runs record
those folders. So `e24-59`, condition 3's deciding reading at 1.0, was read before `e24-112`, the
deciding reading of conditions 1 and 2 at 0.985 (2026-12-31T23:13Z): a departure from the registered
order, conditions 1 and 2 first and condition 3 after them.

The floor's first rule, which left the cell's records out below the floor, was replaced after review
and before any rescoring by the one pool of Decision 14. Each rule's pilot was read on holdouts 0 to
9 of `e25-synthea` and `e25-thin` (`e25-187`, `e25-190`), the second on `e25-groups-thin` too.

The floor's second part, which redraws a small cell's free fields without the cell's records, has a
rule that was fixed before its first look and, by its own terms, gave no adoption on holdouts 0 to 9
of `e25-thin` and `e25-groups-thin` (`e25-190`). The extension to holdouts 0 to 29, with the same
thresholds and its outcome final, was added after that look and before the further 20 holdouts were
scored; the order stated here is the author's. The thresholds were met on holdouts 0 to 29
(`e25-191`). Adopting on the extension departs from the rule as first written, with no correction
for the two looks, on development holdouts that the rescored runs also contain. No tracked artifact
dates either rule: the first rule first appears in a tracked file at `f0a7736fc`, after both looks
(ADR [`research/free-field-synthesis`](adr/research/free-field-synthesis.md), Rationale).

The rule that a change to an arm after its scores are read makes a new arm does not hold for
`bko-draw` and its ablations, on the user's decision that `bko-draw` is changed in place, with no
second version and everything affected rerun. Each such change is disclosed here with what it
rescores, under the rule of [`direct-index`](../tasks/direct-index.md). For the floor, that is
`e24-groups-thin`, `e24-uci`, `e24-auto-thin`, `e25-groups-thin`, `e25-thin`, `e25-synthea` and
`e25-supported-thin`. The candidate rule keeps the words fixed before its first run, so on a thinned
cell condition 2, against `bko-coherent`, reads the hierarchy draw and the floor together.

The rule that makes `bko-draw` the confirmatory candidate
([E24](EVIDENCE.md#e24-reduced-hierarchy-draw-on-the-diabetes-130-and-uci-removals),
Configuration) reads frames that were read before it was fixed:

- How often each complement clamps and each cap binds on `diabetes-groups` was counted on the same
  100 holdouts the rule scores, from record counts, with no draw and no score.
- The frame itself was built from record counts. ADR
  [`research/diabetes-groups-frame`](adr/research/diabetes-groups-frame.md#consequences) discloses
  how its cardiovascular coding was chosen and holds the counts.
- [E22](EVIDENCE.md#e22-automatic-mappings-on-the-diabetes-130-removal) scored `bko-direct`, the arm
  condition 3 reads `bko-draw` against, on `diabetes-codes-auto-local` at the same cell, fractions
  and holdouts, at the quota rule `fill-to` in place of `expected-size`. Its scores were read before
  the rule was fixed.

ADR [`research/bko-direct-candidate`](adr/research/bko-direct-candidate.md#consequences) discloses
what had been read when the arm was designed.

### What each register entry is to the study

| Entry | Read as |
|---|---|
| [R1](EVIDENCE.md#r1-mondo-and-do-fusion-reproduction) | Not read |
| [E1](EVIDENCE.md#e1-uci-heart-disease-augmentation) | Ablation |
| [E2](EVIDENCE.md#e2-synthea-gap-detection-ablation) | Not read |
| [E3](EVIDENCE.md#e3-synthea-downstream-augmentation) | Ablation |
| [E4](EVIDENCE.md#e4-fill-above-the-threshold) | Not read |
| [E5](EVIDENCE.md#e5-augmentation-against-training-set-size) | Not read |
| [E6](EVIDENCE.md#e6-diabetes-130-subgroup-removal) | Development result |
| [E7](EVIDENCE.md#e7-classifier-panel) | Development result |
| [E8](EVIDENCE.md#e8-membership-inference-nndr-and-dcr-on-e6) | Development result |
| [E9](EVIDENCE.md#e9-elk-hierarchy-and-the-logic-only-ablation) | Ablation |
| [E10](EVIDENCE.md#e10-identifier-perturbation) | Ablation |
| [E11](EVIDENCE.md#e11-lora-classifier-comparison-on-the-diabetes-130-removal) | Development result |
| [E12](EVIDENCE.md#e12-control-arms-on-the-diabetes-130-removal) | Development result |
| [E13](EVIDENCE.md#e13-control-arms-on-the-synthea-removal) | Development result |
| [E14](EVIDENCE.md#e14-donor-floor-and-reuse-cap-on-the-diabetes-130-removal) | Ablation |
| [E15](EVIDENCE.md#e15-ancestor-shrunk-shares-on-the-diabetes-codes-frame) | Ablation |
| [E16](EVIDENCE.md#e16-conditional-is_a-draws-on-the-diabetes-130-removal) | Ablation |
| [E17](EVIDENCE.md#e17-coherent-free-fields-on-the-diabetes-130-removal) | Ablation |
| [E18](EVIDENCE.md#e18-synthetic-share-sweep-on-the-diabetes-130-frame) | Development result |
| [E19](EVIDENCE.md#e19-matched-knowledge-controls-on-the-diabetes-130-removal) | Ablation |
| [E20](EVIDENCE.md#e20-microaggregated-count-fields-on-the-diabetes-130-removal) | Ablation |
| [E21](EVIDENCE.md#e21-share-based-quota-sweep-on-the-diabetes-130-removal) | Development result |
| [E22](EVIDENCE.md#e22-automatic-mappings-on-the-diabetes-130-removal) | Development result |
| [E23](EVIDENCE.md#e23-composite-arm-on-the-diabetes-130-and-synthea-removals) | Development result |
| [E24](EVIDENCE.md#e24-reduced-hierarchy-draw-on-the-diabetes-130-and-uci-removals) | Development result |
| [E25](EVIDENCE.md#e25-core-ablations-of-bko-draw-on-the-diabetes-130-and-synthea-removals) | Ablation |
| [E26](EVIDENCE.md#e26-confirmatory-removals-on-support2-physionet-2012-and-nhamcs) | Confirmatory result |
| [E27](EVIDENCE.md#e27-confirmatory-removal-on-acs-pums) | Exploratory result |
| [B1](EVIDENCE.md#b1-classical-baselines) | Development result |
| [B2](EVIDENCE.md#b2-bayesian-network-baseline) | Development result |
| [B3](EVIDENCE.md#b3-cllm-arms) | Development result |
| [B4](EVIDENCE.md#b4-modern-synthesis-and-prediction-comparators-on-the-diabetes-130-and-synthea-removals) | Development result |
| [B5](EVIDENCE.md#b5-language-model-generators-on-the-diabetes-130-and-synthea-removals) | Development result |
| [B6](EVIDENCE.md#b6-tree-ensemble-generators-on-the-diabetes-130-and-synthea-removals) | Development result |
| [G1](EVIDENCE.md#g1-record-generation-through-the-messages-api) | Not read |
| [G2](EVIDENCE.md#g2-direct-generation-from-the-fused-bkb) | Development result |
| [G3](EVIDENCE.md#g3-guidance-level) | Ablation |
| [G4](EVIDENCE.md#g4-effort-at-summary) | Not read |
| [G5](EVIDENCE.md#g5-bkb-drawn-concepts-llm-filled-fields) | Ablation |
| [G6](EVIDENCE.md#g6-generator-model) | Not read |
| [G7](EVIDENCE.md#g7-bkb-likelihood-curation) | Ablation |
| [C1](EVIDENCE.md#c1-gap-closure-after-fusion) | Ablation |
| [D1](EVIDENCE.md#d1-graded-grounding-and-the-frequency-aware-level) | Not read |
| [D2](EVIDENCE.md#d2-data-contradictions-census) | Not read |
| [P1](EVIDENCE.md#p1-tableshift-readmission-split) | Development comparison |
| [P2](EVIDENCE.md#p2-uci-heart-disease-scored-by-syntheval) | Development comparison |
| [P3](EVIDENCE.md#p3-juwara-removal-fractions-on-the-diabetes-130-frame) | Development comparison |
| [P4](EVIDENCE.md#p4-nist-crc-acs-excerpts-under-sdnist) | Development comparison |

### Completeness and validity for bko-direct

Completeness is read as C1's Configuration fixes it, the per-subgroup gaps that close once the
records that pass validation are fused back, and as G2 reads it for a direct file. Validity is the
share `passed`/`generated`; for the direct arm it holds by construction, since every value is a
training value and every within-group combination is one a training record holds (ADR
[`research/bkb-direct-generation`](adr/research/bkb-direct-generation.md)). It is a reading, not a
claim of clinical validity. The ontology does not constrain `bko-direct`'s unmapped fields.

### Published comparisons

The study runs four protocols beside published numbers. Juwara et al.'s removal fractions, not
those of the control reading rule, are run on E6's cell as ADR
[`research/covariate-bias-comparison`](adr/research/covariate-bias-comparison.md) records and
registered as [P3](EVIDENCE.md#p3-juwara-removal-fractions-on-the-diabetes-130-frame), beside
their Table 2, whose AUC is the full model's on simulated data [`juwara-2024`][juwara-2024].
TableShift's `diabetes_readmission` splits [`gardner-2023`][gardner-2023], reproduced as ADR
[`research/tableshift-comparison`](adr/research/tableshift-comparison.md) records and registered
as [P1](EVIDENCE.md#p1-tableshift-readmission-split). The NIST CRC ACS excerpts, scored with SDNist
[`task-2024`][task-2024], as ADR
[`research/crc-acs-comparison`](adr/research/crc-acs-comparison.md) records and registered as
[P4](EVIDENCE.md#p4-nist-crc-acs-excerpts-under-sdnist). UCI Heart Disease under SynthEval's metrics
[`lautrup-2024`][lautrup-2024], beside the heart-disease results Lautrup et al. report in figures
[`lautrup-2026`][lautrup-2026], as ADR
[`research/syntheval-reading`](adr/research/syntheval-reading.md) records and registered as
[P2](EVIDENCE.md#p2-uci-heart-disease-scored-by-syntheval). Each
is a development comparison, outside the confirmatory family. The CRC ACS reading runs only after
the confirmatory ACS run is recorded.

### Synthetic-share ablation

On E6's frame, the training set of each row-adding arm, `bko-direct`, `ctgan`, `tvae`, `cart`,
`bayes-net`, `tabddpm` and `label-bootstrap` (resampled real rows, the control for synthetic adds
nothing), is rebuilt with 2%, 10%, 25%, 50% and 100% of its rows synthetic, the synthetic rows a
replica of the training split's cells, the total held at the training split's size and the test
set unchanged; `real` keeps every real row. Per share and arm the study reads the flagged
measures, on E6's cell `(6-7, male, 1)` flagged by name, and the privacy readings (membership
inference, NNDR, DCR). It asks two things of `bko-direct`: whether its utility at each share is
non-inferior to `real` within the recall margin, and whether its privacy readings are no worse
than each comparator's. ADR
[`research/synthetic-share-ablation`](adr/research/synthetic-share-ablation.md) holds the design
and [E18](EVIDENCE.md#e18-synthetic-share-sweep-on-the-diabetes-130-frame) the runs. It is a
development reading and registers no confirmatory claim.

### Share-based quota

A run that flags cells by the threshold and keeps the default `fill-to` rule asks each flagged cell
for a fixed fill, `fill_to` less its training records. B4 to B6 and E23 to E27 draw at
`expected-size` instead, one of the rules E21 compares. E21 asks the cell for a count read from the
cell: coverage, the rows at which every concept of fused share at least 0.02 appears with
probability at least 0.95, and its multiples by 2, 4 and 8; the expected size, the cell's size were
its label odds its band's other sex's; and the larger of the two. On E12's arms, splits and seeds,
it reads per count how far each arm's added rows sit from the fused shares, the cell's share of the
training set beside `real`'s, and removed-cell recall against the fixed fill. ADR
[`research/share-based-quota`](adr/research/share-based-quota.md) holds the design and
[E21](EVIDENCE.md#e21-share-based-quota-sweep-on-the-diabetes-130-removal) the runs. E21's Result
selects a supported rule by the ADR's Decision 11. It is a development reading and registers no
confirmatory claim.

### Automatic mapping

The mapping table is written by hand. E22 asks whether rows built from a frame's codebook and the
pinned releases, by a lexical rule or by a local model judging the rule's candidates, serve
`bko-direct` as well, on E6's frame and the `diabetes-codes` frame. The reading is automatic minus
hand on `bko-direct`'s removed-cell recall, paired by holdout, branched as the
[control reading rule](#control-reading-rule) branches a contrast at its margin, 0.0480; automatic
minus `bko-nomap` is read beside it, and the permuted hand table is read on the arms that use the
hierarchy, `bko-hier-w` and `bko-tree`. ADR
[`research/automatic-mapping`](adr/research/automatic-mapping.md) holds the design and
[E22](EVIDENCE.md#e22-automatic-mappings-on-the-diabetes-130-removal) the runs. It is a
development reading and registers no confirmatory claim.

### Language-model classifier

On E6's frame, a language model fine-tuned with LoRA on each arm's training set, the training split
plus the arm's fill, is scored beside the tabular classifiers, with the base model, `none` and
`real` as controls ([E11](EVIDENCE.md#e11-lora-classifier-comparison-on-the-diabetes-130-removal)).
It asks whether the arms' ranking survives a different kind of classifier. ADR
[`research/slm-comparison-design`](adr/research/slm-comparison-design.md) holds the design and its
budget of one day of machine time, which no measured design fits (its Decision 8), so the run
waits on the user's decision. It is a development reading and registers no confirmatory
claim.

### Control reading rule

Contrasts: `bko-direct` minus each of `label-bootstrap`, `bko-nomap`
and `prior-shift`, on removed-cell recall, flagged AUC-PR and flagged Brier, at each fraction, on
E6's and E3's frames. Margin on recall: 0.0480, the half-width of E6's `bko-direct` minus CTGAN
interval on removed-cell recall at full removal (+0.0595 [+0.0115, +0.1075]). Flagged AUC-PR and
flagged Brier have no equivalence margin, so their contrasts fall in `above`, `below` or
`inconclusive`. [E12](EVIDENCE.md#e12-control-arms-on-the-diabetes-130-removal) and
[E13](EVIDENCE.md#e13-control-arms-on-the-synthea-removal) register the runs these contrasts read
on E6's and E3's frames. Each contrast falls in one branch:

| Branch | Interval | Reading |
|---|---|---|
| above | wholly above 0 | The claim is made for that measure, frame and fraction |
| equivalent | wholly inside the margin | A tie is reported; the claim is not made |
| below | wholly below 0 | The control is reported better; it joins the confirmatory primary comparators |
| inconclusive | anything else | Reported as inconclusive; no claim |

What follows: every unit proceeds in every branch. Against `label-bootstrap` or `bko-nomap`,
anything but `above` means pooling is reported as the mechanism at that fraction, and a mapping or
structure claim can come only from the arms `bko-hier-0`, `bko-hier-w`, `bko-hier-closed` and
`bko-tree`. The confirmatory primary endpoint is removed-cell recall if the `prior-shift` contrast
is `above` on recall on E6's frame at either fraction; else flagged Brier if that contrast is in
`bko-direct`'s favour (for Brier, where lower is better, the interval of `bko-direct` minus the
control lies wholly below 0); else no superiority hypothesis is registered and the confirmatory run
reports equivalence, privacy and attribution readings. E12 reads the last case, so the
[confirmatory registration](#confirmatory-registration) holds no primary endpoint.

On E6's frame, `bko-direct` minus `bko-nomap` at full removal is `equivalent` by construction:
the two arms draw one distribution there (ADR
[`research/no-mapping-ablation`](adr/research/no-mapping-ablation.md), Consequences), so the
contrast shows no mapping effect rather than measuring one.

The margin's source is E6's Result: `bko-direct` is "above CTGAN by +0.0595 [+0.0115, +0.1075]"
([E6](EVIDENCE.md#e6-diabetes-130-subgroup-removal)); the margin, like the candidate, was taken
from E6 after its results were read. "Wholly inside the margin" means inside -0.0480 to +0.0480.
"Flagged" means scope `flagged-subgroups`. "Each fraction" means E6's 0.985 and 1.0 and E3's 0.9.
For Brier, where lower is better, a claim is an interval wholly below 0, so `above` and `below` in
the table swap for that measure. The branches are read in order: an interval that excludes 0 is
`above` or `below`, and `equivalent` applies only to an interval that includes 0 and lies inside
the margin. The primary endpoint's choice reads the `prior-shift` contrast at E6's two fractions
with each interval at half the family's error rate (Bonferroni over the two looks), so taking
either fraction keeps the family-wise error at its level.

Each control contrast read within one run (E12, E13) is read under the regression and the boosting
model. It is `below` if either model's interval is, `above` or `equivalent` only if both models'
are, and `inconclusive` otherwise; for Brier, `above` and `below` swap as the table's do. The
0.0480 margin applies to each model's recall. The endpoint choice from the `prior-shift` contrast
needs both models at confidence 0.975 at a fraction. A contrast read across two runs (E22) is
branched on the regression alone, the rule its reading fixed; the boosting model's contrast
across runs, which `compare --beside` reads, is reported and decides nothing.

### Matched-control reading

[E19](EVIDENCE.md#e19-matched-knowledge-controls-on-the-diabetes-130-removal) reads its arms (ADR
[`research/matched-knowledge-controls`](adr/research/matched-knowledge-controls.md)) by one primary
contrast: `bko-direct` minus `bko-pool-random` on removed-cell recall at the thin fraction, 0.985,
on `diabetes`. The claim that K's choice of which fields to pool adds recall is made only when the
regression's and the boosting model's 0.95 intervals both lie wholly above 0; `equivalent` uses the
margin of the [control reading rule](#control-reading-rule), 0.0480, and the branches are read as
that rule reads them. Every other E19 contrast is secondary and descriptive, and a secondary claim
is Holm-adjusted within its fraction. At full removal only `bko-direct` minus `bko-nomap` is left
unread, since there the two arms draw one distribution on E6's frame (ADR
[`research/no-mapping-ablation`](adr/research/no-mapping-ablation.md), Consequences).

The Holm family of a fraction, 0.985 or 1.0, is every secondary regression recall contrast on the
removed cell at that fraction, across both of E19's frames, `diabetes` and `diabetes-supported`;
the boosting model's contrasts are reported unadjusted. The supported runs, `e19-supported-thin`
and `e19-supported-empty` on `diabetes-supported`, carry no Holm-adjusted claim at a fraction
unless that run's `real` minus `none` regression recall interval on the removed cell, at 0.95, lies
wholly above +0.0480.

### Variant inclusion rule

A variant enters `bko-direct-2` when, on each development frame it
runs on, its target measure improves on `bko-direct`'s (interval excludes 0) and its removed-cell
recall is non-inferior within the margin above. Each variant registers one parameter value, except
the `is_a` pseudo-count: of the registered values that pass, the largest enters. `bko-capped`'s
pair of limits, a donor floor of 2 and a reuse cap of 1, is one registered value. `bko-micro` is a
variant of its own that refines `bko-capped`'s: its one registered value, a mean over 3 donors at
`bko-capped`'s limits, is read against `bko-capped` rather than `bko-direct`. It enters only if
`bko-capped`'s value enters and, on each development frame it runs on, `bko-micro`'s target
measure improves on `bko-capped`'s (interval excludes 0) with removed-cell recall non-inferior to
`bko-capped`'s within the margin above. The closed arm `bko-hier-closed` is an ablation and
registers no value.

Each variant's target measure is the one its register entry names. A variant passes only if it
passes at each removal fraction of each frame it runs on. The regression decides; the boosting
model is reported. "Improves" means the target's own interval lies wholly on the measure's better
side of 0: `privacy`'s line for a match-attack target, and for a count or a classifier measure the
corrected resampled t interval `compare` uses, at 0.95, family 1. The better side is below 0 for
match AUC, counts, `code-share-error` and Brier, and above 0 for recall. Non-inferior means the
regression's recall interval lies wholly above -0.0480. No correction is made across variants or
fractions beyond each interval's own.

### Composite arm

`bko-direct-2` composes two variants that passed the
[variant inclusion rule](#variant-inclusion-rule): `bko-hier-w` at `hierarchy=20.0` and
`bko-coherent`'s change to the free fields. Its development runs draw at the quota rule `expected-size` run-wide, so `bko-direct` is asked the same count. E23
reads it against the in-run `bko-direct` on E6's frame at both removal fractions and on E3's
frame. The deciding contrast is removed-cell recall under the regression, non-inferior when its
interval lies wholly above -0.0480, the [control reading rule](#control-reading-rule)'s margin;
the boosting model's is reported. Beside it the study reads whether each part keeps its own
target, as the variant inclusion rule reads a target: E16's, the narrow-without-broad count of
`contradictions --rows`; E17's, the three Diabetes coherence-rule counts, on E6's frame; and
`privacy`'s `match-auc-outside`, E17's shift. ADR
[`research/bko-direct-candidate`](adr/research/bko-direct-candidate.md) holds the composition and
[E23](EVIDENCE.md#e23-composite-arm-on-the-diabetes-130-and-synthea-removals) the runs. It is a
development reading and registers no confirmatory claim.

`bko-draw` is the composite over the pairs some record can show, reduced, with each broad concept
drawn given whether any of its narrow ones is present and its conditional capped where its
complement would clamp (ADR
[`research/bkb-direct-generation`](adr/research/bkb-direct-generation.md), Decision 13), under a
donor floor: a unit whose cell holds fewer than 20 records showing the drawn pattern is copied from
the label group's records that show it, the cell's among them (Decision 14;
[Disclosure](#disclosure)), and the free fields of the rows of a cell of 1 to 19 training records
are redrawn without the cell's records, where another training record holds the cell's label. A pool
may itself hold fewer than 20 records, since the floor counts the cell's matching records and not
the pool's. It draws on the confirmatory frames, which `bko-direct-2` refuses. The added draw
improves no target measure, so the variant inclusion rule does not read it.
[E24](EVIDENCE.md#e24-reduced-hierarchy-draw-on-the-diabetes-130-and-uci-removals)'s Configuration
holds the rule that reads it and the runs, and is a development reading too.

### Confirmatory registration

The confirmatory runs, their contrasts and their readings are fixed before anything is fitted, drawn
or scored on a confirmatory dataset.
[E26](EVIDENCE.md#e26-confirmatory-removals-on-support2-physionet-2012-and-nhamcs) registers the
health family, SUPPORT2, PhysioNet 2012 and NHAMCS, and
[E27](EVIDENCE.md#e27-confirmatory-removal-on-acs-pums) ACS PUMS, a separate exploratory family. The
tag `registration/confirmatory` marks the registered commit, and nothing registered changes after it
(ADR [`research/e1-evaluation-protocol`](adr/research/e1-evaluation-protocol.md), The confirmatory
registration).

**Candidate.** `bko-draw`, which ADR
[`research/bko-direct-candidate`](adr/research/bko-direct-candidate.md) names under
[E24](EVIDENCE.md#e24-reduced-hierarchy-draw-on-the-diabetes-130-and-uci-removals)'s rule.

**Primary endpoint: none.** The [control reading rule](#control-reading-rule) chooses the endpoint
from `bko-direct` minus `prior-shift`, and
[E12](EVIDENCE.md#e12-control-arms-on-the-diabetes-130-removal) reads that contrast in
`bko-direct`'s favour on neither recall nor Brier. So no superiority hypothesis and no primary
contrast is registered, and the runs report equivalence, privacy and attribution readings.

**Comparators.** `bko-draw` is read against:

- the six comparison-set arms, `none` among them, with `bayes-net` and `tabddpm`;
- four matched controls. `label-bootstrap` and `prior-shift` are the two E12 reads `below`.
  `hb-marginals` and `eb-marginals` are the two
  [E19](EVIDENCE.md#e19-matched-knowledge-controls-on-the-diabetes-130-removal)'s decision carries
  forward, chosen after its data were read;
- the generators outside the lock, `arf`, `forest-diffusion`, `tabsyn`, `cuts`, `great` and
  `realtabformer`, whatever their development runs score, and the classifier `tabpfn`.

`bko-nomap` reads `equivalent` or `inconclusive` in E12 and E13, never `below`, so it is no
comparator, and neither are `gaussian-copula` and `cart`. `real` is the oracle, not a comparator. An
arm that cannot run on a dataset is left out there; `NOT_RUNNABLE`
(`bko.evaluate.runs_confirmatory`) lists each with its reason.

**Two removals per cell.** ADR
[`research/confirmatory-dataset-selection`](adr/research/confirmatory-dataset-selection.md),
Decision 2, picks each dataset's cell, thin fraction and cutoff from training counts. At 1.0 the
cell is missing, a question of identification. At the thin fraction it is scarce, a question of
estimation. 1.0 runs first and is read first, across the registration: every 1.0 run of E26 and E27
is queued or launched before any thin run, and no thin run's scores are read until every 1.0 family
is read. The tools outside the lock run at 1.0 alone, so each fits once per holdout and dataset.
Every run draws at the quota rule `expected-size`.

**Holdouts.** Seeds 0 to 99 for `bko-draw`, its ablations, the controls, the baselines in the lock,
ARF and TabPFN. ForestDiffusion, TabSyn, CuTS, GReaT and REaLTabFormer run on seeds 0 to 9, the tier
their pilots set (ADR
[`research/tree-ensemble-comparators`](adr/research/tree-ensemble-comparators.md), Decision 7). More
holdouts would buy almost no precision: the corrected variance factor is `1/J + n2/n1` (ADR
[`research/e1-evaluation-protocol`](adr/research/e1-evaluation-protocol.md), Rationale). At the
Diabetes 130 frame's held-out ratio, 0.2505 (`runs/e12-21/scores.csv`), the half-width at 100
holdouts is about 3% above the floor no count goes below, and a contrast whose standard deviation
over holdouts exceeds 0.0489 stays wider than the margin at any count. At the same standard
deviation, 10 holdouts give an interval 1.32 times as wide as 100.

**Margin.** 0.0480 on recall, the [control reading rule](#control-reading-rule)'s, taken from E6 and
not widened for the smaller health cells.

**Families.** Every contrast in this table but TabPFN's is on recall under the regression, source
`augmented`, scope `flagged-subgroups`, at 0.95, over the run's registered holdouts. `HOLM`
(`bko.evaluate.runs_confirmatory`) is authoritative for each family's contrasts, each with the run
it is read in; the table describes them.

Two checks come before a family is read:

- Every `versions` line of its runs' logs, resumed folders included, reads `dirty=false` and
  `commit=` the commit that `git rev-parse 'registration/confirmatory^{commit}'` prints. No `bko`
  command compares them, so the reader lists the distinct ones over every folder of the family's
  runs: each slice's with its `-rows` and `-panel`, the merged folders and any resume's.

      rg -a --no-ignore --no-filename -o 'versions commit=\S+ dirty=\S+' -g '*.log' runs/<run-id> <more>... </dev/null | sort -u

  It must print one line, `versions commit=<that commit> dirty=false`, and nothing on standard
  error, where `rg` names a folder or log it could not read.
- Each run's `scores.log` flags the removed cell alone, as the count filter leaves it. A run that
  flags another cell is reported with its scope named and makes no `above` reading.

| Family | Contrasts | Size | Correction |
|---|---|---|---|
| Comparators, health, 1.0 | `bko-draw` minus each of `none`, `class-weight`, `smote`, `adasyn`, `ctgan`, `tvae`, `bayes-net`, `tabddpm`, `label-bootstrap`, `prior-shift`, `hb-marginals`, `eb-marginals`, `arf`, `forest-diffusion`, `tabsyn`, `cuts`, `great` and `realtabformer`: 18 on SUPPORT2, 18 on PhysioNet 2012, 17 on NHAMCS, which has no `tabsyn` | 53 | Holm |
| Comparators, health, thin | `bko-draw` minus each of the first 12 above, per dataset | 36 | Holm |
| TabPFN, health, 1.0 | `bko-draw` minus `none` on `recall-tabpfn`, per dataset | 3 | Holm |
| Core ablations, per dataset, 1.0 | `bko-draw` minus each of `bko-draw-base`, `bko-draw-nohier`, `bko-draw-nocoherent`, `bko-draw-nomap` and `bko-draw-logic` on SUPPORT2 and on NHAMCS; minus `bko-draw-base`, `bko-draw-nomap` and `bko-draw-logic` on PhysioNet 2012 | 5, 5, 3 | Holm |
| Core ablations, per dataset, thin | `bko-draw` minus each of the five above and `bko-draw-nofloor` on SUPPORT2 and on NHAMCS; minus `bko-draw-base`, `bko-draw-nocoherent`, `bko-draw-nomap`, `bko-draw-logic` and `bko-draw-nofloor` on PhysioNet 2012 | 6, 6, 5 | Holm |
| Paid, one family per fraction | `bko-draw` minus `bko` on SUPPORT2 and PhysioNet 2012 | 2 | Holm; a run not launched counts at p = 1 here and in no other family |
| ACS, 1.0 | `bko-draw` minus each of the 18 less `hb-marginals` and `cuts` | 16 | Holm, exploratory |
| ACS, thin | `bko-draw` minus each of the 12 less `hb-marginals` | 11 | Holm, exploratory |
| ACS core ablations, 1.0 | `bko-draw` minus `bko-draw-base` and `bko-draw-nomap` | 2 | Holm, exploratory |
| ACS core ablations, thin | `bko-draw` minus `bko-draw-base`, `bko-draw-nocoherent`, `bko-draw-nomap` and `bko-draw-nofloor` | 4 | Holm, exploratory |
| Outside every family | `bko-draw` minus `real`; `bko-draw-base` minus each appendix variant; ACS's TabPFN contrast; every boosting, AUC-PR and Brier contrast | none | none, descriptive |

Each core family is one dataset's at one fraction, read in that dataset's core run, and a Size cell
lists SUPPORT2's, NHAMCS's and PhysioNet 2012's in that order. The thin families read the donor
floor, as `bko-draw` minus `bko-draw-nofloor`. `bko-draw-nofloor` is an arm of the thin core runs
alone: at 1.0, in a run that flags the emptied cell alone, the floor changes no pick and no cell is
redrawn apart, so its fill is `bko-draw`'s bytes.

On PhysioNet 2012 and ACS `bko-draw` keeps no `is_a` pair, so it draws `bko-draw-nohier`'s bytes,
both under the donor floor. `bko-draw` minus `bko-draw-nohier` is 0 by construction there and enters
no family. `bko-draw-nocoherent` there is the floored draw with no free field redrawn. At 1.0, in a
run that flags the emptied cell alone, the floor changes no pick, so it draws `bko-draw-base`'s
bytes: its contrast repeats `bko-draw-base`'s and enters no family. At the thin fraction the count
filter leaves the thinned cell 5 to 19 training records (ADR
[`research/confirmatory-dataset-selection`](adr/research/confirmatory-dataset-selection.md),
Decision 2). That is under the floor of 20, both for the matching records a pick reads and for the
total the redraw counts, so `bko-draw-nocoherent` differs from `bko-draw-base` by the floor and both
contrasts enter. The one with `bko-draw-nocoherent` reads the coherent free fields alone, their
redraw floor among them, and the one with `bko-draw-base` reads them and the floor together.

A family's `p_holm` ([`holm-1979`][holm-1979]) is read in two passes of `paired`:

1. One invocation per run of the family, with no `--holm-with`, writes each contrast's `p`. It reads
   the family's contrasts and nothing else, so a boosting or AUC-PR contrast takes an invocation of
   its own.
2. One invocation per run, with `--holm-with` naming every other first-pass file of the family and
   `--holm-family` the family's name in `HOLM`, writes its `p_holm`. It takes the size from `HOLM`,
   and refuses a contrast that is no member by its run and two arms, and a member given twice. It
   does not check the measure, so the reader does.

Only the second pass's `p_holm` is cited. Every second-pass log of a family holds the same
`paired holm-family` line: the family's name, its size, its defined contrasts, and the members that
count at p = 1, `absent` from every file or `undefined`.

The file each pass reads depends on the measure. `recall`, `recall-hgb`, `auc-pr` and `auc-pr-hgb`
come from the `scores.csv` that `score` writes, merged over a sliced run's slices. `recall-tabpfn`,
`brier` and `brier-hgb` come from the `scores.csv` that `panel` writes, merged the same way.

**Decision table.** The regression's interval and the boosting model's each take a branch of the
[control reading rule](#control-reading-rule), and the two combine as that rule combines a contrast
within one run:

| Regression \ boosting | above | equivalent | inconclusive | below |
|---|---|---|---|---|
| above | above | inconclusive | inconclusive | below |
| equivalent | inconclusive | equivalent | inconclusive | below |
| inconclusive | inconclusive | inconclusive | inconclusive | below |
| below | below | below | below | below |

The correction comes after. A combined `above` in a Holm family stands only when the regression
contrast's `p_holm` is below 0.05, and is otherwise written
`inconclusive (above before correction)`. `below` and `equivalent` stand unadjusted, with `p_holm`
printed beside them, so no correction hides a reading against the candidate. With no primary
endpoint, an `above` is a secondary reading for its dataset, fraction and comparator, never the
paper's claim. A `below` names the comparator as better on that dataset and fraction. It would be
the reversal reading of ADR
[`research/bko-direct-candidate`](adr/research/bko-direct-candidate.md) only on a registered primary
measure, and none is registered.

A contrast of the TabPFN family combines with no other model. It is branched on its own 0.95
interval alone, by the control reading rule's `above`, `below`, `equivalent` and `inconclusive`. Its
`above` stands only when its own `p_holm` in that family is below 0.05, and is otherwise written
`inconclusive (above before correction)`. Its `below` and `equivalent` stand unadjusted.

These are read beside the families and carry no claim:

- flagged AUC-PR and flagged Brier under both models, each interval `above`, `below` or
  `inconclusive` with no margin, the first two swapped for Brier;
- `privacy` at 0.95, each arm against its run's reference arm per scope, unadjusted and with no
  verdict. The reference is `bko-draw`, or `bko-draw-base` for the appendix variants;
- `attribution` over a `trace` of `bko-draw`'s fill at holdout 0 of each main run;
- `truth`, `representativeness`, `contradictions --rows` and `panel`.

The Configurations of E26 and E27 list the readings by name. A reading they do not list is
exploratory when reported.

**Platform.** Every stage of a confirmatory run that checks a fill or a score against the run's
folder (`rows`, `privacy`, `trace`, `panel` and `shared`) runs on the platform that scored the run.
A contrast across two runs pairs runs scored on one platform, or is reported with the count of
holdouts on which their shared arms' scores differ. [DEVELOPMENT.md](DEVELOPMENT.md#platforms),
Platforms, holds what differs between platforms, and unit
[`coherent-draw-platform-bytes`](../tasks/coherent-draw-platform-bytes.md) looks for the cause.

**Runs that stop.**

- **A cause outside the code** is one of these: a power loss; a reboot; a process killed by a
  signal, an operator's stop included; the semaphore limit; a full disk; the queue's `refused`
  state, which marks a job the queue would not start or commit; and, for a paid run, a stop the API
  caused or an error for the credential or the account, as the paid rule below defines them. An
  error the code raises because of one of these is that cause's. Every other refusal, fit failure or
  error the code raises is the code's, and so is a stop nobody can classify. A paid run's stop by
  its ceiling or its projection is neither, and has its own rule below.
- A refusal that starts nothing is no stop of a run, and the command is given again once its cause
  is removed. `launch` refuses so on battery power. `queue run` refuses so, before any job starts,
  on battery power, while a live runner or job holds the tag's lock, in a checkout with uncommitted
  changes or at another commit than the tag's, for other requests, cores, GPU slots or data root
  than the tag records, and for a plan its planner refuses. A refusal of a stopped paid run's call
  log is not one of these, and has its own rule below.
- Before any resume, the queue runner's own log is kept, since a resume clears each requeued job's
  exit, signal and reason from the queue's state. The resume itself keeps the job's stage logs,
  under `runs/queue/<tag>/kept/`. Each stop is classified from those logs and the runner's, or from
  a paid run's own logs, and its cause is written in the run's Runs row before anyone opens that
  run's scores. The row also lists each resume and cites the runner's log by sha256.
- After a power loss, a tag is resumed before anything is read from its runs. The resume runs again
  each complete job whose outputs no longer match the sha256s recorded at its commit, and every job
  that needs it, directly or through another. A finished stage whose files or whose marker's bytes
  are lost, or that follows a damaged job, is discarded and its job requeued (ADR
  [`tooling/run-queue`](adr/tooling/run-queue.md), Check on resume). A paid run is outside this
  check, and its files are bound by the sha256s its Runs row records once it completes.
- A stage whose marker file is absent counts as unfinished, so outputs its job had already moved
  stay in `runs/`. The queue then refuses the tag, for a folder it did not complete, or the job, for
  a target that holds other bytes than the stage's. Where the target is one that the job's own
  earlier attempt left, neither refusal is the code's: the operator moves the target under the tag's
  `kept/`, records the move in the run's Runs row, and resumes the tag. A target that nobody can
  show to be the job's own is another writer's.
- A tag cannot be resumed when its `queue.json` is missing or cannot be read as a queue state, or
  when the system refuses, on a resume and again when the command is repeated, to read a marker or
  an output. That is a cause outside the code. Each run of the tag is first classified from the logs
  that remain. A run stays as its Runs row then records it where that is ended finally, or complete
  with files that still match the row's sha256s. Every other run of the tag is run again whole,
  under a new queue tag and into fresh folder ids, and its old folders are kept and not read.
- A free run stopped by a cause outside the code is resumed with the identical command until it
  completes or ends by the code. The resumes have no cap but the rule for repeated kills below. A
  job the queue refuses for needing more GPU slots than its tag was started with runs again under a
  new tag. A job refused because the checkout had moved or was dirty runs again once the checkout is
  restored, however often that happens. Any other job that fails or is refused again for the same
  reason on such a resume, with no new cause outside the code but the queue's own refusal, has met
  the code's refusal. A target that holds another writer's bytes ends a job so.
- A job of a free run, or a paid run, stopped three times running by a signal that killed it or a
  process it started, with no power loss, reboot or operator's stop among the three, has met the
  code's refusal, and that is final. The three need not kill the same process. A comparator's child,
  a parallel attempt's child and a pool's worker are such processes, and the error the code raises
  for one is a kill here. A broken pool's error names no signal, so the system's own log must show
  the kill; without it nobody can classify the stop. A child that the code itself kills, as at a
  time limit, is no such kill. `launch`'s supervisor does not count kills, so a resume it makes
  after the third is not read.
- A stop that is the code's is final. The run is recorded as it ended, and nothing registered
  changes. Beside the jobs of the power-loss rule, a resume requeues every job of its tag that is
  not complete and has no finished stage, so it can rerun a job that ended by a refusal or a fit
  failure of the code. The rerun of such a job is not read, nor is any merge or reading made from
  it: the first ending is the run's record.
- A comparator fit that passes its registered time ceiling, or a comparator's draw that passes its
  draw timeout, is recorded did-not-finish, and that is final (ADR
  [`research/tree-ensemble-comparators`](adr/research/tree-ensemble-comparators.md), Decision 7).
- A run that does not finish its holdouts gives no contrast. Its contrasts count in their family at
  p = 1, which is what `--holm-family` computes, so a stopped run cannot shrink its family (ADR
  [`research/paired-contrast-reading`](adr/research/paired-contrast-reading.md), Decision 4).
- No family is read until each of its runs is complete, has ended finally or, for a paid run, is
  recorded as not launched. A paid run so recorded when its family is read stays not launched: a
  later launch of it is a new named run, outside this registration.
- A paid run launches only on the user's word. A resume that raises its ceiling, or that follows a
  stop by its ceiling or its projection, needs the user's word again, given before anyone opens its
  scores. E26 records the word and whether it came before or after the first confirmatory score was
  read: its Configuration, Paid runs, for the launches, and its Runs row for a raised ceiling. A run
  whose higher ceiling the user declines ends there as unfinished: no contrast, and p = 1 in its
  family. The projection is the spend after `projection_after` holdouts, scaled to every holdout.
- A paid run stopped by a cause outside the code is resumed under the ceiling it ran under, without
  the user's word. The resumes have no cap but the rule for repeated kills above. A stop the API
  caused is an API failure or an idle call that `launch`'s supervisor resumes
  ([DEVELOPMENT.md](DEVELOPMENT.md#evaluation), Supervision). An error the API returns for the
  credential, the account or its credit, a 401 or a 403 among them, is a cause outside the code too,
  and the run resumes once it is fixed. Any other API error that the supervisor does not resume is
  the code's. Where the supervisor does not resume the run, or its `--retries` ran out, the operator
  does, with `launch --resume`.
- A stopped paid run whose last call log that holds a call is refused by `launch --resume`, or by
  the `score` it starts, ends there as unfinished: no contrast, and p = 1 in its family. It is never
  started afresh, which would draw new paid replies. This holds for a log that a power loss damaged
  and for a resume that stopped while it replayed
  (`cleanup:generate/resume-refuses-damaged-or-replaying-log`). A refusal for want of a raised
  ceiling is no refusal of the log.
- A paid run stopped before any call was logged drew nothing, and is launched again as a first
  launch. Where a power loss leaves it in doubt whether a call was logged, the log counts as
  damaged.

**Expected precision.** Many contrasts are expected to read `inconclusive`. These are the
half-widths of the 0.95 intervals on removed-cell recall under the regression in the development
runs, each over 100 holdouts unless its row says 10. The UCI row alone pools other flagged cells. Of
E21's quota rules the rows hold `expected-size`'s contrast with CTGAN alone, the rule the
confirmatory runs draw under. Of E22's other mappings they hold `diabetes-codes-auto-local` alone,
in `bko-draw`'s contrast. The candidate's own rows, `bko-draw` minus another arm, are E24's and
E25's, drawn at `expected-size` too. Those against a tool outside the lock pair E25's runs with B4's
and B6's, scored on another platform
([E25](EVIDENCE.md#e25-core-ablations-of-bko-draw-on-the-diabetes-130-and-synthea-removals), Result,
Comparator pairing); the confirmatory runs hold both arms in one run. The contrasts with CTGAN,
SMOTE and E13's comparators are read from `compare`'s `criteria.log`, the others from `paired`. The
Diabetes 130 cell holds 317 test label-1 records per holdout and the Synthea cell 13.

| Development contrast | Half-width | Read from |
|---|---|---|
| A variant of `bko-direct` minus `bko-direct`, Diabetes 130 | 0.0054 (`bko-hier-0` at 1.0) to 0.0424 (`bko-draw` at 0.985 on `diabetes-groups`) | `runs/e16-32/paired.csv`, `runs/e24-112/paired.csv` |
| `bko-draw` minus `bko-direct`, `diabetes-groups` | 0.0204 at 1.0, 0.0424 at 0.985 | `runs/e24-68/paired.csv`, `runs/e24-112/paired.csv` |
| `bko-draw` minus `bko-coherent`, `diabetes-groups` | 0.0171 at 1.0, 0.0215 at 0.985 | `runs/e24-68/paired.csv`, `runs/e24-112/paired.csv` |
| `bko-draw` minus `bko-direct`, `diabetes-codes-auto-local` | 0.0152 at 1.0, 0.0345 at 0.985 | `runs/e24-59/paired.csv`, `runs/e24-117/paired.csv` |
| `bko-draw` minus `bko-direct`, UCI with `(<55, male, 1)` removed, recall pooled over the run's three flagged cells, `(<55, female, 1)`, `(<55, male, 1)` and `(>=55, female, 1)` | 0.0525 | `runs/e24-114/paired.csv` |
| `bko-draw` minus a core ablation, `diabetes` and `diabetes-groups` | 0.0124 (`bko-draw-nohier` at 0.985 on `diabetes`) to 0.0323 (`bko-draw-logic` at 0.985 on `diabetes-groups`) | `runs/e25-200/paired.csv`, `runs/e25-199/paired.csv` |
| `bko-draw` minus `arf`, Diabetes 130 | 0.0211 at 1.0, 0.0252 at 0.985 | `runs/e25-272/paired.csv`, `runs/e25-270/paired.csv` |
| `bko-draw` minus `tabsyn`, `cuts` or `forest-diffusion` over 10 holdouts, Diabetes 130 | 0.0201 (`tabsyn` at 1.0) to 0.0470 (`cuts` at 0.985) | `runs/e25-262/paired.csv`, `runs/e25-266/paired.csv`; between them `e25-260`, `e25-268`, `e25-276` and `e25-278` |
| `bko-direct` minus `none`, Diabetes 130 | 0.0257 at 1.0, 0.0392 at 0.985 | `runs/e19-54/paired.csv`, `runs/e19-50/paired.csv` |
| `bko-direct` minus CTGAN, Diabetes 130 | 0.0480 at 1.0, the margin's own source, and 0.0506 at 0.985 | `runs/e12-33/criteria.log`, `runs/e12-27/criteria.log` |
| `bko-direct` minus CTGAN at the `expected-size` quota, Diabetes 130 | 0.0443 at 1.0, 0.0501 at 0.985 | `runs/e21-156/criteria.log`, `runs/e21-155/criteria.log` |
| `bko-direct` minus SMOTE, Diabetes 130 | 0.0257 at 1.0, where SMOTE scores as `none`, and 0.0494 at 0.985 | `runs/e12-33/criteria.log`, `runs/e12-27/criteria.log` |
| `bko-direct` minus a registered matched control, Diabetes 130 | 0.0185 (`prior-shift` at 1.0) to 0.0390 (`label-bootstrap` at 0.985) | `runs/e12-35/paired.csv`, `runs/e12-29/paired.csv` |
| `bko-direct-2` minus `bko-direct`, Synthea at 0.9 | 0.0390 | `runs/e23-45/paired.csv` |
| `bko-draw` minus a core ablation, Synthea at 0.9 | 0.0196 (`bko-draw-nohier`) to 0.1126 (`bko-draw-logic`) | `runs/e25-201/paired.csv` |
| `bko-draw` minus `arf`, Synthea at 0.9 | 0.0696 | `runs/e25-274/paired.csv` |
| `bko-draw` minus `tabsyn` or `forest-diffusion` over 10 holdouts, Synthea at 0.9 | 0.0825 (`tabsyn`) and 0.1040 (`forest-diffusion`) | `runs/e25-264/paired.csv`, `runs/e25-280/paired.csv` |
| `bko-direct` minus a comparator of E13 that this registration holds, Synthea at 0.9 | 0.0528 (`adasyn`) to 0.1338 (`class-weight`) | `runs/e13-5/criteria.log` |
| `diabetes-supported` | 0.0248 (`bko-direct` minus `label-bootstrap` at 1.0) to 0.1138 (`bko-direct` minus `hb-marginals` at 0.985) | `runs/e19-55/paired.csv`, `runs/e19-51/paired.csv` |

The confirmatory health cells hold 64 to 105 test label-1 records per holdout, fewer than Diabetes
130's and more than Synthea's, so their intervals may be wider than the margin. No point prediction
is registered, because the test count alone does not give one. By the square root of the count, a
Synthea half-width would be 4.9 times the Diabetes 130 one. It is 2.4 and 3.7 times for the contrast
with `none` (`runs/e13-5/criteria.log` against the `none` row above), and between 1.0 and 5.3 times
for the contrasts between two arms.

What is expected, stated before any run:

- CTGAN's contrast at 1.0 has a half-width near the margin or above it, so it is unlikely to read
  `equivalent`: on Diabetes 130 it is 0.0480 in E12 and 0.0443 at `expected-size` in E21, with 317
  test label-1 records against the confirmatory cells' 64 to 105;
- most intervals at the thin fraction straddle the margin;
- the boosting model reads wider on most contrasts. In E12, E16, E17, E19, E23 and E25 on E6's
  frame, and in E24 and E25 on `diabetes-groups` and `diabetes-codes-auto-local`, E25's pairings
  with the tools outside the lock left out, its half-widths run from 0.0145 (`bko-hier-0` minus
  `bko-direct`, `runs/e16-29/paired.csv`) to 0.1162 (`bko-direct` minus `prior-shift`,
  `runs/e12-29/paired.csv`). `equivalent` needs both models, so this makes it rarer still;
- `above` and `below` stay readable where a difference is large beside its half-width, as
  `bko-direct` minus `none` is in both Diabetes 130 runs.

Full removal cannot show what the ontology adds. Every removed cell is an age band, a sex and a
label, and the ontology says nothing about age or sex. At 1.0 the direct draw takes every concept
share from the label group (ADR
[`research/no-mapping-ablation`](adr/research/no-mapping-ablation.md), Consequences), and E12 and
E19 read `bko-direct` `above` no data-only control there. The thin runs are where E12's control
finding can replicate in full.

[acs-nd]: https://www.census.gov/data/developers/about/terms-of-service.html
[borisov-2023]: https://arxiv.org/abs/2210.06280
[cai-2025]: https://arxiv.org/abs/2502.20260
[carriero-2025]: https://doi.org/10.1002/sim.10320
[chawla-2002]: https://doi.org/10.1613/jair.953
[clore-2014]: https://doi.org/10.24432/C5230J
[colorectal-nd]: https://pmc.ncbi.nlm.nih.gov/articles/PMC11330441/
[cwe-nd]: https://cwe.mitre.org/about/termsofuse.html
[dalpozzolo-2015]: https://doi.org/10.1109/SSCI.2015.33
[efron-1975]: https://doi.org/10.1080/01621459.1975.10479864
[fecho-2022]: https://doi.org/10.1111/cts.13301
[fecho-2025]: https://doi.org/10.1111/cts.70284
[gardner-2023]: https://arxiv.org/abs/2312.07577
[gelman-2006]: https://doi.org/10.1017/cbo9780511790942
[hasny-2026]: https://arxiv.org/abs/2512.19602
[he-2008]: https://doi.org/10.1109/IJCNN.2008.4633969
[hoeffding-1963]: https://doi.org/10.1080/01621459.1963.10500830
[hollmann-2025]: https://doi.org/10.1038/s41586-024-08328-6
[holm-1979]: https://www.jstor.org/stable/4615733
[hpo-2026]: https://github.com/obophenotype/human-phenotype-ontology/tree/920d4eb3608b50a2c19ddb10290224ab35a759c5/src/ontology
[jackson-2019]: https://doi.org/10.1186/s12859-019-3002-3
[johnson-2021]: https://doi.org/10.13026/4mxk-na84
[johnson-2023]: https://doi.org/10.13026/dp1f-ex47
[jolicoeur-martineau-2023]: https://arxiv.org/abs/2309.09968
[juwara-2024]: https://doi.org/10.1016/j.patter.2024.100946
[kallus-2019]: https://arxiv.org/abs/1902.05826
[kazakov-2014]: https://doi.org/10.1007/s10817-013-9296-3
[kev-nd]: https://github.com/cisagov/kev-data
[kim-2022]: https://doi.org/10.1371/journal.pone.0271260
[kim-2026]: https://arxiv.org/abs/2606.03347
[lautrup-2024]: https://doi.org/10.1007/s10618-024-01081-4
[lautrup-2026]: https://arxiv.org/abs/2507.19700
[lin-2026]: https://proceedings.mlr.press/v306/lin26p.html
[luo-2022]: https://doi.org/10.1093/bib/bbac409
[manski-2003]: https://doi.org/10.1007/b97478
[matentzoglu-2022]: https://doi.org/10.1093/database/baac087
[mondo-2026]: https://github.com/monarch-initiative/mondo/blob/9bfccbe9217cdfa6a225058bfa6e4bd55512b432/src/ontology/Makefile
[nchs-nd]: https://www.cdc.gov/nchs/policy/data-user-agreement.html
[nhamcs-nd]: https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHAMCS/readme2022.txt
[nhanes-2024]: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/MCQ_L.htm
[nori-2023]: https://arxiv.org/abs/2311.16452
[nvd-nd]: https://nvd.nist.gov/developers/terms-of-use
[polyanskiy-2024]: https://doi.org/10.1017/9781108966351
[saito-2015]: https://doi.org/10.1371/journal.pone.0118432
[santos-2024]: https://doi.org/10.1371/journal.pone.0296864
[seedat-2024]: https://arxiv.org/abs/2312.12112
[silva-2012a]: https://physionet.org/content/challenge-2012/1.0.0/
[silva-2012b]: https://pmc.ncbi.nlm.nih.gov/articles/PMC3965265/
[solatorio-2023]: https://arxiv.org/abs/2302.02041
[strack-2014]: https://doi.org/10.1155/2014/781670
[task-2024]: https://doi.org/10.18434/mds2-3024
[translator-2019]: https://doi.org/10.1111/cts.12591
[unni-2022]: https://doi.org/10.1111/cts.13302
[vandengoorbergh-2022]: https://doi.org/10.1093/jamia/ocac093
[vanderbilt-2026]: https://hbiostat.org/data/
[vcdb-nd]: https://github.com/vz-risk/VCDB
[vero-2024]: https://proceedings.mlr.press/v235/vero24a.html
[watanabe-1960]: https://doi.org/10.1147/rd.41.0066
[watson-2023]: https://arxiv.org/abs/2205.09435
[welvaars-2023]: https://doi.org/10.1093/jamiaopen/ooad033
[xu-2019]: https://arxiv.org/abs/1907.00503
[zhang-2024]: https://arxiv.org/abs/2310.09656
