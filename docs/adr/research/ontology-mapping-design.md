---
status: accepted
topic: research
created: 2026-10-16
updated: 2026-12-27
---
# The ontology mapping: pinned OBO releases read by pronto, and a typed table of sourced rows

## Context

RESEARCH, Represent, asks the BKO to map ontology concepts to dataset fields, starting with the
disease label and chest-pain type; to document each mapping's source, encoding and limits, with
clinician review where available; to govern numeric fields by separately specified range
constraints; and to exclude from scope any concept without a defensible field
([`docs/RESEARCH.md`](../../RESEARCH.md#represent)). The 2-pager names three tools for ontology
access: owlready2, pronto and OLS4. The gate is offline: it reads no download and makes no request.

Measured on 2026-10-16 on the MONDO and HPO releases `bko.datasets.sources` holds:

- **MONDO carries `property_value: skos:exactMatch SCTID:<code>` annotations.** The Synthea
  ablation's SNOMED-CT code sits on the myocardial ischemia concept and on no other live term.
  Measured on 2026-10-27: the Synthea disorder codes of essential hypertension, type 2 diabetes,
  hyperlipidemia, myocardial infarction, ST-elevation myocardial infarction and stroke each sit on
  one live MONDO concept; the code of acute non-ST-elevation myocardial infarction sits on none.
- **MONDO carries ICD-9 references only as `xref: ICD9:<code>` lines**, never as a
  `skos:exactMatch`. Measured on 2026-11-02: an ICD-9 xref's qualifier takes several shapes (a
  `source` naming another ontology's class, or `MONDO:equivalentTo` or `MONDO:relatedTo` with
  `MONDO:i2s`, or none), and pronto keeps the id only; fastobo, the parser pronto runs, reads
  the qualifiers. Of the Diabetes 130 diagnosis categories
  the table maps, 428 sits on heart failure and congestive heart failure and 491 on bronchitis and
  chronic bronchitis; each other sits on one live concept. No live concept carries ICD9:414.
- **HPO carries no SNOMED-CT reference.**
- **pronto read both releases**, with every term converted to standard-library values, no import
  and no warning.

[E9](../../EVIDENCE.md#e9-elk-hierarchy-and-the-logic-only-ablation) records whether ELK, a classifier
for EL+bottom (EL with the bottom concept) within the OWL 2 EL profile, derives subclass links the
loaded hierarchy lacks, or the reverse. MONDO's release build runs ELK through ROBOT, a Java
command-line tool distributed as a jar
([`mondo-2026`](../../literature.md#ontologies-reasoners-and-knowledge-graphs)); HPO's release build
runs no reasoner, builds `hp.owl` as a merge of the editors' file and builds `hp.obo` from a
different artefact, its simple non-classified release
([`hpo-2026`](../../literature.md#ontologies-reasoners-and-knowledge-graphs)).

`bko.datasets.uci` records the codebook of every categorical field, but no unit or range for a
numeric one. owlready2 is the lock's only package that ships an sdist alone, so it builds Cython on
every clone that installs its extra.

## Decision Drivers

* **Must name a source for every row**, so a reader can check each mapping against what it cites.
* **Must keep the gate offline and deterministic.**
* **Must let downstream stages read the table without a parser.**
* **Should build no sdist on a fresh clone.**
* **Should make the BKO's scope explicit**, so an unmapped concept is not read as a gap.

## Decision

We will **read pinned GitHub release OBO files with pronto, and hold the mapping as typed
constants in `bko.ontology.mapping`, each row naming its source.**

- **Ontology access**: the MONDO and HPO GitHub release OBO files, parsed by pronto; DO, which only
  `bko.ontology.santos` reads, from its release tag's `src/ontology/doid.obo`, since DO's GitHub
  releases carry no assets.
- **Pins and fetch**: the releases are `MONDO`, `HPO` and `DO` in `bko.datasets.sources`, with the size
  and sha256 `bko.datasets.sources` holds; `bko.ontology.releases.load_releases` calls
  `bko.datasets.fetch.ensure` for the commands that read them. Releases are held per dataset:
  the evaluate stage alone reads a dataset's releases through
  `bko.evaluate.data.dataset_releases(dataset, context)`. A dataset may hold its own release map:
  a catalog entry's `releases`, which ACS's uses to add the Occupation Ontology, OccO, beside HP
  (ADR [`research/acs-frame`](acs-frame.md)); every other dataset reads `context.releases`, HP and
  MONDO. The `ontology check` command loads each prefix its rows name, from its own `RELEASES`
  or, for a prefix those lack, a catalog entry's map. The app, `gaps`, `generate`, `fusion` and
  `ontology` commands each serve one dataset per run and read their `Context.releases`. A
  command that reads several datasets loads one release per prefix, and the contradiction census
  refuses two datasets that pin one prefix to different releases. An OWL-only release is a
  `Source` whose `filename` ends `.owl`. Its conversion refuses an OWL file that names an import,
  then runs the pinned ROBOT jar's `convert` to OBO at fetch time. The OBO sits beside the OWL in
  its snapshot directory, named `<owl stem>.robot-<jar sha256[:16]>.obo`, so a snapshot that
  fails its pin is removed with it and a re-pinned jar converts again. Later loads reuse it, and
  every load logs its size and sha256. A converted file the loader refuses is a
  `ReleaseFormatError` (exit 3), as for any release.
- **Parse cache**: `bko.ontology.release_cache` stores each release's parsed `Ontology` as JSON
  beside the file the parser reads (the converted OBO for an OWL-only release), named
  `<parsed file>.parsed.json`, never pickle. Its key is the release name, the parsed file's sha256
  as read on disk, the ROBOT jar's sha256 (for a converted release), the pronto and fastobo
  versions, and a digest of every `.py` file under the packages `release_cache.PACKAGES` names
  (`bko.ontology`, `bko.datasets` and `bko.core`), so an edit to any module there rebuilds every
  cache. A cache whose key or schema differs from the current one is rebuilt, and so is one that
  cannot be read or decoded, with a warning; a decode refuses a replayed record whose logger is
  outside `bko.ontology` or whose level is not a standard one. A cache is written to a temporary
  file made with `mkstemp`, given the parsed file's mode, and moved into place, so processes that
  start together leave one whole file. A cache is written only while `bko.ontology` logs at INFO or
  below and `logging.logThreads` is true; otherwise a load still reads a cache already written, but
  a miss parses, writes nothing and logs a `skipped` line. The cache holds the `bko.ontology`
  records the parse logged on its own thread (the CWE and VERIS readers' parse lines, the OBO
  loader's parse warnings), and a hit replays them verbatim. A replayed line carries the writing
  run's text, so a cache copied with its release to another path replays the old path.
  `load_releases` logs the `parser` line and each `release` line on every load, outside the cache,
  so a hit and a fresh parse differ only in the `release cache` line on logger
  `bko.ontology.releases`: `release cache hit release=<name> path=<cache> bytes=<n> sha256=<hex>`,
  the same with `miss`, and at WARNING
  `release cache rebuild release=<name> path=<cache> reason=<reason> bytes=<n> sha256=<hex>`, where
  the reason is `unreadable`, `schema`, `key` or `shape`. Three more lines log at WARNING, and in
  each the load returns the parse:
  `release cache unwritten release=<name> path=<cache> reason=<reason> error=<error>` when the cache
  cannot be encoded or written, where the reason is `miss` for a first write or the rebuild's
  reason; `release cache skipped release=<name> path=<cache> reason=<reason> cause=<cause>` when the
  logging conditions above do not hold, where the cause is `threads` or `level`; and
  `release cache unkeyed release=<name> path=<cache> error=<error>` when the key cannot be built (a
  package version or a module that cannot be read), in which case nothing is written. `path`,
  `bytes` and `sha256` name the cache file.
- **Loader output**: `bko.ontology.obo` is the only module that imports pronto or fastobo; it
  returns frozen standard-library `Ontology` and `Term` values with sorted tuples and a sorted term
  map. A term keeps each xref's qualifiers, read by a second fastobo pass over the same path since
  pronto drops them, and the literal `property_value`s of `ANNOTATION_PREDICATES`: OccO's SOC id,
  `OCCO:00000008`, which an occupation row is checked against.
- **Table form**: typed `Final` constants in `bko.ontology.mapping`, with the row types in
  `bko.ontology.schema`. The range constraints belong to a frame, so they are defined in
  `bko.datasets` (`RangeConstraint` in `bko.datasets.frames`, UCI's `RANGES` in
  `bko.datasets.uci`), and `bko.ontology.schema` and `bko.ontology.mapping` re-export them.
- **Row meaning**: when every clause of a row holds for a record, the record shows the row's
  concept (SSSOM `skos:broadMatch`, with the dataset state as subject). Rows record presence only.
- **Mapping rule**: a field state maps to a concept when `heart-disease.names` names the concept,
  when a cited guideline defines the concept by a cutoff on the field, or when the Cleveland
  protocol papers (Detrano 1985) define the field's finding. Every row records its limits. The
  resting blood pressure cutoff is 130 mm Hg.
- **Cutoff sources**: a cutoff row's source is the work it read the cutoff in. Where the work
  that defines the cutoff cannot be read, an open primary record that reproduces the definition,
  an adapted table included, stands in: the row's source is that record, its limits name the
  original, and the original stays `not-fetched` in
  [`docs/literature.md`](../../literature.md). SUPPORT2's and PhysioNet 2012's SIRS and SOFA
  rows read `bone-1992` and `vincent-1996` in `singer-2016`; NHANES's blood pressure rows read
  `whelton-2018` in `muntner-2018`, and its cholesterol rows `ncep-2001` in `nhlbi-2001`. UCI
  Heart Disease's field rows are the exception: `trestbps` cites `whelton-2018`, `chol`
  `ncep-2001`, and `oldpeak` and `slope` `gibbons-2002`, each an original not fetched, since
  run folders of `uci` are re-read under identity checks and its rows stay as they are.
- **Concept matching**: a dataset item, a field, a state or a flag its documentation names, maps
  to the nearest live term whose name or `EXACT` synonym names the item's condition or
  impairment. ADR [`research/acs-frame`](acs-frame.md) Decision 5 maps four of ACS's six
  disability items this way, and ADR [`research/nhamcs-frame`](nhamcs-frame.md) Decision 6
  NHAMCS's chronic flags, with its order of releases and its rule for an item naming several
  conditions. An item whose
  only naming term is obsolete maps through that term's `replaced_by` to the live term; no
  current row maps that way. A code row reads a code annotation instead, under the rules of ADRs
  [`research/diabetes-diagnosis-codes`](diabetes-diagnosis-codes.md) and
  [`research/nhamcs-frame`](nhamcs-frame.md).
- **Scope**: a concept is in scope when a row maps it or it is an `is_a` ancestor of a mapped
  concept in its release, reached through classes with the release's prefix. Every other concept is
  out of scope; `OUT_OF_SCOPE` records the near misses considered and why each was rejected, and the
  check refuses one that is an `is_a` ancestor of a mapped concept. Each dataset's BKO holds the
  part of this scope its own rows reach: the field mappings' concepts for UCI Heart Disease and the
  code mappings' for Synthea, each with its `is_a` ancestors in its release, following only parents
  with the release's prefix.
- **Synthea code rows**: a Synthea disorder code maps to the one live MONDO concept that carries
  its `skos:exactMatch`, applied mechanically: ST-elevation myocardial infarction maps because its
  code has one, beside myocardial infarction. `CODE_MAPPINGS` holds ischemic heart disease and six
  rows for hypertension, type 2 diabetes, hyperlipidemia, myocardial infarction, ST-elevation
  myocardial infarction and stroke. A disorder code of these named conditions with no such
  concept is an `UnmappedCode` row in `UNMAPPED_CODES` with its reason, and the check refuses one
  that gains a live `skos:exactMatch`; the population's other codes with no match, such as type 2
  diabetes complications, have no row. No finding or situation code joins.
- **Synthea field rows**: the Synthea frame's guidance reads field rows derived from
  `CODE_MAPPINGS`, not a second table (ADR
  [`research/synthea-downstream-design`](synthea-downstream-design.md)). Each code row other than
  ischemic heart disease becomes a `FieldMapping` with the clause `Codes(<its indicator column>,
  {1})` and the row's concept, label and source, and ischemic heart disease becomes the label row,
  `Codes(target, {1})`. `bko.ontology.frames.SYNTHEA_FIELD_ROWS` holds them.
- **No out-of-scope row above a mapped concept**: once type 2 diabetes maps, diabetes mellitus
  (MONDO:0005015) is its `is_a` ancestor and so in scope, and it has no out-of-scope row. The
  reason no UCI field grounds it, that `fbs` is one reading, sits in the `fbs` row's limits, which
  name the concept; UCI's scope takes the field mappings' concepts only, so it still excludes
  diabetes mellitus.
- **Diabetes 130 rows**: `bko.ontology.icd9` holds them. An ICD-9 row (`ICD9_MAPPINGS`) maps a
  diagnosis category to a live MONDO concept that carries the category's `xref: ICD9:<code>`, and
  declares every live concept carrying that xref; where two do, the row maps the one that spans
  the category's subcodes, and its limits name the other. A category left out because no live
  concept carries its xref is an `UnmappedIcd9` row in `UNMAPPED_ICD9`, and the check refuses one
  that gains a holder. A group row (`GROUP_MAPPINGS`) is an ICD-9 row of the `diabetes-groups`
  frame alone. It may map a range of categories by the range's own xref,
  `ICD9:<first>-<last>`: its `codes` hold every whole category of the range, its `xref` alone names
  the range, and `Icd9Mapping` refuses a row whose codes are not exactly the range's, since the
  check reads the xref and its holders and never the codes. The check covers the group rows; they
  stay outside `ICD9_MAPPINGS`, so no other frame's rows change, and outside `MAPPED`, so the ELK
  comparison's scope does not (ADR
  [`research/diabetes-groups-frame`](diabetes-groups-frame.md)). A lab row (`LAB_MAPPINGS`) maps
  the archive's result states of `A1Cresult` and `max_glu_serum`, verbatim, to an HPO phenotype. The
  `ICD9_MAPPINGS` and `LAB_MAPPINGS` rows' concepts join the table's scope. The `diabetes-codes`
  frame's per-code rows are generated from the release's `MONDO:equivalentTo` xrefs and stay outside
  the scope (ADR
  [`research/diabetes-diagnosis-codes`](diabetes-diagnosis-codes.md)).
- **Coded states**: a frame that holds a measured lab or vital with a cited cutoff keeps it as a
  coded field: `0` = not measured, then one state per band between the cited cutoffs, so a row is
  a `Codes` clause on the abnormal states and a missing value shows no concept. A cutoff read as
  "at or above" puts the value at it in the upper state; one read as "above" keeps it in the
  lower. A numeric field with missing values and no cited cutoff is coded the same way at the
  tertiles of its measured values over the records the frame keeps and maps no concept (ADR
  [`research/support2-frame`](support2-frame.md)). A physiologically implausible recorded 0, in a
  heart rate, a blood pressure, a temperature, a white cell count or a field like them, codes as
  not measured, and a field coded at tertiles takes them once those zeros are masked; each frame
  ADR lists its fields, a field whose 0 is plausible left out (ADRs
  [`research/support2-frame`](support2-frame.md) and
  [`research/physionet2012-frame`](physionet2012-frame.md)).
- **The catalog**: `bko.ontology.catalog.CATALOG` holds each frame over an archive other than UCI
  Heart Disease's, Synthea's and Diabetes 130's, an entry naming its pins, its loader, its frame
  builder, its field rows and, when its rows name another ontology, its own release map.
  `bko.evaluate.data` reaches it through its context's `catalog`, and `bko.gaps` lists each entry's
  training split as its own command, so a new entry edits no stage beyond one `Dataset` member and
  one alternative at each of `bko.evaluate.data`'s four `match` sites. The frames over the Diabetes
  130 archive have no entry: `bko.evaluate.data` loads `diabetes`, `diabetes-codes` and
  `diabetes-groups` through `bko.datasets.diabetes.load_diabetes`, and the TableShift frame through
  `bko.datasets.tableshift.load_tableshift`.
- **Range bounds**: published plausibility tables, the OHDSI Data Quality Dashboard v1.4.1 first
  ([`blacketer-2021`](../../literature.md#gap-detection-and-data-quality)) and the MIMIC-III
  benchmark where the Dashboard rejects a Cleveland record
  ([`harutyunyan-2019`](../../literature.md#gap-detection-and-data-quality)); team-specified where
  no published bound exists, with the reason below. UCI's bounds are `bko.datasets.uci.RANGES`.
- **SNOMED-CT evidence**: MONDO's `skos:exactMatch SCTID:<code>` annotation, which the check
  requires on the mapped concept and on no other live concept, and on no live concept for an
  excluded code.
- **ICD-9 evidence**: MONDO's `xref: ICD9:<code>`, or a group row's `xref: ICD9:<first>-<last>`,
  with that exact id and any qualifier, which the check requires on the mapped concept; the
  release's live holders of the xref must equal the row's declared holders, and an excluded category
  must have none.
- **ELK comparison**: `bko.ontology.elk` runs the pinned ROBOT jar with ELK on the pinned OWL
  files of the same MONDO and HPO releases, as a Java subprocess outside the gate, and compares its
  classification with the hierarchy the OBO releases give (`python -m bko.ontology elk`), as
  ancestor pairs a class holds on one side only. ROBOT runs `reason` with
  `--equivalent-classes-allowed all`, so an inferred equivalence is kept rather than stopping the
  run, then `convert --check false`, so the OBO writer skips its document-structure checks rather
  than refusing a class they reject. The pins are `ROBOT_JAR`, `MONDO_OWL` and `HPO_OWL` in
  `bko.datasets.sources`. No Python module parses OWL; `bko.ontology.elk.read_hierarchy` reads
  ROBOT's classified OBO output (Ruled Out, the hand-written reader's carve-out), an
  `equivalent_to:` line as `is_a` both ways. An HPO pair that differs can come from the build as
  well as from classification: `hp.owl` and `hp.obo` are built from different artefacts.
- **Offline concept check**: none in the gate. `python -m bko.ontology check` checks every concept
  row against the real releases.
- **Extra**: `ontology = ["pronto>=2.7", "fastobo>=0.14"]`, installed by `make setup`; owlready2
  leaves the lock. `ty.toml` reads fastobo, a compiled extension without stubs, as `Any`.
- **Sources vocabulary**: a row's `source` is the `name` of a `Source` in `bko.datasets.sources`
  (`uci-heart-disease` means `heart-disease.names` inside that archive), a key in
  [`docs/literature.md`](../../literature.md), or an ADR id under `docs/adr/`; a row an
  automatic builder emits names ADR [`research/automatic-mapping`](automatic-mapping.md).

## Rationale

pronto, because the 2-pager names it and OBO is the format both projects release. A
standard-library value layer, as `research/bkb-layer-source` chose for the BKB, keeps pronto out
of every consumer and every test, and removes the order pronto's thread pool would impose.
Constants, as `uci.CODEBOOK` holds the codebook, let every stage import the table and let offline
tests hold it to the codebook and the registry. The releases sit with the other downloads in
`bko.datasets.sources`, the one home for pins.

ELK runs through ROBOT because that is how MONDO's release build runs it, so the comparison uses
the reasoner and the OWL reader that built MONDO's hierarchy. A subprocess keeps Java out of the
Python process and out of the gate, as the Synthea run already does, and a Python OWL parser
would be a second reader whose disagreements with the OWL API would read as hierarchy
differences.

Guideline cutoffs join the text-named rows because the research tests whether medical knowledge
guides generation, and a cited guideline is that knowledge. Text-named rows alone ground four of
the thirteen predictors, which would reduce the BKO arms to label-by-cell counts. The resting blood
pressure cutoff is the 2017 ACC/AHA guideline's stage 1, 130 mm Hg
([`whelton-2018`](../../literature.md#clinical-definitions)), because it is the current US
guideline; JNC 7's 140 mm Hg ([`chobanian-2003`](../../literature.md#clinical-definitions)) is
kept in the row's limits. The `ca` and `thal` readings come from Detrano 1985
([`detrano-1985a`](../../literature.md#clinical-definitions),
[`detrano-1985b`](../../literature.md#clinical-definitions)) because it is the Cleveland group's
own protocol.

An open record that reproduces a definition stands in for an original behind a bot check or a
paywall, because the cutoff is the definition's and the record shows it; the limits keep the
original in view, and the registry says the original was not read. UCI's rows keep the
originals they cite because changing a row of a dataset that run folders read would break their
identity checks. A term's name or exact synonym is the release's own statement of what the term
means, so matching on either asserts no more than the release does, and `replaced_by` is the
release's own pointer from an obsolete term to the term that carries its meaning.

The range bounds take the Dashboard first, because one concept-level table covers most fields.
They take MIMIC-III where the Dashboard rejects a Cleveland record (its 50 to 500 mg/dL rejects a
real cholesterol of 564), since a bound that rejects a real record is wrong for this frame. Age
runs 18 to 120 years because the frame is adults and 120 admits every recorded age. oldpeak runs
-10 to 10 mm because the exercise-testing guideline counts both depression and elevation, and
10 mm is far beyond every UCI site.

The parse cache exists because every `bko.evaluate` process loads the releases before its first
holdout, and a batch starts many such processes, each paying the same parse of unchanged bytes.
JSON, because the cache holds only standard-library values and JSON is read as data, where
reading a pickle runs code the file names and ties the file to class layouts. The key covers
everything a parse's output depends on: the bytes it reads, the jar that converted them, the
parser versions and the code a parse runs. The code digest stands in for a version number a
person would have to remember to bump, so no edit to a parsing module can leave a stale cache,
at the cost of a full parse after any edit under those packages. Content hashes, never
modification times, because a re-download can keep a time and a copy can change one.

## Consequences

**Gained**: an offline gate; rows a person can re-verify against the releases with one command;
no sdist build on a fresh clone.
**Accepted**: the gate cannot catch a concept the release lacks; a re-pin can fail rows; OLS4 is
unavailable; labels are copies of release names (MONDO under CC BY 4.0; HPO under its license,
attributed in `bko.datasets.sources`); the range checks catch gross errors only; with presence-only
rows, a record check derived from `is_a` alone rejects nothing, so record validation leans on the
ranges and the codebook; the guideline cutoffs, the Detrano readings and the team-specified bounds
await clinician review (RESEARCH, Represent); an ICD-9 xref asserts no equivalence, so the choice
among a category's holders is the team's; a parse cache is a derived file beside each release,
rebuilt on any key change, so the first load after a re-pin, a library upgrade or an edit to any
module of `bko.ontology`, `bko.datasets` or `bko.core` parses in full; a cache hit returns the
cache's table without re-checking it against the pinned release bytes, so a cache file edited in
place is read as the release, a risk accepted because tampering needs write access to `data/`, which
already reaches `.venv` and `src`; the ELK comparison needs a JDK and a 16 GB Java heap
(`bko.ontology.elk.ELK_MEMORY_GB`), and the gate cannot catch a change in ROBOT's or ELK's output; a
converted OWL release is not guaranteed to load, and its OBO is keyed by the OWL's and the jar's
sha256s and has none of its own. Measured on 2026-11-24 under the pinned ROBOT jar, with the output
read by pronto in memory: the Occupation Ontology's OWL (version IRI `releases/2025-10-06`, no
import statement) converts to an OBO that pronto reads with no skipped construct, 1,801 terms under
`data-version: releases/2025-10-06`; the pinned `hp.owl` converts too, but pronto refuses the result
(a `SyntaxError` on an imported term's `def:` whose xref is written `Pathbase: Curation`).

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| OLS4 for ontology access | Live and unversioned; needs the network at runtime, and the gate is offline | 2026-10-16 |
| owlready2 for ontology access | An OWL quadstore, and the lock's only sdist-only package | 2026-10-16 |
| A hand-written OBO reader | Re-implements escapes and qualifiers; not a tool the 2-pager names. One carve-out: `bko.ontology.elk.read_hierarchy` reads ROBOT's classified OBO output, not a release, because pronto refuses the classified HPO file (a `SyntaxError` on an imported term's cross-reference `[Pathbase: Curation]`); it reads only the `id:`, `is_a:` and `equivalent_to:` lines of term stanzas (carve-out added 2026-11-05) | 2026-10-16 |
| The pins in `bko.ontology` | A second home for downloads | 2026-10-16 |
| A `python -m bko.datasets ontologies` fetch command | No fetch-only command exists; baselines and evaluate call `ensure` themselves | 2026-10-16 |
| Returning `pronto.Ontology` | Leaks pronto into every consumer and test, with thread and hash order | 2026-10-16 |
| A committed TSV or full SSSOM table | No package data exists anywhere, and field states are not CURIEs | 2026-10-16 |
| A markdown table of the rows | A second home, unchecked | 2026-10-16 |
| Absence rows | An asymptomatic history alongside exercise angina is clinically consistent; absence claims need review | 2026-10-16 |
| Text-named rows only | Grounds four of thirteen predictors; the BKO arms would reduce to label-by-cell counts, which `research/bko-formal-gap-definition` evaluates separately | 2026-10-16 |
| Listing all of MONDO and HPO as scope | An unbounded default turns every unmapped concept into a gap | 2026-10-16 |
| Data-derived range bounds | `bko.baselines.records` already refuses added rows outside the split's range, and RESEARCH asks for separately specified constraints | 2026-10-16 |
| Evidence from an xref's qualifier, for SNOMED-CT or the curated ICD-9 rows | SNOMED-CT rows read `skos:exactMatch`; the curated ICD-9 rows are held fixed by run folders and only 2 of the 10 in `ICD9_MAPPINGS` carry `MONDO:equivalentTo`, so they read the xref id under any qualifier and declare every live holder. The generated `diabetes-codes` rows read the qualifier (ADR [`research/diabetes-diagnosis-codes`](diabetes-diagnosis-codes.md)) | 2026-11-24 |
| SNOMED-CT evidence from HPO | HPO carries no SNOMED-CT reference | 2026-10-16 |
| Committed release slices and a manifest for an offline concept check | HPO's license bars altered extracts, and the table changes only on a re-pin | 2026-10-16 |
| Keeping owlready2 in the `ontology` extra | A Cython build on every clone for a library nothing imports | 2026-10-16 |
| One scope for every dataset, the union of the table's concepts | A concept only another dataset's rows map can never be held, so its statements would be gaps of the table, not of the data, against RESEARCH's rule that a concept without a defensible field is out of scope | 2026-10-17 |
| The release tests inside `make check` | The gate reads no download, and a clone without `data/` would fail them or skip them on a condition that reads as a pass | 2026-10-17 |
| Defining the range constraints in `bko.ontology` | Validation and generation read them, and neither is an ontology stage; they belong to the frame in `bko.datasets` | 2026-10-26 |
| Mapping acute non-ST-elevation myocardial infarction to a broader concept, such as acute myocardial infarction (MONDO:0004781) | A broader concept is not an equivalence; the code rows hold `skos:exactMatch` only | 2026-10-27 |
| Leaving ST-elevation myocardial infarction out because myocardial infarction already maps | The rule is mechanical; a judgment per code would need a source the release does not give | 2026-10-27 |
| An out-of-scope row for diabetes mellitus | Once type 2 diabetes maps it is an is_a ancestor and in scope; the check refuses an out-of-scope row above a mapped concept | 2026-10-27 |
| Parsing the OWL releases in Python, with owlready2 or an RDF library, for the ELK comparison | A second OWL reader beside the OWL API the release builds use, and owlready2 builds an sdist; see Rationale | 2026-11-05 |
| One global `RELEASES` map for every dataset | A dataset whose concepts come from another ontology would need its prefix in every dataset's map | 2026-11-24 |
| A Python OWL parser for an OWL-only release | A second OWL reader beside the OWL API ROBOT runs; ROBOT already converts OWL to OBO | 2026-11-24 |
| Pinning a converted OBO by its own sha256 | ROBOT's serialisation is not known to be byte-stable across JDKs; the OWL and the jar are pinned, and each load logs the OBO's digest | 2026-11-24 |
| A second, tolerant OBO reader for converted files | A third reader beside pronto and `read_hierarchy`; a converted file pronto refuses is refused as any release is | 2026-11-24 |
| The check loading only its own HP and MONDO releases | ACS's occupation rows name OccO, which only ACS's catalog entry pins | 2026-11-25 |
| A cutoff row read only in its original work | Some originals cannot be read; see Rationale | 2026-11-26 |
| Matching a dataset item to a live term's name alone | It leaves ACS's `DPHY` unmapped, which only an exact synonym names (ADR [`research/acs-frame`](acs-frame.md)) | 2026-11-26 |
| Leaving out an item whose only naming term is obsolete | The release names the live successor in `replaced_by`; see Rationale | 2026-11-26 |
| Tertiles over every record of the published file | They take in records the frame drops and values it does not code, so the cuts are not those of the records they code | 2026-11-26 |
| Reading a physiologically implausible recorded 0 as measured | It shows a finding, such as Hypotension from a mean arterial pressure of 0, from no measurement | 2026-11-26 |
| Parsing every release on every load | Every `bko.evaluate` process pays the parse before its first holdout, and a batch starts many such processes | 2026-12-17 |
| A pickle cache | Reading a pickle runs code the file names, and a pickle ties the cache to class layouts; JSON holds the same standard-library values and is read as data | 2026-12-17 |
| An ICD-9 row by its first category's `ICD9:<code>` xref only | A group concept carries its group's range: MONDO puts `ICD9:420-429` on cardiovascular disorder and `ICD9:430-438` on cerebrovascular disorder, and neither `ICD9:420` nor `ICD9:430` on them (ADR [`research/diabetes-groups-frame`](diabetes-groups-frame.md)) | 2026-12-27 |

## Enforcement

- Owner: `src/bko/ontology/`
- Pinned by: `tests/test_ontology_obo.py`, `tests/test_ontology_imports.py`,
  `tests/test_datasets_sources.py`, `tests/test_ontology_mapping.py`, `tests/test_ontology_check.py`,
  `tests/test_ontology_icd9.py`, `tests/test_ontology_cli.py`, `tests/test_ontology_elk.py` (the
  comparison and ROBOT's argv, with a fake runner), `tests/test_ontology_convert.py` (an OWL-only
  release's conversion through `src/bko/ontology/convert.py`, its jar-keyed name and its
  failures, with a fake runner), `tests/test_ontology_annotations.py` (the kept literal
  annotations), `tests/test_ontology_occupations.py` (an occupation row's SOC id, and the check's
  releases from a catalog entry's map), `tests/test_evaluate_data.py` (each dataset's releases),
  `tests/test_contradictions_census.py` (one release per prefix across the census's datasets),
  `tests/test_ontology_release_cache.py` (the cache's key, rebuild reasons, replayed lines,
  atomic write and field-by-field equality with a fresh parse), and, with `--releases`,
  `tests/test_ontology_pinned_releases.py` and `tests/test_ontology_groups_pinned.py` (the group
  rows and their `is_a` pairs)
- `python -m bko.ontology check` is the check the gate cannot make, and
  `tests/test_ontology_pinned_releases.py` asserts it over the real releases when `--releases` is
  passed; a person runs one of them after editing the table, re-pinning, or changing
  `bko.ontology.obo` or pronto (`docs/DEVELOPMENT.md`, Ontologies).

## Reversal Conditions

**`bko.ontology.obo` is replaced if pronto cannot load a pinned release, or `uv lock` stops
resolving pronto or fastobo on Python 3.14**; the check is
`tests/test_ontology_pinned_releases.py` with `--releases`, and `uv lock`.

**A Python OWL library returns when a unit's acceptance needs OWL axioms read inside `make check`,
where no test runs Java**; the check is a search of `tasks/` for an acceptance that names OWL and
`make check`.

**OLS4 joins when a unit's acceptance reads a concept outside the pinned releases**; the check is
a search of `tasks/` for one.

**A clinician's verdicts replace the team's choices when a clinician reviews the table**; this
record and the rows are then edited.

**The parse cache is removed when a cache hit's `Ontology` differs from a fresh parse in any
field**; the checks are
`tests/test_ontology_release_cache.py::test_the_cache_read_back_equals_the_parse_field_by_field`
and, against the pinned releases,
`tests/test_ontology_pinned_releases.py::test_each_release_round_trips_the_cache_encoding`.

**A converted OBO gains its own pin when two machines log different sha256s for one OWL release
under the pinned ROBOT jar**; the check is the converted release's log line on each machine.

**The releases are re-pinned when E1's or E2's configuration names another release**; the check
is a comparison of that configuration with `bko.datasets.sources`.

## Related

- [uv, ruff and ty, wrapped by a Makefile](../tooling/uv-ruff-ty.md)
- [src layout, one subpackage per pipeline stage](../tooling/src-layout.md)
- [The Synthea ablation: a pinned generated population, with whole patients removed](synthea-ablation-design.md)
- [The Synthea downstream design: a 40-and-over frame, one thinned cell and an in-run reference](synthea-downstream-design.md)
- [The UCI evaluation frame: Cleveland records, a binary label and a cell-stratified split](uci-evaluation-frame.md)
- [A dataset gap is an ungrounded BKO statement](bko-formal-gap-definition.md)
- [The diabetes-codes dataset keeps each ICD-9 diagnosis code and maps it through MONDO's equivalentTo xrefs](diabetes-diagnosis-codes.md)
- [The diabetes-groups frame adds three ICD-9 group indicators to exercise the hierarchy draw](diabetes-groups-frame.md)
