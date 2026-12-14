---
status: accepted
topic: research
created: 2026-12-14
updated: 2026-12-14
---
# NVD's frame: CVEs of 2016 to 2023 from NVD's yearly feeds, mirrored, with the KEV label, CVSS v3 cells and CWE 5.0's ChildOf hierarchy

## Context

ADR [`research/non-health-dataset-selection`](non-health-dataset-selection.md) chose NVD CVE
records with the CISA KEV label, over CWE, as an exploratory non-health family
([`nvd-nd`](../../literature.md#datasets), [`kev-nd`](../../literature.md#datasets),
[`cwe-nd`](../../literature.md#datasets)). It reads the label from the record's
`cisaExploitAdd`, the cells from `baseSeverity` by `attackVector` of the `cvssMetricV31` entry
whose `type` is `Primary`, and the hierarchy from CWE's ChildOf relation. Its record is a
vulnerability, so the frame names its own cell axes under ADR
[`research/generalised-cell-axes`](generalised-cell-axes.md).

The CVE API 2.0 (`services.nvd.nist.gov/rest/json/cves/2.0`) serves its records in pages, and a
page's bytes change as records are modified, so no download of it can be held at one sha256. NVD
publishes the same records in bulk as yearly JSON 2.0 feeds,
`https://nvd.nist.gov/feeds/json/cve/2.0/nvdcve-2.0-<year>.json.gz`, one per CVE year, each with a
`.meta` file giving its `lastModifiedDate`, its `gzSize` and the sha256 of its decompressed JSON.
A feed is one JSON document: `totalResults`, `format` `NVD_CVE`, `version` `2.0`, a `timestamp`,
and a `vulnerabilities` list whose entries each hold one `cve` object as the API serves it. NVD
rewrites the yearly feeds in place: the eight `.meta` files of 2016 to 2023, fetched
2026-12-14T16:58:31Z to 2026-12-14T16:58:55Z, each give a `lastModifiedDate` of 2026-12-10, so a
pin on nvd.nist.gov holds bytes nobody can fetch again.

Each record's `weaknesses` list holds entries by `source`, NVD's own (`nvd@nist.gov`) and a CVE
numbering authority's, each with a `type` and values such as `CWE-79` and NVD's two placeholders
`NVD-CWE-Other` and `NVD-CWE-noinfo`. CWE 5.0 is published as `cwec_v5.0.xml.zip`, one member
`cwec_v5.0.xml`, whose root reads `<Weakness_Catalog Name="CWE" Version="5.0" Date="2026-10-28"
xmlns="http://cwe.mitre.org/cwe-8" ...>`; it holds 984 `Weakness` elements, 431 `Grouping`
elements, 62 `View` elements and no `Category` element (counted 2026-12-14). A weakness names its
parents as `Related_Weakness` elements of `Nature="ChildOf"`, each with the `View_ID` it holds in;
1,106 of the 1,324 `ChildOf` elements name view 1000, Research Concepts.

The cohort was measured on 2026-12-14, before any frame code, over the eight mirrored feeds and
the yearly feeds of 2002 to 2015, 2024 and 2025 read from nvd.nist.gov that day (those fourteen
are not mirrored or held at any sha256). Rejected records were left out, and a record counted as
in KEV when its `cisaExploitAdd` was present and not null:

| CVE years | Records whose metric is | KEV share |
|---|---|---|
| 2002 to 2015 | a Primary v3.1 entry | 149 of 3,199, 4.66% |
| 2002 to 2015 | no Primary v3.1 entry | 55 of 75,624, 0.07% |
| 2016 to 2023 | a Primary v3.1 entry | 894 of 104,201, 0.86% |
| 2016 to 2023 | a Primary v3.0 entry and no Primary v3.1 entry | 1 of 38,607, under 0.01% |
| 2016 to 2023 | neither | 121 of 12,814, 0.94% |
| 2016 to 2023 | any | 1,016 of 155,622, 0.65% |
| 2024 and 2025 | any | 357 of 82,296, 0.43% |

## Decision Drivers

* **Must be read from bytes held at a sha256**, so every reading loads the records it names.
* **Must fix the cohort, the label, the axes and every row before any count is read**, so no
  figure picks them.
* **Must keep the label out of the cohort's selection**: no rule admits a record for a property
  that travels with KEV listing.
* **Must keep NVD's terms**: its notice is shown wherever the data is, and nothing generated is
  attributed to the NVD.

## Decision

**1. The snapshot.** The records are NVD's yearly JSON 2.0 feeds for the CVE years 2016 to 2023,
NVD's bytes unmodified. The eight feeds, with their `.meta` files and a `NOTICE.txt`, are mirrored
as the release `data-nvd-2026-12-14` of the project repository
(`https://github.com/joe-dartmouth/synthetic/releases/tag/data-nvd-2026-12-14`). `NOTICE.txt`
gives NVD's notice, the origin URLs, the fetch times and each file's sha256. Each feed is one
`Source` in `bko.datasets.sources_security`, its URL the release asset, its size and sha256 the
gzip's, and `agreement=None`, the value ADR `research/confirmatory-dataset-selection` point 4
gives open data:

| Year | Size, bytes | sha256 of the gzip | NVD's sha256 of the JSON |
|---|---|---|---|
| 2016 | 5,172,256 | `7e50f4820785f73999c91831e3953474ef54962addc076fa5bcb06062832fcdd` | `681bc47fef4d92e202dbad5f3ddd21300005de0d5764214c0e34e47bd6f3a247` |
| 2017 | 7,711,157 | `569fd76c9f08e79f85b2206052be9cb6d1e5efd9d5e98d72e5f226733d932f9c` | `62eacbd32d8aec6b6282124cceca645aa1152c5619c4edf0c42ddf505fb60d63` |
| 2018 | 8,275,500 | `f650fef49cc93a636f957ec19dd0a1e3716a900f70561dea2c3b7bb20c829774` | `a8be903d5a6e0c4b308a1a6a3715d7265322b22cd234a6abe90d7cd7154ae27e` |
| 2019 | 10,203,937 | `b1ff79a0632cd160feab595e8e3b108f72f9c57c516f1987ea793b69a6dca0c5` | `9df0b7f97668ba9c61421acf9be00e4458f09f9424333cd46e28b79dd126b86c` |
| 2020 | 14,019,156 | `95558051b16df5a37b2d7112f9d8d1cf3a8bacc43a725797175c49bacb4fab81` | `0dffd0ee118c95d20937f7088bd56d6befeaa778c28444507b03a80be5a6f869` |
| 2021 | 16,873,425 | `f9e8830c3d46f829875afa6a32f3d73fcdbd394819f4e3bbf395916b281651ce` | `5268a4531e76bd96df66a99c3b6a08f1f7e33cfed875bebcf19c8fce6f3f69df` |
| 2022 | 18,470,679 | `6a90f5e86668a1edcdadc75c9da0c7332cf53203e190569c3add1d53f045ed18` | `a5e69c72db3da4f8bdf93f61d2ee07035df671efd202fa20e24d709b0d35b7f4` |
| 2023 | 20,338,332 | `6f0945582a8c8058b0e47d7b8671a716017d847e656c6932401bc49d6230fda5` | `b27edb624f3081652d50b25dca030a39d80c9bd0f26e693ed1be7e6a33bdbfa9` |

Each feed was fetched from `https://nvd.nist.gov/feeds/json/cve/2.0/nvdcve-2.0-<year>.json.gz`,
with its `.meta`, between 2026-12-14T16:58:31Z and 2026-12-14T16:58:55Z; its byte count equalled
the `.meta` `gzSize` and its decompressed sha256 the `.meta` `sha256`, and each asset downloaded
back from its public URL gave the sha256 above (2026-12-14T17:00:25Z). The loader checks the
gzip's sha256 as every pinned download is checked, decompresses it under a cap
(`JSON_LIMIT`, 512 MiB), refusing a member past the cap before it is fully read, checks the JSON's
sha256 against NVD's (`FEED_JSON_SHA256`), and refuses a feed whose `totalResults` differs from
its `vulnerabilities` count. A CVE id held by two feeds is refused.

**2. The cohort.** One record per CVE whose id's year is 2016 to 2023. A record whose
`vulnStatus` is `Rejected` is left out. The record's metric is its `cvssMetricV31` entry whose
`type` is `Primary`, else its `cvssMetricV30` entry whose `type` is `Primary`; a record with
neither, a Secondary-only record among them, is left out. Each exclusion and the v3.0 fallback are
counted in the loader's `cohort` line, which gives `records`, `kev`, `v30`, `rejected`,
`secondary_only`, `no_v3`, `kev_excluded` (the KEV members among the records left out), and
`overflow` and `dropped` (point 5). Two Primary entries of one version are refused, naming the
CVE. `record_id` is the CVE's year times 10^8 plus its sequence number, so `CVE-2021-44228` is
`202100044228` and a record's id does not depend on its feed's order. Every cohort record enters:
there is no sampling.

**3. The label.** `target` is 1 when the record's `cisaExploitAdd` is present and not null, 0
otherwise.

**4. The cells.** The first axis is `severity`, the metric's `baseSeverity`, coded in the order
LOW, MEDIUM, HIGH, CRITICAL; the second is `attack_vector`, its `attackVector`, coded in the
order NETWORK, ADJACENT_NETWORK, LOCAL, PHYSICAL. A severity of `NONE`, or any value outside
those, is refused. A gap listing's cell columns are `severity,attack_vector,target`.

**5. The fields.** The two axes; the metric's seven other CVSS v3 base metrics (attack
complexity, privileges required, user interaction, scope, and confidentiality, integrity and
availability impact), each coded by its values; `cvss_version`, 3.1 or 3.0; and three weakness
slots, `cwe_1` to `cwe_3`. A slot holds a CWE id's number, `-1` for `NVD-CWE-noinfo`, `-2` for
`NVD-CWE-Other`, and 0 when empty. The slots take the record's distinct weakness values, NVD's
own entries first, then the other sources'; a record holding more than three is kept with its
first three, and the `cohort` line counts such records (`overflow`) and the values they lose
(`dropped`). A weakness value that is neither `CWE-<number>` nor a
placeholder is refused. No other item of the record enters: no description, no reference, no
configuration, no date, no base score and no exploitability or impact sub-score.

**6. The hierarchy.** The release is CWE 5.0, `cwec_v5.0.xml.zip`, sha256
`bcda44c9abf61ff977f50c3c6649eea5a97a7b0626b0396c2c3ec4bfb973a3dc`, its `Source` `CWE_5_0`,
`agreement=None`. `bko.ontology.cwe.parse_cwe` converts its XML into the loader's `Ontology`,
`CWE:<id>` each term: a weakness's parents are its `ChildOf` relations whose `View_ID` is 1000,
every one kept but one whose target is a `Deprecated` or `Obsolete` entry, sorted; no other nature
(`PeerOf`, `CanPrecede` and the rest) and no other view's `ChildOf` is followed. A `Deprecated` or
`Obsolete` entry is obsolete, a grouping has no parent, and the version is the root's. A document
type declaration or an entity declaration is refused, and so is a root outside the
`http://cwe.mitre.org/cwe-8` namespace and a repeated ID. `bko.ontology.releases.READERS`, keyed by
a release's `Source` name, names this reader for `CWE_5_0`'s `cwe`; every other release keeps the
OBO reader.

**7. The rows.** A slot's CWE id maps to the CWE concept of the same number where CWE 5.0 holds it
as a live weakness; the placeholders, deprecated ids, groupings and views are frame codes with no
concept. `python -m bko.ontology.cwe codes --part low`, `--part mid` and `--part high` write the
code rows, for CWE ids below 400, from 400 to 999 and from 1000 up, into
`bko.ontology.cwe_codes_low`, `bko.ontology.cwe_codes_mid` and `bko.ontology.cwe_codes_high`, split
so each module stays under the size cap, generated and regenerated, never edited.
`bko.ontology.nvd_rows` holds one field row per (mapped id, slot), so each slot's rows partition its
mapped ids and an id maps the same concept in any slot. The CVSS fields map nothing.

**8. Attribution.** The loader logs `NOTICE`, NVD's notice, on every load. The NVD FAQ asks a
service to show:

    This product uses data from the NVD API but is not endorsed or certified by the NVD.

and the NVD API terms say "If you modify the content accessed through the API, you may not
attribute the source as the NVD.", both as ADR `research/non-health-dataset-selection` quotes
them. A generated row is modified content, so nothing attributes a generated row to the NVD.

**9. The order.** The frame's code and rows are committed; then the training split
(`split(records, seed=0, axes=frame.cell_axes).train`) is counted, its record count, its KEV
records and their rate, with its digest, and recorded in this record at `3fef140`; then the gap
listing is read. A training split below 5,000 records excludes the frame
and revises ADR `research/non-health-dataset-selection`.

**10. What runs.** `python -m bko.gaps nvd` lists the training split's gaps, and
`python -m bko.evaluate contradictions --dataset nvd` reads its census. The frame names its own
axes, so `score` and every reading of person cells refuse it (ADR
`research/generalised-cell-axes`); it scores no arm.

## Rationale

The yearly feeds are the API's records as NVD publishes them in bulk, so the frame reads the
fields the selection ADR names, in the API's shape, from bytes a sha256 can hold. NVD rewrites
those feeds in place, so the only pin that can be fetched again is a copy the project holds; a
release asset is a fixed download URL, and the loader's sha256 check fails closed if it is
removed or altered. NVD's own JSON sha256 ties each mirrored gzip to the bytes NVD published, so
the mirror is checked against the source and not only against itself.

The cohort is the CVEs NVD itself scored in CVSS v3. Version 3.1 only, over every year, would admit
the 2002 to 2015 CVEs that carry a Primary v3.1 entry: 4.66% of them are in KEV, against 0.07% of
the other CVEs of those years and 0.86% of 2016 to 2023's v3.1 records, so the version would select
on the label: those 3,199 records hold 149 of those years' 204 KEV listings. CVSS v3.1 was published
in 2019, and NVD's Primary v3.0 entries of 2016 to 2023 stand where no v3.1 entry was added, so the
v3.0 fallback keeps a record whichever v3 version NVD scored it in. Both versions share their base
metrics' names and values, so one coding reads both, and `cvss_version` keeps the difference
visible. A Secondary entry is a numbering authority's score, not NVD's, so taking one would mix two
scorers in one cell. The cutoff at 2023 lets labels mature: CISA lists CVEs years after they are
published, and 2024 and 2025 hold KEV at 0.43% against 0.65% for 2016 to 2023.

Sampling would select records by a rule the frame chooses; every cohort record enters, and the
rare label is the frame's property, which the readings report. The three slots follow the
NHAMCS frame's per-column rows (ADR [`research/nhamcs-frame`](nhamcs-frame.md), Decision 5); NVD's
own weakness entries go first because they are the analysis the metric comes from.

View 1000, Research Concepts, holds every weakness under the abstraction hierarchy, so its `ChildOf`
relations are the parent relation the selection ADR quotes. A weakness may hold several parents in
one view; keeping every one keeps the ontology's `is_a` as CWE states it. A link to a retired entry
is the exception: CWE 5.0 keeps the deprecated CWE-377 as the only view-1000 parent of the live
CWE-378 and CWE-379, and an OBO release keeps an obsolete class out of the hierarchy, and a
fragment's scope refuses an obsolete class, so the link is dropped and the two weaknesses become
roots. The other natures are not parent relations. A grouping or a view is an organising set, not a
weakness, and a placeholder names no weakness, so none of them shows a concept. The XML reader
refuses document type and entity declarations because the loader reads only the catalog's own
elements and a declaration could expand content the file does not hold.

## Consequences

**The order, by commit.** The frame's code and rows are at `f2bc03d` (Add the NVD frame over CWE
with the KEV label). The training split's count is recorded at `3fef140` (Record the NVD frame's
training split count), before any gap listing or census ran: `CATALOG["nvd"].read` on the data root,
fetching the eight release assets, then `split(records, seed=0, axes=frame.cell_axes).train`, as
this command does:

    uv run --no-sync python -c 'from bko.datasets.fetch import default_data_dir, open_https; from bko.datasets.frames import digest; from bko.datasets.split import split; from bko.ontology.catalog import CATALOG; records, frame = CATALOG["nvd"].read(default_data_dir(), open_url=open_https); train = split(records, seed=0, axes=frame.cell_axes).train; print(len(records), int(records["target"].sum()), digest(records), len(train), int(train["target"].sum()), round(float(train["target"].mean()), 4), digest(train))' </dev/null

Run at `f2bc03d`, the loader's `cohort` line reads `records=142808 kev=895 v30=38607
rejected=11469 secondary_only=11914 no_v3=900 overflow=63 dropped=77`: 142,808 records, 895 of
them in KEV, 38,607 of them on the v3.0 fallback; 11,469 rejected CVEs, 11,914 with a Secondary v3
metric only and 900 with no v3 metric are left out; 63 records name more than three weaknesses and
lose 77 values. The records' digest is
`0c0e060d025ba8dd7da8b9b7b6b598ab3616d57a8b38098d824ee76f59fd3dd8`. The training split holds
114,247 records, 718 of them in KEV, a rate of 0.0063, digest
`452a69fe856c7776e7adfd50624e0f6e673df3fbf5eebb0ba870a67631c6bc87`. The split is above Decision 9's
floor of 5,000 records.

**The release and the rows.** CWE 5.0 reads as 1,477 terms: 956 live and 28 obsolete weaknesses,
310 live and 121 obsolete groupings, and 46 live and 16 obsolete views. Of its 1,106 view-1000
`ChildOf` relations, the two to CWE-377 are dropped (Decision 6); the other 1,104 give parents to
944 weaknesses and to no grouping or view. The code rows hold
the 956 live weaknesses: 341 below 400, 359 from 400 to 999 and 256 from 1000 up.

**The gap listing, after the count.** Run `d1-18`, at `3fef140`, stopped with exit 2 on
`CWE:377 is obsolete in cwe 5.0`, the link Decision 6 drops; the gap listing of record is run
`d1-19`, at `9d1129f`, `uv run --no-sync python -m bko.gaps nvd` into `runs/d1-19/gaps-nvd.csv`
and `runs/d1-19/gaps-nvd.log`, exit 0, its `versions` line reading `dirty=false`, closing
`gaps rows=44919 sha256=1f98a57c1f5a6c17c1f13cee02f5a6175cb2245419d9aded9e1e3b0248f352bb`:
per-subgroup 31,636 rows, population-level 398 gaps in each of the 32 cells, frequency-aware 533
rows, and 14 cells below the count threshold of 20, 8 of them empty. Its `scope` line reads
`classes=956 statements=1104`. Its csv sha256 is
`1f98a57c1f5a6c17c1f13cee02f5a6175cb2245419d9aded9e1e3b0248f352bb` and its log sha256
`c2753742af70a4c55a7f1f4e4de2c323669de48b5178f922dcec506e624894a7`; its `data` line gives the
records' digest above and its `split` line the test fingerprint
`d31525d4144f0f6e2eda8526ee07cdb0e32ed7e355e2d8c38f08baf9a5d81940`.
[`EVIDENCE.md`](../../EVIDENCE.md) keeps the runs' rows.

**The check, the release tests and the census, at `9bf2593`.** `uv run --no-sync python -m
bko.ontology check` exited 0, its log ending `checked 1777 rows: 0 disagree`. The release tests,
`tests/test_datasets_nvd_pinned.py`, `tests/test_ontology_cwe_pinned.py` and
`tests/test_ontology_pinned_releases.py` under `--releases`, pass at `9394d79`, whose one test
change from `9bf2593` is the last file's list of the releases the table reads. The census is run
`d2-18`, `uv run --no-sync python -m bko.evaluate contradictions --dataset nvd` into
`runs/d2-18/contradictions.csv` and `runs/d2-18/contradictions.log`, exit 0, its `versions` line
reading `dirty=false`, over the training split above, 2,868 field rows, digest
`751e1be3b50c099c14e9fcb914442c7b99b677499df6a9c4cf583bb0c746b988`, and 2,928 `is_a` pairs among the
mapped weaknesses, 24 of the 32 cells examined: `census kind=narrow-without-broad` 7,203,
`child-share-above-parent` 3,587, `empty-cell` 8, `all-show` 1 and `code-overlap` 0. The `all-show`
row is CWE-20 in the cell `CRITICAL/ADJACENT_NETWORK/1`, which holds one record. Its csv sha256 is
`baa06bc50d8139d4c267049806380ab6dd9ca56f0f0b65a60fbf04b0332dfb49` and its log sha256
`94e5a5a9eaf42db0f91e9d9a1f8b4c8cd5a29da38a9b12827fe9cf92da6af080`. Its log holds three kinds of
line `d1-19`'s, from `9d1129f`, lacks: one `feed` line per feed, its raw records and NVD's JSON
sha256; the `cohort` line's `kev_excluded=121`, the KEV members among the 12,814 records with a
Secondary v3 metric only or none, as the Context's table counts them, and none rejected; and the
line `cwe parse release=cwe version=5.0 entries=1477 hierarchy_links=1106 retired_links=2`, the two
links to CWE-377 Decision 6 drops. Its `cohort` line otherwise reads as `f2bc03d`'s above, and its
`data` line gives the records' digest above. The commits this section names are commits of pull
request #178, kept at `refs/pull/178/head` after its squash merge.

**Gained**: a non-health frame read from NVD's own bytes, held at their sha256 in the project's
release, with a label every record defines, two coded axes that partition the records, and a
hierarchy converted from CWE's published XML. **Accepted**: the project hosts NVD's feeds; KEV is
rare, under 1% of the cohort on the measurement above, so many cells hold few KEV records; CVEs of
2024 on, and those NVD never scored in v3, are outside the frame; a record with more than three
distinct weaknesses keeps three; and weakness ids CWE 5.0 does not hold as live weaknesses stay
frame codes with no concept.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| A snapshot read through the CVE API 2.0's pages | A page's bytes change as records are modified, so no download holds at one sha256 | 2026-12-13 |
| Pinning the feeds at nvd.nist.gov | NVD rewrites its yearly feeds in place; every feed of 2016 to 2023 was rewritten 2026-12-10, so a pin there cannot be fetched again | 2026-12-14 |
| A third party's repackaged NVD release, such as the fkie-cad mirror | It is not NVD's bytes, and its retention is unverified | 2026-12-13 |
| Primary v3.1 only, over every CVE year | The pre-2016 CVEs with a v3.1 entry hold KEV at 4.66%, so the version selects on the label (Rationale) | 2026-12-14 |
| A Secondary entry when no Primary one exists | It is a numbering authority's score, so a cell would mix two scorers | 2026-12-14 |
| CVEs of 2024 and later | Their KEV labels have not matured (Rationale) | 2026-12-14 |
| Sampling the cohort, such as balancing KEV | The frame would choose which records enter; the rare label is reported instead | 2026-12-14 |
| CWE parents through `PeerOf`, `CanPrecede` or another view's `ChildOf` | None is the abstraction hierarchy the selection ADR quotes | 2026-12-14 |
| Keeping a `ChildOf` link to a deprecated or obsolete entry | It puts an obsolete class above a live weakness, which a fragment's scope refuses and an OBO release never does | 2026-12-14 |
| Mapping a placeholder, a deprecated id, a grouping or a view to a concept | None names a live weakness of CWE 5.0 | 2026-12-14 |

## Enforcement

- Owner: `src/bko/datasets/nvd.py`
- Pinned by: `tests/test_datasets_nvd.py`, `tests/test_ontology_cwe.py`,
  `tests/test_gaps_nvd.py`, `tests/test_evaluate_nvd.py`, `tests/test_datasets_sources.py`, and,
  under `--releases`, `tests/test_datasets_nvd_pinned.py` (the feeds' bytes, the `feed` and
  `cohort` lines, the records' and the training split's counts and digests) and
  `tests/test_ontology_cwe_pinned.py` (the release's entries, its hierarchy, the `cwe parse` line
  and the committed code rows)

## Reversal Conditions

**An asset of the release `data-nvd-2026-12-14` is removed or its bytes change**, which the
loader's sha256 check reports. **The training split falls under 5,000 records**, which excludes
the frame and revises ADR `research/non-health-dataset-selection`. **MITRE withdraws or changes
`cwec_v5.0.xml.zip`.** **The NVD terms or notice, or the FAQ's public-domain statement,
change.**

## Related

- [Non-health frames are chosen by a four-condition rule, with terms quoted from the primary page: NVD with KEV over CWE, and VCDB](non-health-dataset-selection.md)
- [A frame names two ordered cell axes: a banded or coded first axis, a coded second axis, then the label](generalised-cell-axes.md)
- [NHAMCS 2022 ED's frame: hospital admission as the label, ICD-10-CM diagnoses and chronic flags on MONDO](nhamcs-frame.md)
- [Confirmatory datasets are chosen by a fixed rule before any record is loaded, and each choice's terms are quoted from its primary page](confirmatory-dataset-selection.md)
