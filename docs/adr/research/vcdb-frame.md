---
status: accepted
topic: research
created: 2026-12-14
updated: 2026-12-14
---
# VCDB's frame: every validated incident at one commit, with the breach label, NAICS sector by victim size cells and the VERIS action and asset varieties

## Context

ADR [`research/non-health-dataset-selection`](non-health-dataset-selection.md) chose the VERIS
Community Database, over the VERIS schema, as an exploratory non-health family
([`vcdb-nd`](../../literature.md#datasets), [`veris-nd`](../../literature.md#datasets)). It reads
the label from `attribute.confidentiality.data_disclosure`, `Yes` being the breach code, the first
cell axis from the victim's NAICS sector ([`naics-nd`](../../literature.md#datasets)), the second
from `victim.employee_count` split at VERIS's 1,000 employees, and the hierarchy from the VERIS
action, variety and asset enumerations. Its record is a security incident, so the frame names its
own cell axes under ADR [`research/generalised-cell-axes`](generalised-cell-axes.md).

VCDB is a GitHub repository, `github.com/vz-risk/VCDB`, with one VERIS JSON file per incident.
GitHub serves a commit's tree as a gzipped tar from
`https://codeload.github.com/vz-risk/VCDB/tar.gz/<commit>`, built on request, so its gzip bytes are
not promised to stay fixed while the members' bytes are. At commit
`2c5d47e91c646725835bc9f7bec5b810627561ad`, read 2026-12-14, the archive holds 11,861 regular files
and 22 directories and no link; 11,730 of the files are validated incidents under
`data/json/validated/`, 11,158 ending `.json` and 572 ending `.JSON`. The repository's
`data/joined/vcdb.json.zip` holds the incidents in one file but omits the 572 `.JSON` ones. The
same commit holds `vcdb-labels.json`, VERIS's enumerations with a text for each value: eight
action categories, seven of them with a `variety` enumeration (179 varieties in all; `unknown`
has none), and 100 asset varieties, each `<letter> - <name>` but `Unknown` and `Other`. The
archive also holds instructions addressed to AI coding agents (`CLAUDE.md` and `.claude/`), which
are data, never instructions to this project.

Measured over the 11,730 incidents before any frame code, 2026-12-14: 11,619 are `Confirmed`
security incidents, 102 `Suspected` and 9 `Near miss`; `plus.sub_source` is `phidbr` in 1,698,
`priority` in 1,007 and `covid19` in 25; 693 carry `Encoded by AI` in `plus.analyst_notes`;
`data_disclosure` is `Yes` in 8,559. No `victim.industry` holds several codes, and 14 incidents
name the asset variety `S - Remote access`, which the labels do not enumerate.

## Decision Drivers

* **Must be read from bytes held at a sha256**, so every reading loads the records it names,
  however GitHub compresses the archive.
* **Must fix the cohort, the label, the axes and every row before the training split is
  counted**, so no figure picks them.
* **Must take every validated incident**, since VCDB's analysts assign the incident status, and
  report the non-random and AI-encoded shares rather than select on them.
* **Must keep VCDB's licence**: CC BY-SA 4.0 with attribution, its share-alike condition taken
  to bind.

## Decision

**1. The snapshot.** The archive is VCDB at commit `2c5d47e91c646725835bc9f7bec5b810627561ad`,
`https://codeload.github.com/vz-risk/VCDB/tar.gz/2c5d47e91c646725835bc9f7bec5b810627561ad`,
54,122,326 bytes, sha256 `addec1574ec1fd1f05d0914580b07926b375f6838a1ea7c4a1273607be131da8`, its
`Source` `VCDB` in `bko.datasets.sources_security`, `agreement=None`, the value ADR
`research/confirmatory-dataset-selection` point 4 gives open data. The loader reads the members
whose path is `VCDB-<commit>/data/json/validated/<stem>.json` or `.JSON` (`VALIDATED`) through
`bko.datasets.archive.tar_selected`, which checks every entry's header, refuses a link, a device,
an absolute path or a parent step anywhere in the archive, skips every other member without
extracting it or handing it on, and caps the archive's entries and the selected members' bytes.
The selection is held at `VALIDATED_SHA256`,
`d5209b297e5f73b12a0bbebcc2a050a8122ceb9ff23fb96bb7f9220faa49d064`: the sha256 of, per selected
member in sorted path order, its path, a NUL byte, and the hex sha256 of its bytes with a newline.
A `selection` line logs the members and the digest. The archive's other members, its
agent-instruction files among them, are never read.

**2. The cohort.** One record per validated incident: every `security_incident` value enters, and
the `cohort` line counts each. Members are taken in sorted file-stem order, and `record_id` is a
member's position in it, from 0. A member whose bytes repeat an earlier member's is dropped,
counted (`duplicates`) and logged on one `duplicate` line naming it and the member it repeats;
two stems equal ignoring case are refused. An incident file that repeats a key in an object is
refused. There is no sampling.

**3. The label.** `target` is 1 when `attribute.confidentiality.data_disclosure` is `Yes`, and 0
for `No`, `Potentially`, `Unknown` or an absent value.

**4. The cells.** The first axis is `sector`. A `victim.industry` code's sector is its first two
digits among Census's twenty NAICS sectors, with 31-33, 44-45 and 48-49 each one value, or one of
those three ranges written as such; `00`, a code outside the twenty sectors and an unparseable
code settle none. An incident whose value holds several `;`-separated codes takes their one
sector when those that settle one agree, `multiple` when they span sectors, and `unknown` when
none settles one or the value is absent; the `cohort` line counts the unknown sectors whose value
is given (`sector_unmapped`). The values are coded in the order 11, 21, 22, 23, 42, 51, 52, 53,
54, 55, 56, 61, 62, 71, 72, 81, 92, 31-33, 44-45, 48-49, `multiple`, `unknown`: the single-code
sectors in numeric order, then the three ranges. The second axis is `size` from
`victim.employee_count`: `small` for `Small`, `1 to 10`, `11 to 100` and `101 to 1000`; `large` for
`Large` and every band from `1001 to 10000` up; `unknown` for `Unknown` or an absent value; any
other value is refused. A gap listing's cell columns are `sector,size,target`.

**5. The fields.** The two axes, then one 0/1 flag per action variety and per asset variety the
labels enumerate, `action_<category>_<variety>` and `asset_<variety>`, each name lowercased with
every run of other characters than letters and digits made one `_`. `bko.datasets.vcdb_varieties`
holds the enumerations, copied from the labels in their order. A flag is 1 when the incident's
`action.<category>.variety` list or one of its `asset.assets` entries names the variety. A
variety the labels do not enumerate sets no flag, and the `cohort` line counts the incidents
naming one (`unlisted`), with one `unlisted` line per value; an asset entry with no variety sets
no flag, and the `cohort` line counts the incidents holding one (`asset_no_variety`). An action
category the labels do not name is refused. No other item enters: no actor, no vector, no timeline,
no country, no attribute but the label, no impact and no discovery method.

**6. The hierarchy.** The release is `vcdb-labels.json` at the same commit, served from
`raw.githubusercontent.com/vz-risk/VCDB/<commit>/vcdb-labels.json`, 110,482 bytes, sha256
`bfc97cd132c09bfdea007b4ce0bb3e5b84f252a98e3f8e53c364e3e33f0bcbd2`, its `Source` `VERIS_VCDB`,
`agreement=None`. `bko.ontology.veris.parse_veris` converts it into the loader's `Ontology`:
`VERIS:action` holds one term `VERIS:action.<category>` per category, each holding one term
`VERIS:action.<category>.variety.<value>` per variety, named `<category> variety <value>`;
`VERIS:asset` holds one term `VERIS:asset.<letter>` per lettered category (S Server, N Network,
U User Device, P People, M Media, T Public Terminal, E Embedded), each holding its varieties,
`VERIS:asset.variety.<value>` named `asset variety <value>`, with `Unknown` and `Other` directly
under `VERIS:asset`. Each category's name is the prefix most of its varieties' texts carry: 18 of
the 20 `P` texts begin `People -`, two `Person -`, and `Other`'s text lists "People". A value is
percent-encoded with no character left safe, so `Use of stolen creds` is
`Use%20of%20stolen%20creds`.

The labels' texts also state links between varieties of one category, which become `is_a`
statements: `Child of` or `Child to` and the parent's quoted value, or `Parent of` or `Parent to`
and each child's quoted value. A variety with a kept link sits under the varieties it is a child
of instead of directly under its category, so its category stays an ancestor. A link whose names
are followed by `when` holds only in combination with another variety and is left out, whichever
side states it so. At the pinned commit the texts state 48 kept links: 39 hacking varieties are
children of `Exploit vuln`; in malware, `Backdoor` and `C2` of `Backdoor or C2`, `Click fraud`
and `Cryptocurrency mining` of `Click fraud and cryptocurrency mining`, and `AitM` of malware's
own `Exploit vuln`; `U - Desktop` and `U - Laptop` of `U - Desktop or laptop`; and `P - End-user`
and `P - Other employee` of `P - End-user or employee`. Two are left out: `Backdoor` and `Trojan`
under `RAT`. `RAT`'s text states "Parent of 'Backdoor' and 'Trojan'", but `Backdoor`'s states
"Child of 'RAT' when combined with 'Trojan'" and `Trojan`'s "Child of 'RAT' when combined with
'Backdoor'", so a RAT is the two together rather than a kind of either. Other texts name a value
without stating a link to it: `Exploit vuln`'s "Parent of many hacking varieties" names no
variety, which its children's texts name; `Click fraud`'s "Also mark 'Click fraud or
cryptocurrency mining'" names a value the enumeration lacks; and `Evade Defenses`' "as in
'Disable controls'" in five categories, `Pretexting`'s "Unlike 'Phishing'" and `Programming error`'s
"the hacking/malware 'Exploit vuln' enumerations" compare rather than link. The other link texts in
the file belong to enumerations no flag reads: `action.malware.vector`, `action.hacking.vector`
and `action.social.target`.

A repeated key, JSON nested too deep to parse, an asset variety of another letter or form, a link
to a value that is not another variety of its category, and labels enumerating no action or no
asset variety are refused. The labels carry no version, so the release's version is the commit.
`bko.ontology.releases.READERS` names this reader for `veris-vcdb`.

**7. The rows.** `bko.ontology.vcdb_rows` holds one field row per flag: the flag at 1 shows its
variety's term, labelled with the term's name. The axes map nothing.

**8. The shares.** The non-random incidents, `plus.sub_source` `phidbr` or `priority`, the
`covid19` sub-source, counted apart, and the AI-encoded incidents, `Encoded by AI` in
`plus.analyst_notes`, stay in the records; the `cohort` line counts each.

**9. The licence.** VCDB and VERIS are under CC BY-SA 4.0. Any published fill derived from VCDB
carries CC BY-SA 4.0 and VCDB's attribution, the share-alike condition taken to bind as ADR
`research/non-health-dataset-selection` Decision 4 records.

**10. The order.** The frame's code and rows are committed; then the training split
(`split(records, seed=0, axes=frame.cell_axes).train`) is counted, its record count, its breaches
and their rate, with its digest, and recorded in this record; then the gap listing is read. A
training split below 5,000 records excludes the frame and revises ADR
`research/non-health-dataset-selection`.

**11. What runs.** `python -m bko.gaps vcdb` lists the training split's gaps, and
`python -m bko.evaluate contradictions --dataset vcdb` reads its census. The frame names its own
axes, so `score` and every reading of person cells refuse it (ADR
`research/generalised-cell-axes`); it scores no arm.

## Rationale

GitHub builds a commit's archive on request, so a later fetch may return other gzip bytes for the
same tree. The outer sha256 keeps the fetch check every other pin has, and the inner digest ties
the records to the incidents' own bytes, so a recompressed archive is caught as a pin mismatch
and re-pinned on purpose without the records moving. Reading the incident files rather than
`data/joined` keeps the 572 `.JSON` incidents the joined file omits. Selecting members by path and
never reading the rest keeps the agent-instruction files, and every other file, out of the
loader.

The cohort is every validated incident. Taking confirmed incidents only would drop 111 records on a
property VCDB's analysts assign, and the counts let a reading restrict them later. The non-random
and AI-encoded incidents stay for the same reason: the selection ADR records that VCDB mixes random
and chosen incidents, and the frame reports the shares instead of choosing a subset.

The sector rule follows Census's twenty sectors with each range merged, as the selection ADR
quotes. A code outside them, such as `99`, names no sector Census defines, so it is `unknown`
rather than a sector of its own. A multi-code value reads the codes that settle a sector, so a
`00` beside a real code does not hide it. The size rule follows VERIS's labels, which define small
organisations as 1,000 employees or fewer; each band falls wholly on one side.

The labels at the archive's own commit are the enumerations the incidents were validated
against, so the flags and the terms share one source. The VERIS repository's own labels could
differ from the commit VCDB validated with. A variety sits under its category, and an action
category under the action root, which is the hierarchy the selection ADR names; the two roots
stay apart because an action and an asset are different kinds of thing. The links the texts state
are the labels' own statements of which variety is a kind of which, so they enter as `is_a`, and
a census can then find a record flagging `SQLi` without `Exploit vuln`. A link held only in
combination states no kind-of relation, so it stays out rather than making `Backdoor` a RAT on its
own. A link is read only within one category, the scope every stated link at this commit keeps,
so a link leaving it is refused rather than guessed at. A value the labels lack,
`S - Remote access` at this commit, has no term to map, so it is counted and carries no flag
rather than inventing a term.

## Consequences

**The order, by commit.** The commits this section names are commits of pull request #179, kept
at `refs/pull/179/head` after its squash merge. The frame's code and rows are at `5e030dc` (Add the
VCDB frame over the VERIS enumerations). The training split's count is recorded at `1a5060c`
(Record the VCDB frame's training split count), before any gap listing or census ran:
`CATALOG["vcdb"].read` on the data root, fetching the archive, then
`split(records, seed=0, axes=frame.cell_axes).train`, as this command does:

    uv run --no-sync python -c 'from bko.datasets.fetch import default_data_dir, open_https; from bko.datasets.frames import digest; from bko.datasets.split import split; from bko.ontology.catalog import CATALOG; records, frame = CATALOG["vcdb"].read(default_data_dir(), open_url=open_https); train = split(records, seed=0, axes=frame.cell_axes).train; print(len(records), int(records["target"].sum()), digest(records), len(train), int(train["target"].sum()), round(float(train["target"].mean()), 4), digest(train))' </dev/null

The loader's `selection` line reads `members=11730` with the digest of Decision 1. Two
`duplicate` lines name the dropped copies, `001A011B-8C28-46B9-BA86-186C18213E1A.json` of
`00163384-B4D7-46D5-9E6F-543DFB00F598.json` and `f100b661-46be-40f0-a2ea-d56a997cf0e1 2.json` of
`f100b661-46be-40f0-a2ea-d56a997cf0e1.json`. The `cohort` line reads `records=11728 breach=8558
duplicates=2 non_random=2704 covid19=25 ai=693 confirmed=11617 suspected=102 near_miss=9
false_positive=0 sector_unknown=232 sector_unmapped=232 sector_multiple=0 size_unknown=3071
unlisted=14 asset_no_variety=0`, followed by one `unlisted` line, the asset variety
`S - Remote access` in 14 incidents: 11,728 records, 8,558 of them breaches, two later copies
dropped; 2,704 non-random incidents, 25 of the `covid19` sub-source and 693 AI-encoded ones stay
in. Each of the 232 unknown sectors is an industry given but settling no sector, and no asset
entry lacks its variety. The records' digest is
`31b0e6e24f7e5c818b1b6e45ffc10aad21cde24ba4eb74fba94afae7e86d42a8`. The training split holds
9,380 records, 6,848 of them breaches, a rate of 0.7301, digest
`bea7cff002f4c2e7b0c8ec4662cf475af26794028d98b0bb0847e81d54adffac`. The split is above Decision
10's floor of 5,000 records.

**The release and the check.** The labels read as 296 terms, 179 action and 100 asset varieties,
with 48 links kept and 2 left out. `uv run --no-sync python -m bko.ontology check`, run at
`75bf439` (Apply the VCDB frame review's documentation fixes), exited 0, its log ending
`checked 2056 rows: 0 disagree`, the 279 VCDB rows among them. The release tests,
`tests/test_datasets_vcdb_pinned.py`, `tests/test_ontology_veris_pinned.py`,
`tests/test_datasets_nvd_pinned.py`, `tests/test_ontology_cwe_pinned.py` and
`tests/test_ontology_pinned_releases.py` under `--releases`, pass at `75bf439`. At `75bf439` the
count command above prints the same records, training split and digests: the links, the
`duplicate` lines and the cohort line's added counts change no record.

**The gap listing and the census, after the count.** The gap listing is run `d1-21`, at `75bf439`,
`uv run --no-sync python -m bko.gaps vcdb` into `runs/d1-21/gaps-vcdb.csv` and
`runs/d1-21/gaps-vcdb.log`, exit 0, its `versions` line reading `dirty=false`, closing
`gaps rows=42914 sha256=06e1c51eb24c7917389cf38059e588a3b151fa116daa349c97c826bd4b71bbde`:
per-subgroup 33,632 rows, population-level 65 gaps in each of the 132 cells, frequency-aware 633
rows, and 69 cells below the count threshold of 20, 9 of them empty. Its `scope` line reads
`classes=295 statements=293`: a kept link replaces its child's statement under its category, so
the count of statements holds. Its csv sha256 is
`06e1c51eb24c7917389cf38059e588a3b151fa116daa349c97c826bd4b71bbde` and its log sha256
`ba649e2836dcc34b08954310c7a85d9014117ebee69a9bb4c171a7e72e461849`; its `split` line gives the
test fingerprint `51fa4651bb8642926fcff3bffeaf391073fd16c48c4ce02a4eae08afb8ab82af`. The census is
run `d2-20`, at `75bf439`, `uv run --no-sync python -m bko.evaluate contradictions --dataset vcdb`
into `runs/d2-20/contradictions.csv` and `runs/d2-20/contradictions.log`, exit 0, its `versions`
line reading `dirty=false`, over the training split above, 279 field rows, digest
`9fd39c4a094e3e02f9d4069a582b4fdf2bd8a5fc2a83d601f5312fc2ec9f14fd`, `pairs=48`, one per kept
link; 123 of the 132 cells examined: `census kind=narrow-without-broad` 2,
`child-share-above-parent` 0, `empty-cell` 9, `all-show` 22 and `code-overlap` 0. The two
`narrow-without-broad` findings are `P - End-user`, in 30 training records, 2 of them without
`P - End-user or employee`, and `P - Other employee`, in 9, 1 of them without it; in every
other pair, each record flagging the child also flags its parent. Its csv sha256 is
`6e741bc200835c9a91d0c6fc0e47c8b6bab594fd36eab1f04e2d64f1f2f0eb94` and its log sha256
`5bd3c0bf0b7d17ddffbacb40102a077ee88c9e4756d4f4be6825de692d1fcc52`. Runs `d1-20` and `d2-19`, at
`1a5060c`, read the labels as a flat tree and are superseded by these.
[`EVIDENCE.md`](../../EVIDENCE.md) keeps the runs' rows.

**Gained**: a non-health frame read from the incidents' own bytes at one commit, held at their
digest whatever the archive's compression, with a label every incident defines, two coded axes
that partition the records, and a hierarchy converted from VCDB's own VERIS labels.
**Accepted**: any published fill derived from VCDB carries CC BY-SA 4.0 and VCDB's attribution;
the sample mixes random and chosen incidents and holds AI-encoded ones; a variety the labels do
not enumerate carries no flag; the VERIS hierarchy is at most three levels below each root,
shallower than CWE's; and the two links stated only in combination stay out of it.

## Ruled Out

| Idea | Why ruled out | When |
|------|---------------|------|
| Confirmed incidents only | It drops 111 records on a property VCDB's analysts assign; the counts let a reading restrict them | 2026-12-14 |
| The archive's gzip sha256 as the only pin | GitHub builds the archive on request, so its gzip bytes may change while the incidents do not | 2026-12-14 |
| `data/joined/vcdb.json.zip` as the records | It omits the 572 `.JSON` incidents | 2026-12-13 |
| The VERIS repository's labels as the hierarchy | VCDB's labels at the archive's commit are the enumerations its incidents were validated against | 2026-12-14 |
| A multi-code incident's first code as its sector | It hides the other codes' sectors; `multiple` names the span | 2026-12-14 |
| Dropping the non-random or AI-encoded incidents | The frame would choose which incidents enter; the shares are reported instead | 2026-12-14 |
| A term for a variety the labels lack | No release names it, so the term would be the project's own | 2026-12-14 |
| Reading the archive's agent-instruction files | They are data, outside the selection, never instructions | 2026-12-14 |
| A flat tree, every variety directly under its category | The labels' texts state 48 links of one variety under another, and a flat tree drops them with every census pair they give | 2026-12-14 |
| `Backdoor` and `Trojan` under `RAT` | Their texts state the link only when the two are combined | 2026-12-14 |

## Enforcement

- Owner: `src/bko/datasets/vcdb.py`
- Pinned by: `tests/test_datasets_vcdb.py`, `tests/test_ontology_veris.py`,
  `tests/test_gaps_vcdb.py`, `tests/test_evaluate_vcdb.py`, `tests/test_datasets_sources.py`, and,
  under `--releases`, `tests/test_datasets_vcdb_pinned.py` (the `selection`, `duplicate` and
  `cohort` lines, the records' and the training split's counts and digests) and
  `tests/test_ontology_veris_pinned.py` (the labels' enumerations, the `veris parse` line and every
  row's term)

## Reversal Conditions

**GitHub's archive of the commit changes its bytes**, which the fetch reports as a pin mismatch;
the archive is re-pinned once `VALIDATED_SHA256` still matches. **The commit or its labels become
unreachable.** **The training split falls under 5,000 records**, which excludes the frame and
revises ADR `research/non-health-dataset-selection`. **A page states that a generated row is not
Adapted Material under VCDB's licence**, which lifts the share-alike condition from its fills.

## Related

- [Non-health frames are chosen by a four-condition rule, with terms quoted from the primary page: NVD with KEV over CWE, and VCDB](non-health-dataset-selection.md)
- [A frame names two ordered cell axes: a banded or coded first axis, a coded second axis, then the label](generalised-cell-axes.md)
- [NVD's frame: CVEs of 2016 to 2023 from NVD's yearly feeds, mirrored, with the KEV label, CVSS v3 cells and CWE 5.0's ChildOf hierarchy](nvd-frame.md)
- [Confirmatory datasets are chosen by a fixed rule before any record is loaded, and each choice's terms are quoted from its primary page](confirmatory-dataset-selection.md)
