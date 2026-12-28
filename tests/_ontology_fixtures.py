"""Offline inputs for the `bko.ontology` tests: OBO release text, a routing opener, a fake ROBOT.

The MONDO:0024644 stanza of `MONDO_TEXT`, with the header lines that declare its prefixes, is from
MONDO release 2026-10-06 (CC BY 4.0). Its six other stanzas with a `skos:exactMatch SCTID:` line
abridge that release's stanzas to the id, name, is_a and that line, qualifiers dropped. Each stanza
with an `xref: ICD9:` line carries that release's line for the ICD-9 category the table names,
qualifier kept, beside the id and name, and beside the lines above for MONDO:0001134 and
MONDO:0004781. Every other `MONDO_TEXT` stanza is invented: an edge case, or a stub of a parent or
a table concept that reuses the release's id and name.
`SANTOS_MONDO_TEXT` abridges MONDO release 2026-10-06 (CC BY 4.0) to the id, name and is_a lines
and the skos:exactMatch lines to DO of the six MONDO classes of Santos et al.'s example, with the
id and name of their parents, qualifiers dropped; `SANTOS_DO_TEXT` abridges Human Disease Ontology
release 2026-09-30 (CC0 1.0) the same way. `HPO_TEXT` is invented: it reuses HPO ids and labels
only, and no HPO file content. `FakeRobot` stands in for ROBOT, so no test runs Java.
`start_cache_child` and `cache_child` run in a spawned child of the release cache's race test:
the first keeps the pool's barrier in `CHILD_BARRIER` and sets `bko.ontology` to INFO, and the
second loads an OBO file through the cache once every child has reached the barrier.
"""

from __future__ import annotations

import io
import logging
import subprocess
from collections.abc import Mapping, Sequence
from multiprocessing.synchronize import Barrier as BarrierType
from pathlib import Path
from typing import Final

from bko.datasets.sources import Source
from bko.ontology import release_cache
from bko.ontology.obo import parse_obo
from bko.ontology.terms import Ontology, Term
from tests._gaps_fixtures import LADDER_HPO, LADDER_MONDO


_REDUNDANT_IS_A = (
    'is_a: MONDO:0024643 {source="MONDO:Redundant", '
    'source="https://orcid.org/0000-0002-6601-2165"} ! myocardial disorder'
)

MONDO_TEXT = f"""\
format-version: 1.2
data-version: releases/2026-10-06
idspace: SCTID http://identifiers.org/snomedct/
idspace: skos http://www.w3.org/2004/02/skos/core#
ontology: mondo

[Term]
id: MONDO:0024644
name: myocardial ischemia
xref: SCTID:414545008 {{source="MONDO:equivalentTo"}}
is_a: MONDO:0005053 ! ischemic disease
{_REDUNDANT_IS_A}
property_value: skos:exactMatch SCTID:414545008

[Term]
id: MONDO:0005053
name: ischemic disease

[Term]
id: MONDO:0024643
name: myocardial disorder

[Term]
id: MONDO:0006715
name: coronary stenosis

[Term]
id: MONDO:0005015
name: diabetes mellitus

[Term]
id: MONDO:0001134
name: essential hypertension
xref: ICD9:401 {{source="DOID:10825"}}
is_a: MONDO:0005044 ! hypertensive disorder
property_value: skos:exactMatch SCTID:59621000

[Term]
id: MONDO:0005044
name: hypertensive disorder

[Term]
id: MONDO:0005148
name: type 2 diabetes mellitus
is_a: MONDO:0005015 ! diabetes mellitus
property_value: skos:exactMatch SCTID:44054006

[Term]
id: MONDO:0021187
name: hyperlipidemia
is_a: MONDO:0005066 ! metabolic disease
property_value: skos:exactMatch SCTID:55822004

[Term]
id: MONDO:0005066
name: metabolic disease

[Term]
id: MONDO:0005068
name: myocardial infarction
is_a: MONDO:0024643 ! myocardial disorder
property_value: skos:exactMatch SCTID:22298006

[Term]
id: MONDO:0041656
name: ST-elevation myocardial infarction
is_a: MONDO:0004781 ! acute myocardial infarction
property_value: skos:exactMatch SCTID:401303003

[Term]
id: MONDO:0004781
name: acute myocardial infarction
xref: ICD9:410 {{source="DOID:9408"}}

[Term]
id: MONDO:0005098
name: stroke disorder
is_a: MONDO:0011057 ! cerebrovascular disorder
property_value: skos:exactMatch SCTID:230690007

[Term]
id: MONDO:0011057
name: cerebrovascular disorder
xref: ICD9:430-438 {{source="EFO:0003763", source="DOID:6713"}}

[Term]
id: MONDO:0004995
name: cardiovascular disorder
xref: ICD9:420-429 {{source="EFO:0000319"}}

[Term]
id: MONDO:0004849
name: pulmonary emphysema
xref: ICD9:492 {{source="EFO:0000464"}}

[Term]
id: MONDO:0021661
name: coronary atherosclerosis

[Term]
id: MONDO:0005016
name: diabetic kidney disease
xref: ICD9:250.4 {{source="EFO:0000401"}}

[Term]
id: MONDO:0005252
name: heart failure
xref: ICD9:428 {{source="EFO:0003144"}}

[Term]
id: MONDO:0005009
name: congestive heart failure
xref: ICD9:428 {{source="DOID:6000"}}

[Term]
id: MONDO:0000944
name: cerebral artery occlusion
xref: ICD9:434 {{source="DOID:10127"}}

[Term]
id: MONDO:0005249
name: pneumonia
xref: ICD9:486 {{source="MONDO:equivalentTo", source="MONDO:i2s"}}

[Term]
id: MONDO:0005607
name: chronic bronchitis
xref: ICD9:491 {{source="EFO:0006505"}}

[Term]
id: MONDO:0003781
name: bronchitis
xref: ICD9:491 {{source="DOID:6132"}}

[Term]
id: MONDO:0005002
name: chronic obstructive pulmonary disease
xref: ICD9:496 {{source="EFO:0000341", source="MONDO:relatedTo", source="MONDO:i2s"}}

[Term]
id: MONDO:0005300
name: chronic kidney disease
xref: ICD9:585 {{source="MONDO:equivalentTo", source="MONDO:i2s"}}

[Term]
id: MONDO:0004605
name: chronic ulcer of skin
xref: ICD9:707 {{source="DOID:8549"}}

[Term]
id: MONDO:0005155
name: cirrhosis of liver

[Term]
id: MONDO:0021063
name: malignant colon neoplasm

[Term]
id: MONDO:0008903
name: lung cancer

[Term]
id: MONDO:0001627
name: dementia

[Term]
id: MONDO:0004992
name: cancer

[Term]
id: MONDO:0004979
name: asthma

[Term]
id: MONDO:0002050
name: depressive disorder

[Term]
id: MONDO:0005147
name: type 1 diabetes mellitus

[Term]
id: MONDO:0004375
name: end stage renal failure

[Term]
id: MONDO:0005109
name: HIV infectious disease

[Term]
id: MONDO:0011122
name: obesity disorder

[Term]
id: MONDO:0007147
name: obstructive sleep apnea syndrome

[Term]
id: MONDO:0005298
name: osteoporosis

[Term]
id: MONDO:9999998
name: obsolete test term
is_obsolete: true
replaced_by: MONDO:0024644

[Term]
id: MONDO:9999999
is_obsolete: true
replaced_by: ENVO:03000144

[Term]
id: MONDO:9999997
name: Sjögren-like test term
"""
"""A MONDO-shaped release: a stanza per MONDO id the mapping table names, the code rows' abridged
from the release, their stub parents, and invented edge cases."""

HPO_LABELS: Mapping[str, str] = {
    "HP:0000822": "Hypertension",
    "HP:0001658": "Myocardial infarction",
    "HP:0001681": "Angina pectoris",
    "HP:0001712": "Left ventricular hypertrophy",
    "HP:0001717": "Coronary artery calcification",
    "HP:0003074": "Hyperglycemia",
    "HP:0003115": "Abnormal EKG",
    "HP:0003124": "Hypercholesterolemia",
    "HP:0004421": "Elevated systolic blood pressure",
    "HP:0005145": "Coronary artery stenosis",
    "HP:0012250": "ST segment depression",
    "HP:0033992": "Chronotropic incompetence",
    "HP:0040217": "Elevated hemoglobin A1c",
    "HP:0100749": "Chest pain",
    "HP:0500018": "Abnormal cardiac exercise stress test",
    "HP:0001259": "Coma",
    "HP:0001649": "Tachycardia",
    "HP:0002789": "Tachypnea",
    "HP:0001945": "Fever",
    "HP:0002045": "Hypothermia",
    "HP:0001974": "Increased total leukocyte count",
    "HP:0001882": "Decreased total leukocyte count",
    "HP:0002615": "Hypotension",
    "HP:0003259": "Elevated circulating creatinine concentration",
    "HP:0002904": "Hyperbilirubinemia",
    "HP:0012418": "Hypoxemia",
    "HP:0000365": "Hearing impairment",
    "HP:0000505": "Visual impairment",
    "HP:0100543": "Cognitive impairment",
    "HP:0001288": "Gait disturbance",
    "HP:0005117": "Elevated diastolic blood pressure",
    "HP:0003233": "Decreased circulating HDL-C concentration",
    "HP:0001873": "Thrombocytopenia",
    "HP:0004372": "Reduced consciousness",
}
"""Every HP id the mapping table names, with its label in HPO release 2026-09-01."""

HPO_TEXT = (
    "format-version: 1.2\ndata-version: hp/releases/2026-09-01\nontology: hp.obo\n"
    + "".join(f"\n[Term]\nid: {curie}\nname: {name}\n" for curie, name in HPO_LABELS.items())
)
"""An HPO-shaped release: one bare stanza per id in `HPO_LABELS`."""

SANTOS_MONDO_TEXT = """\
format-version: 1.2
data-version: releases/2026-10-06
idspace: skos http://www.w3.org/2004/02/skos/core#
ontology: mondo

[Term]
id: MONDO:0006960
name: sciatic neuropathy
is_a: MONDO:0001397 ! mononeuropathy
property_value: skos:exactMatch DOID:11446

[Term]
id: MONDO:0001543
name: lesion of sciatic nerve
is_a: MONDO:0001829 ! lumbosacral plexus lesion
is_a: MONDO:0006960 ! sciatic neuropathy
is_a: MONDO:0024334 ! peripheral nerve lesion
property_value: skos:exactMatch DOID:12528

[Term]
id: MONDO:0001397
name: mononeuropathy
is_a: MONDO:0005244 ! peripheral neuropathy
property_value: skos:exactMatch DOID:1188

[Term]
id: MONDO:0002121
name: mononeuritis simplex
is_a: MONDO:0001397 ! mononeuropathy
is_a: MONDO:0002122 ! neuritis
property_value: skos:exactMatch DOID:1802

[Term]
id: MONDO:0002122
name: neuritis
is_a: MONDO:0005244 ! peripheral neuropathy
is_a: MONDO:0021166 ! inflammatory disease
property_value: skos:exactMatch DOID:1803

[Term]
id: MONDO:0021166
name: inflammatory disease
is_a: MONDO:7770007 ! disease by developmental or physiological process

[Term]
id: MONDO:0001829
name: lumbosacral plexus lesion

[Term]
id: MONDO:0024334
name: peripheral nerve lesion

[Term]
id: MONDO:0005244
name: peripheral neuropathy

[Term]
id: MONDO:7770007
name: disease by developmental or physiological process
"""
"""The MONDO side of Santos et al.'s example, abridged from release 2026-10-06."""

DOID_9473_STANZA = (
    "[Term]\nid: DOID:9473\nname: mononeuritis of lower limb\nis_a: DOID:1802 ! mononeuritis\n\n"
)
"""One DO stanza of the example, which a test removes."""

SANTOS_DO_TEXT = f"""\
format-version: 1.2
data-version: releases/2026-09-30/doid.obo
ontology: doid

[Term]
id: DOID:11446
name: sciatic neuropathy
is_a: DOID:12528 ! lesion of sciatic nerve

[Term]
id: DOID:12528
name: lesion of sciatic nerve
is_a: DOID:9473 ! mononeuritis of lower limb

{DOID_9473_STANZA}[Term]
id: DOID:1802
name: mononeuritis
is_a: DOID:1188 ! mononeuropathy

[Term]
id: DOID:1188
name: mononeuropathy
is_a: DOID:870 ! neuropathy

[Term]
id: DOID:1803
name: neuritis
is_a: DOID:870 ! neuropathy

[Term]
id: DOID:870
name: neuropathy
"""
"""The DO side of Santos et al.'s example, abridged from release 2026-09-30."""


def write_obo(directory: Path, text: str, name: str = "release.obo") -> Path:
    """Write `text` as UTF-8 to `directory / name` and return the path."""
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


class RoutingOpener:
    """Serve a body per URL, or raise; record every call.

    `error` is raised on open, for any URL. An unknown URL fails the test.
    """

    def __init__(self, bodies: Mapping[str, bytes], error: BaseException | None = None) -> None:
        self.bodies = bodies
        self.error = error
        self.calls: list[tuple[str, float]] = []

    def __call__(self, url: str, timeout: float) -> io.BytesIO:
        self.calls.append((url, timeout))
        if self.error is not None:
            raise self.error
        if url not in self.bodies:
            msg = f"unexpected URL {url}"
            raise AssertionError(msg)
        return io.BytesIO(self.bodies[url])


SANTOS_REPORT = (
    "kind,item,paper,measured,status\n"
    "term,MONDO:0006960,Sciatic Neuropathy,MONDO:0006960 sciatic neuropathy,match\n"
    "term,MONDO:0001543,Lesion of Sciatic Nerve,MONDO:0001543 lesion of sciatic nerve,match\n"
    "term,MONDO:0001397,Mononeuropathy,MONDO:0001397 mononeuropathy,match\n"
    "term,MONDO:0002121,Mononeuritis Simplex,MONDO:0002121 mononeuritis simplex,match\n"
    "term,MONDO:0002122,Neuritis,MONDO:0002122 neuritis,match\n"
    "term,MONDO:0021166,Inflammatory Disease,MONDO:0021166 inflammatory disease,match\n"
    "term,DOID:114466,Sciatic Neuropathy,DOID:114466 absent; DOID:11446 sciatic "
    "neuropathy,erratum\n"
    "term,DOID:12528,Lesion of Sciatic Nerve,DOID:12528 lesion of sciatic nerve,match\n"
    "term,DOID:9473,Mononeuritis of Lower Limb,DOID:9473 mononeuritis of lower limb,match\n"
    "term,DOID:1188,Mononeuropathy,DOID:1188 mononeuropathy,match\n"
    "term,DOID:1802,Mononeuritis,DOID:1802 mononeuritis,match\n"
    "pta,TM1,MONDO:0006960 | MONDO:0001543,mondo,match\n"
    "pta,TM2,MONDO:0001397 | MONDO:0006960,mondo,match\n"
    "pta,TM3,MONDO:0001397 | MONDO:0002121,mondo,match\n"
    "pta,TM4,MONDO:0002122 | MONDO:0002121,mondo,match\n"
    "pta,TM5,TM4: Inflammatory Disease | Mononeuritis,mondo,erratum\n"
    "pta,TD1,DOID:12528 | DOID:11446,do,match\n"
    "pta,TD2,DOID:9473 | DOID:12528,do,match\n"
    "pta,TD3,DOID:1802 | DOID:9473,do,match\n"
    "pta,TD4,DOID:1188 | DOID:1802,do,match\n"
    "pta,TB1,MONDO:0001543 | DOID:12528,bridge,match\n"
    "pta,TB2,DOID:12528 | MONDO:0001543,bridge,match\n"
    "pta,TB3,MONDO:0006960 | DOID:11446,bridge,match\n"
    "pta,TB4,DOID:11446 | MONDO:0006960,bridge,match\n"
    "pta,TB5,MONDO:0001397 | DOID:1188,bridge,match\n"
    "pta,TB6,DOID:1188 | MONDO:0001397,bridge,match\n"
    "pta,TB7,MONDO:0002121 | DOID:1802,bridge,match\n"
    "pta,TB8,DOID:1802 | MONDO:0002121,bridge,match\n"
    "instantiation,pass 1,TM1 TD1,TM1 TD1 TB2 TB3,erratum\n"
    "instantiation,pass 2,TM2 TD2 TB1 TB2 TB3 TB4,TM2 TD2 TB1 TB4,erratum\n"
    "instantiation,after pass 2,TM1 TM2 TD1 TD2 TB1 TB2 TB3 TB4,TM1 TM2 TD1 TD2 TB1 TB2 TB3 "
    "TB4,match\n"
    "instantiation,fixpoint,17 PTAs,17 PTAs,match\n"
    "inference,a,0.33,0.3333333333333333,match\n"
    "inference,b,0.33,0.3333333333333333,match\n"
    "inference,a under pybkb normalization,,0.5,reported\n"
    "chain,fused,DOID:11446 -> MONDO:0021166,DOID:11446 -> DOID:12528 -> DOID:9473 -> DOID:1802 -> "
    "MONDO:0002121 -> MONDO:0002122 -> MONDO:0021166,match\n"
    "chain,mondo fragment,absent,absent,match\n"
    "chain,do fragment,absent,absent,match\n"
    "chain,mondo release,absent,absent,match\n"
    "chain,probability,,0.001371742112482853,reported\n"
)
"""What `python -m bko.ontology reproduce` writes for the two texts above, byte for byte."""


ELK_MONDO: Final = LADDER_MONDO.replace(
    "id: MONDO:9000005\nname: unrelated disorder\nis_a: MONDO:9000001\n",
    "id: MONDO:9000005\nname: unrelated disorder\nis_a: MONDO:9000002 ! heart disorder\n",
).replace(
    "id: MONDO:9000003\nname: myocardial ischemia\nis_a: MONDO:9000002\n",
    "id: MONDO:9000003\nname: myocardial ischemia\nis_a: MONDO:9000001\n",
)
"""ELK's output for the MONDO ladder: the unrelated disorder moved under heart disorder, and
myocardial ischemia moved from under heart disorder to under disease."""


class FakeRobot:
    """Writes its stderr, then a canned OBO to the argv's output, or fails as told.

    The OBO is `text` when given, else `ELK_MONDO` for an input naming `mondo` and `LADDER_HPO`
    for any other. With `leak`, the OBO is written before a non-zero exit or a timeout too, as a
    ROBOT killed mid-write leaves part of one.
    """

    def __init__(
        self,
        status: int = 0,
        stderr: bytes = b"",
        timeout: bool = False,
        write: bool = True,
        text: str | None = None,
        leak: bool = False,
    ) -> None:
        self.status = status
        self.stderr = stderr
        self.timeout = timeout
        self.write = write
        self.text = text
        self.leak = leak
        self.calls: list[list[str]] = []
        self.cwds: list[Path] = []

    def __call__(self, argv: Sequence[str], timeout: float, cwd: Path, stderr: Path) -> int:
        self.calls.append(list(argv))
        self.cwds.append(cwd)
        stderr.write_bytes(self.stderr)
        succeeds = self.status == 0 and not self.timeout
        if self.write and (succeeds or self.leak):
            out = Path(argv[argv.index("--output") + 1])
            owl = Path(argv[argv.index("--input") + 1]).read_bytes()
            canned = ELK_MONDO if b"mondo" in owl else LADDER_HPO
            out.write_text(canned if self.text is None else self.text, encoding="utf-8")
        if self.timeout:
            raise subprocess.TimeoutExpired(list(argv), timeout)
        return self.status


CHILD_BARRIER: list[BarrierType] = []
"""The barrier `start_cache_child` hands a spawned child, held for `cache_child`."""


def start_cache_child(barrier: BarrierType) -> None:
    """Keep `barrier` for `cache_child` and log the child's `bko.ontology` records at INFO."""
    CHILD_BARRIER.append(barrier)
    logging.getLogger("bko.ontology").setLevel(logging.INFO)


def cache_child(path: str) -> tuple[str, str, dict[str, Term]]:
    """Load the OBO at `path` through the release cache, parsing once every child has started."""

    def parse() -> Ontology:
        CHILD_BARRIER[0].wait(timeout=60)
        return parse_obo(Path(path), name="toy")

    source = Source(
        name="toy",
        url="https://example.invalid/toy",
        filename="toy.obo",
        size=0,
        sha256="",
        agreement=None,
    )
    ontology = release_cache.cached(source, Path(path), robot_sha256=None, parse=parse)
    return ontology.name, ontology.version, dict(ontology.terms)
