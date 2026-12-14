"""The row types of the concept-to-field mapping table in `bko.ontology.mapping`.

A field mapping means one thing: when its clauses all hold for a record, the record shows its
concept (SSSOM `skos:broadMatch`, with the dataset state as subject). No row says a concept is
absent. `RangeConstraint` is defined with the frame it bounds, in `bko.datasets.frames`, and
re-exported here. That import loads `bko.datasets.cells`, and so pandas. The Diabetes 130 row
types are defined with their rows in `bko.ontology.icd9`, and NHAMCS's generated row type in
`bko.ontology.icd10_row`; each imports only the standard library, and nothing else is imported but
the standard library.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from bko.datasets.frames import RangeConstraint  # ruff: ignore[unused-import]  (re-exported)
from bko.ontology.icd9 import Icd9Code, Icd9Mapping, LabMapping, UnmappedIcd9
from bko.ontology.icd10_row import Icd10Code


@dataclass(frozen=True, slots=True)
class Codes:
    """A categorical field holding one of some codes.

    Attributes:
        field: A categorical UCI field, or the label.
        codes: A non-empty subset of the field's codebook.
    """

    field: str
    codes: frozenset[int]

    def holds(self, value: float) -> bool:
        """Return whether `value` is one of the codes."""
        return value in self.codes


@dataclass(frozen=True, slots=True)
class AtLeast:
    """A numeric field at or above a limit.

    Attributes:
        field: A numeric UCI field.
        value: The inclusive limit, inside the field's range constraint.
    """

    field: str
    value: float

    def holds(self, value: float) -> bool:
        """Return whether `value` is at or above the limit."""
        return value >= self.value


type Clause = Codes | AtLeast


@dataclass(frozen=True, slots=True)
class FieldMapping:
    """Field states that show a concept.

    Attributes:
        when: Clauses that must all hold, each on a different field.
        concept: The MONDO or HP curie.
        label: The concept's name in its pinned release, verbatim.
        source: What establishes the mapping, from the vocabulary `bko.ontology.mapping` states.
        limits: Where the mapping stops being true.
    """

    when: tuple[Clause, ...]
    concept: str
    label: str
    source: str
    limits: str

    def applies(self, record: Mapping[str, float]) -> bool:
        """Return whether every clause holds for `record`, a value per field name."""
        return all(clause.holds(record[clause.field]) for clause in self.when)


def shown(record: Mapping[str, float], rows: Iterable[FieldMapping]) -> frozenset[str]:
    """The concepts `record` shows: each one some row of `rows` mapping it applies to."""
    return frozenset(row.concept for row in rows if row.applies(record))


@dataclass(frozen=True, slots=True)
class Unmapped:
    """Categorical field states no concept defensibly matches.

    Attributes:
        field: A categorical UCI field, or the label.
        codes: The codes left unmapped.
        reason: Why no concept matches.
        source: What supports the reason.
    """

    field: str
    codes: frozenset[int]
    reason: str
    source: str


@dataclass(frozen=True, slots=True)
class CodeMapping:
    """A SNOMED-CT code, as Synthea writes it, and the MONDO concept the release equates with it.

    Attributes:
        snomed: The code.
        concept: The MONDO curie.
        label: The concept's name in its pinned release, verbatim.
        source: The release that asserts the equivalence.
    """

    snomed: str
    concept: str
    label: str
    source: str


@dataclass(frozen=True, slots=True)
class OutOfScope:
    """A concept considered and rejected: no field grounds it defensibly.

    Attributes:
        concept: The MONDO or HP curie.
        label: The concept's name in its pinned release, verbatim.
        reason: Why no field grounds it.
        source: What supports the reason.
    """

    concept: str
    label: str
    reason: str
    source: str


@dataclass(frozen=True, slots=True)
class UnmappedCode:
    """A SNOMED-CT code, as Synthea writes it, that no MONDO concept is equated with.

    Attributes:
        snomed: The code.
        label: The code's description, as Synthea writes it.
        reason: Why no concept maps it.
        source: What supports the reason.
    """

    snomed: str
    label: str
    reason: str
    source: str


@dataclass(frozen=True, slots=True)
class OccupationCode:
    """An ACS `OCCP` code, as the file writes it, and the Occupation Ontology class it maps to.

    Attributes:
        code: The `OCCP` code, four characters with its leading zeros.
        soc: The class's US SOC id, its `OCCO:00000008` literal, such as `11-1011.00`.
        concept: The OccO curie.
        label: The class's name in its pinned release, verbatim.
    """

    code: str
    soc: str
    concept: str
    label: str


@dataclass(frozen=True, slots=True)
class CweCode:
    """A CWE id a weakness slot of the NVD frame holds, and the live CWE weakness it names.

    Attributes:
        code: The CWE id's number, the slot's code.
        label: The weakness's name in its pinned release, verbatim.
    """

    code: int
    label: str

    @property
    def concept(self) -> str:
        """The weakness's curie, `CWE:<code>`."""
        return f"CWE:{self.code}"


type ConceptRow = (
    FieldMapping
    | CodeMapping
    | OutOfScope
    | Icd9Mapping
    | LabMapping
    | Icd9Code
    | Icd10Code
    | OccupationCode
    | CweCode
)

type CheckedRow = ConceptRow | UnmappedCode | UnmappedIcd9

type CodedRow = CodeMapping | UnmappedCode
"""A row whose subject is a Synthea SNOMED-CT code."""


def rows_digest(rows: Sequence[FieldMapping]) -> str:
    """The sha256 of `rows` as JSON, in their order, each clause's codes sorted."""
    document = [
        {
            "when": [[type(c).__name__, c.field, reads(c)] for c in row.when],
            "concept": row.concept,
            "label": row.label,
            "source": row.source,
            "limits": row.limits,
        }
        for row in rows
    ]
    return hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()


def reads(clause: Clause) -> list[int] | float:
    """What `clause` reads: its codes in ascending order, or its threshold."""
    return sorted(clause.codes) if isinstance(clause, Codes) else clause.value
