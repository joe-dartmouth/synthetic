"""Check the table's rows against parsed releases: `python -m bko.ontology check`'s core.

The rows are the concept rows, the generated ICD-9 and ICD-10-CM code rows, ACS occupation rows,
NVD CWE rows and VCDB variety rows among them, the excluded Synthea codes and the excluded ICD-9
categories
(`bko.ontology.mapping.CHECKED_ROWS`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, assert_never

from bko.ontology.icd9 import EXACT, Icd9Code, Icd9Mapping, LabMapping, UnmappedIcd9
from bko.ontology.icd10_row import Icd10Code
from bko.ontology.schema import (
    AtLeast,
    CheckedRow,
    Clause,
    CodedRow,
    CodeMapping,
    Codes,
    ConceptRow,
    CweCode,
    FieldMapping,
    OccupationCode,
    OutOfScope,
    UnmappedCode,
)
from bko.ontology.terms import ENTRY_KIND, SOC_ID, Ontology, ancestors


type Table = Literal[
    "field",
    "code",
    "out-of-scope",
    "excluded-code",
    "icd9",
    "icd9-code",
    "icd10cm-code",
    "excluded-icd9",
    "occupation-code",
    "cwe-code",
]

EXCLUDED_PREFIX: Final = "MONDO"
"""The release an excluded code or ICD-9 category is checked against: the one code rows map
into."""

_EXACT: Final = "skos:exactMatch"
_XREF: Final = "xref"
_EXACT_XREF: Final = f"xref {EXACT}"

type _Key = tuple[str, str]
"""What a term carries: `(skos:exactMatch, <SCTID: object>)`, `(xref, <ICD9: id>)` or
`(xref MONDO:equivalentTo, <ICD9: or ICD10CM: id>)`."""

type _Holders = Mapping[str, Mapping[_Key, tuple[str, ...]]]
"""Per release prefix, each wanted key to the live terms that carry it."""


@dataclass(frozen=True, slots=True)
class Verdict:
    """One checked row against its release: a concept row or an excluded code.

    Attributes:
        table: Which kind of row it is.
        subject: The dataset side: `cp in 1|2|3`, `chol >= 240`, `A1Cresult in >7|>8`,
            `SCTID:414545008` (a code row or an excluded code), `ICD9:428` (an ICD-9 row, a
            generated code row or an excluded category), `ICD9:420-429` (an ICD-9 row over a
            range), `ICD10CM:I50.9` (a generated ICD-10-CM row), `OCCP:0010` (an occupation row),
            `CWE-79` (a CWE row), or empty.
        concept: The row's concept; empty for an excluded code or category.
        label: The row's label; for an excluded code or category, its description.
        problem: None when the release agrees; otherwise how it disagrees.
    """

    table: Table
    subject: str
    concept: str
    label: str
    problem: str | None


def check(rows: Iterable[CheckedRow], ontologies: Mapping[str, Ontology]) -> tuple[Verdict, ...]:
    """Check each row, in order, against the ontology its concept's prefix names.

    An excluded code or ICD-9 category names no concept, so it is checked against the
    `EXCLUDED_PREFIX` release.

    An out-of-scope row also disagrees when its concept is an `is_a` ancestor of a concept another
    of `rows` maps, since the scope rule puts every such ancestor in scope. An excluded code
    disagrees when a live `EXCLUDED_PREFIX` concept carries its `skos:exactMatch`, and an excluded
    ICD-9 category when one carries its xref. An ICD-9 row disagrees when its concept lacks its xref
    or the release's live holders of the xref differ from the row's declared ones; a generated ICD-9
    or ICD-10-CM code row likewise, counting only xrefs under the qualifier `EXACT`. A generated
    code row's concept joins no out-of-scope check, since it is outside the table's scope. An
    occupation row disagrees when its concept's distinct `OCCO:00000008` literals are not exactly
    its SOC id, as `bko.ontology.occupations.generate` maps only such a class, and joins no
    out-of-scope check either; a CWE row likewise when its concept is not a weakness
    (`bko.ontology.cwe.weakness_codes`). Each release's holders are collected in one pass per
    call, however many code rows, ICD-9 rows and excluded codes or categories name its prefix.
    """
    rows = tuple(rows)
    mapped = frozenset(
        row.concept
        for row in rows
        if isinstance(row, FieldMapping | CodeMapping | Icd9Mapping | LabMapping)
    )
    wanted: dict[str, set[_Key]] = {}
    for row in rows:
        match row:
            case CodeMapping() | Icd9Mapping() | Icd9Code() | Icd10Code():
                wanted.setdefault(_prefix(row), set()).add(_key(row))
            case UnmappedCode() | UnmappedIcd9():
                wanted.setdefault(EXCLUDED_PREFIX, set()).add(_key(row))
    holders = {
        prefix: _holders(ontologies[prefix], frozenset(keys))
        for prefix, keys in wanted.items()
        if prefix in ontologies
    }
    return tuple(_verdict(row, ontologies, mapped, holders) for row in rows)


def _verdict(
    row: CheckedRow, ontologies: Mapping[str, Ontology], mapped: frozenset[str], holders: _Holders
) -> Verdict:
    match row:
        case UnmappedCode() | UnmappedIcd9():
            return Verdict(
                table="excluded-code" if isinstance(row, UnmappedCode) else "excluded-icd9",
                subject=_key(row)[1],
                concept="",
                label=row.label,
                problem=_excluded_problem(row, ontologies, holders),
            )
        case (
            FieldMapping()
            | CodeMapping()
            | OutOfScope()
            | Icd9Mapping()
            | LabMapping()
            | Icd9Code()
            | Icd10Code()
            | OccupationCode()
            | CweCode()
        ):
            table, subject = _describe(row)
            return Verdict(
                table=table,
                subject=subject,
                concept=row.concept,
                label=row.label,
                problem=_problem(row, ontologies, mapped, holders),
            )
        case _:
            assert_never(row)


def _describe(row: ConceptRow) -> tuple[Table, str]:
    match row:
        case FieldMapping(when=when):
            described: tuple[Table, str] = ("field", " and ".join(_clause(c) for c in when))
        case CodeMapping():
            described = ("code", _target(row))
        case OutOfScope():
            described = ("out-of-scope", "")
        case Icd9Mapping(xref=xref):
            described = ("icd9", xref)
        case Icd9Code():
            described = ("icd9-code", row.xref)
        case Icd10Code():
            described = ("icd10cm-code", row.xref)
        case LabMapping(field=field, states=states):
            described = ("field", f"{field} in {'|'.join(sorted(states))}")
        case OccupationCode(code=code):
            described = ("occupation-code", f"OCCP:{code}")
        case CweCode(code=code):
            described = ("cwe-code", f"CWE-{code}")
        case _:
            assert_never(row)
    return described


def _clause(clause: Clause) -> str:
    match clause:
        case Codes(field=field, codes=codes):
            return f"{field} in {'|'.join(str(code) for code in sorted(codes))}"
        case AtLeast(field=field, value=value):
            return f"{field} >= {value:g}"
        case _:
            assert_never(clause)


def _problem(
    row: ConceptRow, ontologies: Mapping[str, Ontology], mapped: frozenset[str], holders: _Holders
) -> str | None:
    prefix = _prefix(row)
    ontology = ontologies.get(prefix)
    if ontology is None:
        return f"no release for prefix {prefix}"
    where = f"{ontology.name} {ontology.version}"
    term = ontology.terms.get(row.concept)
    if term is None:
        return f"absent from {where}"
    if term.obsolete:
        return f"obsolete in {where}; replaced by {', '.join(term.replaced_by) or 'nothing'}"
    if term.name is None:
        return f"has no name in {where}"
    if term.name != row.label:
        return f"named '{term.name}' in {where}"
    return _kind_problem(row, ontology, where, mapped, holders)


def _kind_problem(
    row: ConceptRow,
    ontology: Ontology,
    where: str,
    mapped: frozenset[str],
    holders: _Holders,
) -> str | None:
    """What a live, correctly named concept row's own kind of check finds."""
    # `check` indexes every prefix a code or ICD-9 row names that `ontologies` holds.
    match row:
        case CodeMapping():
            return _match_problem(row, ontology, where, holders[_prefix(row)])
        case Icd9Mapping() | Icd9Code() | Icd10Code():
            return _xref_problem(row, ontology, where, holders[_prefix(row)])
        case OutOfScope():
            return _scope_problem(row, ontology, where, mapped)
        case OccupationCode():
            return _soc_problem(row, ontology, where)
        case CweCode():
            term = ontology.terms.get(row.concept)
            kinds = () if term is None else term.annotation(ENTRY_KIND)
            if kinds != ("Weakness",):
                return f"{where} gives {row.concept} entry kind {_listed(kinds)}, not a weakness"
            return None
        case FieldMapping() | LabMapping():
            return None
        case _:
            assert_never(row)


def _soc_problem(row: OccupationCode, ontology: Ontology, where: str) -> str | None:
    held = sorted(set(ontology.terms[row.concept].annotation(SOC_ID)))
    if held != [row.soc]:
        return f"{where} gives {row.concept} {SOC_ID} {_listed(held)}; the row says {row.soc}"
    return None


def _scope_problem(
    row: OutOfScope, ontology: Ontology, where: str, mapped: frozenset[str]
) -> str | None:
    below = sorted(
        curie
        for curie in mapped
        if curie in ontology.terms
        and row.concept in ancestors(ontology, curie, prefix=row.concept.partition(":")[0])
    )
    if below:
        return f"is_a ancestor of mapped {', '.join(below)} in {where}, so it is in scope"
    return None


def _prefix(row: ConceptRow) -> str:
    return row.concept.partition(":")[0]


def prefixes(rows: Iterable[CheckedRow]) -> frozenset[str]:
    """The release prefixes `check` reads for `rows`.

    Each concept row's concept prefix, and `EXCLUDED_PREFIX` for an excluded code or category.
    """
    return frozenset(
        EXCLUDED_PREFIX if isinstance(row, UnmappedCode | UnmappedIcd9) else _prefix(row)
        for row in rows
    )


def _target(row: CodedRow) -> str:
    return f"SCTID:{row.snomed}"


def _key(row: CodedRow | Icd9Mapping | Icd9Code | Icd10Code | UnmappedIcd9) -> _Key:
    match row:
        case CodeMapping() | UnmappedCode():
            return _EXACT, _target(row)
        case Icd9Mapping() | UnmappedIcd9():
            return _XREF, row.xref
        case Icd9Code() | Icd10Code():
            return _EXACT_XREF, row.xref
        case _:
            assert_never(row)


def _excluded_problem(
    row: UnmappedCode | UnmappedIcd9, ontologies: Mapping[str, Ontology], holders: _Holders
) -> str | None:
    if EXCLUDED_PREFIX not in ontologies:
        return f"no release for prefix {EXCLUDED_PREFIX}"
    key = _key(row)
    # `check` indexes `EXCLUDED_PREFIX` whenever it checks an excluded row and holds its release.
    found = holders[EXCLUDED_PREFIX].get(key, ())
    if found:
        return f"{' '.join(key)} is on {', '.join(found)}"
    return None


def _holders(ontology: Ontology, keys: frozenset[_Key]) -> Mapping[_Key, tuple[str, ...]]:
    """For each of `keys`, the live terms that carry it, in term order.

    A term carries `(skos:exactMatch, object)` through its matches, `(xref, id)` through its
    xref ids, whatever the release's qualifier on the xref, and `(xref MONDO:equivalentTo, id)`
    through each xref whose `source` qualifiers include `EXACT`.
    """
    holders: dict[_Key, list[str]] = {}
    for curie, term in ontology.terms.items():
        if term.obsolete:
            continue
        exact = ((_EXACT_XREF, x) for x in term.xrefs if EXACT in term.xref_sources(x))
        for key in (*term.matches, *((_XREF, xref) for xref in term.xrefs), *exact):
            if key in keys:
                curies = holders.setdefault(key, [])
                if not curies or curies[-1] != curie:
                    curies.append(curie)
    return {key: tuple(curies) for key, curies in holders.items()}


def _match_problem(
    row: CodeMapping, ontology: Ontology, where: str, holders: Mapping[_Key, tuple[str, ...]]
) -> str | None:
    key = _key(row)
    target = key[1]
    if key not in ontology.terms[row.concept].matches:
        return f"{where} has no skos:exactMatch {target} on {row.concept}"
    others = [curie for curie in holders.get(key, ()) if curie != row.concept]
    if others:
        return f"skos:exactMatch {target} is also on {', '.join(others)}"
    return None


def _xref_problem(
    row: Icd9Mapping | Icd9Code | Icd10Code,
    ontology: Ontology,
    where: str,
    holders: Mapping[_Key, tuple[str, ...]],
) -> str | None:
    term = ontology.terms[row.concept]
    if row.xref not in term.xrefs:
        return f"{where} has no xref {row.xref} on {row.concept}"
    key = _key(row)
    if key[0] == _EXACT_XREF and EXACT not in term.xref_sources(row.xref):
        return f"{where} has xref {row.xref} on {row.concept} without source {EXACT}"
    live = holders.get(key, ())
    if frozenset(live) != row.holders:
        declared = _listed(sorted(row.holders))
        return f"{' '.join(key)} is on {_listed(live)}; the row declares {declared}"
    return None


def _listed(curies: Sequence[str]) -> str:
    """`curies` joined by commas, or `none`."""
    return ", ".join(curies) or "none"
