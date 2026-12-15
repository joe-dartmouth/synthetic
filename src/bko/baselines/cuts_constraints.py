"""CuTS's declarative constraints, restricted to K: the mapping table and its pinned releases.

ADR `research/matched-knowledge-controls`, Decision 1, makes K the mapping table plus the pinned
releases its rows name. `constraints` writes the part of K CuTS's constraint language can state:
each field a mapping row names, held to its codebook or its plausible range, as a row constraint;
and each `is_a` pair of mapped concepts as an implication, a record showing the narrow concept
showing the broad one too. Nothing here reads a record, a label rate or a test split. The pairs
come from the pinned releases (`bko.gaps.contradictions.is_a_pairs`); `DIABETES_PAIRS` holds E6's,
which a `--releases` test checks against the releases. ADR `research/modern-comparators` records
what CuTS can and cannot express of K.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from bko.datasets.frames import FrameSpec
from bko.ontology.schema import AtLeast, Clause, Codes, FieldMapping


DIABETES_PAIRS: Final[tuple[tuple[str, str], ...]] = (
    ("MONDO:0005016", "MONDO:0005300"),
    ("MONDO:0005607", "MONDO:0005002"),
)
"""Each `(narrow, broad)` pair of the Diabetes frame's mapped concepts that `is_a` joins in the
pinned MONDO and HPO releases: diabetic kidney disease under chronic kidney disease, and chronic
bronchitis under chronic obstructive pulmonary disease."""


def constraints(
    rows: Sequence[FieldMapping], pairs: Sequence[tuple[str, str]], frame: FrameSpec
) -> tuple[tuple[str, object], ...]:
    """The CuTS parameters that state `rows` and `pairs` on `frame`: its name and the programs.

    Returns:
        `("frame", name)`, `("row_constraints", lines)` and `("implications", lines)`. A row
        constraint holds a mapped field to its codebook (`field in {codes}`) or its plausible
        range (`field >= low AND field <= high`), one per field in the order the rows first name
        it. An implication reads `A IMPLIES B`, each side the concept's rows joined by `OR`, a
        row's clauses by `AND`, one per pair in `pairs`' order.

    Raises:
        ValueError: If a pair names a concept no row maps, or a row names a field the frame
            lacks.
    """
    fields = list(dict.fromkeys(clause.field for row in rows for clause in row.when))
    unknown = [name for name in fields if name not in frame.columns]
    if unknown:
        msg = f"the rows name fields the frame {frame.name} lacks: {unknown}"
        raise ValueError(msg)
    ranges = {r.field: (r.low, r.high) for r in frame.ranges}
    row_lines = []
    for name in fields:
        if name == frame.label:
            row_lines.append(f"{name} in {{{', '.join(map(str, frame.label_codes))}}}")
        elif name in frame.categorical:
            row_lines.append(f"{name} in {{{', '.join(map(str, sorted(frame.codebook[name])))}}}")
        else:
            low, high = ranges[name]
            row_lines.append(f"{name} >= {low} AND {name} <= {high}")
    implications = [f"{_shown(n, rows)} IMPLIES {_shown(b, rows)}" for n, b in pairs]
    return (
        ("frame", frame.name),
        ("row_constraints", tuple(row_lines)),
        ("implications", tuple(implications)),
    )


def _shown(concept: str, rows: Sequence[FieldMapping]) -> str:
    """The condition under which a record shows `concept`: any of its rows applies."""
    mapped = [row for row in rows if row.concept == concept]
    if not mapped:
        msg = f"no row maps {concept}"
        raise ValueError(msg)
    parts = [" AND ".join(_clause(c) for c in row.when) for row in mapped]
    return parts[0] if len(parts) == 1 else "(" + " OR ".join(f"({p})" for p in parts) + ")"


def _clause(clause: Clause) -> str:
    """One clause in CuTS's syntax: a code set as `field in {codes}`, a limit as `field >= v`."""
    if isinstance(clause, Codes):
        codes = sorted(clause.codes)
        if len(codes) == 1:
            return f"{clause.field} == {codes[0]}"
        return f"{clause.field} in {{{', '.join(map(str, codes))}}}"
    if isinstance(clause, AtLeast):
        return f"{clause.field} >= {clause.value}"
    msg = f"no CuTS syntax for {clause!r}"
    raise TypeError(msg)
