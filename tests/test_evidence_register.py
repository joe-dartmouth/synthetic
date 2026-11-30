"""Each results-register entry has a register row, and a `complete` one fills its result fields."""

from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

ENTRY = re.compile(r"^## ([A-Z]\d+)\. ", re.MULTILINE)
"""An entry's heading in `docs/EVIDENCE.md`: its id, then a full stop."""

ROW = re.compile(r"^\| \[([A-Z]\d+)\]\(EVIDENCE\.md#[^)]+\) \| [^|]+ \|$", re.MULTILINE)
"""A row of the register table: the entry's id linked to its heading, then how it is read."""


def _register_table() -> str:
    """The table under RESEARCH section 11's `What each register entry is to the study`."""
    research = (ROOT / "docs" / "RESEARCH.md").read_text(encoding="utf-8")
    _, _, rest = research.partition("### What each register entry is to the study\n")
    section, _, _ = rest.partition("\n### ")
    return section


REQUIRED = ("Runs", "Result", "Read against")
"""The fields a `complete` entry fills."""


FIELD = re.compile(r"^\| ([A-Z][a-z]+(?: [a-z]+)*) \|(.*)\|$", re.MULTILINE)
"""A field row of an entry's table: the field's name, then its cell."""


def empty_complete_fields(evidence: str) -> list[str]:
    """Each `complete` entry's required field whose cell is empty or missing, as `<id> <field>`."""
    headings = list(ENTRY.finditer(evidence))
    problems: list[str] = []
    for heading, after in zip(headings, [*headings[1:], None], strict=True):
        body = evidence[heading.end() : after.start() if after else len(evidence)]
        cells = {name: cell.strip() for name, cell in FIELD.findall(body)}
        if cells.get("Status") != "`complete`":
            continue
        entry = heading.group(1)
        problems.extend(f"{entry} {field}" for field in REQUIRED if not cells.get(field))
    return problems


def test_every_evidence_entry_has_a_register_row():
    evidence = (ROOT / "docs" / "EVIDENCE.md").read_text(encoding="utf-8")
    entries = ENTRY.findall(evidence)
    rows = ROW.findall(_register_table())
    assert entries
    assert [entry for entry in entries if entry not in rows] == []


def test_every_complete_entry_fills_runs_result_and_read_against():
    evidence = (ROOT / "docs" / "EVIDENCE.md").read_text(encoding="utf-8")
    assert empty_complete_fields(evidence) == []


def test_an_emptied_runs_cell_is_found(tmp_path: Path):
    evidence = (ROOT / "docs" / "EVIDENCE.md").read_text(encoding="utf-8")
    entry = ENTRY.findall(evidence)[0]
    lines = evidence.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"## {entry}. "))
    runs = next(i for i in range(start, len(lines)) if lines[i].startswith("| Runs | "))
    lines[runs] = "| Runs | |"
    copy = tmp_path / "EVIDENCE.md"
    copy.write_text("\n".join(lines), encoding="utf-8")
    assert empty_complete_fields(copy.read_text(encoding="utf-8")) == [f"{entry} Runs"]
