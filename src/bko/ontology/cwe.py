"""Read a pinned CWE XML release into the loader's `Ontology`, and generate the NVD's CWE rows.

`parse_cwe` reads the catalog with expat, refusing a document type or an entity declaration, so
the text cannot define what it expands to. Each `Weakness`, `Grouping` and `View` entry becomes a
term `CWE:<ID>` named by its `Name`, carrying its element's name under `ENTRY_KIND`; a `Deprecated`
or `Obsolete` status makes it obsolete. A term's parents are every `ChildOf` target of view 1000,
the complete weakness hierarchy (`HIERARCHY_VIEW`), but an obsolete one, which leaves the
hierarchy as an OBO release's obsolete class does; no other relation or view is followed, so a
grouping and a view have none. The release's version is the root's `Version`.

`python -m bko.ontology.cwe codes --part low`, `--part mid` and `--part high` print the generated
rows modules, committed as `bko.ontology.cwe_codes_low`, `cwe_codes_mid` and `cwe_codes_high`
(CWE ids split at `SPLITS`), since one or two modules would pass the size cap: one row per live
weakness of the pinned release (`weakness_codes`). ADR `research/nvd-frame` records the rule.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
import sys
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, NoReturn
from xml.parsers import expat

from bko.core.logs import configure
from bko.datasets.archive import member_text
from bko.datasets.errors import ContractError, DatasetError
from bko.datasets.fetch import UrlOpener, default_data_dir, ensure, open_https, read_verified
from bko.datasets.sources import Source
from bko.datasets.sources_security import CWE_5_0
from bko.ontology.schema import CweCode
from bko.ontology.terms import ENTRY_KIND, Ontology, Term


logger = logging.getLogger("bko.ontology.cwe")

NAMESPACE: Final = "http://cwe.mitre.org/cwe-8"
"""The namespace of CWE's schema version 8, which CWE 5.0's catalog is written in."""

HIERARCHY_VIEW: Final = "1000"
"""The view whose `ChildOf` relations make the hierarchy: research concepts, every weakness."""

ENTRIES: Final[Mapping[str, str]] = MappingProxyType(
    {"Weaknesses": "Weakness", "Groupings": "Grouping", "Views": "View"}
)
"""Each container of the catalog and the entry element it holds."""

OBSOLETE: Final = frozenset({"Deprecated", "Obsolete"})
"""The statuses that make an entry obsolete."""

SPLITS: Final = (400, 1000)
"""The first CWE id of the `mid` part, then of the `high` part."""

type Part = Literal["low", "mid", "high"]

PARTS: Final[tuple[Part, ...]] = ("low", "mid", "high")
"""The generated modules: CWE ids below the first of `SPLITS`, up to the second, then from it."""

_ID: Final = re.compile(r"[1-9][0-9]{0,5}")


@dataclass
class _Entry:
    """One catalog entry as it is read."""

    number: str
    kind: str
    name: str
    status: str
    parents: set[str] = field(default_factory=set)


class _Catalog:
    """The expat handlers that collect a catalog's entries, refusing what no catalog holds."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.path: list[str] = []
        self.version: str | None = None
        self.entry: _Entry | None = None
        self.entries: dict[str, _Entry] = {}

    def refuse(self, problem: str) -> NoReturn:
        """Raise the error naming the release and `problem`."""
        msg = f"{self.name}: {problem}"
        raise ContractError(msg)

    def doctype(self, *_: object) -> NoReturn:
        """Refuse a document type declaration, which could declare entities."""
        self.refuse("the catalog declares a document type, which a CWE catalog never does")

    def entity(self, *_: object) -> NoReturn:
        """Refuse an entity declaration, which would expand text the release does not hold."""
        self.refuse("the catalog declares an entity, which a CWE catalog never does")

    def start(self, tag: str, attributes: dict[str, str]) -> None:
        """Open an element: the root, an entry or a relation of the open entry."""
        space, _, local = tag.rpartition(" ")
        if not self.path:
            if (space, local) != (NAMESPACE, "Weakness_Catalog"):
                self.refuse(f"the root is {tag!r}, not Weakness_Catalog in {NAMESPACE}")
            self.version = attributes.get("Version")
        elif space == NAMESPACE and len(self.path) == 2 and ENTRIES.get(self.path[1]) == local:
            self.entry = self._entry(local, attributes)
        elif self.entry is not None and local == "Related_Weakness" and space == NAMESPACE:
            self._relation(self.entry, attributes)
        self.path.append(local if space == NAMESPACE else tag)

    def end(self, _tag: str) -> None:
        """Close an element, keeping an entry once it closes."""
        self.path.pop()
        if len(self.path) == 2 and self.entry is not None:
            if self.entry.number in self.entries:
                self.refuse(f"CWE-{self.entry.number} is listed more than once")
            self.entries[self.entry.number] = self.entry
            self.entry = None

    def _entry(self, kind: str, attributes: dict[str, str]) -> _Entry:
        number, name, status = (attributes.get(key) for key in ("ID", "Name", "Status"))
        if number is None or not _ID.fullmatch(number) or not name or not status:
            self.refuse(f"a {kind} entry's ID {number!r}, Name {name!r} or Status {status!r}")
        return _Entry(number, kind, name, status)

    def _relation(self, entry: _Entry, attributes: dict[str, str]) -> None:
        if attributes.get("Nature") != "ChildOf" or attributes.get("View_ID") != HIERARCHY_VIEW:
            return
        target = attributes.get("CWE_ID")
        if target is None or not _ID.fullmatch(target):
            self.refuse(f"CWE-{entry.number} names the parent {target!r}, not a CWE id")
        entry.parents.add(f"CWE:{target}")


def parse_cwe(text: str, *, name: str) -> Ontology:
    """Parse a CWE XML catalog into an `Ontology` called `name`.

    A `ChildOf` link to a `Deprecated` or `Obsolete` entry is dropped, so no live weakness sits
    under a retired one. Logs one `cwe parse` line: the entries, the distinct view-1000 `ChildOf`
    links read, and those dropped as `retired_links`.

    Raises:
        ContractError: If the text declares a document type or an entity, is not well-formed
            XML, its root is not `Weakness_Catalog` in `NAMESPACE` or has no `Version`, an entry
            lacks its ID, name or status or repeats an ID, a hierarchy parent is not an id, or it
            holds no entry.
    """
    catalog = _Catalog(name)
    parser = expat.ParserCreate(namespace_separator=" ")
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    parser.StartDoctypeDeclHandler = catalog.doctype
    parser.EntityDeclHandler = catalog.entity
    parser.StartElementHandler = catalog.start
    parser.EndElementHandler = catalog.end
    try:
        parser.Parse(text, True)
    except expat.ExpatError as exc:
        msg = f"{name}: not well-formed XML: {exc}"
        raise ContractError(msg) from exc
    if not catalog.version:
        catalog.refuse("the root has no Version")
    if not catalog.entries:
        catalog.refuse("the catalog holds no entry")
    retired = frozenset(
        f"CWE:{entry.number}" for entry in catalog.entries.values() if entry.status in OBSOLETE
    )
    logger.info(
        "cwe parse release=%s version=%s entries=%d hierarchy_links=%d retired_links=%d",
        name,
        catalog.version,
        len(catalog.entries),
        sum(len(entry.parents) for entry in catalog.entries.values()),
        sum(len(entry.parents & retired) for entry in catalog.entries.values()),
    )
    terms = {
        f"CWE:{entry.number}": Term(
            curie=f"CWE:{entry.number}",
            name=entry.name,
            parents=tuple(sorted(entry.parents - retired)),
            xrefs=(),
            matches=(),
            obsolete=entry.status in OBSOLETE,
            replaced_by=(),
            annotations=((ENTRY_KIND, entry.kind),),
        )
        for entry in catalog.entries.values()
    }
    return Ontology(
        name=name, version=catalog.version, terms=MappingProxyType(dict(sorted(terms.items())))
    )


def load_cwe(source: Source, data_dir: Path) -> Ontology:
    """Verify `source`'s zip under `data_dir` and parse its one catalog member; never fetches.

    The member is the zip's file name without `.zip`.

    Raises:
        UnavailableError: If the snapshot is absent.
        ContractError: If it contradicts its pin, lacks the member, or breaks `parse_cwe`.
    """
    member = source.filename.removesuffix(".zip")
    return parse_cwe(member_text(read_verified(source, data_dir), member, source), name=source.name)


def weakness_codes(ontology: Ontology) -> tuple[CweCode, ...]:
    """One row per live weakness of `ontology`, by CWE id: no grouping, view or obsolete entry."""
    rows = [
        CweCode(int(curie.partition(":")[2]), term.name or "")
        for curie, term in ontology.terms.items()
        if not term.obsolete and term.annotation(ENTRY_KIND) == ("Weakness",)
    ]
    return tuple(sorted(rows, key=lambda row: row.code))


def part(row: CweCode) -> Part:
    """Which generated module holds `row`, by where its id falls among `SPLITS`."""
    return PARTS[sum(row.code >= split for split in SPLITS)]


_HEADER: Final = '''"""The NVD frame's CWE rows for ids {span}, generated from CWE {version}.

`python -m bko.ontology.cwe codes --part {part}` writes this module; regenerate it rather than
editing it. Each row names one live weakness of the pinned CWE release by its id and its name
(ADR `research/nvd-frame`). `_ROWS` holds one (id, name) tuple per line.
"""

from __future__ import annotations

from itertools import starmap
from typing import Final

from bko.ontology.schema import CweCode


'''

_FOOTER: Final = '''
CWE_CODES: Final[tuple[CweCode, ...]] = tuple(starmap(CweCode, _ROWS))
"""Each live weakness of this part, in id order, with its name."""
'''

_BREAKING: Final = frozenset({"Cc", "Zl", "Zp"})
"""The Unicode categories holding every character `str.splitlines` splits at."""


def render(rows: Sequence[CweCode], which: Part, *, version: str) -> str:
    """The text of `which` part's generated module holding `rows`, as `ruff format` leaves it.

    Raises:
        ValueError: If a row belongs to the other part, or its name is empty or holds a
            line-breaking character, naming the row's id.
    """
    low, high = SPLITS
    span = {"low": f"below {low}", "mid": f"from {low} to {high - 1}", "high": f"from {high} up"}[
        which
    ]
    lines = [
        _HEADER.format(span=span, part=which, version=version),
        "# fmt: off\n",
        "_ROWS: Final[tuple[tuple[int, str], ...]] = (\n",
    ]
    for row in rows:
        if part(row) != which:
            msg = f"CWE-{row.code} belongs to the {part(row)} part"
            raise ValueError(msg)
        if not row.label or any(unicodedata.category(char) in _BREAKING for char in row.label):
            msg = f"CWE-{row.code}: its name {row.label!r} is empty or would break its line"
            raise ValueError(msg)
        escaped = row.label.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'    ({row.code}, "{escaped}"),\n')
    lines.extend((")\n# fmt: on\n", _FOOTER))
    return "".join(lines)


def main(
    argv: Sequence[str] | None = None,
    *,
    source: Source = CWE_5_0,
    open_url: UrlOpener = open_https,
) -> int:
    """Write `codes --part <part>`'s module text to stdout as UTF-8 bytes.

    Fetches the release into the data root if absent, and logs a closing `cwe codes` line whose
    sha256 is that of the bytes written.

    Returns:
        0 done; a `DatasetError`'s exit code when the release cannot be read; 2 another I/O
        failure.
    """
    parser = argparse.ArgumentParser(prog="python -m bko.ontology.cwe", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    codes = commands.add_parser("codes", help="print a part of the generated CWE rows")
    codes.add_argument("--part", choices=PARTS, required=True)
    codes.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        data_dir = default_data_dir() if args.data_dir is None else args.data_dir.resolve()
        ensure(source, data_dir, open_url=open_url)
        ontology = load_cwe(source, data_dir)
    except DatasetError as exc:
        logger.error("%s", exc)  # ruff: ignore[error-instead-of-exception]
        return exc.exit_code
    except OSError as exc:
        logger.error("%s", exc)  # ruff: ignore[error-instead-of-exception]
        return 2
    rows = [row for row in weakness_codes(ontology) if part(row) == args.part]
    data = render(rows, args.part, version=ontology.version).encode()
    logger.info(
        "cwe codes part=%s release=%s version=%s rows=%d sha256=%s",
        args.part,
        source.name,
        ontology.version,
        len(rows),
        hashlib.sha256(data).hexdigest(),
    )
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    configure()
    sys.exit(main())
