"""Read VCDB's pinned VERIS labels into the loader's `Ontology`: the action and asset varieties.

`parse_veris` reads the labels' JSON, refusing a repeated key, and builds two trees. The action
tree is `VERIS:action`, one term `VERIS:action.<category>` per action category under it, and one
term `VERIS:action.<category>.variety.<value>` per variety its category enumerates under that.
The asset tree is `VERIS:asset`, one term `VERIS:asset.<letter>` per asset category under it, and
one term `VERIS:asset.variety.<value>` per asset variety under its letter's term, `Unknown` and
`Other` directly under `VERIS:asset`. A variety whose text, or another variety's, states a link
(`variety_links`) sits under the varieties it is a child of instead of directly under its
category. A value is percent-encoded with no character left safe, so an id holds no space. No
other enumeration of the labels enters. The labels carry no version, so the release's version is
the pinned commit. ADR `research/vcdb-frame` records the rule.
"""

from __future__ import annotations

import functools
import json
import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final
from urllib.parse import quote

from bko.datasets.errors import ContractError
from bko.datasets.fetch import read_verified
from bko.datasets.sources import Source
from bko.datasets.sources_security import VCDB_COMMIT
from bko.datasets.vcdb import unique_keys
from bko.ontology.terms import Ontology, Term


logger = logging.getLogger(__name__)

PREFIX: Final = "VERIS"
"""The prefix of every term this reader builds and of every VCDB field row's concept."""

ACTION: Final = f"{PREFIX}:action"
"""The action tree's root."""

ASSET: Final = f"{PREFIX}:asset"
"""The asset tree's root."""

ASSET_CATEGORIES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "S": "Server",
        "N": "Network",
        "U": "User Device",
        "P": "People",
        "M": "Media",
        "T": "Public Terminal",
        "E": "Embedded",
    }
)
"""Each asset category's letter, the prefix of its varieties, and its name: the prefix most of its
varieties' texts in the labels carry."""

UNSORTED: Final = frozenset({"Unknown", "Other"})
"""The asset varieties with no category letter, which sit under the asset root."""

_ASSET_VARIETY: Final = re.compile(r"(?P<letter>[A-Z]) - \S.*")
_CATEGORY: Final = re.compile(r"[a-z]+")
_LINK: Final = re.compile(
    r"\b(?P<kind>Child|Parent) (?:of|to) "
    r"(?P<names>'[^']*'(?:(?:,\s*|\s+(?:and|or)\s+)'[^']*')*)(?P<when>\s+when\b)?"
)
_QUOTED: Final = re.compile(r"'([^']*)'")
_ASSETS: Final = "asset.assets.variety"


def action_category(category: str) -> str:
    """The term id of the action category `category`."""
    return f"{ACTION}.{category}"


def action_variety(category: str, variety: str) -> str:
    """The term id of the variety `variety` of the action category `category`."""
    return f"{action_category(category)}.variety.{quote(variety, safe='')}"


def asset_category(letter: str) -> str:
    """The term id of the asset category whose varieties start `letter`."""
    return f"{ASSET}.{letter}"


def asset_variety(variety: str) -> str:
    """The term id of the asset variety `variety`."""
    return f"{ASSET}.variety.{quote(variety, safe='')}"


def variety_name(category: str, variety: str) -> str:
    """The name of a variety's term: its category, `variety`, then its value, as `SQLi`."""
    return f"{category} variety {variety}"


def _object(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        msg = f"{where} is not a JSON object"
        raise ContractError(msg)
    return value


def _enumeration(value: object, where: str) -> Mapping[str, str]:
    """An enumeration: an object of each value to its text."""
    found = _object(value, where)
    if not all(isinstance(text, str) for text in found.values()):
        msg = f"{where} maps a value to something other than text"
        raise ContractError(msg)
    return found


def variety_links(
    varieties: Mapping[str, str], where: str
) -> tuple[frozenset[tuple[str, str]], frozenset[tuple[str, str]]]:
    """The `(child, parent)` links the texts of one category's `varieties` state: kept, left out.

    A text states a link by `Child of` or `Child to` and its parent's quoted value, or by
    `Parent of` or `Parent to` and each child's quoted value, the values separated by commas,
    `and` or `or`. A link whose names are followed by `when`, as in `Child of 'RAT' when combined
    with 'Trojan'`, holds only in combination with another variety; it is left out, even where the
    other side states it without the condition. Every other stated link is kept.

    Raises:
        ContractError: If a link names a value that is not another variety of `varieties`.
    """
    stated: set[tuple[str, str]] = set()
    conditional: set[tuple[str, str]] = set()
    for value, text in varieties.items():
        for match in _LINK.finditer(text):
            for name in _QUOTED.findall(match["names"]):
                if name == value or name not in varieties:
                    msg = (
                        f"{where}: {value!r} links to {name!r}, which is not another variety of "
                        "its category"
                    )
                    raise ContractError(msg)
                link = (value, name) if match["kind"] == "Child" else (name, value)
                (conditional if match["when"] else stated).add(link)
    return frozenset(stated - conditional), frozenset(conditional)


def _term(curie: str, name: str, *parents: str | None) -> Term:
    return Term(
        curie=curie,
        name=name,
        parents=tuple(parent for parent in parents if parent is not None),
        xrefs=(),
        matches=(),
        obsolete=False,
        replaced_by=(),
    )


@dataclass(frozen=True, slots=True)
class _Group:
    """One category's varieties, the set within which a stated link may fall.

    Attributes:
        path: Where the labels hold them, such as `action.hacking.variety`.
        category: Their category's term id.
        varieties: Each variety's text.
        kind: The word each variety's term name starts with, its action category or `asset`.
        curie: Each variety's term id.
    """

    path: str
    category: str
    varieties: Mapping[str, str]
    kind: str
    curie: Callable[[str], str]


def parse_veris(text: str, *, name: str, version: str) -> Ontology:
    """Parse VERIS labels into an `Ontology` called `name` at `version`.

    Logs one `veris left_out` line per link `variety_links` leaves out, then one `veris parse`
    line: the terms, the action varieties, the asset varieties, the links kept and those left out
    (`conditional`).

    Raises:
        ContractError: If the text is not JSON, nests too deep or repeats a key in an object,
            `action` or `asset.assets.variety` is not an object, an action category's name is not
            lowercase letters or its `variety` does not map each value to text, an asset variety
            is neither `<letter> - <name>` of a letter `ASSET_CATEGORIES` holds nor one of
            `UNSORTED`, a stated link leaves its category (`variety_links`), or the labels
            enumerate no action variety or no asset variety.
    """
    where = f"{name} {version}"
    try:
        labels = json.loads(text, object_pairs_hook=unique_keys)
    except (ValueError, RecursionError) as exc:
        msg = f"{where}: not VERIS labels: {exc}"
        raise ContractError(msg) from exc
    root = _object(labels, f"{where}: the labels")
    terms = [_term(ACTION, "action", None), _term(ASSET, "asset", None)]
    groups = []
    for category, fields in _object(root.get("action"), f"{where}: action").items():
        if not _CATEGORY.fullmatch(category):
            msg = f"{where}: action category {category!r} is not lowercase letters"
            raise ContractError(msg)
        terms.append(_term(action_category(category), category, ACTION))
        path = f"action.{category}.variety"
        held = _object(fields, f"{where}: action.{category}")
        groups.append(
            _Group(
                path=path,
                category=action_category(category),
                varieties=_enumeration(held.get("variety", {}), f"{where}: {path}"),
                kind=category,
                curie=functools.partial(action_variety, category),
            )
        )
    actions = sum(len(group.varieties) for group in groups)
    assets_field = _object(root.get("asset"), f"{where}: asset").get("assets")
    assets = _enumeration(
        _object(assets_field, f"{where}: asset.assets").get("variety"), f"{where}: {_ASSETS}"
    )
    terms.extend(
        _term(asset_category(letter), category, ASSET)
        for letter, category in ASSET_CATEGORIES.items()
    )
    groups.extend(_asset_groups(assets, where))
    if not actions or not assets:
        msg = f"{where}: the labels enumerate {actions} action and {len(assets)} asset varieties"
        raise ContractError(msg)
    links = conditional = 0
    for group in groups:
        kept, left_out = variety_links(group.varieties, f"{where}: {group.path}")
        links += len(kept)
        conditional += len(left_out)
        for child, parent in sorted(left_out):
            logger.info(
                "veris left_out release=%s enumeration=%s child=%r parent=%r",
                name,
                group.path,
                child,
                parent,
            )
        terms.extend(_variety_terms(group, kept))
    logger.info(
        "veris parse release=%s version=%s terms=%d action_varieties=%d asset_varieties=%d "
        "links=%d conditional=%d",
        name,
        version,
        len(terms),
        actions,
        len(assets),
        links,
        conditional,
    )
    return Ontology(
        name=name,
        version=version,
        terms=MappingProxyType({term.curie: term for term in sorted(terms, key=lambda t: t.curie)}),
    )


def _asset_groups(assets: Mapping[str, str], where: str) -> list[_Group]:
    """The asset varieties, one group per category term they sit under."""
    by_category: dict[str, dict[str, str]] = {}
    for variety, text in assets.items():
        by_category.setdefault(_parent(variety, where), {})[variety] = text
    return [
        _Group(_ASSETS, category, varieties, "asset", asset_variety)
        for category, varieties in by_category.items()
    ]


def _variety_terms(group: _Group, kept: frozenset[tuple[str, str]]) -> list[Term]:
    """Each variety's term, under the varieties `kept` makes it a child of, else its category."""
    above: dict[str, list[str]] = {}
    for child, parent in kept:
        above.setdefault(child, []).append(group.curie(parent))
    return [
        _term(
            group.curie(variety),
            variety_name(group.kind, variety),
            *sorted(above.get(variety, [group.category])),
        )
        for variety in group.varieties
    ]


def _parent(variety: str, where: str) -> str:
    """The term id of the asset variety `variety`'s parent: its letter's category, or the root."""
    if variety in UNSORTED:
        return ASSET
    match = _ASSET_VARIETY.fullmatch(variety)
    if match is None or match["letter"] not in ASSET_CATEGORIES:
        msg = (
            f"{where}: asset variety {variety!r} is neither '<letter> - <name>' of a letter in "
            f"{', '.join(ASSET_CATEGORIES)} nor one of {', '.join(sorted(UNSORTED))}"
        )
        raise ContractError(msg)
    return asset_category(match["letter"])


def load_veris(source: Source, data_dir: Path) -> Ontology:
    """Verify `source`'s labels under `data_dir` and parse them at `VCDB_COMMIT`; never fetches.

    Raises:
        UnavailableError: If the snapshot is absent.
        ContractError: If it contradicts its pin, is not UTF-8 text, or breaks `parse_veris`.
    """
    try:
        text = read_verified(source, data_dir).decode("utf-8")
    except UnicodeDecodeError as exc:
        msg = f"{source.name}: the labels are not UTF-8 text: {exc}"
        raise ContractError(msg) from exc
    return parse_veris(text, name=source.name, version=VCDB_COMMIT)
