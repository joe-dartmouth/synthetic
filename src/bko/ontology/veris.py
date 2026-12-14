"""Read VCDB's pinned VERIS labels into the loader's `Ontology`: the action and asset varieties.

`parse_veris` reads the labels' JSON, refusing a repeated key, and builds two trees. The action
tree is `VERIS:action`, one term `VERIS:action.<category>` per action category under it, and one
term `VERIS:action.<category>.variety.<value>` per variety its category enumerates under that.
The asset tree is `VERIS:asset`, one term `VERIS:asset.<letter>` per asset category under it, and
one term `VERIS:asset.variety.<value>` per asset variety under its letter's term, `Unknown` and
`Other` directly under `VERIS:asset`. A value is percent-encoded with no character left safe, so
an id holds no space. No other enumeration of the labels enters. The labels carry no version, so
the release's version is the pinned commit. ADR `research/vcdb-frame` records the rule.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final
from urllib.parse import quote

from bko.datasets.errors import ContractError
from bko.datasets.fetch import read_verified
from bko.datasets.sources import Source
from bko.datasets.sources_security import VCDB_COMMIT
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
        "P": "Person",
        "M": "Media",
        "T": "Public Terminal",
        "E": "Embedded",
    }
)
"""Each asset category's letter, the prefix of its varieties, and its name in VERIS."""

UNSORTED: Final = frozenset({"Unknown", "Other"})
"""The asset varieties with no category letter, which sit under the asset root."""

_ASSET_VARIETY: Final = re.compile(r"(?P<letter>[A-Z]) - \S.*")
_CATEGORY: Final = re.compile(r"[a-z]+")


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


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    repeated = sorted({key for key in keys if keys.count(key) > 1})
    if repeated:
        msg = f"a JSON object repeats the key {repeated[0]!r}"
        raise ValueError(msg)
    return dict(pairs)


def _object(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        msg = f"{where} is not a JSON object"
        raise ContractError(msg)
    return value


def _enumeration(value: object, where: str) -> tuple[str, ...]:
    """The keys of an enumeration: an object of each value to its text."""
    found = _object(value, where)
    if not all(isinstance(text, str) for text in found.values()):
        msg = f"{where} maps a value to something other than text"
        raise ContractError(msg)
    return tuple(found)


def _term(curie: str, name: str, parent: str | None) -> Term:
    return Term(
        curie=curie,
        name=name,
        parents=() if parent is None else (parent,),
        xrefs=(),
        matches=(),
        obsolete=False,
        replaced_by=(),
    )


def parse_veris(text: str, *, name: str, version: str) -> Ontology:
    """Parse VERIS labels into an `Ontology` called `name` at `version`.

    Logs one `veris parse` line: the terms, the action varieties and the asset varieties.

    Raises:
        ContractError: If the text is not JSON or repeats a key in an object, `action` or
            `asset.assets.variety` is not an object, an action category's name is not lowercase
            letters or its `variety` does not map each value to text, an asset variety is neither
            `<letter> - <name>` of a letter `ASSET_CATEGORIES` holds nor one of `UNSORTED`, or the
            labels enumerate no action variety or no asset variety.
    """
    where = f"{name} {version}"
    try:
        labels = json.loads(text, object_pairs_hook=_unique)
    except ValueError as exc:
        msg = f"{where}: not VERIS labels: {exc}"
        raise ContractError(msg) from exc
    root = _object(labels, f"{where}: the labels")
    terms = [_term(ACTION, "action", None), _term(ASSET, "asset", None)]
    actions = 0
    for category, fields in _object(root.get("action"), f"{where}: action").items():
        if not _CATEGORY.fullmatch(category):
            msg = f"{where}: action category {category!r} is not lowercase letters"
            raise ContractError(msg)
        terms.append(_term(action_category(category), category, ACTION))
        held = _object(fields, f"{where}: action.{category}")
        for variety in _enumeration(held.get("variety", {}), f"{where}: action.{category}.variety"):
            terms.append(
                _term(
                    action_variety(category, variety),
                    variety_name(category, variety),
                    action_category(category),
                )
            )
            actions += 1
    assets_field = _object(root.get("asset"), f"{where}: asset").get("assets")
    assets = _object(assets_field, f"{where}: asset.assets").get("variety")
    varieties = _enumeration(assets, f"{where}: asset.assets.variety")
    terms.extend(
        _term(asset_category(letter), category, ASSET)
        for letter, category in ASSET_CATEGORIES.items()
    )
    terms.extend(
        _term(asset_variety(variety), variety_name("asset", variety), _parent(variety, where))
        for variety in varieties
    )
    if not actions or not varieties:
        msg = f"{where}: the labels enumerate {actions} action and {len(varieties)} asset varieties"
        raise ContractError(msg)
    logger.info(
        "veris parse release=%s version=%s terms=%d action_varieties=%d asset_varieties=%d",
        name,
        version,
        len(terms),
        actions,
        len(varieties),
    )
    return Ontology(
        name=name,
        version=version,
        terms=MappingProxyType({term.curie: term for term in sorted(terms, key=lambda t: t.curie)}),
    )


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
