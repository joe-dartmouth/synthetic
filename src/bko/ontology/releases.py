"""Fetch the pinned releases a command reads into the data root, then load them.

The loader in `bko.ontology.obo` never fetches; the commands of `bko.ontology` and `bko.gaps`
fetch through `load_releases`, which logs each release's identity. An OWL-only release is
converted to OBO first (`bko.ontology.convert`). A release in another format is read by its
reader in `READERS`, keyed by its source's name; every other release is OBO, and one whose file
name ends `XML_SUFFIX` with no reader is refused before it is fetched. Each parse goes through
`bko.ontology.release_cache`, so a second load of unchanged bytes parses nothing.
"""

from __future__ import annotations

import importlib.metadata
import logging
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Final

from bko.datasets.errors import ContractError
from bko.datasets.fetch import UrlOpener, ensure
from bko.datasets.sources import ROBOT_JAR, Source
from bko.datasets.sources_security import CWE_5_0, VERIS_VCDB
from bko.ontology import release_cache
from bko.ontology.convert import Convert, converted
from bko.ontology.cwe import load_cwe
from bko.ontology.obo import load_ontology, parse_obo
from bko.ontology.terms import Ontology
from bko.ontology.veris import load_veris


logger = logging.getLogger(__name__)

READERS: Final[Mapping[str, Callable[[Source, Path], Ontology]]] = MappingProxyType(
    {CWE_5_0.name: load_cwe, VERIS_VCDB.name: load_veris}
)
"""The reader of each release that is not OBO, by its source's name: CWE's XML catalog and
VCDB's VERIS labels."""

XML_SUFFIX: Final = ".xml.zip"
"""The file name ending of a zipped XML release, which no OBO reader reads."""


def load_releases(
    sources: Mapping[str, Source],
    data_dir: Path,
    *,
    open_url: UrlOpener,
    convert: Convert = converted,
) -> dict[str, Ontology]:
    """Fetch each release into `data_dir` if absent, then verify and parse it, logging its identity.

    A release whose `filename` ends `.owl` goes through `convert`, and the OBO it returns is parsed;
    one `READERS` names is read by its reader.

    Args:
        sources: The pinned release for each concept prefix.
        data_dir: The data root.
        open_url: The HTTPS opener `ensure` fetches with.
        convert: Converts an OWL-only release to OBO and returns the OBO's path.

    Returns:
        Each prefix's release, in prefix order.

    Raises:
        ContractError: If a release's file name ends `XML_SUFFIX` and `READERS` names no reader
            for it.
        DatasetError: As `bko.datasets.fetch.ensure`, `load_ontology` and `convert`.
    """
    for source in sources.values():
        if source.filename.endswith(XML_SUFFIX) and source.name not in READERS:
            msg = f"{source.name}: {source.filename} is not OBO, and READERS names no reader for it"
            raise ContractError(msg)
    logger.info("parser pronto %s", importlib.metadata.version("pronto"))
    ontologies: dict[str, Ontology] = {}
    for prefix, source in sorted(sources.items()):
        if source.filename.endswith(".owl"):
            path = convert(source, data_dir, open_url=open_url)
            ontology = release_cache.cached(
                source,
                path,
                robot_sha256=ROBOT_JAR.sha256,
                parse=partial(parse_obo, path, name=source.name),
            )
        else:
            path = ensure(source, data_dir, open_url=open_url)
            reader = READERS.get(source.name, load_ontology)
            ontology = release_cache.cached(
                source, path, robot_sha256=None, parse=partial(reader, source, data_dir)
            )
        logger.info(
            "release %s data_version=%s snapshot=%s terms=%d obsolete=%d",
            source.name,
            ontology.version,
            source.sha256[:16],
            len(ontology.terms),
            sum(term.obsolete for term in ontology.terms.values()),
        )
        ontologies[prefix] = ontology
    return ontologies
