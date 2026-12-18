"""Keep each parsed release beside its file, so a second load of unchanged bytes parses nothing.

`bko.ontology.releases.load_releases` wraps each parse in `cached`. The cache is a JSON file named
for the parsed file with `.parsed.json` added, beside it. Its key holds the release's name, the
parsed file's sha256, the ROBOT jar's sha256 for a converted release, the pronto and fastobo
versions, and `code_digest` of the code a parse runs; a file whose key differs from the load's,
whose schema is not `SCHEMA`, or that does not decode is rebuilt with a WARNING. The key never
reads a modification time. A key that cannot be built (a missing package version, an unreadable
module) logs a WARNING and the load returns the plain parse, writing nothing.

A hit replays the `bko.ontology` records the parse logged, plus one `release cache hit` line. The
replay holds only the records that passed `bko.ontology`'s level when the cache was written, and
a replayed record's funcName and lineno are the cache's, not the parser's. The capture is one
handler on `bko.ontology` that keeps the calling thread's records only, so a line a parse logs
from a worker thread is never replayed, and a record of a child logger with `propagate=False`, or
one the child's own level drops, is not captured. A decode refuses, with reason `shape`, a
record whose logger is outside `bko.ontology` or whose level is not a standard one, so a cache
file cannot log as another logger.

A cache is written into a hidden temporary file beside it, given the parsed file's mode, and
renamed into place, so processes that miss together leave one whole file. A cache that cannot be
encoded or written leaves none, logs a WARNING, and the load returns the parse. A parse is cached
only while `bko.ontology` logs at INFO and `logging.logThreads` is true, since the capture tells
this thread's records by their thread, so a cache never lacks a line a hit would replay; a parse
outside those conditions logs a `release cache skipped` WARNING. A decode that cannot rebuild a
`Term` rebuilds the cache with reason `shape`. `ENABLED` turns the cache off: the gate's
`tests/conftest.py` does, so no test reads or writes one unless it turns it back on.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import importlib.util
import json
import logging
import os
import tempfile
import threading
from collections.abc import Callable, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import MappingProxyType
from typing import Final

from bko.datasets.sources import Source
from bko.ontology.terms import Ontology, Term


logger = logging.getLogger("bko.ontology.releases")

SCHEMA: Final = 1
"""The cache file's layout; a file of another schema is rebuilt."""

ENABLED: bool = True
"""Whether `cached` reads and writes cache files; when False it only parses."""

PACKAGES: Final = ("bko.ontology", "bko.datasets", "bko.core")
"""The packages whose modules `code_digest` covers: every `bko` module a parse imports."""

SUFFIX: Final = ".parsed.json"
"""What a cache file's name adds to the parsed file's."""

_CAPTURED: Final = "bko.ontology"
"""The logger whose records a parse emits and a hit replays."""

_LEVELS: Final = frozenset(
    {logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL}
)
"""The levels a replayed record may carry."""

_TERM_FIELDS: Final = tuple(field.name for field in dataclasses.fields(Term))


class _ShapeError(Exception):
    """A cache file that is JSON but not the layout `SCHEMA` names."""


class _Capture(logging.Handler):
    """Collect the records of one thread as `[logger, levelno, message]`."""

    def __init__(self) -> None:
        super().__init__()
        self.thread = threading.get_ident()
        self.records: list[list[str | int]] = []

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread == self.thread:
            self.records.append([record.name, record.levelno, record.getMessage()])


def code_digest(packages: Sequence[str] = PACKAGES) -> str:
    """The sha256 over every `*.py` under each package's directory, computed once per process.

    Files are taken in sorted order of their path relative to the package directory's parent,
    and each path and each file's bytes is framed by its length, so no two trees share a digest.
    """
    return _digest(tuple(packages))


@functools.cache
def _digest(packages: tuple[str, ...]) -> str:
    files: dict[str, Path] = {}
    for package in packages:
        spec = importlib.util.find_spec(package)
        if spec is None or not spec.submodule_search_locations:
            msg = f"{package} is not a package"
            raise ValueError(msg)
        root = Path(next(iter(spec.submodule_search_locations)))
        for path in root.rglob("*.py"):
            files[path.relative_to(root.parent).as_posix()] = path
    digest = hashlib.sha256()
    for relative in sorted(files):
        for part in (relative.encode(), files[relative].read_bytes()):
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
    return digest.hexdigest()


def cached(
    source: Source, path: Path, *, robot_sha256: str | None, parse: Callable[[], Ontology]
) -> Ontology:
    """Return `parse()`'s release, read from its cache file beside `path` when the key matches.

    Args:
        source: The release; its name is part of the key and of each line.
        path: The file `parse` reads.
        robot_sha256: The ROBOT jar's sha256 for a release converted from OWL, else None.
        parse: Parses `path`; called only on a miss or when the key cannot be built.

    Returns:
        The release, equal field by field to what `parse` returns.

    Raises:
        Exception: Whatever `parse` raises; no cache is written.
    """
    if not ENABLED:
        return parse()
    cache = path.with_name(path.name + SUFFIX)
    try:
        key = _key(source, path, robot_sha256)
    except (OSError, ValueError, PackageNotFoundError) as exc:
        logger.warning("release cache unkeyed release=%s path=%s error=%s", source.name, cache, exc)
        return parse()
    reason = None
    if cache.exists():
        held, reason = _read(cache, key)
        if held is not None:
            ontology, logged, size, digest = held
            for name, levelno, message in logged:
                logging.getLogger(name).log(levelno, "%s", message)
            logger.info(
                "release cache hit release=%s path=%s bytes=%d sha256=%s",
                source.name,
                cache,
                size,
                digest,
            )
            return ontology
    capture = _Capture()
    captured = logging.getLogger(_CAPTURED)
    captured.addHandler(capture)
    try:
        ontology = parse()
    finally:
        captured.removeHandler(capture)
    if not logging.logThreads or not captured.isEnabledFor(logging.INFO):
        logger.warning(
            "release cache skipped release=%s path=%s reason=%s cause=%s",
            source.name,
            cache,
            reason or "miss",
            "level" if logging.logThreads else "threads",
        )
        return ontology
    try:
        body = _encode(key, capture.records, ontology)
        _write(cache, body, path.stat().st_mode & 0o777)
    except (OSError, ValueError) as exc:
        logger.warning(
            "release cache unwritten release=%s path=%s reason=%s error=%s",
            source.name,
            cache,
            reason or "miss",
            exc,
        )
        return ontology
    digest = hashlib.sha256(body).hexdigest()
    if reason is None:
        logger.info(
            "release cache miss release=%s path=%s bytes=%d sha256=%s",
            source.name,
            cache,
            len(body),
            digest,
        )
    else:
        logger.warning(
            "release cache rebuild release=%s path=%s reason=%s bytes=%d sha256=%s",
            source.name,
            cache,
            reason,
            len(body),
            digest,
        )
    return ontology


def _key(source: Source, path: Path, robot_sha256: str | None) -> dict[str, str | None]:
    with path.open("rb") as handle:
        file_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    return {
        "release": source.name,
        "file_sha256": file_sha256,
        "robot_sha256": robot_sha256,
        "pronto": version("pronto"),
        "fastobo": version("fastobo"),
        "code": code_digest(),
    }


type _Held = tuple[Ontology, list[tuple[str, int, str]], int, str]


def _read(cache: Path, key: dict[str, str | None]) -> tuple[_Held, None] | tuple[None, str]:
    """The cache's release, records, size and sha256 and None, or None and why it is rebuilt."""
    try:
        body = cache.read_bytes()
        held: object = json.loads(body)
    except OSError, ValueError, RecursionError:
        return None, "unreadable"
    if not isinstance(held, dict):
        return None, "shape"
    if held.get("schema") != SCHEMA:
        return None, "schema"
    if held.get("key") != key:
        return None, "key"
    try:
        ontology, logged = _decode(held)
    except _ShapeError, KeyError, TypeError, ValueError:
        return None, "shape"
    return (ontology, logged, len(body), hashlib.sha256(body).hexdigest()), None


def _encode(key: dict[str, str | None], logged: list[list[str | int]], ontology: Ontology) -> bytes:
    held = {
        "schema": SCHEMA,
        "key": key,
        "logged": logged,
        "term_fields": list(_TERM_FIELDS),
        "ontology": {
            "name": ontology.name,
            "version": ontology.version,
            "terms": [
                [getattr(ontology.terms[curie], field) for field in _TERM_FIELDS]
                for curie in sorted(ontology.terms)
            ],
        },
    }
    return json.dumps(held, separators=(",", ":")).encode()


def _write(cache: Path, body: bytes, mode: int) -> None:
    """Write `body` to a hidden file of `mode` beside `cache`, then rename it into place."""
    handle, name = tempfile.mkstemp(dir=cache.parent, prefix=".")
    temporary = Path(name)
    try:
        try:
            out = os.fdopen(handle, "wb")
        except BaseException:
            os.close(handle)
            raise
        with out:
            os.fchmod(out.fileno(), mode)
            out.write(body)
            out.flush()
            os.fsync(out.fileno())
        temporary.replace(cache)
    finally:
        temporary.unlink(missing_ok=True)


def _decode(held: dict[object, object]) -> tuple[Ontology, list[tuple[str, int, str]]]:
    if held.get("term_fields") != list(_TERM_FIELDS):
        msg = "term_fields"
        raise _ShapeError(msg)
    logged = [_record(item) for item in _list(held.get("logged"))]
    ontology = held.get("ontology")
    if not isinstance(ontology, dict):
        msg = "ontology"
        raise _ShapeError(msg)
    terms = [_term(item) for item in _list(ontology.get("terms"))]
    curies = [term.curie for term in terms]
    if curies != sorted(set(curies)):
        msg = "terms out of order"
        raise _ShapeError(msg)
    decoded = Ontology(
        name=_text(ontology.get("name")),
        version=_text(ontology.get("version")),
        terms=MappingProxyType({term.curie: term for term in terms}),
    )
    return decoded, logged


def _record(item: object) -> tuple[str, int, str]:
    values = _list(item)
    if len(values) != 3 or not isinstance(values[1], int) or isinstance(values[1], bool):
        msg = f"record {item!r}"
        raise _ShapeError(msg)
    name, levelno = _text(values[0]), values[1]
    if not (name == _CAPTURED or name.startswith(f"{_CAPTURED}.")) or levelno not in _LEVELS:
        msg = f"record {item!r}"
        raise _ShapeError(msg)
    return name, levelno, _text(values[2])


def _term(item: object) -> Term:
    values = _list(item)
    if len(values) != len(_TERM_FIELDS):
        msg = f"term {item!r}"
        raise _ShapeError(msg)
    field = dict(zip(_TERM_FIELDS, values, strict=True))
    name, obsolete = field["name"], field["obsolete"]
    if not isinstance(obsolete, bool):
        msg = f"obsolete {obsolete!r}"
        raise _ShapeError(msg)
    return Term(
        curie=_text(field["curie"]),
        name=None if name is None else _text(name),
        parents=_texts(field["parents"]),
        xrefs=_texts(field["xrefs"]),
        matches=_pairs(field["matches"]),
        obsolete=obsolete,
        replaced_by=_texts(field["replaced_by"]),
        xref_qualifiers=tuple(_qualifier(entry) for entry in _list(field["xref_qualifiers"])),
        annotations=_pairs(field["annotations"]),
        synonyms=_pairs(field["synonyms"]),
    )


def _qualifier(item: object) -> tuple[str, tuple[tuple[str, str], ...]]:
    values = _list(item)
    if len(values) != 2:
        msg = f"qualifier {item!r}"
        raise _ShapeError(msg)
    return _text(values[0]), _pairs(values[1])


def _pairs(item: object) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    for entry in _list(item):
        values = _texts(entry)
        if len(values) != 2:
            msg = f"pair {entry!r}"
            raise _ShapeError(msg)
        pairs.append((values[0], values[1]))
    return tuple(pairs)


def _texts(item: object) -> tuple[str, ...]:
    return tuple(_text(value) for value in _list(item))


def _list(item: object) -> list[object]:
    if not isinstance(item, list):
        msg = f"not a list: {item!r}"
        raise _ShapeError(msg)
    return item


def _text(item: object) -> str:
    if not isinstance(item, str):
        msg = f"not a string: {item!r}"
        raise _ShapeError(msg)
    return item
