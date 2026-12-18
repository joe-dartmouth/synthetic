"""The release parse cache: a second load of unchanged bytes parses nothing and logs the same lines.

Java never runs: `FakeRobot` stands in for ROBOT. `tests/conftest.py` turns the cache off for every
test; the `on` fixture turns it back on.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import importlib.util
import json
import logging
import multiprocessing
import os
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Final

import pytest

from bko.datasets.fetch import snapshot_dir
from bko.datasets.sources import Source
from bko.ontology import release_cache, releases
from bko.ontology.convert import converted
from bko.ontology.obo import parse_obo
from bko.ontology.terms import Ontology, Term
from tests._datasets_fixtures import archive, pin
from tests._gaps_fixtures import LADDER_HPO, LADDER_MONDO
from tests._ontology_fixtures import (
    MONDO_TEXT,
    FakeRobot,
    RoutingOpener,
    cache_child,
    start_cache_child,
    write_obo,
)
from tests.test_ontology_cwe import LADDER as CWE_LADDER
from tests.test_ontology_veris import SMALL as VERIS_LABELS


JAVA: Final = Path("/opt/jdk/bin/java")
ROBOT: Final = b"robot" * 50
OWL: Final = b'<?xml version="1.0"?>\n<rdf:RDF><owl:Ontology rdf:about="hpo"/></rdf:RDF>\n'
CACHE_LINE: Final = "release cache "
ANNOTATED: Final = """
[Term]
id: MONDO:9999996
name: annotated test term
synonym: "annotated term" EXACT []
synonym: "test term with notes" RELATED []
property_value: OCCO:00000008 "11-1011.00" xsd:string
"""
"""An invented stanza with synonyms and a kept annotation, so the round trip carries both."""


@dataclasses.dataclass(frozen=True)
class Fixture:
    """Four releases, one per parse path, and what loads them."""

    sources: dict[str, Source]
    opener: RoutingOpener
    convert: Callable[..., Path]
    data_dir: Path

    def load(self) -> dict[str, Ontology]:
        return releases.load_releases(
            self.sources, self.data_dir, open_url=self.opener, convert=self.convert
        )


def _java() -> tuple[Path, str]:
    return JAVA, 'openjdk version "21.0.4"'


@pytest.fixture
def on(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(release_cache, "ENABLED", True)
    caplog.set_level(logging.INFO, logger="bko.ontology")


@pytest.fixture
def four(tmp_path: Path) -> Fixture:
    obo_body = (MONDO_TEXT + ANNOTATED).encode()
    obo = dataclasses.replace(pin(obo_body, "toy-obo"), filename="toy.obo")
    owl = dataclasses.replace(pin(OWL, "toy-owl"), filename="toy.owl")
    cwe_body = archive(CWE_LADDER, member="cwec_v5.0.xml")
    cwe = dataclasses.replace(pin(cwe_body, "cwe"), filename="cwec_v5.0.xml.zip")
    veris_body = VERIS_LABELS.encode()
    veris = dataclasses.replace(pin(veris_body, "veris-vcdb"), filename="vcdb-labels.json")
    jar = pin(ROBOT, name="robot-jar")
    bodies = {
        obo.url: obo_body,
        owl.url: OWL,
        cwe.url: cwe_body,
        veris.url: veris_body,
        jar.url: ROBOT,
    }
    convert = partial(converted, resolve_java=_java, robot=jar, runner=FakeRobot(text=LADDER_HPO))
    return Fixture(
        sources={"CWE": cwe, "HP": owl, "MONDO": obo, "VERIS": veris},
        opener=RoutingOpener(bodies),
        convert=convert,
        data_dir=tmp_path,
    )


def _caches(root: Path) -> list[Path]:
    return sorted(root.rglob("*.parsed.json"))


def _lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(CACHE_LINE)]


def _digest(path: Path) -> tuple[int, str]:
    body = path.read_bytes()
    return len(body), hashlib.sha256(body).hexdigest()


class Counted:
    """A parse of one OBO file that counts its calls."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.calls = 0

    def __call__(self) -> Ontology:
        self.calls += 1
        return parse_obo(self.path, name="toy")


TOY: Final = Source(
    name="toy",
    url="https://example.invalid/toy",
    filename="toy.obo",
    size=0,
    sha256="",
    agreement=None,
)


def _load(path: Path, parse: Callable[[], Ontology], robot: str | None = None) -> Ontology:
    return release_cache.cached(TOY, path, robot_sha256=robot, parse=parse)


def _cache_of(path: Path) -> Path:
    return path.with_name(path.name + ".parsed.json")


def _same(left: Ontology, right: Ontology) -> None:
    assert (left.name, left.version) == (right.name, right.version)
    assert list(left.terms) == list(right.terms)
    for curie, term in left.terms.items():
        assert right.terms[curie] == term
    assert isinstance(right.terms, MappingProxyType)


def test_a_hit_parses_nothing(
    four: Fixture, on: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[str] = []

    def spy[**P](name: str, function: Callable[P, Ontology]) -> Callable[P, Ontology]:
        def counted(*args: P.args, **kwargs: P.kwargs) -> Ontology:
            calls.append(name)
            return function(*args, **kwargs)

        return counted

    monkeypatch.setattr(releases, "parse_obo", spy("parse_obo", releases.parse_obo))
    monkeypatch.setattr(releases, "load_ontology", spy("load_ontology", releases.load_ontology))
    readers = {name: spy(name, reader) for name, reader in releases.READERS.items()}
    monkeypatch.setattr(releases, "READERS", MappingProxyType(readers))
    four.load()
    assert sorted(calls) == ["cwe", "load_ontology", "parse_obo", "veris-vcdb"]
    calls.clear()
    four.load()
    assert calls == []
    assert sum(line.startswith("release cache hit ") for line in _lines(caplog)) == 4


def test_the_cache_read_back_equals_the_parse_field_by_field(
    four: Fixture, on: None, caplog: pytest.LogCaptureFixture
) -> None:
    fresh = four.load()
    caplog.clear()
    again = four.load()
    assert [line.split()[2] for line in _lines(caplog)] == ["hit"] * 4
    assert list(again) == list(fresh)
    for prefix, ontology in fresh.items():
        _same(ontology, again[prefix])
    annotated = again["MONDO"].terms["MONDO:9999996"]
    assert annotated.annotations == (("OCCO:00000008", "11-1011.00"),)
    assert annotated.synonyms == (("EXACT", "annotated term"), ("RELATED", "test term with notes"))


def _differ_file(path: Path, monkeypatch: pytest.MonkeyPatch) -> str | None:
    del monkeypatch
    write_obo(path.parent, LADDER_MONDO.replace("disease", "illness"), path.name)
    return None


def _differ_robot(path: Path, monkeypatch: pytest.MonkeyPatch) -> str | None:
    del path, monkeypatch
    return "f" * 64


def _differ_version(name: str) -> Callable[[Path, pytest.MonkeyPatch], str | None]:
    real = release_cache.version

    def differ(path: Path, monkeypatch: pytest.MonkeyPatch) -> str | None:
        del path
        monkeypatch.setattr(
            release_cache, "version", lambda held: "0.0.0" if held == name else real(held)
        )
        return None

    return differ


def _differ_code(path: Path, monkeypatch: pytest.MonkeyPatch) -> str | None:
    del path
    monkeypatch.setattr(release_cache, "code_digest", lambda: "0" * 64)
    return None


def _differ_schema(path: Path, monkeypatch: pytest.MonkeyPatch) -> str | None:
    del path
    monkeypatch.setattr(release_cache, "SCHEMA", release_cache.SCHEMA + 1)
    return None


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (_differ_file, "key"),
        (_differ_robot, "key"),
        (_differ_version("pronto"), "key"),
        (_differ_version("fastobo"), "key"),
        (_differ_code, "key"),
        (_differ_schema, "schema"),
    ],
    ids=["file", "robot jar", "pronto", "fastobo", "code", "schema"],
)
def test_a_changed_key_rebuilds(
    tmp_path: Path,
    on: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    change: Callable[[Path, pytest.MonkeyPatch], str | None],
    reason: str,
) -> None:
    path = write_obo(tmp_path, LADDER_MONDO, "toy.obo")
    parse = Counted(path)
    _load(path, parse)
    robot = change(path, monkeypatch)
    caplog.clear()
    rebuilt = _load(path, parse, robot)
    assert parse.calls == 2
    size, digest = _digest(_cache_of(path))
    expected = (
        f"release cache rebuild release=toy path={_cache_of(path)} reason={reason} "
        f"bytes={size} sha256={digest}"
    )
    assert _lines(caplog) == [expected]
    assert [r.levelno for r in caplog.records if r.getMessage().startswith(CACHE_LINE)] == [
        logging.WARNING
    ]
    _same(parse_obo(path, name="toy"), rebuilt)
    _same(rebuilt, _load(path, parse, robot))
    assert parse.calls == 2


def test_the_same_bytes_with_a_new_mtime_hit(
    tmp_path: Path, on: None, caplog: pytest.LogCaptureFixture
) -> None:
    path = write_obo(tmp_path, LADDER_MONDO, "toy.obo")
    parse = Counted(path)
    _load(path, parse)
    later = path.stat().st_mtime + 3600
    os.utime(path, (later, later))
    caplog.clear()
    _load(path, parse)
    assert parse.calls == 1
    assert [line.split()[2] for line in _lines(caplog)] == ["hit"]


def test_changed_bytes_with_the_old_mtime_rebuild(
    tmp_path: Path, on: None, caplog: pytest.LogCaptureFixture
) -> None:
    path = write_obo(tmp_path, LADDER_MONDO, "toy.obo")
    parse = Counted(path)
    _load(path, parse)
    held = path.stat()
    changed = LADDER_MONDO.replace("disease", "illnes!")
    assert len(changed) == len(LADDER_MONDO)
    write_obo(tmp_path, changed, "toy.obo")
    os.utime(path, ns=(held.st_atime_ns, held.st_mtime_ns))
    caplog.clear()
    ontology = _load(path, parse)
    assert parse.calls == 2
    assert "reason=key" in _lines(caplog)[0]
    _same(parse_obo(path, name="toy"), ontology)


def test_a_plain_test_runs_with_the_cache_off(
    four: Fixture, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="bko.ontology")
    assert release_cache.ENABLED is False
    four.load()
    four.load()
    assert _caches(four.data_dir) == []
    assert _lines(caplog) == []


def _spoil(cache: Path, how: str) -> None:
    match how:
        case "truncated":
            cache.write_bytes(cache.read_bytes()[: cache.stat().st_size // 2])
        case "not utf-8":
            cache.write_bytes(b"\xff\xfe{")
        case "nested":
            cache.write_bytes(b"[" * 200_000)
        case _:
            cache.chmod(0)


@pytest.mark.parametrize(
    "how",
    [
        "truncated",
        "not utf-8",
        "nested",
        pytest.param(
            "unreadable",
            marks=pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 0"),
        ),
    ],
)
def test_a_truncated_cache_rebuilds_with_a_warning(
    tmp_path: Path, on: None, caplog: pytest.LogCaptureFixture, how: str
) -> None:
    path = write_obo(tmp_path, LADDER_MONDO, "toy.obo")
    parse = Counted(path)
    fresh = _load(path, parse)
    _spoil(_cache_of(path), how)
    caplog.clear()
    rebuilt = _load(path, parse)
    assert parse.calls == 2
    assert "reason=unreadable" in _lines(caplog)[0]
    assert caplog.records[-1].levelno == logging.WARNING
    _same(fresh, rebuilt)
    _same(fresh, _load(path, parse))
    assert parse.calls == 2


def _shaped(held: dict[str, object], where: str) -> object:
    ontology = held["ontology"]
    assert isinstance(ontology, dict)
    match where:
        case "not an object":
            return [held]
        case "term_fields":
            return held | {"term_fields": ["curie"]}
        case "a term":
            terms = ontology["terms"]
            assert isinstance(terms, list)
            return held | {"ontology": ontology | {"terms": [[1, 2], *terms[1:]]}}
        case "a parent":
            terms = ontology["terms"]
            assert isinstance(terms, list)
            first = list(terms[0])
            first[2] = [7]
            return held | {"ontology": ontology | {"terms": [first, *terms[1:]]}}
        case "logged":
            return held | {"logged": [["bko.ontology.obo", "INFO"]]}
        case "a logger outside":
            return held | {"logged": [["bko.evaluate", logging.INFO, "a line"]]}
        case "a logger sharing the prefix":
            return held | {"logged": [["bko.ontologyx", logging.INFO, "a line"]]}
        case "a level not standard":
            return held | {"logged": [["bko.ontology.obo", 25, "a line"]]}
        case "out of order" | "duplicate curies":
            terms = ontology["terms"]
            assert isinstance(terms, list)
            moved = (
                [terms[1], terms[0], *terms[2:]] if where == "out of order" else [*terms, terms[-1]]
            )
            return held | {"ontology": ontology | {"terms": moved}}
        case "obsolete not a bool" | "a pair of one":
            terms = ontology["terms"]
            assert isinstance(terms, list)
            first = list(terms[0])
            if where == "obsolete not a bool":
                first[_FIELD["obsolete"]] = 0
            else:
                first[_FIELD["matches"]] = [["skos:exactMatch"]]
            return held | {"ontology": ontology | {"terms": [first, *terms[1:]]}}
        case _:
            return held | {"ontology": None}


_FIELD: Final = {field.name: index for index, field in enumerate(dataclasses.fields(Term))}


@pytest.mark.parametrize(
    "where",
    [
        "not an object",
        "term_fields",
        "a term",
        "a parent",
        "logged",
        "a logger outside",
        "a logger sharing the prefix",
        "a level not standard",
        "out of order",
        "duplicate curies",
        "obsolete not a bool",
        "a pair of one",
        "ontology",
    ],
)
def test_a_wrong_shape_cache_rebuilds(
    tmp_path: Path, on: None, caplog: pytest.LogCaptureFixture, where: str
) -> None:
    path = write_obo(tmp_path, LADDER_MONDO, "toy.obo")
    parse = Counted(path)
    fresh = _load(path, parse)
    cache = _cache_of(path)
    cache.write_text(json.dumps(_shaped(json.loads(cache.read_bytes()), where)))
    caplog.clear()
    rebuilt = _load(path, parse)
    assert parse.calls == 2
    assert "reason=shape" in _lines(caplog)[0]
    _same(fresh, rebuilt)


def test_a_term_the_decode_cannot_build_rebuilds(
    tmp_path: Path, on: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = write_obo(tmp_path, LADDER_MONDO, "toy.obo")
    parse = Counted(path)
    fresh = _load(path, parse)

    def refuse(**fields: object) -> Term:
        msg = f"Term() got {sorted(fields)}"
        raise TypeError(msg)

    monkeypatch.setattr(release_cache, "Term", refuse)
    caplog.clear()
    rebuilt = _load(path, parse)
    assert parse.calls == 2
    assert "reason=shape" in _lines(caplog)[0]
    _same(fresh, rebuilt)


def test_no_cache_is_written_without_thread_ids(
    tmp_path: Path, on: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(logging, "logThreads", False)
    path = write_obo(tmp_path, LADDER_MONDO, "toy.obo")
    counted = Counted(path)

    def parse() -> Ontology:
        logging.getLogger("bko.ontology.obo").warning("toy parse line")
        return counted()

    _load(path, parse)
    _load(path, parse)
    assert counted.calls == 2
    assert [r.getMessage() for r in caplog.records].count("toy parse line") == 2
    assert _left(tmp_path) == ["toy.obo"]
    skipped = f"release cache skipped release=toy path={_cache_of(path)} reason=miss cause=threads"
    assert _lines(caplog) == [skipped, skipped]
    assert {r.levelno for r in caplog.records if r.getMessage() == skipped} == {logging.WARNING}


def _records(caplog: pytest.LogCaptureFixture) -> list[tuple[str, int, str]]:
    return [
        (r.name, r.levelno, r.getMessage())
        for r in caplog.records
        if r.name.startswith("bko.ontology")
        and r.name != "bko.ontology.convert"
        and not r.getMessage().startswith(CACHE_LINE)
    ]


def test_a_hit_logs_the_fresh_parses_lines_plus_one_hit_line(
    four: Fixture, on: None, caplog: pytest.LogCaptureFixture
) -> None:
    four.load()
    fresh = _records(caplog)
    assert [line.split()[2] for line in _lines(caplog)] == ["miss"] * 4
    assert any(message.startswith("cwe parse ") for _, _, message in fresh)
    assert any(message.startswith("veris parse ") for _, _, message in fresh)
    caplog.clear()
    four.load()
    assert _records(caplog) == fresh
    cache = _cache_of(snapshot_dir(four.sources["MONDO"], four.data_dir) / "toy.obo")
    size, digest = _digest(cache)
    assert f"release cache hit release=toy-obo path={cache} bytes={size} sha256={digest}" in (
        _lines(caplog)
    )
    assert len(_lines(caplog)) == 4


@pytest.fixture
def spawned() -> Iterator[ProcessPoolExecutor]:
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(2)
    with ProcessPoolExecutor(
        2, mp_context=context, initializer=start_cache_child, initargs=(barrier,)
    ) as pool:
        yield pool


def _left(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


def test_threads_that_miss_together_leave_one_whole_cache(tmp_path: Path, on: None) -> None:
    path = write_obo(tmp_path, LADDER_MONDO, "toy.obo")
    barrier = threading.Barrier(4)

    def parse() -> Ontology:
        barrier.wait(timeout=60)
        return parse_obo(path, name="toy")

    found: list[Ontology] = []
    workers = [threading.Thread(target=lambda: found.append(_load(path, parse))) for _ in range(4)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=120)
    assert len(found) == 4
    for ontology in found[1:]:
        _same(found[0], ontology)
    assert _left(tmp_path) == ["toy.obo", "toy.obo.parsed.json"]
    again = Counted(path)
    _same(found[0], _load(path, again))
    assert again.calls == 0


def test_spawned_processes_that_miss_together_leave_one_whole_cache(
    tmp_path: Path, on: None, spawned: ProcessPoolExecutor
) -> None:
    child_path = write_obo(tmp_path, LADDER_MONDO, "toy.obo")
    results = list(spawned.map(cache_child, [str(child_path)] * 2))
    assert results[0] == results[1]
    assert results[0][2] == dict(parse_obo(child_path, name="toy").terms)
    assert _left(tmp_path) == ["toy.obo", "toy.obo.parsed.json"]
    never = Counted(child_path)
    _load(child_path, never)
    assert never.calls == 0


def _refuse_replace(self: Path, target: object) -> Path:
    msg = f"refused {self} -> {target}"
    raise OSError(msg)


def test_a_failed_replace_leaves_no_cache_and_no_temp(
    tmp_path: Path, on: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = write_obo(tmp_path, LADDER_MONDO, "toy.obo")

    monkeypatch.setattr(Path, "replace", _refuse_replace)
    ontology = _load(path, Counted(path))
    _same(parse_obo(path, name="toy"), ontology)
    assert _left(tmp_path) == ["toy.obo"]
    [line] = _lines(caplog)
    assert line.startswith(
        f"release cache unwritten release=toy path={_cache_of(path)} reason=miss error=refused "
    )
    assert caplog.records[-1].levelno == logging.WARNING


def test_the_cache_is_json(tmp_path: Path, on: None) -> None:
    path = write_obo(tmp_path, LADDER_MONDO, "toy.obo")
    _load(path, Counted(path), "a" * 64)
    held = json.loads(_cache_of(path).read_text(encoding="utf-8"))
    assert list(held) == ["schema", "key", "logged", "term_fields", "ontology"]
    assert held["schema"] == release_cache.SCHEMA
    assert held["key"] == {
        "release": "toy",
        "file_sha256": hashlib.sha256(LADDER_MONDO.encode()).hexdigest(),
        "robot_sha256": "a" * 64,
        "pronto": release_cache.version("pronto"),
        "fastobo": release_cache.version("fastobo"),
        "code": release_cache.code_digest(),
    }
    assert held["term_fields"] == [field.name for field in dataclasses.fields(Term)]
    ontology = held["ontology"]
    assert list(ontology) == ["name", "version", "terms"]
    curies = [term[0] for term in ontology["terms"]]
    assert curies == sorted(curies)
    assert len(curies) == len(parse_obo(path, name="toy").terms)


def _imports(module: str) -> set[str]:
    spec = importlib.util.find_spec(module)
    assert spec is not None
    assert spec.origin is not None
    tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            found.add(node.module)
            package = importlib.util.find_spec(node.module)
            if node.module.startswith("bko") and package and package.submodule_search_locations:
                found.update(
                    f"{node.module}.{alias.name}"
                    for alias in node.names
                    if importlib.util.find_spec(f"{node.module}.{alias.name}") is not None
                )
    return {name for name in found if name.startswith("bko.")}


def test_the_code_digest_covers_every_bko_module_a_parse_imports() -> None:
    seen: set[str] = set()
    pending = ["bko.ontology.releases"]
    while pending:
        module = pending.pop()
        if module not in seen:
            seen.add(module)
            pending.extend(_imports(module))
    assert "bko.ontology.cwe" in seen
    outside = sorted(
        module
        for module in seen
        if not any(module == p or module.startswith(f"{p}.") for p in release_cache.PACKAGES)
    )
    assert outside == []
    digest = release_cache.code_digest()
    assert len(digest) == 64
    assert digest != release_cache.code_digest(("bko.ontology",))


def _tree(root: Path, files: dict[str, bytes]) -> Path:
    package = root / "framed_tree"
    package.mkdir(parents=True)
    for name, body in files.items():
        (package / name).write_bytes(body)
    return root


def test_the_code_digest_frames_each_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    split = _tree(tmp_path / "split", {"a.py": b"1", "b.py": b"2"})
    joined = _tree(tmp_path / "joined", {"a.py": b"1framed_tree/b.py2"})
    digests: list[str] = []
    for root in (split, joined):
        with monkeypatch.context() as patch:
            patch.syspath_prepend(str(root))
            importlib.invalidate_caches()
            digests.append(release_cache._digest.__wrapped__(("framed_tree",)))
    assert digests[0] != digests[1]


def test_disabled_reads_and_writes_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="bko.ontology")
    path = write_obo(tmp_path, LADDER_MONDO, "toy.obo")
    _cache_of(path).write_bytes(b"not json")
    parse = Counted(path)
    _load(path, parse)
    _load(path, parse)
    assert parse.calls == 2
    assert _cache_of(path).read_bytes() == b"not json"
    assert _left(tmp_path) == ["toy.obo", "toy.obo.parsed.json"]
    assert _lines(caplog) == []


def test_a_converted_release_is_keyed_by_the_pinned_robot_jar(four: Fixture, on: None) -> None:
    four.load()
    keys = {
        held["key"]["release"]: held["key"]["robot_sha256"]
        for held in (json.loads(cache.read_bytes()) for cache in _caches(four.data_dir))
    }
    assert keys == {
        "cwe": None,
        "toy-obo": None,
        "toy-owl": releases.ROBOT_JAR.sha256,
        "veris-vcdb": None,
    }


def test_a_parse_that_raises_writes_nothing_and_removes_its_handler(
    tmp_path: Path, on: None
) -> None:
    path = write_obo(tmp_path, LADDER_MONDO, "toy.obo")
    before = list(logging.getLogger("bko.ontology").handlers)

    def parse() -> Ontology:
        msg = "toy parse failed"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="toy parse failed"):
        _load(path, parse)
    assert logging.getLogger("bko.ontology").handlers == before
    assert _left(tmp_path) == ["toy.obo"]


def test_above_info_a_miss_writes_nothing_and_a_cache_still_hits(
    tmp_path: Path, on: None, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="bko.ontology")
    path = write_obo(tmp_path, LADDER_MONDO, "toy.obo")
    parse = Counted(path)
    _load(path, parse)
    _load(path, parse)
    assert parse.calls == 2
    assert _left(tmp_path) == ["toy.obo"]
    skipped = f"release cache skipped release=toy path={_cache_of(path)} reason=miss cause=level"
    assert _lines(caplog) == [skipped, skipped]
    caplog.set_level(logging.INFO, logger="bko.ontology")
    fresh = _load(path, parse)
    assert parse.calls == 3
    caplog.set_level(logging.WARNING, logger="bko.ontology")
    _same(fresh, _load(path, parse))
    assert parse.calls == 3


def _version_missing(name: str) -> str:
    raise release_cache.PackageNotFoundError(name)


def _code_unreadable() -> str:
    msg = "a module vanished"
    raise OSError(msg)


@pytest.mark.parametrize(
    ("target", "replacement"),
    [("version", _version_missing), ("code_digest", _code_unreadable)],
    ids=["package version", "code digest"],
)
def test_a_key_that_cannot_be_built_returns_the_parse_and_writes_nothing(
    tmp_path: Path,
    on: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    target: str,
    replacement: Callable[..., str],
) -> None:
    path = write_obo(tmp_path, LADDER_MONDO, "toy.obo")
    monkeypatch.setattr(release_cache, target, replacement)
    parse = Counted(path)
    _same(parse_obo(path, name="toy"), _load(path, parse))
    assert parse.calls == 1
    assert _left(tmp_path) == ["toy.obo"]
    [line] = _lines(caplog)
    assert line.startswith(f"release cache unkeyed release=toy path={_cache_of(path)} error=")
    assert caplog.records[-1].levelno == logging.WARNING


def test_a_failed_rebuild_names_its_reason(
    tmp_path: Path, on: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = write_obo(tmp_path, LADDER_MONDO, "toy.obo")
    _load(path, Counted(path))
    _cache_of(path).write_bytes(b"not json")
    monkeypatch.setattr(Path, "replace", _refuse_replace)
    caplog.clear()
    _load(path, Counted(path))
    [line] = _lines(caplog)
    assert line.startswith(
        f"release cache unwritten release=toy path={_cache_of(path)} reason=unreadable error="
    )
    assert _cache_of(path).read_bytes() == b"not json"


def test_the_cache_takes_the_parsed_files_mode(tmp_path: Path, on: None) -> None:
    path = write_obo(tmp_path, LADDER_MONDO, "toy.obo")
    for mode in (0o640, 0o604):
        path.chmod(mode)
        _cache_of(path).unlink(missing_ok=True)
        _load(path, Counted(path))
        assert _cache_of(path).stat().st_mode & 0o777 == mode


def test_a_lone_surrogate_round_trips(tmp_path: Path, on: None) -> None:
    path = write_obo(tmp_path, LADDER_MONDO, "toy.obo")
    term = Term(
        curie="TOY:1",
        name="half \ud800 pair",
        parents=(),
        xrefs=(),
        matches=(),
        obsolete=False,
        replaced_by=(),
    )
    held = Ontology(name="toy", version="v", terms=MappingProxyType({"TOY:1": term}))

    _load(path, lambda: held)
    assert _left(tmp_path) == ["toy.obo", "toy.obo.parsed.json"]
    never = Counted(path)
    _same(held, _load(path, never))
    assert never.calls == 0


def test_a_cache_that_cannot_be_encoded_is_unwritten(
    tmp_path: Path, on: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = write_obo(tmp_path, LADDER_MONDO, "toy.obo")

    def refuse(*_: object) -> bytes:
        msg = "cannot encode"
        raise UnicodeEncodeError("utf-8", "\ud800", 0, 1, msg)

    monkeypatch.setattr(release_cache, "_encode", refuse)
    _same(parse_obo(path, name="toy"), _load(path, Counted(path)))
    assert _left(tmp_path) == ["toy.obo"]
    [line] = _lines(caplog)
    assert line.startswith(
        f"release cache unwritten release=toy path={_cache_of(path)} reason=miss"
    )


def test_each_cache_holds_only_its_own_threads_lines(tmp_path: Path, on: None) -> None:
    barrier = threading.Barrier(2)
    paths: dict[str, Path] = {}
    for tag in ("left", "right"):
        (tmp_path / tag).mkdir()
        paths[tag] = write_obo(tmp_path / tag, LADDER_MONDO, "toy.obo")

    def parse(tag: str) -> Ontology:
        barrier.wait(timeout=60)
        logging.getLogger("bko.ontology.obo").info("parse line %s", tag)
        barrier.wait(timeout=60)
        return parse_obo(paths[tag], name="toy")

    workers = [
        threading.Thread(target=_load, args=(path, partial(parse, tag)))
        for tag, path in paths.items()
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=120)
    for tag, path in paths.items():
        logged = json.loads(_cache_of(path).read_bytes())["logged"]
        assert logged == [["bko.ontology.obo", logging.INFO, f"parse line {tag}"]]
