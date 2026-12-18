"""The parser and resolver of `docs/EVIDENCE.md`'s sha256 citations, over `tmp_path` alone.

`tests/test_evidence_hashes.py` runs them over the register and `runs/` under `--evidence`; these
cases build both in `tmp_path`, so the gate checks the rules without reading a run folder.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from tests._evidence import Citation, candidates, citations, folder_index, run_ids, verdict


ROOT = Path(__file__).resolve().parents[1]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _cited(name: str, data: bytes, *ids: str) -> Citation:
    return Citation("E1", frozenset(ids), name, _sha(data))


def test_a_cited_file_with_its_bytes_is_verified(tmp_path: Path) -> None:
    _file(tmp_path / "e1-3" / "scores.csv", b"held")
    assert verdict(tmp_path, _cited("scores.csv", b"held", "e1-3")) == "verified"


def test_a_changed_byte_is_a_mismatch(tmp_path: Path) -> None:
    _file(tmp_path / "e1-3" / "scores.csv", b"helt")
    assert verdict(tmp_path, _cited("scores.csv", b"held", "e1-3")) == "mismatch"


def test_a_file_name_no_folder_holds_is_a_mismatch(tmp_path: Path) -> None:
    (tmp_path / "e1-3").mkdir()
    assert verdict(tmp_path, _cited("scores.csv", b"held", "e1-3")) == "mismatch"


def test_a_path_no_folder_holds_is_a_mismatch(tmp_path: Path) -> None:
    assert verdict(tmp_path, _cited("e1-3/other.txt", b"held")) == "mismatch"


def test_a_label_token_is_not_checked(tmp_path: Path) -> None:
    text = "## E1. Toy\n\n| Runs | `e1-3`: `replay` `" + "0" * 64 + "` |\n"
    [citation] = citations(text)
    assert citation.name == "replay"
    assert verdict(tmp_path, citation) == "label"


@pytest.mark.parametrize("name", ["score.csv", "threshold.log", "e10-full.zsh"])
def test_a_file_name_outside_the_roles_is_checked(tmp_path: Path, name: str) -> None:
    (tmp_path / "e1-3").mkdir()
    assert verdict(tmp_path, _cited(name, b"held", "e1-3")) == "mismatch"
    _file(tmp_path / "e1-3" / name, b"held")
    assert verdict(tmp_path, _cited(name, b"held", "e1-3")) == "verified"


@pytest.mark.parametrize("name", ["replay", "-cllm", "criteria-*.csv", "g3-7-vs-g3-12"])
def test_a_token_that_is_no_file_name_is_a_label(tmp_path: Path, name: str) -> None:
    assert verdict(tmp_path, _cited(name, b"held", "e1-3")) == "label"


def test_a_file_name_in_a_cell_with_no_run_id_is_a_mismatch(tmp_path: Path) -> None:
    _file(tmp_path / "e1-3" / "scores.csv", b"held")
    assert verdict(tmp_path, _cited("scores.csv", b"held")) == "mismatch"


def test_the_given_digest_decides(tmp_path: Path) -> None:
    _file(tmp_path / "e1-3" / "scores.csv", b"held")
    citation = _cited("scores.csv", b"other", "e1-3")
    assert verdict(tmp_path, citation, lambda path: citation.sha256) == "verified"


def test_ids_in_ranges_and_braces_are_candidates() -> None:
    cell = "`e21-159` to `e21-161`; `runs/e22-{4..5}`; `e1-3-replay`; `runs/c1-2/`"
    assert run_ids(cell) == {"e21-159", "e21-160", "e21-161", "e22-4", "e22-5", "e1-3", "c1-2"}


def test_a_range_across_two_stems_names_its_ends_alone() -> None:
    assert run_ids("`e21-3` to `e22-5`") == {"e21-3", "e22-5"}


def test_a_suffix_folder_and_rehearsal_are_candidates(tmp_path: Path) -> None:
    sibling = _file(tmp_path / "e1-3-replay" / "scores.csv", b"a")
    rehearsal = _file(tmp_path / "e1-3" / "rehearsal" / "scores.csv", b"b")
    _file(tmp_path / "e1-30" / "scores.csv", b"c")
    citation = _cited("scores.csv", b"b", "e1-3")
    assert candidates(tmp_path, citation) == sorted([sibling, rehearsal])
    assert verdict(tmp_path, citation) == "verified"


def test_a_scratchpad_path_is_read_through_its_linked_folder(tmp_path: Path) -> None:
    linked = _file(tmp_path / "p2-2" / "baselines_hd.csv", b"rows")
    citation = _cited("scratchpad/lautrup/results/baselines_hd.csv", b"rows", "p2-2")
    assert candidates(tmp_path, citation) == [linked]
    assert verdict(tmp_path, citation) == "verified"


def test_a_path_under_runs_is_read_from_its_own_place(tmp_path: Path) -> None:
    named = _file(tmp_path / "e1-3" / "deep" / "x.txt", b"x")
    assert candidates(tmp_path, _cited("runs/e1-3/deep/x.txt", b"x")) == [named]


def test_a_path_out_of_runs_is_left_out(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    outside = _file(tmp_path / "secret.txt", b"s")
    (runs / "e1-3").mkdir(parents=True)
    (runs / "e1-3" / "scores.csv").symlink_to(outside)
    assert candidates(runs, _cited("../secret.txt", b"s")) == []
    assert candidates(runs, _cited("scores.csv", b"s", "e1-3")) == []
    assert verdict(runs, _cited("scores.csv", b"s", "e1-3")) == "mismatch"


def test_each_citation_takes_its_own_entry_and_cell() -> None:
    first, second, third = "a" * 64, "b" * 64, "c" * 64
    text = (
        f"| Runs | `x-1`: `scores.csv` `{first}` |\n"
        "## E1. One\n\n"
        f"| Runs | `e1-3`: `scores.csv` `{second}` |\n"
        "## E2. Two\n\n"
        f"| Runs | `e2-4`: `scores.csv` `{third}` |\n"
    )
    found = [(c.entry, sorted(c.ids), c.sha256) for c in citations(text)]
    assert found == [("", ["x-1"], first), ("E1", ["e1-3"], second), ("E2", ["e2-4"], third)]


def test_the_register_yields_citations_under_every_entry_heading() -> None:
    found = citations((ROOT / "docs" / "EVIDENCE.md").read_text(encoding="utf-8"))
    assert found, "the parser found no citation in docs/EVIDENCE.md"
    assert all(c.entry and c.ids for c in found), [c for c in found if not (c.entry and c.ids)]


def test_an_escaped_table_pipe_does_not_split_a_cell() -> None:
    first, second = "a" * 64, "b" * 64
    text = (
        "## E21. Toy\n\n"
        f"| Runs | `e21-1`: `rg 'x\\|y'` then `scores.csv` `{first}`, `criteria.log` `{second}` |\n"
        "| Result | `scores.csv` `" + "c" * 64 + "` |\n"
    )
    found = citations(text)
    assert [(c.entry, c.name, c.sha256) for c in found] == [
        ("E21", "scores.csv", first),
        ("E21", "criteria.log", second),
    ]
    assert all(c.ids == {"e21-1"} for c in found)


@pytest.mark.parametrize("between", ["", "sha256 ", "(sha256 "])
def test_a_digest_after_sha256_is_cited(between: str) -> None:
    digest = "d" * 64
    [citation] = citations(f"## E1. Toy\n\n| Runs | `e1-3`: `scores.csv` {between}`{digest}` |\n")
    assert (citation.name, citation.sha256) == ("scores.csv", digest)


def test_ids_inside_run_paths_and_letter_suffixes_are_candidates() -> None:
    cell = "`runs/e6-51/attribution.csv`; `e6-1b-16000`; `e6-1c`; `runs/e7-4-judged/x.log`"
    assert run_ids(cell) == {"e6-51", "e6-1b", "e6-1c", "e7-4"}


def test_a_file_name_is_read_in_the_scratch_directory_its_cell_names(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    held = _file(tmp_path / "scratchpad" / "rerun" / "out.txt", b"o")
    text = (
        "## E1. Toy\n\n| Runs | by `scratchpad/rerun/run.zsh`, which wrote `out.txt` (sha256 "
        f"`{_sha(b'o')}`) |\n"
    )
    [citation] = citations(text)
    assert citation.scratch == {"scratchpad/rerun"}
    assert candidates(runs, citation) == [held]
    assert verdict(runs, citation) == "verified"


def test_a_scratch_path_out_of_scratchpad_is_left_out(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    (tmp_path / "scratchpad").mkdir()
    _file(tmp_path / "secret.txt", b"s")
    citation = Citation("E1", frozenset(), "secret.txt", _sha(b"s"), frozenset({"scratchpad/.."}))
    assert candidates(runs, citation) == []


@pytest.mark.parametrize("name", ["runs/g3-<n>/criteria.csv", "runs/e1-{1..3}/scores.csv"])
def test_a_placeholder_path_is_a_label(tmp_path: Path, name: str) -> None:
    assert verdict(tmp_path, _cited(name, b"held")) == "label"


def test_the_folder_index_files_suffixed_folders_under_their_run(tmp_path: Path) -> None:
    for name in ("e1-3", "e1-3-replay", "e1-30"):
        (tmp_path / name).mkdir()
    index = folder_index(tmp_path)
    assert [folder.name for folder in index["e1-3"]] == ["e1-3", "e1-3-replay"]
    assert [folder.name for folder in index["e1-30"]] == ["e1-30"]
