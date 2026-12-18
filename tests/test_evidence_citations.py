"""The parser and resolver of `docs/EVIDENCE.md`'s sha256 citations, over `tmp_path` alone.

`tests/test_evidence_hashes.py` runs them over the register and `runs/` under `--evidence`; these
cases build both in `tmp_path`, so the gate checks the rules without reading a run folder.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from tests._evidence import Citation, candidates, citations, run_ids, verdict


ROLES = frozenset({"scores.csv", "criteria.csv", "criteria.log"})


def _is_role(name: str) -> bool:
    return name in ROLES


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
    assert verdict(tmp_path, _cited("scores.csv", b"held", "e1-3"), _is_role) == "verified"


def test_a_changed_byte_is_a_mismatch(tmp_path: Path) -> None:
    _file(tmp_path / "e1-3" / "scores.csv", b"helt")
    assert verdict(tmp_path, _cited("scores.csv", b"held", "e1-3"), _is_role) == "mismatch"


def test_a_role_name_no_folder_holds_is_a_mismatch(tmp_path: Path) -> None:
    (tmp_path / "e1-3").mkdir()
    assert verdict(tmp_path, _cited("scores.csv", b"held", "e1-3"), _is_role) == "mismatch"


def test_a_path_no_folder_holds_is_a_mismatch(tmp_path: Path) -> None:
    assert verdict(tmp_path, _cited("e1-3/other.txt", b"held"), _is_role) == "mismatch"


def test_a_label_token_is_not_checked(tmp_path: Path) -> None:
    text = "## E1. Toy\n\n| Runs | `e1-3`: `replay` `" + "0" * 64 + "` |\n"
    [citation] = citations(text)
    assert citation.name == "replay"
    assert verdict(tmp_path, citation, _is_role) == "label"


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
    assert verdict(tmp_path, citation, _is_role) == "verified"


def test_a_scratchpad_path_is_read_through_its_linked_folder(tmp_path: Path) -> None:
    linked = _file(tmp_path / "p2-2" / "baselines_hd.csv", b"rows")
    citation = _cited("scratchpad/lautrup/results/baselines_hd.csv", b"rows", "p2-2")
    assert candidates(tmp_path, citation) == [linked]
    assert verdict(tmp_path, citation, _is_role) == "verified"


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
    assert verdict(runs, _cited("scores.csv", b"s", "e1-3"), _is_role) == "mismatch"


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
