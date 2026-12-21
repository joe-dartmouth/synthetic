"""The rules of the Result figure check in `tests/_evidence_figures.py`, on fixtures in `tmp_path`.

ADR `tooling/evidence-hash-check` (Decision 7) records the check.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from bko.evaluate.context import Context
from bko.evaluate.paired_inputs import PAIRED_COLUMNS
from bko.evaluate.scores import Measure
from tests import _evidence_figures
from tests._evidence_figures import Group, Reading, check, problems
from tests.test_evaluate_compare import write
from tests.test_evaluate_paired import FOUR, held, run, series


READING = Reading(
    "r-2",
    (
        "paired",
        "runs/r-1/scores.csv",
        "--pair",
        "smote:none",
        "--measure",
        "recall",
        "--measure",
        "recall-hgb",
        "--scope",
        "all",
    ),
)
"""A reading of the fixture's two measures."""

GROUP = Group(
    "E1",
    "`smote`: recall LR",
    ((READING, "smote", "none", "recall"), (READING, "smote", "none", "recall-hgb")),
)
"""The fixture's one Result sentence: recall LR, then HGB."""


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A repository root whose `runs/r-1/scores.csv` holds a run of four holdouts."""
    folder = tmp_path / "runs" / "r-1"
    folder.mkdir(parents=True)
    rows = [
        *held(FOUR.holdout_seeds),
        *series({"smote": [0.1, 0.15, 0.05, 0.3], "none": [0.2, 0.2, 0.2, 0.2]}),
        *series(
            {"smote": [0.4, 0.2, 0.3, 0.1], "none": [0.1, 0.1, 0.1, 0.1]},
            measure=Measure.RECALL_HGB,
        ),
    ]
    write(folder, "scores.csv", rows)
    return tmp_path


def figures(root: Path) -> list[str]:
    """Each fixture row's `mean [low, high]`, derived by `paired` directly."""
    code, out = run([str(root / arg) if arg.startswith("runs/") else arg for arg in READING.argv])
    assert code == 0
    lines = out.splitlines()[1:]
    found = []
    for line in lines:
        mean, low, high = (float(v) for v in line.split(",")[6:9])
        found.append(f"{mean:+.6f} [{low:+.6f}, {high:+.6f}]")
    return found


def register(recall: str, hgb: str, *, anchor: str = "`smote`: recall LR") -> str:
    """A register whose E1 Result cell prints the two figures after `anchor`."""
    return (
        "# Register\n\n## E1. A fixture\n\n| Field | Entry |\n|---|---|\n"
        "| Runs | `r-1`, `r-2` |\n"
        f"| Result | Contrasts (mean [low, high]). {anchor} {recall}, HGB {hgb}. |\n"
        "| Read against | nothing |\n"
    )


def checked(text: str, root: Path, groups: tuple[Group, ...] = (GROUP,)) -> list[str]:
    return problems(text, groups, root, context=Context(experiment=FOUR))


def test_a_figure_that_matches_its_derivation_passes(root):
    recall, hgb = figures(root)
    assert recall.startswith("-")
    assert checked(register(recall, hgb), root) == []


def test_check_counts_the_figures_it_compared(root):
    recall, hgb = figures(root)
    assert check(register(recall, hgb), (GROUP,), root, context=Context(experiment=FOUR)) == (
        [],
        2,
    )


def test_a_changed_sign_is_reported(root):
    recall, hgb = figures(root)
    flipped = "+" + recall[1:]
    found = checked(register(flipped, hgb), root)
    assert len(found) == 1
    assert "recall" in found[0]
    assert flipped.split(" ")[0] in found[0]


def test_a_changed_bound_is_reported(root):
    recall, hgb = figures(root)
    mean, bounds = hgb.split(" ", 1)
    low, high = bounds.strip("[]").split(", ")
    changed = f"{mean} [{low}, {high[0]}{float(high[1:]) + 0.000001:.6f}]"
    found = checked(register(recall, changed), root)
    assert len(found) == 1
    assert "recall-hgb" in found[0]
    assert high in found[0]


def test_a_figure_with_no_run_folder_is_reported(root, monkeypatch):
    recall, hgb = figures(root)
    (root / "runs" / "r-1" / "scores.csv").unlink()
    (root / "runs" / "r-1").rmdir()

    def refused(*args: object, **kwargs: object) -> int:
        raise AssertionError("the reader ran without its run folder")

    monkeypatch.setattr(_evidence_figures, "main", refused)
    found = checked(register(recall, hgb), root)
    assert found
    assert any("runs/r-1" in line for line in found)


@pytest.mark.parametrize("anchor", ["`smote`: recall LR `smote`: recall LR", "`smote`: recall"])
def test_an_anchor_that_occurs_twice_or_never_is_reported(root, anchor):
    recall, hgb = figures(root)
    found = checked(register(recall, hgb, anchor=anchor), root)
    assert any("`smote`: recall LR" in line for line in found)


def test_fewer_figures_than_rows_is_reported(root):
    recall, _ = figures(root)
    text = register(recall, "unread")
    found = checked(text, root)
    assert any("1 figure" in line for line in found)


def test_a_reader_outside_the_readers_is_refused(root, monkeypatch):
    recall, hgb = figures(root)
    other = Reading("r-3", ("compare", *READING.argv[1:]))

    def refused(*args: object, **kwargs: object) -> int:
        raise AssertionError("a reader outside READERS ran")

    monkeypatch.setattr(_evidence_figures, "main", refused)
    group = Group("E1", GROUP.anchor, tuple((other, *row[1:]) for row in GROUP.rows))
    found = checked(register(recall, hgb), root, (group,))
    assert any("compare" in line for line in found)


def test_a_nonzero_exit_of_the_reader_is_reported(root):
    recall, hgb = figures(root)
    absent = Reading("r-4", (*READING.argv[:-3], "auc-pr", *READING.argv[-2:]))
    assert "auc-pr" in absent.argv
    group = Group("E1", GROUP.anchor, ((absent, "smote", "none", "recall"),) * 2)
    found = checked(register(recall, hgb), root, (group,))
    assert any("r-4" in line and "exited 2" in line for line in found)


def test_derivation_writes_nothing_under_the_run_folder(root):
    recall, hgb = figures(root)
    before = sorted((p, p.stat().st_mtime_ns) for p in (root / "runs").rglob("*"))
    assert checked(register(recall, hgb), root) == []
    after = sorted((p, p.stat().st_mtime_ns) for p in (root / "runs").rglob("*"))
    assert after == before


def test_a_reading_that_derives_no_rows_is_reported(root, monkeypatch):
    recall, hgb = figures(root)

    def header_only(argv: list[str], **kwargs: object) -> int:
        out = kwargs["out"]
        assert isinstance(out, io.StringIO)
        out.write(",".join(PAIRED_COLUMNS) + "\n")
        return 0

    monkeypatch.setattr(_evidence_figures, "main", header_only)
    found, compared = check(register(recall, hgb), (GROUP,), root, context=Context(experiment=FOUR))
    assert compared == 0
    assert any("r-2" in line and "derives no rows" in line for line in found)


def test_a_lost_figure_is_a_shortfall_before_the_next_anchor(root):
    recall, hgb = figures(root)
    text = register(recall, f"{recall}, {hgb}", anchor="`smote`: recall LR")
    text = text.replace(", HGB ", ". Again: ", 1)
    again = Group("E1", "Again:", GROUP.rows)
    found = checked(text, root, (GROUP, again))
    assert len(found) == 1
    assert "`smote`: recall LR" in found[0]
    assert "1 figure" in found[0]


def test_a_runs_path_that_leaves_runs_is_refused(root, monkeypatch):
    recall, hgb = figures(root)
    (root / "outside").mkdir()
    (root / "runs" / "r-1" / "scores.csv").rename(root / "outside" / "scores.csv")

    def refused(*args: object, **kwargs: object) -> int:
        raise AssertionError("the reader ran outside runs/")

    monkeypatch.setattr(_evidence_figures, "main", refused)
    escaping = Reading(
        "r-5",
        tuple(
            "runs/../outside/scores.csv" if arg.startswith("runs/") else arg for arg in READING.argv
        ),
    )
    group = Group("E1", GROUP.anchor, tuple((escaping, *row[1:]) for row in GROUP.rows))
    found = checked(register(recall, hgb), root, (group,))
    assert any("r-5" in line and "runs/../outside/scores.csv" in line for line in found)
