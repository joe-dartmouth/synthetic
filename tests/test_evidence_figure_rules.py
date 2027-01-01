"""The rules of the Result figure check in `tests/_evidence_figures.py`, on fixtures in `tmp_path`.

ADR `tooling/evidence-hash-check` (Decision 7) records the check.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Callable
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

DETACHED = "a p_holm is printed away from the figure it belongs to, so it is not compared"
"""The end of the problem a detached `p_holm` gives."""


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


def derived_rows(root: Path) -> list[dict[str, str]]:
    """The fixture reading's CSV rows, derived by `paired` directly."""
    code, out = run([str(root / arg) if arg.startswith("runs/") else arg for arg in READING.argv])
    assert code == 0
    return list(csv.DictReader(io.StringIO(out)))


def figures(root: Path) -> list[str]:
    """Each fixture row's `mean [low, high]`."""
    return [
        f"{float(row['mean']):+.6f} [{float(row['low']):+.6f}, {float(row['high']):+.6f}]"
        for row in derived_rows(root)
    ]


def p_holms(root: Path) -> list[str]:
    """Each fixture row's Holm-adjusted p at `%.6g`."""
    return [f"{float(row['p_holm']):.6g}" for row in derived_rows(root)]


def with_p(figure: str, p_holm: str) -> str:
    """`figure` with `p_holm` printed after it, as a Result prints it."""
    return f"{figure} (`p_holm={p_holm}`)"


def spaced(figure: str) -> str:
    """A printed `mean [low, high]` as a problem names it: `mean low high`."""
    return figure.replace(" [", " ").replace(",", "").removesuffix("]")


def register(
    recall: str, hgb: str, *, anchor: str = "`smote`: recall LR", entry: str = "E1"
) -> str:
    """A register whose `entry` Result cell prints the two figures after `anchor`."""
    return (
        f"# Register\n\n## {entry}. A fixture\n\n| Field | Entry |\n|---|---|\n"
        "| Runs | `r-1`, `r-2` |\n"
        f"| Result | Contrasts (mean [low, high]). {anchor} {recall}, HGB {hgb}. |\n"
        "| Read against | nothing |\n"
    )


def checked(text: str, root: Path, groups: tuple[Group, ...] = (GROUP,)) -> list[str]:
    """`problems` over `groups` at the fixture's run of four holdouts."""
    return problems(text, groups, root, context=Context(experiment=FOUR))


def counted(text: str, root: Path, groups: tuple[Group, ...] = (GROUP,)) -> tuple[list[str], int]:
    """`check` over `groups` at the fixture's run of four holdouts."""
    return check(text, groups, root, context=Context(experiment=FOUR))


def recorder(calls: list[list[str]]) -> Callable[..., int]:
    """A `main` that records its argv in `calls` and fails, for a reader that must not run."""

    def reader(argv: list[str], **kwargs: object) -> int:
        calls.append(argv)
        return 2

    return reader


def test_a_figure_that_matches_its_derivation_passes(root: Path) -> None:
    recall, hgb = figures(root)
    assert recall.startswith("-")
    assert checked(register(recall, hgb), root) == []


def test_check_counts_the_figures_it_compared(root: Path) -> None:
    recall, hgb = figures(root)
    assert counted(register(recall, hgb), root) == ([], 2)


def test_a_changed_sign_is_reported(root: Path) -> None:
    recall, hgb = figures(root)
    flipped = "+" + recall[1:]
    assert checked(register(flipped, hgb), root) == [
        (
            f"E1 '`smote`: recall LR': smote:none recall reads {spaced(flipped)}, "
            f"r-2 derives {spaced(recall)}"
        )
    ]


def test_a_changed_bound_is_reported(root: Path) -> None:
    recall, hgb = figures(root)
    mean, bounds = hgb.split(" ", 1)
    low, high = bounds.strip("[]").split(", ")
    changed = f"{mean} [{low}, {high[0]}{float(high[1:]) + 0.000001:.6f}]"
    assert changed != hgb
    assert checked(register(recall, changed), root) == [
        (
            f"E1 '`smote`: recall LR': smote:none recall-hgb reads {spaced(changed)}, "
            f"r-2 derives {spaced(hgb)}"
        )
    ]


def test_a_figure_with_no_run_folder_is_reported(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recall, hgb = figures(root)
    (root / "runs" / "r-1" / "scores.csv").unlink()
    (root / "runs" / "r-1").rmdir()
    calls: list[list[str]] = []
    monkeypatch.setattr(_evidence_figures, "main", recorder(calls))
    found = checked(register(recall, hgb), root)
    assert found == [f"reading r-2: run folder runs/r-1 is absent under {root}"]
    assert calls == []


@pytest.mark.parametrize(
    ("anchor", "count"), [("`smote`: recall LR `smote`: recall LR", 2), ("`smote`: recall", 0)]
)
def test_an_anchor_that_occurs_twice_or_never_is_reported(
    root: Path, anchor: str, count: int
) -> None:
    recall, hgb = figures(root)
    assert checked(register(recall, hgb, anchor=anchor), root) == [
        f"E1 '`smote`: recall LR': the anchor occurs {count} times in the Result cell, not once"
    ]


def test_fewer_figures_than_rows_is_reported(root: Path) -> None:
    recall, _ = figures(root)
    assert checked(register(recall, "unread"), root) == [
        "E1 '`smote`: recall LR': 1 figure(s) after the anchor, 2 rows listed"
    ]


def test_a_group_that_lists_no_figure_is_reported(root: Path) -> None:
    recall, hgb = figures(root)
    group = Group("E1", GROUP.anchor, ())
    assert counted(register(recall, hgb), root, (group,)) == (
        ["E1 '`smote`: recall LR': the group lists no figure"],
        0,
    )


def test_an_entry_the_register_lacks_is_reported(root: Path) -> None:
    recall, hgb = figures(root)
    group = Group("E9", GROUP.anchor, GROUP.rows)
    assert counted(register(recall, hgb), root, (group,)) == (["E9: no Result cell"], 0)


def test_the_named_entrys_result_cell_is_read(root: Path) -> None:
    recall, hgb = figures(root)
    flipped = "+" + recall[1:]
    text = register(recall, hgb) + "\n" + register(flipped, hgb, entry="E2")
    assert checked(text, root) == []
    assert checked(text, root, (GROUP._replace(entry="E2"),)) == [
        (
            f"E2 '`smote`: recall LR': smote:none recall reads {spaced(flipped)}, "
            f"r-2 derives {spaced(recall)}"
        )
    ]


def test_figures_after_the_listed_rows_are_not_checked(root: Path) -> None:
    recall, _ = figures(root)
    group = Group("E1", GROUP.anchor, GROUP.rows[:1])
    assert counted(register(recall, "+9.000000 [+9.000000, +9.000000]"), root, (group,)) == (
        [],
        1,
    )


def test_a_reader_outside_the_readers_is_refused(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recall, hgb = figures(root)
    other = Reading("r-3", ("compare", *READING.argv[1:]))
    calls: list[list[str]] = []
    monkeypatch.setattr(_evidence_figures, "main", recorder(calls))
    group = Group("E1", GROUP.anchor, tuple((other, *row[1:]) for row in GROUP.rows))
    found = checked(register(recall, hgb), root, (group,))
    assert found == ["reading r-3: reader 'compare' is not one of ['paired']"]
    assert calls == []


def test_a_failing_reading_shared_by_two_groups_is_reported_once(root: Path) -> None:
    recall, hgb = figures(root)
    other = Reading("r-3", ("compare", *READING.argv[1:]))
    groups = (
        Group("E1", GROUP.anchor, ((other, "smote", "none", "recall"),)),
        Group("E1", "HGB", ((other, "smote", "none", "recall-hgb"),)),
    )
    assert counted(register(recall, hgb), root, groups) == (
        ["reading r-3: reader 'compare' is not one of ['paired']"],
        0,
    )


def test_a_nonzero_exit_of_the_reader_is_reported(root: Path) -> None:
    recall, hgb = figures(root)
    absent = Reading("r-4", (*READING.argv[:-3], "auc-pr", *READING.argv[-2:]))
    assert "auc-pr" in absent.argv
    group = Group("E1", GROUP.anchor, ((absent, "smote", "none", "recall"),) * 2)
    assert counted(register(recall, hgb), root, (group,)) == (
        [
            (
                "reading r-4: paired exited 2: the file holds no series arm=smote "
                "source=augmented measure=auc-pr scope=all"
            )
        ],
        0,
    )


def test_derivation_writes_nothing_under_the_run_folder(root: Path) -> None:
    recall, hgb = figures(root)
    before = sorted((p, p.stat().st_mtime_ns) for p in (root / "runs").rglob("*"))
    assert checked(register(recall, hgb), root) == []
    after = sorted((p, p.stat().st_mtime_ns) for p in (root / "runs").rglob("*"))
    assert after == before


def test_a_reading_that_derives_no_rows_is_reported(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recall, hgb = figures(root)
    monkeypatch.setattr(_evidence_figures, "main", fake(",".join(PAIRED_COLUMNS) + "\n"))
    assert counted(register(recall, hgb), root) == (["reading r-2: paired derives no rows"], 0)


@pytest.mark.parametrize("blank", ["", "nan"])
def test_an_undefined_derivation_never_equals_a_printed_figure(
    root: Path, monkeypatch: pytest.MonkeyPatch, blank: str
) -> None:
    recall, hgb = figures(root)
    monkeypatch.setattr(
        _evidence_figures, "main", fake(csv_rows(("smote", "none", "recall", blank)))
    )
    group = Group("E1", GROUP.anchor, GROUP.rows[:1])
    assert counted(register(recall, hgb), root, (group,)) == (
        [
            (
                f"E1 '`smote`: recall LR': smote:none recall reads {spaced(recall)}, "
                "r-2 derives undefined undefined undefined"
            )
        ],
        1,
    )


def test_a_lost_figure_is_a_shortfall_before_the_next_anchor(root: Path) -> None:
    recall, hgb = figures(root)
    text = register(recall, f"{recall}, {hgb}").replace(", HGB ", ". Again: ", 1)
    again = Group("E1", "Again:", GROUP.rows)
    assert checked(text, root, (GROUP, again)) == [
        "E1 '`smote`: recall LR': 1 figure(s) after the anchor, 2 rows listed"
    ]


def test_a_runs_path_that_leaves_runs_is_refused(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recall, hgb = figures(root)
    (root / "outside").mkdir()
    (root / "runs" / "r-1" / "scores.csv").rename(root / "outside" / "scores.csv")
    calls: list[list[str]] = []
    monkeypatch.setattr(_evidence_figures, "main", recorder(calls))
    escaping = Reading(
        "r-5",
        tuple(
            "runs/../outside/scores.csv" if arg.startswith("runs/") else arg for arg in READING.argv
        ),
    )
    group = Group("E1", GROUP.anchor, tuple((escaping, *row[1:]) for row in GROUP.rows))
    found = checked(register(recall, hgb), root, (group,))
    assert found == [f"reading r-5: runs/../outside/scores.csv resolves outside {root / 'runs'}"]
    assert calls == []


def fake(text: str, code: int = 0, raised: BaseException | None = None) -> Callable[..., int]:
    """A `main` that writes `text` and returns `code`, or raises `raised`."""

    def reader(argv: list[str], **kwargs: object) -> int:
        out = kwargs["out"]
        assert isinstance(out, io.StringIO)
        out.write(text)
        if raised is not None:
            raise raised
        return code

    return reader


def csv_rows(*rows: tuple[str, str, str, str], p_holm: str = "") -> str:
    """A paired CSV whose rows hold `(arm, against, measure, mean)`, low and high equal to mean.

    Every row's p is blank and its Holm-adjusted p is `p_holm`.
    """
    lines = [",".join(PAIRED_COLUMNS)]
    for arm, against, measure, mean in rows:
        lines.append(
            f"{arm},{against},augmented,{measure},all,0.95,{mean},{mean},{mean},4,4,0,,{p_holm}"
        )
    return "\n".join(lines) + "\n"


def test_a_mistyped_contrast_names_the_readings_near_rows(root: Path) -> None:
    recall, hgb = figures(root)
    group = Group("E1", GROUP.anchor, ((READING, "smote", "none", "recal"), GROUP.rows[1]))
    found = checked(register(recall, hgb), root, (group,))
    assert found == [
        (
            "E1 '`smote`: recall LR': r-2 has no row for smote:none recal; "
            "its rows: smote:none recall, smote:none recall-hgb"
        )
    ]


def test_several_rows_for_one_contrast_are_reported(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recall, hgb = figures(root)
    text = csv_rows(("smote", "none", "recall", "0.1"), ("smote", "none", "recall", "0.2"))
    monkeypatch.setattr(_evidence_figures, "main", fake(text))
    found = checked(register(recall, hgb), root, (Group("E1", GROUP.anchor, GROUP.rows[:1]),))
    assert found == [
        "E1 '`smote`: recall LR': r-2 has 2 rows for smote:none recall (several scopes or sources)"
    ]


def test_a_path_outside_runs_is_refused(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recall, hgb = figures(root)
    calls: list[list[str]] = []
    monkeypatch.setattr(_evidence_figures, "main", recorder(calls))
    other = Reading("r-6", (*READING.argv, "--holm-with", "data/paired.csv"))
    group = Group("E1", GROUP.anchor, tuple((other, *row[1:]) for row in GROUP.rows))
    found = checked(register(recall, hgb), root, (group,))
    assert found == ["reading r-6: data/paired.csv is a path outside runs/"]
    assert calls == []


@pytest.mark.parametrize(
    ("raised", "expected"),
    [(SystemExit(None), ([], 1)), (SystemExit("x"), (["reading r-2: paired exited 1: x"], 0))],
)
def test_a_system_exit_reads_as_its_exit_code(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    raised: SystemExit,
    expected: tuple[list[str], int],
) -> None:
    monkeypatch.setattr(
        _evidence_figures,
        "main",
        fake(csv_rows(("smote", "none", "recall", "0.1")), raised=raised),
    )
    printed = "+0.100000 [+0.100000, +0.100000]"
    group = Group("E1", GROUP.anchor, GROUP.rows[:1])
    assert counted(register(printed, printed), root, (group,)) == expected


def test_an_exit_problem_carries_the_readers_last_error_line(root: Path) -> None:
    recall, hgb = figures(root)
    usage = Reading("r-7", (*READING.argv, "--bogus"))
    absent = Reading("r-4", (*READING.argv[:-3], "auc-pr", *READING.argv[-2:]))
    groups = (
        Group("E1", GROUP.anchor, ((usage, "smote", "none", "recall"),)),
        Group("E1", "HGB", ((absent, "smote", "none", "recall"),)),
    )
    found = checked(register(recall, hgb), root, groups)
    assert found == [
        (
            "reading r-7: paired exited 2: python -m bko.evaluate: error: unrecognized "
            "arguments: --bogus"
        ),
        (
            "reading r-4: paired exited 2: the file holds no series arm=smote "
            "source=augmented measure=auc-pr scope=all"
        ),
    ]


def test_an_exception_of_the_reader_is_a_problem(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recall, hgb = figures(root)
    monkeypatch.setattr(_evidence_figures, "main", fake("", raised=RuntimeError("broke")))
    found = checked(register(recall, hgb), root)
    assert len(found) == 1
    head, trace = found[0].split("\n", 1)
    assert head == "reading r-2: paired raised RuntimeError: broke"
    assert trace.startswith("Traceback (most recent call last):")


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("a,b\n1,2\n", "KeyError"),
        (csv_rows(("smote", "none", "recall", "x")), "ValueError"),
        (",".join(PAIRED_COLUMNS) + "\nsmote,none,augmented,recall,all,0.95,0.1\n", "TypeError"),
    ],
)
def test_an_unreadable_csv_is_a_problem(
    root: Path, monkeypatch: pytest.MonkeyPatch, text: str, error: str
) -> None:
    recall, hgb = figures(root)
    monkeypatch.setattr(_evidence_figures, "main", fake(text))
    found = checked(register(recall, hgb), root)
    assert len(found) == 1
    assert found[0].startswith(f"reading r-2: paired's CSV cannot be read: {error}")


def test_a_p_holm_that_matches_its_derivation_passes(root: Path) -> None:
    recall, hgb = figures(root)
    recall_p, hgb_p = p_holms(root)
    assert recall_p != hgb_p
    assert counted(register(with_p(recall, recall_p), with_p(hgb, hgb_p)), root) == ([], 2)


def test_a_wrong_p_holm_is_reported(root: Path) -> None:
    recall, hgb = figures(root)
    recall_p, hgb_p = p_holms(root)
    assert checked(register(with_p(recall, hgb_p), with_p(hgb, hgb_p)), root) == [
        (
            f"E1 '`smote`: recall LR': smote:none recall reads p_holm={hgb_p}, "
            f"r-2 derives p_holm={recall_p}"
        )
    ]


def test_a_p_holm_is_compared_beside_a_figure_that_prints_none(root: Path) -> None:
    recall, hgb = figures(root)
    recall_p, hgb_p = p_holms(root)
    assert checked(register(recall, with_p(hgb, hgb_p)), root) == []
    assert checked(register(recall, with_p(hgb, recall_p)), root) == [
        (
            f"E1 '`smote`: recall LR': smote:none recall-hgb reads p_holm={recall_p}, "
            f"r-2 derives p_holm={hgb_p}"
        )
    ]


def test_a_figure_and_its_p_holm_both_wrong_are_both_reported(root: Path) -> None:
    recall, hgb = figures(root)
    recall_p, hgb_p = p_holms(root)
    flipped = "+" + recall[1:]
    assert checked(register(with_p(flipped, hgb_p), hgb), root) == [
        (
            f"E1 '`smote`: recall LR': smote:none recall reads {spaced(flipped)}, "
            f"r-2 derives {spaced(recall)}"
        ),
        (
            f"E1 '`smote`: recall LR': smote:none recall reads p_holm={hgb_p}, "
            f"r-2 derives p_holm={recall_p}"
        ),
    ]


@pytest.mark.parametrize(
    ("derived", "printed", "differs"),
    [
        ("0.012345678", "0.0123457", None),
        ("0.012345678", "0.0123456", "0.0123457"),
        ("0.012345678", "0.012346", "0.0123457"),
        ("1.0", "1", None),
        ("1.0", "1.0", "1"),
        ("0.000015", "1.5e-05", None),
        ("0.000015", "1.5e-06", "1.5e-05"),
        ("", "0.0123457", "undefined"),
        ("", "undefined", "undefined"),
        ("", "nan", "undefined"),
        ("nan", "undefined", "undefined"),
        ("nan", "nan", "undefined"),
    ],
)
def test_a_p_holm_is_compared_as_text_at_six_significant_digits(
    root: Path, monkeypatch: pytest.MonkeyPatch, derived: str, printed: str, differs: str | None
) -> None:
    text = csv_rows(("smote", "none", "recall", "0.1"), p_holm=derived)
    monkeypatch.setattr(_evidence_figures, "main", fake(text))
    figure = with_p("+0.100000 [+0.100000, +0.100000]", printed)
    group = Group("E1", GROUP.anchor, GROUP.rows[:1])
    found = checked(register(figure, "unread"), root, (group,))
    problem = (
        f"E1 '`smote`: recall LR': smote:none recall reads p_holm={printed}, "
        f"r-2 derives p_holm={differs}"
    )
    assert found == ([] if differs is None else [problem])


def test_a_printed_p_holm_with_no_holm_column_is_reported(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = csv_rows(("smote", "none", "recall", "0.1"))
    without = "\n".join(line.rpartition(",")[0] for line in text.splitlines()) + "\n"
    monkeypatch.setattr(_evidence_figures, "main", fake(without))
    figure = with_p("+0.100000 [+0.100000, +0.100000]", "0.0123457")
    group = Group("E1", GROUP.anchor, GROUP.rows[:1])
    assert checked(register(figure, "unread"), root, (group,)) == [
        "reading r-2: paired's CSV cannot be read: KeyError('p_holm')"
    ]


@pytest.mark.parametrize(
    "prose",
    [
        "`p_holm=0.5` for recall",
        "`p_holm` 0.5 and 0.25",
        "`p_holm` .5",
        "`p_holm` = 0.5",
        "`p_holm` of 0.5",
        "`p_holm` is 0.5",
        "`p_holm` equals 0.9",
        "**`p_holm`** 0.5",
        "`p_holm=nan`",
        "(`p_holm` = `0.9`)",
        "(`p_holm`: `0.9`)",
        "(`p_holm` \u2248 0.9)",
    ],
)
def test_a_p_holm_printed_away_from_its_figure_is_reported(root: Path, prose: str) -> None:
    recall, hgb = figures(root)
    assert checked(register(recall, f"{hgb}; {prose}"), root) == [
        f"E1 '`smote`: recall LR': smote:none recall-hgb: {DETACHED}"
    ]
    group = Group("E1", GROUP.anchor, GROUP.rows[:1])
    assert checked(register(recall, f"{hgb}; {prose}"), root, (group,)) == []


def test_a_p_holm_outside_parentheses_is_detached(root: Path) -> None:
    recall, hgb = figures(root)
    recall_p, _ = p_holms(root)
    assert checked(register(f"{recall} `p_holm={recall_p}`", hgb), root) == [
        f"E1 '`smote`: recall LR': smote:none recall: {DETACHED}"
    ]


def test_a_p_holm_between_two_figures_is_detached_from_the_first(root: Path) -> None:
    recall, hgb = figures(root)
    recall_p, _ = p_holms(root)
    prose = "on every paired holdout of the run, each interval unadjusted"
    assert len(prose) > 40
    assert checked(register(f"{recall} {prose}, `p_holm` {recall_p}", hgb), root) == [
        f"E1 '`smote`: recall LR': smote:none recall: {DETACHED}"
    ]


def test_a_p_holm_before_the_first_figure_is_reported(root: Path) -> None:
    recall, hgb = figures(root)
    recall_p, _ = p_holms(root)
    assert checked(register(f"(`p_holm={recall_p}`) {recall}", hgb), root) == [
        (
            "E1 '`smote`: recall LR': a p_holm is printed before the first figure, "
            "so it is not compared"
        )
    ]


def test_a_detached_p_holm_leaves_the_groups_figures_compared(root: Path) -> None:
    recall, hgb = figures(root)
    flipped = "+" + recall[1:]
    assert counted(register(flipped, f"{hgb}; `p_holm` 0.5"), root) == (
        [
            f"E1 '`smote`: recall LR': smote:none recall-hgb: {DETACHED}",
            (
                f"E1 '`smote`: recall LR': smote:none recall reads {spaced(flipped)}, "
                f"r-2 derives {spaced(recall)}"
            ),
        ],
        2,
    )


def test_the_next_groups_p_holm_is_not_detached_from_this_group(root: Path) -> None:
    recall, hgb = figures(root)
    _, hgb_p = p_holms(root)
    groups = (
        Group("E1", GROUP.anchor, GROUP.rows[:1]),
        Group("E1", "HGB", GROUP.rows[1:]),
    )
    assert counted(register(recall, with_p(hgb, hgb_p)), root, groups) == ([], 2)


def test_prose_that_bounds_every_p_holm_is_not_a_printed_value(root: Path) -> None:
    recall, hgb = figures(root)
    prose = "every other `p_holm` above 0.05 (`rg -o 'p_holm=\\S+' runs/r-2/paired.log`)"
    assert checked(register(recall, f"{hgb}; {prose}"), root) == []


@pytest.mark.parametrize(
    "prose",
    [
        "every other `p_holm` above 0.05",
        "`p_holm=\\S+`",
        "`p_holm` <0.05",
        "`p_holm` < 0.05",
        "`p_holm<0.05`",
        "`p_holm < 0.05`",
        "`p_holm` > 0.05",
        "`p_holm>0.05`",
        "`p_holm`, 5 contrasts",
        "`p_holm` (5 contrasts)",
        "adjusted p 0.0236",
    ],
)
def test_prose_that_prints_no_p_holm_value_passes(root: Path, prose: str) -> None:
    recall, hgb = figures(root)
    assert checked(register(f"{prose}: {recall}", f"{hgb}; {prose}"), root) == []


@pytest.mark.parametrize("expected", [None, 1])
def test_a_group_with_its_expected_attached_p_holms_passes(
    root: Path, expected: int | None
) -> None:
    recall, hgb = figures(root)
    _, hgb_p = p_holms(root)
    group = GROUP._replace(attached=expected)
    assert checked(register(recall, with_p(hgb, hgb_p)), root, (group,)) == []


def test_an_unlisted_figures_p_holm_is_not_counted_as_attached(root: Path) -> None:
    recall, hgb = figures(root)
    _, hgb_p = p_holms(root)
    group = GROUP._replace(rows=GROUP.rows[:1], attached=0)
    assert checked(register(recall, with_p(hgb, hgb_p)), root, (group,)) == []


@pytest.mark.parametrize("expected", [0, 2])
def test_another_count_of_attached_p_holms_is_reported(root: Path, expected: int) -> None:
    recall, hgb = figures(root)
    _, hgb_p = p_holms(root)
    group = GROUP._replace(attached=expected)
    assert counted(register(recall, with_p(hgb, hgb_p)), root, (group,)) == (
        [
            (
                "E1 '`smote`: recall LR': 1 listed figure(s) print an attached p_holm, "
                f"{expected} expected"
            )
        ],
        2,
    )
