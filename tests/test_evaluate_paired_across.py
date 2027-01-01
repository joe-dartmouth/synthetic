"""`python -m bko.evaluate paired --against-run R --against-scores S`: a pair across two files.

ADR `research/paired-contrast-reading` records the reading; `bko.evaluate.paired_across` holds
the across form, and `bko.evaluate.beside.pairable` the rule that pairs two files' holdouts.
"""

from __future__ import annotations

import dataclasses
import io
import logging
import re
import statistics
from fractions import Fraction
from pathlib import Path

import pytest

from bko.evaluate.__main__ import main
from bko.evaluate.context import Context
from bko.evaluate.criteria import corrected_interval
from bko.evaluate.dataset import Dataset
from bko.evaluate.experiment import Removal
from bko.evaluate.holm import holm
from bko.evaluate.named_run import NamedRun
from bko.evaluate.paired import two_sided_p
from bko.evaluate.scores import HELD_OUT_ARM, Measure, Scope, Score, Source
from bko.gaps.quota import QuotaRule
from tests._guided_fixtures import YOUNG_SICK
from tests.test_evaluate_compare import write
from tests.test_evaluate_paired import FOUR, RATIO, frame, held, series


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

OURS = {"bko": [0.5, 0.6, 0.55, 0.7], "none": [0.4, 0.45, 0.5, 0.4]}
"""The run's arms' recall by holdout 0 to 3."""

THEIRS = {
    "bko": [0.45, 0.5, 0.6, 0.5],
    "smote": [0.4, 0.4, 0.4, 0.4],
}
"""The other file's arms' recall by holdout 0 to 3."""


def scores_file(tmp_path: Path, name: str, values: dict, extra: tuple[Score, ...] = ()) -> Path:
    return write(tmp_path, name, [*held(FOUR.holdout_seeds), *series(values), *extra])


def run(argv: list[str], caplog, *, other=FOUR, dataset=Dataset.UCI) -> tuple[int, str]:
    """`main`'s exit code and output for `argv`, `e1` and `c` being `FOUR`, `other` the run `b`."""
    out = io.StringIO()
    context = Context(
        experiment=FOUR, runs={"b": NamedRun(other, dataset=dataset), "c": NamedRun(FOUR)}
    )
    caplog.clear()
    with caplog.at_level(logging.INFO):
        code = main(argv, context=context, out=out)
    return code, out.getvalue()


def across(
    ours: Path, theirs: Path, pair: str = "bko:bko", *extra: str, against: str = "b"
) -> list[str]:
    return [
        "paired",
        str(ours),
        "--pair",
        pair,
        "--measure",
        "recall",
        "--scope",
        "all",
        "--against-run",
        against,
        "--against-scores",
        str(theirs),
        *extra,
    ]


def save(tmp_path: Path, name: str, out: str, caplog) -> Path:
    """Write a reading's CSV and its log, from `caplog`, into the folder `name`."""
    folder = tmp_path / name
    folder.mkdir()
    (folder / "paired.csv").write_text(out, encoding="utf-8")
    (folder / "paired.log").write_text("\n".join(caplog.messages) + "\n", encoding="utf-8")
    return folder / "paired.csv"


def counts_line(caplog) -> str:
    [line] = [m for m in caplog.messages if m.startswith("paired across copies_excluded=")]
    return line


def bko_mean(holdouts: tuple[int, ...]) -> float:
    """The mean of `bko` less `bko`, the run's file less the other's, over `holdouts`."""
    return statistics.fmean(OURS["bko"][h] - THEIRS["bko"][h] for h in holdouts)


def fingerprints(values: tuple[float, ...]) -> tuple[Score, ...]:
    """Each holdout's flagged-cells fingerprint, holdout 0, 1, ..."""
    return tuple(
        Score(h, HELD_OUT_ARM, Source.HELD_OUT, Measure.FLAGGED_FINGERPRINT, Scope.ALL, value)
        for h, value in enumerate(values)
    )


def test_one_file_read_across_itself_writes_the_in_file_reading(tmp_path, caplog):
    path = scores_file(tmp_path, "scores.csv", OURS)
    argv = ["paired", str(path), "--pair", "bko:none", "--measure", "recall", "--scope", "all"]
    code, inside = run(argv, caplog)
    assert code == 0
    code, out = run(across(path, path, "bko:none"), caplog)
    assert code == 0
    assert out == inside
    assert " shared=4 paired=4 excluded=0 copied=0 mismatched=0 " in counts_line(caplog)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_pair_reads_its_arm_from_each_file_over_the_paired_holdouts(tmp_path, caplog):
    mismatched = Score(3, HELD_OUT_ARM, Source.HELD_OUT, Measure.DCR_P5, Scope.ALL, 0.1)
    ours = scores_file(tmp_path, "ours.csv", OURS, fingerprints((7, 7, 7, 7)))
    theirs = scores_file(tmp_path, "theirs.csv", THEIRS, (mismatched, *fingerprints((7, 7, 7, 9))))
    code, out = run(across(ours, theirs), caplog)
    assert code == 0
    contrast = [a - b for a, b in zip(OURS["bko"][:3], THEIRS["bko"][:3], strict=True)]
    interval = corrected_interval(contrast, ratio=RATIO, confidence=0.95, family=1)
    [row] = frame(out).to_dict("records")
    assert (row["arm"], row["against"], row["holdouts"], row["undefined"]) == ("bko", "bko", 3, 0)
    assert (row["mean"], row["low"], row["high"]) == pytest.approx(
        (interval.mean, interval.low, interval.high)
    )
    assert row["p"] == pytest.approx(two_sided_p(contrast, ratio=RATIO))
    assert row["p_holm"] == pytest.approx(row["p"])
    line = counts_line(caplog)
    assert " shared=4 paired=3 excluded=1 copied=0 mismatched=1 " in line
    assert f"path={theirs} " in line
    assert " run=b " in line
    flagged = [m for m in caplog.messages if m.startswith("paired across flagged ")]
    assert flagged == ["paired across flagged holdout=3 ours=7 theirs=9"]
    [run_line] = [m for m in caplog.messages if m.startswith("paired run=")]
    assert " input=scores-across " in run_line
    assert " holdouts=3 " in run_line
    [warned] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warned.startswith("paired across excluded=1 shared=4 paired=3:")


def test_a_copied_holdout_is_left_out_and_counted(tmp_path, caplog):
    copy = Score(0, "bko", Source.ADDED, Measure.TEST_COPIES, Scope.ALL, 1.0)
    ours = scores_file(tmp_path, "ours.csv", OURS, (copy,))
    theirs = scores_file(tmp_path, "theirs.csv", THEIRS)
    code, out = run(across(ours, theirs), caplog)
    assert code == 0
    [row] = frame(out).to_dict("records")
    assert (row["holdouts"], row["undefined"]) == (3, 0)
    assert row["mean"] == pytest.approx(bko_mean((1, 2, 3)))
    assert " paired=3 excluded=1 copied=1 mismatched=0 " in counts_line(caplog)


def test_a_run_that_drops_copies_excludes_a_copied_holdout_both_files_kept(tmp_path, caplog):
    assert FOUR.decontaminate
    kept = Score(0, HELD_OUT_ARM, Source.HELD_OUT, Measure.COPIES_KEPT, Scope.ALL, 1.0)
    copy = Score(0, "bko", Source.ADDED, Measure.TEST_COPIES, Scope.ALL, 1.0)
    ours = scores_file(tmp_path, "ours.csv", OURS, (kept, copy))
    theirs = scores_file(tmp_path, "theirs.csv", THEIRS, (kept,))
    code, out = run(across(ours, theirs), caplog)
    assert code == 0
    [row] = frame(out).to_dict("records")
    assert row["mean"] == pytest.approx(bko_mean((1, 2, 3)))
    assert " paired=3 excluded=1 copied=1 mismatched=0 " in counts_line(caplog)


def test_a_run_that_keeps_copies_pairs_a_copied_holdout_both_files_kept(tmp_path, caplog):
    keeps = dataclasses.replace(FOUR, decontaminate=False)
    kept = tuple(
        Score(h, HELD_OUT_ARM, Source.HELD_OUT, Measure.COPIES_KEPT, Scope.ALL, 1.0)
        for h in FOUR.holdout_seeds
    )
    copy = Score(0, "bko", Source.ADDED, Measure.TEST_COPIES, Scope.ALL, 1.0)
    ours = scores_file(tmp_path, "ours.csv", OURS, (*kept, copy))
    theirs = scores_file(tmp_path, "theirs.csv", THEIRS, kept)
    out = io.StringIO()
    context = Context(experiment=keeps, runs={"b": NamedRun(keeps)})
    with caplog.at_level(logging.INFO):
        assert main(across(ours, theirs), context=context, out=out) == 0
    [row] = frame(out.getvalue()).to_dict("records")
    assert (row["holdouts"], row["undefined"]) == (4, 0)
    assert row["mean"] == pytest.approx(bko_mean((0, 1, 2, 3)))
    assert " paired=4 excluded=0 copied=0 mismatched=0 " in counts_line(caplog)


def test_a_blank_value_on_a_paired_holdout_is_counted_undefined(tmp_path, caplog):
    ours = scores_file(tmp_path, "ours.csv", {**OURS, "bko": [0.5, None, 0.55, 0.7]})
    theirs = scores_file(tmp_path, "theirs.csv", THEIRS)
    code, out = run(across(ours, theirs), caplog)
    assert code == 0
    [row] = frame(out).to_dict("records")
    assert (row["holdouts"], row["undefined"]) == (3, 1)


def test_holm_with_joins_another_reading(tmp_path, caplog):
    ours = scores_file(tmp_path, "ours.csv", OURS)
    theirs = scores_file(tmp_path, "theirs.csv", THEIRS)
    argv = ["paired", str(ours), "--pair", "bko:none", "--measure", "recall", "--scope", "all"]
    code, out = run(argv, caplog)
    assert code == 0
    first = save(tmp_path, "first", out, caplog)
    code, out = run(across(ours, theirs, "bko:bko", "--holm-with", str(first)), caplog)
    assert code == 0
    assert next(m for m in caplog.messages if m.startswith("paired arm=")).endswith(" family=2")


def test_an_across_reading_joins_an_in_file_reading_of_the_same_pair(tmp_path, caplog):
    path = scores_file(tmp_path, "scores.csv", OURS)
    argv = ["paired", str(path), "--pair", "bko:none", "--measure", "recall", "--scope", "all"]
    code, out = run(argv, caplog)
    assert code == 0
    inside = save(tmp_path, "inside", out, caplog)
    code, out = run(across(path, path, "bko:none", "--holm-with", str(inside)), caplog)
    assert code == 0
    assert next(m for m in caplog.messages if m.startswith("paired arm=")).endswith(" family=2")


def test_across_readings_against_two_runs_join(tmp_path, caplog):
    ours = scores_file(tmp_path, "ours.csv", OURS)
    theirs = scores_file(tmp_path, "theirs.csv", THEIRS)
    code, out = run(across(ours, theirs), caplog)
    assert code == 0
    first_p = frame(out)["p"][0]
    first = save(tmp_path, "first", out, caplog)
    assert caplog.messages[-1].endswith(" against=b")
    code, out = run(across(ours, theirs, "bko:bko", "--holm-with", str(first), against="c"), caplog)
    assert code == 0
    [row] = frame(out).to_dict("records")
    assert row["p_holm"] == pytest.approx(holm([row["p"], first_p])[0])
    assert row["p_holm"] > row["p"]
    assert re.search(
        r"paired holm-with path=\S+ sha256=\S+ run=e1 defined=1 against=b$",
        caplog.text,
        re.MULTILINE,
    )
    assert caplog.messages[-1].endswith(" family=2 undefined=0 against=c")


def test_one_across_reading_read_twice_exits_two(tmp_path, caplog):
    ours = scores_file(tmp_path, "ours.csv", OURS)
    theirs = scores_file(tmp_path, "theirs.csv", THEIRS)
    code, out = run(across(ours, theirs), caplog)
    assert code == 0
    first = save(tmp_path, "first", out, caplog)
    code, out = run(across(ours, theirs, "bko:bko", "--holm-with", str(first)), caplog)
    assert (code, out) == (2, "")
    assert "read twice" in caplog.messages[-1]
    assert "against run b" in caplog.messages[-1]


def test_a_replica_reading_pairs_its_replica_series(tmp_path, caplog):
    def replica(values: dict[str, list[float]]) -> list[Score]:
        return [
            Score(h, arm, Source.REPLICA, Measure.RECALL, Scope.ALL, value)
            for arm, by_holdout in values.items()
            for h, value in enumerate(by_holdout)
        ]

    holdouts = held(FOUR.holdout_seeds)
    ours = write(tmp_path, "ours.csv", [*holdouts, *replica(OURS)])
    theirs = write(tmp_path, "theirs.csv", [*holdouts, *replica(THEIRS)])
    code, out = run(across(ours, theirs, "bko:bko", "--source", "replica"), caplog)
    assert code == 0
    [row] = frame(out).to_dict("records")
    assert (row["source"], row["holdouts"], row["undefined"]) == ("replica", 4, 0)


def test_an_unknown_against_run_exits_two(tmp_path, caplog):
    path = scores_file(tmp_path, "scores.csv", OURS)
    code, out = run(across(path, path, against="nope"), caplog)
    assert (code, out) == (2, "")
    assert "'nope'" in caplog.messages[-1]


@pytest.mark.parametrize("flag", ["--against-run", "--against-scores"])
def test_one_flag_without_the_other_exits_two(tmp_path, caplog, flag):
    path = scores_file(tmp_path, "scores.csv", OURS)
    argv = across(path, path)
    index = argv.index(flag)
    del argv[index : index + 2]
    code, out = run(argv, caplog)
    assert (code, out) == (2, "")
    assert "--against-run and --against-scores" in caplog.messages[-1]


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({"removal": Removal(YOUNG_SICK, 0.5)}, "removal"),
        ({"training_fraction": Fraction(1, 2)}, "training_fraction"),
        ({"cutoff": 0.4}, "cutoff"),
        ({"quota_rule": QuotaRule.EXPECTED}, "quota_rule"),
        ({"decontaminate": False}, "decontaminate"),
    ],
    ids=["removal", "training-fraction", "cutoff", "quota-rule", "decontaminate"],
)
def test_a_run_of_another_configuration_exits_two(tmp_path, caplog, change, named):
    path = scores_file(tmp_path, "scores.csv", OURS)
    code, out = run(across(path, path), caplog, other=dataclasses.replace(FOUR, **change))
    assert (code, out) == (2, "")
    assert named in caplog.messages[-1]


def test_a_run_of_another_frame_exits_two(tmp_path, caplog):
    path = scores_file(tmp_path, "scores.csv", OURS)
    code, out = run(across(path, path), caplog, dataset=Dataset.SYNTHEA)
    assert (code, out) == (2, "")
    assert "frame" in caplog.messages[-1]


def test_fewer_than_two_paired_holdouts_exit_two(tmp_path, caplog):
    off = tuple(
        Score(h, HELD_OUT_ARM, Source.HELD_OUT, Measure.DCR_P5, Scope.ALL, 0.1) for h in (0, 1, 2)
    )
    ours = scores_file(tmp_path, "ours.csv", OURS)
    theirs = scores_file(tmp_path, "theirs.csv", THEIRS, off)
    code, out = run(across(ours, theirs), caplog)
    assert (code, out) == (2, "")
    assert "2 or more paired holdouts" in caplog.messages[-1]
    assert " paired=1 " in counts_line(caplog)


@pytest.mark.parametrize(
    ("pair", "named"), [("smote:bko", "'smote'"), ("bko:none", "'none'")], ids=["arm", "against"]
)
def test_an_arm_its_file_lacks_exits_two(tmp_path, caplog, pair, named):
    ours = scores_file(tmp_path, "ours.csv", OURS)
    theirs = scores_file(tmp_path, "theirs.csv", THEIRS)
    code, out = run(across(ours, theirs, pair), caplog)
    assert (code, out) == (2, "")
    assert named in caplog.messages[-1]


def test_a_file_of_other_holdouts_exits_two(tmp_path, caplog):
    ours = scores_file(tmp_path, "ours.csv", OURS)
    theirs = write(tmp_path, "theirs.csv", [*held((0, 1, 2)), *series({"bko": [0.4, 0.5, 0.6]})])
    code, out = run(across(ours, theirs), caplog)
    assert (code, out) == (2, "")
    assert "'b'" in caplog.messages[-1]


@pytest.mark.parametrize(
    "form",
    [
        ["--kind", "empty-cell"],
        ["--fidelity", "column-shapes"],
        ["--measure", "recall", "--scope", "all", "--ratio-from", "x.csv"],
    ],
    ids=["kind", "fidelity", "ratio-from"],
)
def test_the_counts_and_truth_forms_exit_two(tmp_path, caplog, form):
    path = scores_file(tmp_path, "scores.csv", OURS)
    argv = [
        "paired",
        str(path),
        "--pair",
        "bko:none",
        *form,
        "--against-run",
        "b",
        "--against-scores",
        str(path),
    ]
    code, out = run(argv, caplog)
    assert (code, out) == (2, "")
    assert "--against-scores reads scores" in caplog.messages[-1]
