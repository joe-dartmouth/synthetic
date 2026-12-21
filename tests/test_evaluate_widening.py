"""Tests for `python -m bko.evaluate widening`: the drop rule `drops`, the fill marks of
`bko.evaluate.widening_fill` and the reading and its command."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import logging
import math
import re
import shutil
from collections.abc import Callable, Hashable, Mapping
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from bko.baselines.records import Baseline, keep, number, unit_weights
from bko.evaluate import widening as widening_module
from bko.evaluate.__main__ import main
from bko.evaluate.context import Context
from bko.evaluate.direct_arms import TREE_ARM
from bko.evaluate.errors import EvaluationError
from bko.evaluate.experiment import DIRECT_ARM, flagged
from bko.evaluate.named_runs import NamedRun
from bko.evaluate.privacy import distances
from bko.evaluate.run_folder import Folder
from bko.evaluate.run_scores import _arm_scores
from bko.evaluate.scores import Measure, Scope, Score, Source, parse, render
from bko.evaluate.widening import drops, widening
from bko.evaluate.widening_fill import Family, Marked, family, masks
from bko.ontology.schema import Codes, FieldMapping
from tests._datasets_fixtures import archive, cleveland_line, pin
from tests._gaps_fixtures import STENOSIS
from tests._generate_fixtures import SIZES
from tests._ontology_fixtures import RoutingOpener
from tests.test_evaluate_direct import SMALL_G2, g2_context
from tests.test_evaluate_trace import _scored, never


N = 40
WIDENED = {3, 11, 20}
K = 5


def test_drop_counts_are_k_in_both_families() -> None:
    for widened in (set(), {3}, WIDENED, {1, 2, 3, 4, 5}):
        form, placebo = drops(N, widened, K, seed=1, label="widening:a")
        assert len(form) == K
        assert len(placebo) == K


def test_the_smaller_family_makes_up_its_count_from_unwidened_records() -> None:
    form, _ = drops(N, WIDENED, K, seed=1, label="widening:a")
    pool = [i for i in range(N) if i not in WIDENED]
    expected = {
        pool[i] for i in keep(K - len(WIDENED), len(pool), seed=1, label="widening:a:make-up")
    }
    assert form == frozenset(WIDENED | expected)


def test_no_widened_record_survives_the_unwidened_form() -> None:
    form, _ = drops(N, WIDENED, K, seed=1, label="widening:a")
    assert form >= WIDENED


def test_the_placebo_drops_k_unwidened_records() -> None:
    form, placebo = drops(N, WIDENED, K, seed=1, label="widening:a")
    pool = [i for i in range(N) if i not in WIDENED]
    expected = {pool[i] for i in keep(K, len(pool), seed=1, label="widening:a:placebo")}
    assert placebo == frozenset(expected)
    assert not placebo & WIDENED
    assert placebo != form


def test_the_choice_is_seeded_by_the_holdout() -> None:
    first = drops(N, WIDENED, K, seed=1, label="widening:a")
    assert drops(N, WIDENED, K, seed=1, label="widening:a") == first
    other = drops(N, WIDENED, K, seed=1, label="widening:b")
    assert other[0] != first[0]
    assert other[1] != first[1]


def test_a_fill_with_no_widened_record_is_returned_whole() -> None:
    assert drops(N, set(), 0, seed=1, label="widening:a") == (frozenset(), frozenset())


def test_a_short_pool_is_refused() -> None:
    with pytest.raises(EvaluationError):
        drops(6, {0}, 7, seed=1, label="widening:a")
    with pytest.raises(EvaluationError):
        drops(6, {0, 1}, 5, seed=1, label="widening:a")


def test_the_fixture_case_is_pinned_by_hand() -> None:
    assert drops(N, WIDENED, K, seed=1, label="widening:a") == (
        frozenset({3, 7, 11, 20, 31}),
        frozenset({0, 7, 9, 28, 38}),
    )


def test_the_choice_varies_with_the_seed_and_is_pinned_for_a_tiny_fill() -> None:
    assert drops(8, {0}, 3, seed=1, label="widening:t") == (
        frozenset({0, 4, 7}),
        frozenset({1, 6, 7}),
    )
    for seed in (1, 2, 3):
        assert drops(8, {0}, 3, seed=seed, label="widening:t") == drops(
            8, {0}, 3, seed=seed, label="widening:t"
        )
    first = drops(N, WIDENED, K, seed=1, label="widening:a")
    second = drops(N, WIDENED, K, seed=2, label="widening:a")
    assert first[0] != second[0]
    assert first[1] != second[1]


@pytest.mark.parametrize(("n", "widened"), [(10, {50}), (10, {-1}), (-1, set())])
def test_a_widened_index_outside_the_fill_or_a_negative_size_is_refused(
    n: int, widened: set[int]
) -> None:
    with pytest.raises(EvaluationError, match=r"outside|negative"):
        drops(n, widened, 1, seed=1, label="widening:a")


def test_a_family_that_widens_more_than_k_is_refused() -> None:
    with pytest.raises(EvaluationError):
        drops(N, {1, 2, 3}, 2, seed=1, label="widening:a")


# The reading and its command.

ROWS_RUN: Final = (
    FieldMapping(
        when=(Codes("cp", frozenset({1})),),
        concept="HP:9000003",
        label="Angina pectoris",
        source="uci-heart-disease",
        limits="test",
    ),
    FieldMapping(
        when=(Codes("exang", frozenset({1})),),
        concept="HP:9000003",
        label="Angina pectoris",
        source="uci-heart-disease",
        limits="test",
    ),
    FieldMapping(
        when=(Codes("cp", frozenset({1, 2, 3})),),
        concept="HP:9000002",
        label="Chest pain",
        source="uci-heart-disease",
        limits="test",
    ),
    STENOSIS,
)
"""Angina read from `cp` or `exang` and chest pain from `cp`: one `cp`+`exang` block whose two
concepts the label-1 records show together or not at all, so a single one widens."""

ROWS_AGAINST: Final = (ROWS_RUN[0], STENOSIS)
"""Angina from `cp` alone: a block of one field, which never widens."""


def _cp_exang(num: int, index: int) -> tuple[str, str]:
    """Label 1 shows both concepts or neither; label 0 every pattern but neither."""
    if num:
        return ("1.0", "1.0") if index % 2 else ("4.0", "0.0")
    return (("2.0", "0.0"), ("3.0", "0.0"), ("4.0", "1.0"), ("1.0", "0.0"))[index % 4]


BODY: Final = archive(
    "\n".join(
        cleveland_line(
            age=age + index % 7,
            sex=sex,
            num=num,
            cp=_cp_exang(num, index)[0],
            exang=_cp_exang(num, index)[1],
            trestbps=f"{110 + 3 * index}.0",
            chol=f"{200 + 7 * index}.0",
            thalach=f"{120 + 5 * index}.0",
        )
        for (age, sex, num), size in {**SIZES, (40, 0, 1): 5}.items()
        for index in range(size)
    )
    + "\n"
)

W: Final = dataclasses.replace(
    SMALL_G2, holdout_seeds=(0, 1, 2, 3), decontaminate=False, replica_arms=()
)
"""`g2`'s `none` and `bko-direct` on four holdouts, with copies kept."""


def _context(rows: tuple[FieldMapping, ...] = ROWS_RUN) -> Context:
    """`BODY` under `rows`, with `w` and `h` registered as two families of `W`."""
    ctx, _ = g2_context()
    uci = pin(BODY)
    opener = ctx.open_url
    assert isinstance(opener, RoutingOpener)
    runs = {
        "w": NamedRun(W),
        "h": NamedRun(W),
        "n": NamedRun(dataclasses.replace(W, arms=("none",), candidate="none", comparators=())),
        "d": NamedRun(dataclasses.replace(W, decontaminate=True)),
        "wa": NamedRun(dataclasses.replace(W, holdout_seeds=(0, 1))),
        "wb": NamedRun(dataclasses.replace(W, holdout_seeds=(2, 3))),
        "x": NamedRun(dataclasses.replace(W, budget=W.budget + 1)),
        "t": NamedRun(dataclasses.replace(W, arms=(*W.arms, TREE_ARM))),
    }
    return dataclasses.replace(
        ctx,
        uci=uci,
        field_rows=rows,
        open_url=RoutingOpener({**opener.bodies, uci.url: BODY}),
        runs=runs,
        send=never,
    )


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> Path:
    """`w`, `h` and `w`'s slices under `ROWS_RUN`; `hand` and `whand` under `ROWS_AGAINST`."""
    base = tmp_path_factory.mktemp("widening")
    for name, run, rows in (
        ("w", "w", ROWS_RUN),
        ("h", "h", ROWS_RUN),
        ("hand", "h", ROWS_AGAINST),
        ("whand", "w", ROWS_AGAINST),
        ("wa", "wa", ROWS_RUN),
        ("wb", "wb", ROWS_RUN),
    ):
        folder = base / name
        argv = ["score", run, "--candidates", str(folder / "holdout-candidates.jsonl")]
        _scored(folder, _context(rows), [*argv, "--data-dir", str(base / "data")])
    return base


def _family(world: Path, name: str, folder: str, rows: tuple[FieldMapping, ...]) -> Family:
    return family(name, [world / folder], _context(rows), world / "data")


def _main(world: Path, *args: str) -> tuple[int, str]:
    out = io.StringIO()
    argv = ["widening", *args, "--data-dir", str(world / "data")]
    return main(argv, context=_context(), out=out), out.getvalue()


def _lines(caplog: pytest.LogCaptureFixture, side: str) -> dict[int, dict[str, str]]:
    found = {}
    for message in caplog.messages:
        if message.startswith("widening holdout=") and f" side={side} " in message:
            fields = dict(part.split("=", 1) for part in message.split()[1:])
            found[int(fields["holdout"])] = fields
    return found


def _shown(row: Mapping[Hashable, object]) -> tuple[bool, bool]:
    """A row's angina and chest pain under `ROWS_RUN`."""
    return (row["cp"] == 1 or row["exang"] == 1, row["cp"] in {1, 2, 3})


def test_each_fill_is_split_at_its_widened_records(world, caplog):
    caplog.set_level(logging.INFO)
    run = _family(world, "w", "w", ROWS_RUN)
    against = _family(world, "h", "hand", ROWS_AGAINST)
    for holdout in W.holdout_seeds:
        marked = masks(run, run.folders[0], holdout)
        train = marked.ready.ablated.train
        frame = run.data.frame
        shown = {
            (label, _shown(row))
            for label, row in zip(train[frame.label], train.to_dict("records"), strict=True)
        }
        oracle = [
            (row[frame.label], _shown(row)) not in shown for row in marked.rows.to_dict("records")
        ]
        assert [bool(steps) for steps in marked.steps] == oracle
        assert 0 < sum(oracle) < len(oracle)
        assert not any(masks(against, against.folders[0], holdout).steps)
    text = widening(run, against)
    ours, theirs = _lines(caplog, "run"), _lines(caplog, "against")
    scores = parse(text)
    for holdout in W.holdout_seeds:
        k = int(ours[holdout]["widened"])
        assert ours[holdout]["count"] == theirs[holdout]["count"] == str(k)
        assert (ours[holdout]["made_up"], theirs[holdout]["made_up"]) == ("0", str(k))
        assert theirs[holdout]["widened"] == "0"
        steps = masks(run, run.folders[0], holdout).steps
        assert ours[holdout]["either"] == str(sum("either" in s for s in steps))
        assert ours[holdout]["nearest"] == str(sum("nearest" in s for s in steps))
        assert ours[holdout]["placebo"] == theirs[holdout]["placebo"] == str(k)
        assert (theirs[holdout]["either"], theirs[holdout]["nearest"]) == ("0", "0")
        n = int(ours[holdout]["rows"])
        rows = {
            s.arm: s.value
            for s in scores
            if (s.holdout, s.source, s.measure) == (holdout, Source.ADDED, Measure.ROWS)
        }
        assert rows == {
            "run-full": n,
            "run-unwidened": n - k,
            "run-placebo": n - k,
            "against-full": n,
            "against-unwidened": n - k,
            "against-placebo": n - k,
        }
        marked = masks(run, run.folders[0], holdout)
        kept = marked.rows.loc[[not steps for steps in marked.steps]]
        expected = distances(kept, marked.ready.ablated.train, frame=run.data.frame)
        found = {
            s.measure: s.value
            for s in scores
            if (s.holdout, s.arm, s.source) == (holdout, "run-unwidened", Source.ADDED)
        }
        assert {m: found[m] for m in expected} == expected


def test_the_against_mask_is_its_own_redraws(world):
    run = _family(world, "w", "w", ROWS_RUN)
    against = _family(world, "h", "hand", ROWS_AGAINST)
    text = widening(run, against)
    scores = parse(text)
    for holdout in W.holdout_seeds:
        marked = masks(against, against.folders[0], holdout)
        k = sum(bool(steps) for steps in masks(run, run.folders[0], holdout).steps)
        form, _ = drops(
            len(marked.rows), set(), k, seed=holdout, label="widening:uci-heart-disease"
        )
        kept = marked.rows.drop(marked.rows.index[sorted(form)])
        expected = distances(kept, marked.ready.ablated.train, frame=against.data.frame)
        found = {
            s.measure: s.value
            for s in scores
            if (s.holdout, s.arm, s.source) == (holdout, "against-unwidened", Source.ADDED)
        }
        assert {m: found[m] for m in expected} == expected


def test_a_family_that_widens_more_than_the_run_is_refused_before_any_form(world, caplog):
    caplog.set_level(logging.INFO)
    run = _family(world, "h", "hand", ROWS_AGAINST)
    against = _family(world, "w", "w", ROWS_RUN)
    with pytest.raises(EvaluationError, match=r"holdout 0's against fill widens \d+ records"):
        widening(run, against)
    assert not any(m.startswith("widening holdout=") for m in caplog.messages)


def test_the_reading_covers_the_regression_and_the_boosting_model(world):
    run = _family(world, "w", "w", ROWS_RUN)
    against = _family(world, "h", "hand", ROWS_AGAINST)
    scores = parse(widening(run, against))
    for holdout in W.holdout_seeds:
        marked = masks(run, run.folders[0], holdout)
        ready = marked.ready
        experiment, frame = run.experiment, run.data.frame
        kept = number(marked.rows.loc[[not steps for steps in marked.steps]])
        expected = _arm_scores(
            holdout,
            "run-unwidened",
            Baseline(kept, unit_weights(ready.ablated.train), {}),
            ready.ablated,
            ready.ablated.test,
            flagged(ready.ablated.train, experiment, axes=frame.cell_axes),
            run.models,
            frame,
            experiment.cutoff,
            False,
            kept=ready.kept,
        )
        augmented = [s for s in expected if s.source is Source.AUGMENTED]
        found = [
            s
            for s in scores
            if (s.holdout, s.arm, s.source) == (holdout, "run-unwidened", Source.AUGMENTED)
        ]
        assert render(found) == render(augmented)
        full = {
            s.measure: s.value
            for s in scores
            if (s.holdout, s.arm, s.source) == (holdout, "run-full", Source.AUGMENTED)
        }
        for suffix in ("", "-hgb"):
            measures = [s for s in augmented if s.measure.value.endswith(f"recall{suffix}")]
            assert measures, f"no recall{suffix}"
        moved = {s.measure for s in augmented if not _same(full[s.measure], s.value)}
        assert {Measure("auc-pr"), Measure("precision"), Measure("precision-hgb")} <= moved


def _same(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


def test_the_full_form_reproduces_the_folders_scores(world, caplog):
    caplog.set_level(logging.INFO)
    code, out = _main(
        world,
        "w",
        "--against",
        "h",
        "--folder",
        str(world / "w"),
        "--against-folder",
        str(world / "h"),
    )
    assert code == 0, caplog.text
    scores = parse(out)
    for side, folder in (("run", "w"), ("against", "h")):
        stored = parse((world / folder / "scores.csv").read_text(encoding="utf-8"))
        for holdout in W.holdout_seeds:
            mine = [
                dataclasses.replace(s, arm=DIRECT_ARM)
                for s in scores
                if (s.holdout, s.arm) == (holdout, f"{side}-full")
            ]
            theirs = [
                s
                for s in stored
                if (s.holdout, s.arm) == (holdout, DIRECT_ARM)
                and s.source in {Source.ADDED, Source.AUGMENTED}
            ]
            assert render(mine) == render(theirs)
    held = [s for s in scores if s.arm == "none"]
    assert [(s.source, s.measure, s.scope) for s in held] == [
        (Source.HELD_OUT, Measure.HELD_OUT_RATIO, Scope.ALL)
    ] * len(W.holdout_seeds)
    assert caplog.messages[0].startswith("versions ")
    assert caplog.messages[-1].startswith(f"widening rows={len(scores)} sha256=")


def _copy(world: Path, tmp_path: Path, name: str) -> Path:
    shutil.copytree(world / name, tmp_path / name)
    return tmp_path / name


def test_full_scores_that_differ_from_the_folders_exit_3(world, tmp_path, caplog):
    folder = _copy(world, tmp_path, "w")
    csv = folder / "scores.csv"
    lines = csv.read_text(encoding="utf-8").splitlines(keepends=True)
    (at,) = [
        i
        for i, line in enumerate(lines)
        if line.startswith(f"0,{DIRECT_ARM},augmented,recall,all,")
    ]
    lines[at] = f"0,{DIRECT_ARM},augmented,recall,all,0.123\n"
    text = "".join(lines)
    old = hashlib.sha256(csv.read_bytes()).hexdigest()
    csv.write_text(text, encoding="utf-8")
    new = hashlib.sha256(text.encode()).hexdigest()
    log = folder / "scores.log"
    log.write_text(log.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    code, out = _main(
        world, "w", "--against", "h", "--folder", str(folder), "--against-folder", str(world / "h")
    )
    assert (code, out) == (3, "")
    assert "full form" in caplog.text


def test_the_split_refuses_a_redraw_whose_digest_differs_from_the_arm_line(world, tmp_path, caplog):
    folder = _copy(world, tmp_path, "h")
    log = folder / "scores.log"
    text, count = re.subn(
        rf"(arm holdout=1 arm={DIRECT_ARM} attempt=\d+ seed=)\d+",
        r"\g<1>7",
        log.read_text(encoding="utf-8"),
    )
    assert count == 1
    log.write_text(text, encoding="utf-8")
    code, out = _main(
        world, "w", "--against", "h", "--folder", str(world / "w"), "--against-folder", str(folder)
    )
    assert (code, out) == (3, "")
    assert "re-drawn at seed 7 hashes to" in caplog.text


def test_the_output_is_read_by_paired(world, tmp_path):
    code, out = _main(
        world,
        "w",
        "--against",
        "h",
        "--folder",
        str(world / "w"),
        "--against-folder",
        str(world / "h"),
    )
    assert code == 0
    path = tmp_path / "widening.csv"
    path.write_text(out, encoding="utf-8")
    pairs = [
        f"{side}-{form}" for side in ("run", "against") for form in ("full", "unwidened", "placebo")
    ]
    argv = ["paired", "w", str(path), "--measure", "recall", "--scope", "all"]
    for form in ("full", "unwidened", "placebo"):
        argv += ["--pair", f"run-{form}:against-{form}"]
    found = io.StringIO()
    assert main(argv, context=_context(), out=found) == 0
    table = pd.read_csv(io.StringIO(found.getvalue()))
    assert set(table["arm"]) == {p for p in pairs if p.startswith("run-")}


def _paths(world: Path, run: str, against: str, ours: list[str], theirs: list[str]) -> list[str]:
    argv = [run, "--against", against]
    argv += [arg for name in ours for arg in ("--folder", str(world / name))]
    return argv + [arg for name in theirs for arg in ("--against-folder", str(world / name))]


@pytest.mark.parametrize(
    ("run", "ours", "theirs", "code", "message"),
    [
        ("w", ["w"], ["w"], 2, "given twice"),
        ("n", ["w"], ["h"], 2, "bko-direct"),
        ("d", ["w"], ["h"], 2, "decontaminate"),
        ("w", ["h"], ["w"], 3, "is run 'h'"),
        ("w", ["wa"], ["h"], 3, "are not run 'w'"),
        ("w", ["wa", "w"], ["h"], 3, "another folder's too"),
        ("x", ["w"], ["h"], 2, "differ outside their arms"),
        ("t", ["w"], ["h"], 2, TREE_ARM),
    ],
    ids=[
        "folder-twice",
        "no-direct-arm",
        "decontaminate",
        "folder-of-another-run",
        "missing-holdout",
        "overlapping-holdouts",
        "experiments-differ",
        "tree-arm-on-one-side",
    ],
)
def test_a_refused_input_writes_nothing(world, caplog, run, ours, theirs, code, message):
    assert _main(world, *_paths(world, run, "h", ours, theirs)) == (code, "")
    assert message in caplog.text


def test_a_run_read_from_its_slices_is_read_whole(world):
    whole = _main(world, *_paths(world, "w", "h", ["w"], ["h"]))
    assert whole[0] == 0
    assert _main(world, *_paths(world, "w", "h", ["wb", "wa"], ["h"])) == whole


def test_two_families_with_equal_frames_that_are_not_one_object_are_paired(world):
    run = _family(world, "w", "w", ROWS_RUN)
    against = _family(world, "h", "hand", ROWS_AGAINST)
    copied = dataclasses.replace(against.data, frame=dataclasses.replace(against.data.frame))
    assert copied.frame is not run.data.frame
    paired = dataclasses.replace(against, data=copied)
    assert widening(run, paired) == widening(run, against)
    other = dataclasses.replace(against.data.frame, name="uci-other")
    moved = dataclasses.replace(against, data=dataclasses.replace(against.data, frame=other))
    with pytest.raises(EvaluationError, match="score frames whose name differs"):
        widening(run, moved)


@pytest.mark.parametrize("change", ["fewer", "reordered"])
def test_two_families_whose_models_alone_differ_are_refused_naming_the_models(world, change):
    run = _family(world, "w", "w", ROWS_RUN)
    against = _family(world, "h", "hand", ROWS_AGAINST)
    assert widening_module._require(run, against) is None
    items = list(against.models.items())
    assert len(items) > 1
    models = dict(items[:-1]) if change == "fewer" else dict(reversed(items))
    with pytest.raises(EvaluationError, match="or their models differ"):
        widening(run, dataclasses.replace(against, models=models))


def _edit(folder: Path, name: str, edit: Callable[[str], str]) -> None:
    path = folder / name
    text = path.read_text(encoding="utf-8")
    changed = edit(text)
    assert changed != text
    path.write_text(changed, encoding="utf-8")


def _split_moved(text: str) -> str:
    return re.sub(r"(split seed=0 train=)(\d+)", lambda m: f"{m[1]}{int(m[2]) + 1}", text)


def _no_scores_line(text: str) -> str:
    return re.sub(r"^.* scores rows=\d+ sha256=\w+.*\n", "", text, flags=re.MULTILINE)


def _arm_sha(text: str) -> str:
    pattern = rf"(arm holdout=0 arm={DIRECT_ARM} attempt=\d+ seed=\d+ added=\d+ sha256=)\w+"
    return re.sub(pattern, lambda m: m[1] + "0" * 64, text)


@pytest.mark.parametrize(
    ("which", "edit", "message"),
    [
        ("theirs", ("scores.log", _split_moved), "split lines of"),
        ("both", ("scores.log", _split_moved), "split is not"),
        ("theirs", ("scores.log", _arm_sha), "rebuilt hashes to"),
        (
            "ours",
            ("scores.csv", lambda text: text + "0,none,held-out,rows,all,1.0\n"),
            "is not its scores line's",
        ),
        ("ours", ("scores.log", _no_scores_line), "holds no scores line"),
    ],
    ids=[
        "families-split-differ",
        "split-not-the-folders",
        "rebuilt-sha",
        "scores-csv-sha",
        "no-scores-line",
    ],
)
def test_a_folder_that_fails_a_check_exits_3_and_writes_nothing(
    world, tmp_path, caplog, which, edit, message
):
    ours, theirs = _copy(world, tmp_path, "w"), _copy(world, tmp_path, "h")
    for folder in {"ours": [ours], "theirs": [theirs], "both": [ours, theirs]}[which]:
        _edit(folder, *edit)
    argv = ["w", "--against", "h", "--folder", str(ours), "--against-folder", str(theirs)]
    assert _main(world, *argv) == (3, "")
    assert message in caplog.text


def _marking(rows: int, run: str) -> Callable[..., Marked]:
    """`masks`, with `rows` of the run `run`'s first rows marked widened."""
    real = widening_module.masks

    def marked(family: Family, folder: Folder, holdout: int) -> Marked:
        found = real(family, folder, holdout)
        if family.run != run:
            return found
        steps = tuple(
            frozenset({"either"}) if i < rows else steps for i, steps in enumerate(found.steps)
        )
        return dataclasses.replace(found, steps=steps)

    return marked


@pytest.mark.parametrize(
    ("rows", "run", "message"),
    [
        (27, "w", "holdout 0's run fill: widening:uci-heart-disease: 0 unwidened rows are fewer"),
        (20, "h", "holdout 0's against fill widens 2"),
    ],
    ids=["short-pool", "against-widens-more"],
)
def test_a_drop_the_fill_cannot_make_exits_2_and_writes_nothing(
    world, caplog, monkeypatch, rows, run, message
):
    monkeypatch.setattr(widening_module, "masks", _marking(rows, run))
    assert _main(world, *_paths(world, "w", "h", ["w"], ["h"])) == (2, "")
    assert message in caplog.text


def test_the_families_and_their_marks_compare_by_identity():
    assert Family.__eq__ is object.__eq__
    assert Marked.__eq__ is object.__eq__


def _form_rows(scores: list[Score], holdout: int, arm: str) -> str:
    return render(
        dataclasses.replace(s, arm="form") for s in scores if (s.holdout, s.arm) == (holdout, arm)
    )


def test_a_run_that_widens_nothing_scores_three_equal_forms(world, caplog):
    caplog.set_level(logging.INFO)
    run = _family(world, "w", "whand", ROWS_AGAINST)
    against = _family(world, "h", "hand", ROWS_AGAINST)
    scores = parse(widening(run, against))
    for holdout in W.holdout_seeds:
        for side in ("run", "against"):
            full = _form_rows(scores, holdout, f"{side}-full")
            assert full
            assert _form_rows(scores, holdout, f"{side}-unwidened") == full
            assert _form_rows(scores, holdout, f"{side}-placebo") == full
    for side in ("run", "against"):
        assert {line["count"] for line in _lines(caplog, side).values()} == {"0"}


def test_an_against_fill_that_widens_fewer_makes_up_the_rest(world, caplog, monkeypatch):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(widening_module, "masks", _marking(3, "h"))
    run = _family(world, "w", "w", ROWS_RUN)
    against = _family(world, "h", "hand", ROWS_AGAINST)
    scores = parse(widening(run, against))
    ours, theirs = _lines(caplog, "run"), _lines(caplog, "against")
    for holdout in W.holdout_seeds:
        k = int(ours[holdout]["widened"])
        assert k > 3
        assert (theirs[holdout]["widened"], theirs[holdout]["made_up"]) == ("3", str(k - 3))
        marked = widening_module.masks(against, against.folders[0], holdout)
        form, _ = drops(
            len(marked.rows), {0, 1, 2}, k, seed=holdout, label="widening:uci-heart-disease"
        )
        assert {0, 1, 2} <= form
        kept = marked.rows.drop(marked.rows.index[sorted(form)])
        expected = distances(kept, marked.ready.ablated.train, frame=against.data.frame)
        found = {
            s.measure: s.value
            for s in scores
            if (s.holdout, s.arm, s.source) == (holdout, "against-unwidened", Source.ADDED)
        }
        assert {m: found[m] for m in expected} == expected
