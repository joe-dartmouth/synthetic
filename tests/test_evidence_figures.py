"""Each Result figure of `docs/EVIDENCE.md` listed here equals what its run folder derives.

`runs/` is gitignored and present only on the machine that ran each run, so the gate skips this
and `--evidence` runs it (ADR `tooling/evidence-hash-check`, Decision 7). Each reading calls
`paired` in process with the argument list below, copied by hand from its entry's Runs row, and
writes nothing. A `p_holm` printed after a listed figure is compared too. A figure not listed here
is not checked.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests._evidence_figures import Group, Reading, check


pytestmark = [pytest.mark.evidence, pytest.mark.integration]

ROOT = Path(__file__).resolve().parents[1]

CONTROLS = ("label-bootstrap", "bko-nomap", "prior-shift")
"""E13's controls, in its readings' pair order."""

E13_6 = Reading(
    "e13-6",
    (
        "paired",
        "e13-controls",
        "runs/e13-3/scores.csv",
        "--pair",
        "bko-direct:label-bootstrap",
        "--pair",
        "bko-direct:bko-nomap",
        "--pair",
        "bko-direct:prior-shift",
        "--measure",
        "recall",
        "--measure",
        "recall-hgb",
        "--measure",
        "auc-pr",
        "--measure",
        "auc-pr-hgb",
        "--scope",
        "flagged-subgroups",
    ),
)
"""E13's recall and AUC-PR control contrasts."""

E13_8 = Reading(
    "e13-8",
    (
        "paired",
        "e13-controls",
        "runs/e13-3-panel/scores.csv",
        "--pair",
        "bko-direct:label-bootstrap",
        "--pair",
        "bko-direct:bko-nomap",
        "--pair",
        "bko-direct:prior-shift",
        "--measure",
        "brier",
        "--measure",
        "brier-hgb",
        "--scope",
        "flagged-subgroups",
    ),
)
"""E13's Brier control contrasts."""


def e18_recall(name: str, measure: str) -> Reading:
    """E18's share-1 contrast of `bko-direct` against `real` on `measure`, from its merge."""
    return Reading(
        name,
        (
            "paired",
            "e18-all",
            "runs/e18-88/scores.csv",
            "--pair",
            "bko-direct:real",
            "--measure",
            measure,
            "--scope",
            "flagged-subgroups",
        ),
    )


E18_89 = e18_recall("e18-89", "recall")
"""E18's share-1 contrast under the regression."""
E18_90 = e18_recall("e18-90", "recall-hgb")
"""E18's share-1 contrast under the boosting model."""

PAIR = ("--pair", "bko-direct-2:bko-direct")
"""E23's one pair, the composite against the in-run `bko-direct`."""

COHERENCE = ("drug-without-med", "change-without-med", "dose-without-change")
"""E17's three coherence kinds, in E23's readings' kind order."""

TOTAL = "+".join(COHERENCE)
"""The measure `paired --total` names for the three kinds' sum."""


def e23_recall(name: str, run: str, home: str) -> Reading:
    """E23's deciding contrast on `run`, read from its merge `home`."""
    return Reading(
        name,
        (
            "paired",
            run,
            f"runs/{home}/scores.csv",
            *PAIR,
            "--measure",
            "recall",
            "--measure",
            "recall-hgb",
            "--scope",
            "flagged-subgroups",
        ),
    )


def e23_counts(name: str, run: str, home: str, kinds: tuple[str, ...], *, total: bool) -> Reading:
    """E23's contrast of `kinds` in `run`'s `contradictions --rows` CSV at its merge `home`."""
    return Reading(
        name,
        (
            "paired",
            run,
            f"runs/{home}/contradictions.csv",
            *PAIR,
            "--ratio-from",
            f"runs/{home}/scores.csv",
            *(arg for kind in kinds for arg in ("--kind", kind)),
            *(("--total",) if total else ()),
        ),
    )


E23_35 = e23_recall("e23-35", "e23-thin", "e23-11")
"""E23's deciding contrast on `e23-thin`."""
E23_40 = e23_recall("e23-40", "e23-empty", "e23-22")
"""E23's deciding contrast on `e23-empty`."""
E23_45 = e23_recall("e23-45", "e23-synthea", "e23-33")
"""E23's deciding contrast on `e23-synthea`."""
E23_36 = e23_counts("e23-36", "e23-thin", "e23-11", ("narrow-without-broad",), total=False)
"""E16's target, narrow-without-broad, on `e23-thin`."""
E23_41 = e23_counts("e23-41", "e23-empty", "e23-22", ("narrow-without-broad",), total=False)
"""E16's target, narrow-without-broad, on `e23-empty`."""
E23_46 = e23_counts("e23-46", "e23-synthea", "e23-33", ("narrow-without-broad",), total=False)
"""E16's target, narrow-without-broad, on `e23-synthea`."""
E23_37 = e23_counts("e23-37", "e23-thin", "e23-11", COHERENCE, total=True)
"""E17's target, the coherence kinds' sum, on `e23-thin`."""
E23_38 = e23_counts("e23-38", "e23-thin", "e23-11", COHERENCE, total=False)
"""E17's target, each coherence kind, on `e23-thin`."""
E23_42 = e23_counts("e23-42", "e23-empty", "e23-22", COHERENCE, total=True)
"""E17's target, the coherence kinds' sum, on `e23-empty`."""
E23_43 = e23_counts("e23-43", "e23-empty", "e23-22", COHERENCE, total=False)
"""E17's target, each coherence kind, on `e23-empty`."""

FORMS = ("full", "unwidened", "placebo")
"""The widening split's forms in E22's Result sentence order, not `E22_226`'s pair order."""

E22_226 = Reading(
    "e22-226",
    (
        "paired",
        "e22-codes-auto-local-thin",
        "runs/e22-225/widening.csv",
        "--pair",
        "run-unwidened:against-unwidened",
        "--pair",
        "run-placebo:against-placebo",
        "--pair",
        "run-full:against-full",
        "--measure",
        "recall",
        "--measure",
        "recall-hgb",
        "--scope",
        "flagged-subgroups",
    ),
)
"""E22's widening split of `codes-auto-local` against `codes-hand` at 0.985."""

E24_PAIRS = ("bko-direct", "bko-coherent")
"""The arms E24 contrasts `bko-draw` with on `diabetes-groups`, in its readings' pair order."""


def e24_recall(
    name: str, run: str, home: str, pairs: tuple[str, ...], measure: str = "recall"
) -> Reading:
    """E24's contrasts of `bko-draw` with `pairs` on `run` in `measure`, from its merge `home`."""
    return Reading(
        name,
        (
            "paired",
            run,
            f"runs/{home}/scores.csv",
            *(arg for against in pairs for arg in ("--pair", f"bko-draw:{against}")),
            "--measure",
            measure,
            "--scope",
            "flagged-subgroups",
            "--source",
            "augmented",
            "--confidence",
            "0.95",
        ),
    )


E24_67 = e24_recall("e24-67", "e24-groups-thin", "e24-11", E24_PAIRS)
"""E24's candidate rule contrasts on `e24-groups-thin`."""
E24_68 = e24_recall("e24-68", "e24-groups-empty", "e24-22", E24_PAIRS)
"""E24's candidate rule contrasts on `e24-groups-empty`."""
E24_69 = e24_recall("e24-69", "e24-uci", "e24-33", ("bko-direct",))
"""E24's pooled-scope contrast on `e24-uci`, no part of the rule."""
E24_70 = e24_recall("e24-70", "e24-groups-thin", "e24-11", E24_PAIRS, "recall-hgb")
"""E24's boosting contrasts on `e24-groups-thin`."""
E24_71 = e24_recall("e24-71", "e24-groups-empty", "e24-22", E24_PAIRS, "recall-hgb")
"""E24's boosting contrasts on `e24-groups-empty`."""
E24_72 = e24_recall("e24-72", "e24-uci", "e24-33", ("bko-direct",), "recall-hgb")
"""E24's pooled-scope boosting contrast on `e24-uci`."""

E25_RUNS = (
    ("e25-groups-thin", "e25-11"),
    ("e25-groups-empty", "e25-22"),
    ("e25-thin", "e25-33"),
    ("e25-empty", "e25-44"),
    ("e25-synthea", "e25-55"),
    ("e25-supported-thin", "e25-66"),
    ("e25-supported-empty", "e25-77"),
)
"""E25's runs and their merges, in its readings' order: four Diabetes, Synthea, two supported."""


def e25_against(run: str) -> tuple[str, ...]:
    """The arms E25 contrasts `bko-draw` with on `run`, in its readings' pair order."""
    if run.startswith("e25-supported"):
        return ("bko-draw-kb",)
    if run == "e25-synthea":
        return ("bko-draw-nohier", "bko-draw-nomap", "bko-draw-logic")
    return ("bko-draw-nohier", "bko-draw-nocoherent", "bko-draw-nomap", "bko-draw-logic")


def e25_scores(name: str, run: str, folder: str, measure: str) -> Reading:
    """E25's contrasts on `run` in `measure`, read from the merged scores in `folder`."""
    return Reading(
        name,
        (
            "paired",
            run,
            f"runs/{folder}/scores.csv",
            *(arg for against in e25_against(run) for arg in ("--pair", f"bko-draw:{against}")),
            "--measure",
            measure,
            "--scope",
            "flagged-subgroups",
            "--source",
            "augmented",
            "--confidence",
            "0.95",
        ),
    )


def e25_counts(name: str, run: str, home: str, against: str, kinds: tuple[str, ...]) -> Reading:
    """E25's contrast of `kinds`, summed when several, in the counts at `run`'s merge `home`."""
    return Reading(
        name,
        (
            "paired",
            run,
            f"runs/{home}/contradictions.csv",
            "--pair",
            f"bko-draw:{against}",
            *(arg for kind in kinds for arg in ("--kind", kind)),
            *(("--total",) if len(kinds) > 1 else ()),
            "--ratio-from",
            f"runs/{home}/scores.csv",
            "--confidence",
            "0.95",
        ),
    )


E25_RECALL = tuple(
    (run, e25_scores(f"e25-{number}", run, home, "recall"))
    for number, (run, home) in enumerate(E25_RUNS[:5], start=86)
)
"""E25's main reading, `e25-86` to `e25-90`, with each one's run."""
E25_BOOSTING = tuple(
    (run, e25_scores(f"e25-{number}", run, home, "recall-hgb"))
    for number, (run, home) in enumerate(E25_RUNS[:5], start=91)
)
"""E25's boosting contrasts, `e25-91` to `e25-95`, with each one's run."""
E25_NARROW = tuple(
    e25_counts(f"e25-{number}", run, home, "bko-draw-nohier", ("narrow-without-broad",))
    for number, (run, home) in enumerate(E25_RUNS[:5], start=96)
)
"""E25's hierarchy draw's target, `e25-96` to `e25-100`."""
E25_COHERENCE = tuple(
    e25_counts(f"e25-{number}", run, home, "bko-draw-nocoherent", COHERENCE)
    for number, (run, home) in enumerate(E25_RUNS[:4], start=101)
)
"""E25's coherent free fields' target, `e25-101` to `e25-104`."""
E25_DONORS = tuple(
    e25_scores(f"e25-{number}", run, home, "recall")
    for number, (run, home) in enumerate(E25_RUNS[5:], start=105)
)
"""E25's donor records contrasts, `e25-105` and `e25-106`."""
E25_BESIDE = tuple(
    (
        anchor,
        measure,
        tuple(
            (run, e25_scores(f"e25-{number}", run, f"{home}{suffix}", measure))
            for number, (run, home) in enumerate(E25_RUNS, start=start)
        ),
    )
    for anchor, measure, start, suffix in (
        ("AUC-PR under the regression", "auc-pr", 107, ""),
        ("AUC-PR under the boosting model", "auc-pr-hgb", 114, ""),
        ("Brier under the regression", "brier", 121, "-panel"),
        ("Brier under the boosting model", "brier-hgb", 128, "-panel"),
    )
)
"""E25's readings beside, `e25-107` to `e25-134`: each measure's anchor and its seven readings."""

READINGS = (
    E13_6,
    E13_8,
    E18_89,
    E18_90,
    E22_226,
    E23_35,
    E23_40,
    E23_45,
    E23_36,
    E23_41,
    E23_46,
    E23_37,
    E23_38,
    E23_42,
    E23_43,
    E24_67,
    E24_68,
    E24_69,
    E24_70,
    E24_71,
    E24_72,
    *(reading for _, reading in (*E25_RECALL, *E25_BOOSTING)),
    *E25_NARROW,
    *E25_COHERENCE,
    *E25_DONORS,
    *(reading for _, _, readings in E25_BESIDE for _, reading in readings),
)
"""Every reading the groups re-derive."""

CONTROL_GROUPS = tuple(
    Group(
        "E13",
        f"`{control}`: recall LR",
        (
            (E13_6, "bko-direct", control, "recall"),
            (E13_6, "bko-direct", control, "recall-hgb"),
            (E13_6, "bko-direct", control, "auc-pr"),
            (E13_6, "bko-direct", control, "auc-pr-hgb"),
            (E13_8, "bko-direct", control, "brier"),
            (E13_8, "bko-direct", control, "brier-hgb"),
        ),
    )
    for control in CONTROLS
)
"""E13's control contrasts, one Result sentence per control."""

SUMMARY_GROUPS = (
    Group(
        "E13",
        "both in `bko-direct`'s favour:",
        (
            (E13_6, "bko-direct", "prior-shift", "recall"),
            (E13_8, "bko-direct", "prior-shift", "brier"),
        ),
    ),
    Group(
        "E13",
        "`bko-direct` against `bko-nomap` on flagged recall is",
        (
            (E13_6, "bko-direct", "bko-nomap", "recall"),
            (E13_6, "bko-direct", "bko-nomap", "recall-hgb"),
        ),
    ),
)
"""E13's Summary sentences, which repeat four of the control contrasts."""

E23_RECALL_GROUPS = tuple(
    Group(
        "E23",
        anchor,
        (
            (reading, "bko-direct-2", "bko-direct", "recall"),
            (reading, "bko-direct-2", "bko-direct", "recall-hgb"),
        ),
    )
    for anchor, reading in (
        ("Recall on `e23-thin` (0.985):", E23_35),
        ("Recall on `e23-empty` (1.0):", E23_40),
        ("Recall on `e23-synthea`:", E23_45),
    )
)
"""E23's deciding contrasts, one Result sentence per run."""

E23_PART_GROUPS = (
    Group(
        "E23",
        "**Narrow-without-broad**",
        tuple(
            (reading, "bko-direct-2", "bko-direct", "narrow-without-broad")
            for reading in (E23_36, E23_41, E23_46)
        ),
    ),
    Group(
        "E23",
        "**Coherence counts**",
        tuple(
            (reading, "bko-direct-2", "bko-direct", measure)
            for total_reading, kind_reading in ((E23_37, E23_38), (E23_42, E23_43))
            for reading, measure in (
                (total_reading, TOTAL),
                *((kind_reading, kind) for kind in COHERENCE),
            )
        ),
    ),
)
"""E23's parts' targets: E16's count on each run, E17's counts on E6's frame."""

E18_SHARE_ONE_GROUPS = (
    Group(
        "E18",
        "1 (`e18-all`, `runs/e18-89`, `runs/e18-90`):",
        (
            (E18_89, "bko-direct", "real", "recall"),
            (E18_90, "bko-direct", "real", "recall-hgb"),
        ),
    ),
)
"""E18's share-1 Primary figures, the regression's then the boosting model's."""

E22_WIDENING_GROUPS = (
    Group(
        "E22",
        "**Widening split**",
        tuple(
            (E22_226, f"run-{form}", f"against-{form}", measure)
            for form in FORMS
            for measure in ("recall", "recall-hgb")
        ),
    ),
)
"""E22's widening split, each form's regression then boosting contrast."""

E24_RECALL_GROUPS = tuple(
    Group(
        "E24",
        f"{model} on `{run}`",
        tuple((reading, "bko-draw", against, measure) for against in pairs),
    )
    for model, measure, readings in (
        ("Recall", "recall", (E24_67, E24_68, E24_69)),
        ("Boosting", "recall-hgb", (E24_70, E24_71, E24_72)),
    )
    for (run, pairs), reading in zip(
        (
            ("e24-groups-thin", E24_PAIRS),
            ("e24-groups-empty", E24_PAIRS),
            ("e24-uci", ("bko-direct",)),
        ),
        readings,
        strict=True,
    )
)
"""E24's recall contrasts, one Result sentence per run and model."""

E25_RECALL_GROUPS = tuple(
    Group(
        "E25",
        f"{model} on `{run}`",
        tuple((reading, "bko-draw", against, measure) for against in e25_against(run)),
    )
    for model, measure, readings in (
        ("Regression", "recall", E25_RECALL),
        ("Boosting", "recall-hgb", E25_BOOSTING),
    )
    for run, reading in readings
)
"""E25's main reading and its boosting contrasts, one Result sentence per run and model."""

E25_PART_GROUPS = (
    Group(
        "E25",
        "Count `narrow-without-broad`",
        tuple(
            (reading, "bko-draw", "bko-draw-nohier", "narrow-without-broad")
            for reading in E25_NARROW
        ),
    ),
    Group(
        "E25",
        "Coherence total",
        tuple((reading, "bko-draw", "bko-draw-nocoherent", TOTAL) for reading in E25_COHERENCE),
    ),
    Group(
        "E25",
        "Donor contrast",
        tuple((reading, "bko-draw", "bko-draw-kb", "recall") for reading in E25_DONORS),
    ),
)
"""E25's part targets and its donor records contrasts."""

E25_BESIDE_GROUPS = tuple(
    Group(
        "E25",
        anchor,
        tuple(
            (reading, "bko-draw", against, measure)
            for run, reading in readings
            for against in e25_against(run)
        ),
    )
    for anchor, measure, readings in E25_BESIDE
)
"""E25's AUC-PR and Brier contrasts, one Result sentence per measure over its seven runs."""

GROUPS = (
    *SUMMARY_GROUPS,
    *CONTROL_GROUPS,
    *E18_SHARE_ONE_GROUPS,
    *E22_WIDENING_GROUPS,
    *E23_RECALL_GROUPS,
    *E23_PART_GROUPS,
    *E24_RECALL_GROUPS,
    *E25_RECALL_GROUPS,
    *E25_PART_GROUPS,
    *E25_BESIDE_GROUPS,
)
"""Every registered Result sentence."""


def test_every_listed_figure_equals_its_derivation() -> None:
    runs = ROOT / "runs"
    assert runs.is_dir(), f"{runs} is absent: the check needs the machine that ran the runs"
    assert {row[0] for group in GROUPS for row in group.rows} == set(READINGS)
    text = (ROOT / "docs" / "EVIDENCE.md").read_text(encoding="utf-8")
    found, compared = check(text, GROUPS, ROOT)
    assert not found, "Result figures that differ from their derivation:\n" + "\n".join(found)
    listed = sum(len(group.rows) for group in GROUPS)
    assert compared == listed, f"compared {compared} of {listed} listed figures"
    assert compared > 0, "no figure was compared"
