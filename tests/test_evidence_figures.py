"""Each Result figure of `docs/EVIDENCE.md` listed here equals what its run folder derives.

`runs/` is gitignored and present only on the machine that ran each run, so the gate skips this
and `--evidence` runs it (ADR `tooling/evidence-hash-check`, Decision 7). Each reading calls
`paired` in process with the argument list below and writes nothing. The lists are copied by hand
from each entry's Runs row, but for B4's and B6's, whose rows describe theirs in prose and name
the `commands.sh` that holds them, under the gitignored `scratchpad/c4-readings/`. E25's pairings
with those entries' tools are in its Runs row and in that folder's `commands.sh` and
`core-pairings.sh`. A `p_holm` printed after a listed figure is compared too, and each B4, B6, E24
and E25 group states how many of its figures print one. A figure not listed here is not checked.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import pytest

from bko.evaluate.runs_comparators import COMPARATOR_RUNS, FAMILIES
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


def scores_reading(
    name: str, run: str, folder: str, pairs: tuple[str, ...], measure: str
) -> Reading:
    """The contrasts of `bko-draw` with `pairs` on `run` in `measure`, from `folder`'s scores."""
    return Reading(
        name,
        (
            "paired",
            run,
            f"runs/{folder}/scores.csv",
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


E24_RUNS = (
    ("e24-groups-thin", "e24-85", ("bko-direct", "bko-coherent")),
    ("e24-groups-empty", "e24-22", ("bko-direct", "bko-coherent")),
    ("e24-auto-thin", "e24-107", ("bko-direct",)),
    ("e24-auto-empty", "e24-55", ("bko-direct",)),
    ("e24-uci", "e24-96", ("bko-direct",)),
)
"""E24's runs, their merges, and the arms each contrasts `bko-draw` with, in pair order."""

E24_RECALL = tuple(
    scores_reading(name, *run, "recall")
    for name, run in zip(
        ("e24-112", "e24-68", "e24-117", "e24-59", "e24-114"), E24_RUNS, strict=True
    )
)
"""E24's recall contrasts: the candidate rule reads the first four runs', not `e24-uci`'s."""
E24_BOOSTING = tuple(
    scores_reading(name, *run, "recall-hgb")
    for name, run in zip(
        ("e24-113", "e24-71", "e24-118", "e24-74", "e24-115"), E24_RUNS, strict=True
    )
)
"""E24's boosting contrasts, in the runs' order."""

E25_DIABETES = (
    ("e25-groups-thin", "e25-153"),
    ("e25-groups-empty", "e25-22"),
    ("e25-thin", "e25-164"),
    ("e25-empty", "e25-44"),
)
"""E25's Diabetes runs and their merges, in its readings' order."""

E25_SYNTHEA = ("e25-synthea", "e25-175")
"""E25's Synthea run and its merge."""

E25_SUPPORTED = (
    ("e25-supported-thin", "e25-186"),
    ("e25-supported-empty", "e25-77"),
)
"""E25's `diabetes-supported` runs and their merges."""


E25_PARTS = ("bko-draw-nohier", "bko-draw-nocoherent", "bko-draw-nomap", "bko-draw-logic")
"""The ablations every E25 Diabetes run holds, in its readings' pair order."""

E25_AGAINST = {
    "e25-groups-thin": (*E25_PARTS, "bko-draw-nofloor"),
    "e25-groups-empty": E25_PARTS,
    "e25-thin": (*E25_PARTS, "bko-draw-nofloor"),
    "e25-empty": E25_PARTS,
    "e25-synthea": ("bko-draw-nohier", "bko-draw-nomap", "bko-draw-logic", "bko-draw-nofloor"),
    "e25-supported-thin": ("bko-draw-kb", "bko-draw-nofloor"),
    "e25-supported-empty": ("bko-draw-kb",),
}
"""The arms E25 contrasts `bko-draw` with on each run, in its readings' pair order.

A run thinned at 0.985 holds `bko-draw-nofloor`; a 1.0 run does not.
"""


def e25_scores(name: str, run: str, folder: str, measure: str) -> Reading:
    """E25's contrasts on `run` in `measure`, read from the merged scores in `folder`."""
    return scores_reading(name, run, folder, E25_AGAINST[run], measure)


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


E25_FIVE = (*E25_DIABETES, E25_SYNTHEA)
"""E25's main reading's runs: the four Diabetes runs and Synthea."""
E25_RECALL = tuple(
    (run, e25_scores(f"e25-{number}", run, home, "recall"))
    for number, (run, home) in zip((199, 87, 200, 89, 201), E25_FIVE, strict=True)
)
"""E25's main reading, with each one's run."""
E25_BOOSTING = tuple(
    (run, e25_scores(f"e25-{number}", run, home, "recall-hgb"))
    for number, (run, home) in zip((202, 92, 203, 94, 204), E25_FIVE, strict=True)
)
"""E25's boosting contrasts, with each one's run."""
E25_NARROW = tuple(
    e25_counts(f"e25-{number}", run, home, "bko-draw-nohier", ("narrow-without-broad",))
    for number, (run, home) in zip((206, 97, 207, 99, 208), E25_FIVE, strict=True)
)
"""E25's hierarchy draw's target."""
E25_COHERENCE = tuple(
    e25_counts(f"e25-{number}", run, home, "bko-draw-nocoherent", COHERENCE)
    for number, (run, home) in zip((209, 102, 210, 104), E25_DIABETES, strict=True)
)
"""E25's coherent free fields' target."""
E25_DONORS = tuple(
    e25_scores(f"e25-{number}", run, home, "recall")
    for number, (run, home) in zip((211, 106), E25_SUPPORTED, strict=True)
)
"""E25's donor records contrasts, `e25-211` holding the floor's too."""
E25_FLOOR_BOOSTING = scores_reading(
    "e25-205", "e25-supported-thin", "e25-186", ("bko-draw-nofloor",), "recall-hgb"
)
"""E25's floor contrast on `e25-supported-thin` under the boosting model."""
E25_BESIDE = tuple(
    (
        anchor,
        measure,
        tuple(
            (run, e25_scores(f"e25-{number}", run, f"{home}{suffix}", measure))
            for number, (run, home) in zip(numbers, (*E25_FIVE, *E25_SUPPORTED), strict=True)
        ),
    )
    for anchor, measure, numbers, suffix in (
        ("AUC-PR under the regression", "auc-pr", (212, 108, 213, 110, 214, 215, 113), ""),
        (
            "AUC-PR under the boosting model",
            "auc-pr-hgb",
            (216, 115, 217, 117, 218, 219, 120),
            "",
        ),
        ("Brier under the regression", "brier", (220, 122, 221, 124, 222, 223, 127), "-panel"),
        (
            "Brier under the boosting model",
            "brier-hgb",
            (224, 129, 225, 131, 226, 227, 134),
            "-panel",
        ),
    )
)
"""E25's readings beside: each measure's anchor and its seven readings."""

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
        attached=len(pairs) if measure == "recall" else 0,
    )
    for model, measure, readings in (
        ("Recall", "recall", E24_RECALL),
        ("Boosting", "recall-hgb", E24_BOOSTING),
    )
    for (run, _, pairs), reading in zip(E24_RUNS, readings, strict=True)
)
"""E24's recall contrasts, one Result sentence per run and model."""

E25_RECALL_GROUPS = tuple(
    Group(
        "E25",
        f"{model} on `{run}`",
        tuple((reading, "bko-draw", against, measure) for against in E25_AGAINST[run]),
        attached=len(E25_AGAINST[run]) if measure == "recall" else 0,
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
        attached=5,
    ),
    Group(
        "E25",
        "Coherence total",
        tuple((reading, "bko-draw", "bko-draw-nocoherent", TOTAL) for reading in E25_COHERENCE),
        attached=4,
    ),
    Group(
        "E25",
        "Donor contrast",
        tuple((reading, "bko-draw", "bko-draw-kb", "recall") for reading in E25_DONORS),
        attached=2,
    ),
    Group(
        "E25",
        "Floor contrast on `e25-supported-thin`",
        tuple(
            (reading, "bko-draw", "bko-draw-nofloor", measure)
            for reading, measure in (
                (E25_DONORS[0], "recall"),
                (E25_FLOOR_BOOSTING, "recall-hgb"),
            )
        ),
        attached=1,
    ),
)
"""E25's part targets, its donor records contrasts and the floor's on `e25-supported-thin`."""

E25_BESIDE_GROUPS = tuple(
    Group(
        "E25",
        anchor,
        tuple(
            (reading, "bko-draw", against, measure)
            for run, reading in readings
            for against in E25_AGAINST[run]
        ),
        attached=0,
    )
    for anchor, measure, readings in E25_BESIDE
)
"""E25's AUC-PR and Brier contrasts, one Result sentence per measure over its seven runs."""


class ToolRun(NamedTuple):
    """One of B4's and B6's generator runs, with the readings of its merge.

    Attributes:
        entry: The entry's id, `B4` or `B6`.
        run: The whole run's name.
        home: The run's merge folder.
        tool: The generator's arm.
        recall: The recall reading's run id.
        fidelity: The fidelity reading's run id.
        draw: E25's readings of `bko-draw` against the tool: recall, then boosting recall.
        core: E25's readings of its ablations against the tool, in the same order.
    """

    entry: str
    run: str
    home: str
    tool: str
    recall: str
    fidelity: str
    draw: tuple[str, str]
    core: tuple[str, str]


TOOL_RUNS = (
    ToolRun(
        "B4",
        "b4-tabsyn-thin",
        "b4-6",
        "tabsyn",
        "b4-80",
        "b4-88",
        ("e25-260", "e25-261"),
        ("e25-282", "e25-283"),
    ),
    ToolRun(
        "B4",
        "b4-tabsyn-empty",
        "b4-12",
        "tabsyn",
        "b4-81",
        "b4-89",
        ("e25-262", "e25-263"),
        ("e25-284", "e25-285"),
    ),
    ToolRun(
        "B4",
        "b4-tabsyn-synthea",
        "b4-18",
        "tabsyn",
        "b4-82",
        "b4-90",
        ("e25-264", "e25-265"),
        ("e25-286", "e25-287"),
    ),
    ToolRun(
        "B4",
        "b4-cuts-thin",
        "b4-24",
        "cuts",
        "b4-83",
        "b4-91",
        ("e25-266", "e25-267"),
        ("e25-288", "e25-289"),
    ),
    ToolRun(
        "B4",
        "b4-cuts-empty",
        "b4-78",
        "cuts",
        "b4-84",
        "b4-92",
        ("e25-268", "e25-269"),
        ("e25-290", "e25-291"),
    ),
    ToolRun(
        "B6",
        "b6-arf-thin",
        "b6-11",
        "arf",
        "b6-63",
        "b6-69",
        ("e25-270", "e25-271"),
        ("e25-292", "e25-293"),
    ),
    ToolRun(
        "B6",
        "b6-arf-empty",
        "b6-62",
        "arf",
        "b6-64",
        "b6-70",
        ("e25-272", "e25-273"),
        ("e25-294", "e25-295"),
    ),
    ToolRun(
        "B6",
        "b6-arf-synthea",
        "b6-33",
        "arf",
        "b6-65",
        "b6-71",
        ("e25-274", "e25-275"),
        ("e25-296", "e25-297"),
    ),
    ToolRun(
        "B6",
        "b6-forest-diffusion-thin",
        "b6-39",
        "forest-diffusion",
        "b6-66",
        "b6-72",
        ("e25-276", "e25-277"),
        ("e25-298", "e25-299"),
    ),
    ToolRun(
        "B6",
        "b6-forest-diffusion-empty",
        "b6-45",
        "forest-diffusion",
        "b6-67",
        "b6-73",
        ("e25-278", "e25-279"),
        ("e25-300", "e25-301"),
    ),
    ToolRun(
        "B6",
        "b6-forest-diffusion-synthea",
        "b6-51",
        "forest-diffusion",
        "b6-68",
        "b6-74",
        ("e25-280", "e25-281"),
        ("e25-302", "e25-303"),
    ),
)
"""B4's and B6's generator runs, in the entries' text order."""

TABPFN_HOMES = (
    ("b4-tabpfn-thin", "b4-41", "b4-85"),
    ("b4-tabpfn-empty", "b4-52", "b4-86"),
    ("b4-tabpfn-synthea", "b4-63", "b4-87"),
)
"""B4's TabPFN runs: run, home and recall reading."""

TABPFN_PAIRS = (("bko-direct-2", "none"), ("bko-direct-2", "real"), ("bko-direct", "none"))
"""The pairs each TabPFN reading contrasts, in its pair order."""


def tool_pairs(tool: str) -> tuple[tuple[str, str], ...]:
    """Both direct arms against `tool`: a fidelity reading's pairs, in its pair order."""
    return (("bko-direct-2", tool), ("bko-direct", tool))


def recall_pairs(tool: str) -> tuple[tuple[str, str], ...]:
    """`tool_pairs`, then the candidate against `none`: a recall reading's pairs, in order."""
    return (*tool_pairs(tool), ("bko-direct-2", "none"))


def paired_reading(
    name: str, run: str, scores: str, pairs: tuple[tuple[str, str], ...], *rest: str
) -> Reading:
    """A `paired` reading of `run`'s `scores` file over `pairs`, `rest` its other arguments."""
    flags = tuple(part for arm, against in pairs for part in ("--pair", f"{arm}:{against}"))
    return Reading(name, ("paired", run, scores, *flags, *rest, "--confidence", "0.95"))


def recall_flags(*measures: str) -> tuple[str, ...]:
    """The arguments that read `measures` in the flagged cells of the augmented training set."""
    named = tuple(part for measure in measures for part in ("--measure", measure))
    return (*named, "--scope", "flagged-subgroups", "--source", "augmented")


COMPARATOR_RECALL = tuple(
    (
        row,
        paired_reading(
            row.recall,
            row.run,
            f"runs/{row.home}/scores.csv",
            recall_pairs(row.tool),
            *recall_flags("recall", "recall-hgb"),
        ),
    )
    for row in TOOL_RUNS
)
"""B4's and B6's removed-cell recall readings, each after its run."""

COMPARATOR_FIDELITY = tuple(
    (
        row,
        paired_reading(
            row.fidelity,
            row.run,
            f"runs/{row.home}/truth.csv",
            tool_pairs(row.tool),
            "--fidelity",
            "column-shapes",
            "--fidelity",
            "column-pair-trends",
            "--ratio-from",
            f"runs/{row.home}/scores.csv",
        ),
    )
    for row in TOOL_RUNS
)
"""B4's and B6's removed-cell column shape and pair trend readings, each after its run."""

TABPFN_RECALL = tuple(
    (
        run,
        paired_reading(
            name,
            run,
            f"runs/{home}-panel/scores.csv",
            TABPFN_PAIRS,
            *recall_flags("recall-tabpfn"),
        ),
    )
    for run, home, name in TABPFN_HOMES
)
"""B4's removed-cell recall readings under TabPFN, each after its run's name."""

COMPARATOR_GROUPS = (
    *(
        Group(
            row.entry,
            f"Recall on `{row.run}` (",
            tuple(
                (reading, arm, against, measure)
                for arm, against in recall_pairs(row.tool)
                for measure in ("recall", "recall-hgb")
            ),
            attached=0,
        )
        for row, reading in COMPARATOR_RECALL
    ),
    *(
        Group(
            row.entry,
            f"Fidelity on `{row.run}`:",
            tuple(
                (reading, arm, against, measure)
                for arm, against in tool_pairs(row.tool)
                for measure in ("column-shapes", "column-pair-trends")
            ),
            attached=0,
        )
        for row, reading in COMPARATOR_FIDELITY
    ),
    *(
        Group(
            "B4",
            f"TabPFN recall on `{run}`:",
            tuple((reading, arm, against, "recall-tabpfn") for arm, against in TABPFN_PAIRS),
            attached=0,
        )
        for run, reading in TABPFN_RECALL
    ),
)
"""B4's and B6's recall and fidelity contrasts and B4's TabPFN contrasts, in text order."""


def e25_run(row: ToolRun) -> str:
    """The E25 run on `row`'s frame, such as `e25-thin` for `b4-tabsyn-thin`."""
    return f"e25-{row.run.rpartition('-')[2]}"


def e25_tool_readings(
    row: ToolRun, names: tuple[str, str], arms: tuple[str, ...]
) -> tuple[tuple[Reading, str], ...]:
    """E25's contrasts of its `arms` with `row`'s tool across the two runs: a reading per model."""
    ours = e25_run(row)
    return tuple(
        (
            paired_reading(
                name,
                ours,
                f"runs/{dict(E25_FIVE)[ours]}/scores.csv",
                tuple((arm, row.tool) for arm in arms),
                "--against-run",
                row.run,
                "--against-scores",
                f"runs/{row.home}/scores.csv",
                *recall_flags(measure),
            ),
            measure,
        )
        for name, measure in zip(names, ("recall", "recall-hgb"), strict=True)
    )


E25_TOOLS = tuple(
    (f"{label} recall on `{row.run}` (", row.tool, arms, e25_tool_readings(row, names, arms))
    for row in TOOL_RUNS
    for label, names, arms in (
        ("Tool", row.draw, ("bko-draw",)),
        ("Core-arm", row.core, E25_AGAINST[e25_run(row)]),
    )
)
"""E25's pairings with B4's and B6's generator runs: anchor, tool, arms and a reading per model."""

E25_TOOL_GROUPS = tuple(
    Group(
        "E25",
        anchor,
        tuple((reading, arm, tool, measure) for reading, measure in readings for arm in arms),
        attached=0,
    )
    for anchor, tool, arms, readings in E25_TOOLS
)
"""E25's contrasts of `bko-draw`, then of its ablations, with each tool, a sentence per tool run."""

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
    *E24_RECALL,
    *E24_BOOSTING,
    *(reading for _, reading in (*E25_RECALL, *E25_BOOSTING)),
    *E25_NARROW,
    *E25_COHERENCE,
    *E25_DONORS,
    E25_FLOOR_BOOSTING,
    *(reading for _, _, readings in E25_BESIDE for _, reading in readings),
    *(reading for _, reading in (*COMPARATOR_RECALL, *COMPARATOR_FIDELITY, *TABPFN_RECALL)),
    *(reading for *_, readings in E25_TOOLS for reading, _ in readings),
)
"""Every reading the groups re-derive."""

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
    *E25_TOOL_GROUPS,
    *COMPARATOR_GROUPS,
)
"""Every registered Result sentence."""


def test_every_b4_and_b6_run_has_a_listed_figure() -> None:
    registered = {name for name in FAMILIES if name.startswith(("b4-", "b6-"))}
    assert registered <= COMPARATOR_RUNS.keys()
    assert {row[0].argv[1] for group in COMPARATOR_GROUPS for row in group.rows} == registered


def test_every_b4_and_b6_run_has_each_of_its_result_sentences() -> None:
    expected = [
        *(
            (entry, f"{start} on `{row.run}`{end}")
            for row in TOOL_RUNS
            for entry, start, end in (
                (row.entry, "Recall", " ("),
                (row.entry, "Fidelity", ":"),
                ("E25", "Tool recall", " ("),
                ("E25", "Core-arm recall", " ("),
            )
        ),
        *(("B4", f"TabPFN recall on `{home[0]}`:") for home in TABPFN_HOMES),
    ]
    listed = [
        (group.entry, group.anchor)
        for group in GROUPS
        if "`b4-" in group.anchor or "`b6-" in group.anchor
    ]
    assert sorted(listed) == sorted(expected)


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
