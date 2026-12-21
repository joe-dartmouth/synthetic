"""Each Result figure of `docs/EVIDENCE.md` listed here equals what its run folder derives.

`runs/` is gitignored and present only on the machine that ran each run, so the gate skips this
and `--evidence` runs it (ADR `tooling/evidence-hash-check`, Decision 7). Each reading calls
`paired` in process with the argument list below, copied by hand from its entry's Runs row, and
writes nothing. A figure not listed here is not checked.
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

READINGS = (E13_6, E13_8)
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

GROUPS = (*SUMMARY_GROUPS, *CONTROL_GROUPS)
"""Every registered Result sentence."""


def test_every_listed_figure_equals_its_derivation() -> None:
    runs = ROOT / "runs"
    assert runs.is_dir(), f"{runs} is absent: the check needs the machine that ran the runs"
    assert {row[0] for group in GROUPS for row in group.rows} == set(READINGS)
    text = (ROOT / "docs" / "EVIDENCE.md").read_text(encoding="utf-8")
    found, compared = check(text, GROUPS, ROOT)
    assert not found, "Result figures that differ from their derivation:\n" + "\n".join(found)
    assert compared == sum(len(group.rows) for group in GROUPS), "a listed figure was not compared"
    assert compared > 0, "no figure was compared"
