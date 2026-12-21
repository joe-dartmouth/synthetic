"""`Draw.widened`: the fields a direct draw read from a widened pool, by widening step."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Final

import pandas as pd
import pytest

from bko.datasets.uci import UCI_FRAME
from bko.generate.direct import Draw, sample
from bko.ontology.mapping import FIELD_MAPPINGS
from bko.ontology.schema import Codes, FieldMapping
from tests._validate_fixtures import planted
from tests.test_generate_direct import (
    ANGINA,
    CHEST_PAIN,
    LABEL_1_TWO_PATTERNS,
    NAME,
    ONTOLOGIES,
    YOUNG_WOMEN_1,
    draw,
    frame,
)


pytestmark = pytest.mark.filterwarnings("error::FutureWarning")

EITHER: Final = frame(
    [
        *LABEL_1_TWO_PATTERNS,
        planted(age=63, sex=1, target=0, cp=2, exang=0),
        planted(age=63, sex=1, target=0, cp=4, exang=1),
    ]
)
"""A label group lacking each single concept, which the other label's records show."""

NEAREST: Final = frame(LABEL_1_TWO_PATTERNS)
"""A label group lacking each single concept, which no record shows."""


def _draws(train: pd.DataFrame, steps: Counter[str] | None = None) -> tuple[Draw, ...]:
    return sample(
        train,
        {YOUNG_WOMEN_1: 200},
        rows=FIELD_MAPPINGS,
        ontologies=ONTOLOGIES,
        name=NAME,
        seed=0,
        frame=UCI_FRAME,
        steps=steps,
    )[YOUNG_WOMEN_1]


def test_an_either_widened_record_is_flagged_with_its_group_fields():
    draws = _draws(EITHER)
    alone = [d for d in draws if len(d.concepts & {ANGINA, CHEST_PAIN}) == 1]
    assert alone, "shares of 0.5 drew no single concept in 200 records"
    assert all(d.widened == {"cp": "either", "exang": "either"} for d in alone)
    assert all(not d.widened for d in draws if d not in alone)


def test_a_nearest_widened_record_is_flagged_though_its_final_pattern_is_in_the_label_group():
    draws = _draws(NEAREST)
    near = [d for d in draws if {"cp", "exang"} <= d.fallback]
    assert near, "shares of 0.5 drew no single concept in 200 records"
    shown = {d.concepts & {ANGINA, CHEST_PAIN} for d in draws if d not in near}
    for d in near:
        assert d.widened == {"cp": "nearest", "exang": "nearest"}
        assert d.concepts & {ANGINA, CHEST_PAIN} in shown
    assert all(not d.widened for d in draws if d not in near)


def test_a_label_group_fallback_is_not_widened():
    train = frame(
        [planted(age=40, sex=0, target=1, trestbps=120) for _ in range(5)]
        + [planted(age=63, sex=1, target=1, trestbps=150) for _ in range(15)]
    )
    draws = draw(train, {YOUNG_WOMEN_1: 60})[YOUNG_WOMEN_1]
    high = [d for d in draws if d.fallback]
    assert high, "a share above 0 drew no elevated pressure in 60 records"
    assert all(d.fallback == {"trestbps"} and not d.widened for d in high)


@pytest.mark.parametrize("train", [EITHER, NEAREST], ids=["either", "nearest"])
def test_widened_is_a_subset_of_fallback(train: pd.DataFrame):
    draws = _draws(train)
    assert any(d.widened for d in draws)
    assert all(set(d.widened) <= d.fallback for d in draws)


@pytest.mark.parametrize("train", [EITHER, NEAREST], ids=["either", "nearest"])
def test_the_flagged_draws_match_the_logged_widen_counts(train: pd.DataFrame):
    steps: Counter[str] = Counter()
    draws = _draws(train, steps)
    flagged = Counter(step for d in draws for step in set(d.widened.values()))
    assert flagged == steps
    assert sum(steps.values()) > 0


WIDENED_DIGEST: Final = "b8172d00e709b781751ad375e4ea8dc7e17e305e37772ddce688347644f02c04"
"""The sha256 of seeds 0-2's draws on `EITHER` and `NEAREST`, computed before `Draw.widened`
existed; `DRAW_DIGEST`'s `varied()` never widens, so this guards the widening branch's draws."""


def test_the_widening_draw_is_pinned_by_digest():
    draws = [
        [
            [dict(d.record), sorted(d.concepts), sorted(d.fallback)]
            for d in sample(
                train,
                {YOUNG_WOMEN_1: 50},
                rows=FIELD_MAPPINGS,
                ontologies=ONTOLOGIES,
                name=NAME,
                seed=seed,
                frame=UCI_FRAME,
            )[YOUNG_WOMEN_1]
        ]
        for train in (EITHER, NEAREST)
        for seed in range(3)
    ]
    found = hashlib.sha256(json.dumps(draws, sort_keys=True).encode()).hexdigest()
    assert found == WIDENED_DIGEST


def _row(field: str, codes: set[int], concept: str) -> FieldMapping:
    return FieldMapping(
        when=(Codes(field, frozenset(codes)),),
        concept=concept,
        label=concept,
        source="uci-heart-disease",
        limits="test",
    )


TWO_GROUPS: Final = (
    _row("cp", {1}, ANGINA),
    _row("exang", {1}, ANGINA),
    _row("cp", {1, 2, 3}, CHEST_PAIN),
    _row("fbs", {1}, "HP:0004421"),
    _row("restecg", {2}, "HP:0004421"),
    _row("restecg", {1, 2}, "HP:0003124"),
)
"""Two blocks, `cp`+`exang` and `fbs`+`restecg`, each of two concepts."""

BOTH_OR_NEITHER: Final = frame(
    [
        *(planted(age=40, sex=0, target=1, cp=1, exang=1, fbs=1, restecg=2) for _ in range(5)),
        *(planted(age=40, sex=0, target=1, cp=4, exang=0, fbs=0, restecg=0) for _ in range(5)),
    ]
)
"""Every record shows all four concepts or none, so a single concept in either block widens to
the nearest pattern."""


def test_a_draw_widened_in_two_groups_at_one_step_counts_that_step_once():
    steps: Counter[str] = Counter()
    draws = sample(
        BOTH_OR_NEITHER,
        {YOUNG_WOMEN_1: 200},
        rows=TWO_GROUPS,
        ontologies=ONTOLOGIES,
        name=NAME,
        seed=0,
        frame=UCI_FRAME,
        steps=steps,
    )[YOUNG_WOMEN_1]
    twice = [d for d in draws if set(d.widened) == {"cp", "exang", "fbs", "restecg"}]
    assert twice, "no draw widened both blocks in 200 records"
    assert all(set(d.widened.values()) == {"nearest"} for d in twice)
    assert steps == Counter(step for d in draws for step in set(d.widened.values()))
    assert steps["nearest"] == sum(bool(d.widened) for d in draws)


MIXED_STEPS: Final = frame(
    [
        *(planted(age=40, sex=0, target=1, cp=1, exang=1, fbs=1, restecg=2) for _ in range(5)),
        *(planted(age=40, sex=0, target=1, cp=4, exang=0, fbs=0, restecg=0) for _ in range(5)),
        planted(age=63, sex=1, target=0, cp=2, exang=0, fbs=1, restecg=2),
        planted(age=63, sex=1, target=0, cp=4, exang=1, fbs=0, restecg=0),
    ]
)
"""`BOTH_OR_NEITHER`, with the other label's records showing each `cp`+`exang` concept alone and
the `fbs`+`restecg` concepts both or neither."""


def test_two_groups_widened_at_different_steps_keep_each_groups_step():
    steps: Counter[str] = Counter()
    draws = sample(
        MIXED_STEPS,
        {YOUNG_WOMEN_1: 200},
        rows=TWO_GROUPS,
        ontologies=ONTOLOGIES,
        name=NAME,
        seed=0,
        frame=UCI_FRAME,
        steps=steps,
    )[YOUNG_WOMEN_1]
    twice = [d for d in draws if set(d.widened) == {"cp", "exang", "fbs", "restecg"}]
    assert twice, "no draw widened both blocks in 200 records"
    assert all(
        d.widened == {"cp": "either", "exang": "either", "fbs": "nearest", "restecg": "nearest"}
        for d in twice
    )
    assert all(set(d.widened) <= d.fallback for d in draws)
    assert steps == Counter(step for d in draws for step in set(d.widened.values()))
    assert steps["either"] == sum("either" in d.widened.values() for d in draws)
    assert steps["nearest"] == sum("nearest" in d.widened.values() for d in draws)
