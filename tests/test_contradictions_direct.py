"""`bko-direct`'s sampler under each planted data contradiction."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping
from typing import Any

import pandas as pd
import pytest

from bko.datasets.uci import UCI_FRAME
from bko.gaps.errors import GapError
from bko.gaps.observe import Cell
from bko.gaps.shares import label_only
from bko.generate import direct
from bko.generate.direct import Draw, sample
from bko.ontology.schema import shown
from tests._contradiction_fixtures import (
    BROAD,
    KINDS,
    NAME,
    NARROW,
    OM1,
    YW0,
    YW1,
    Planted,
    plant,
)


def draw(
    planted: Planted, quota: Mapping[Cell, int], train: pd.DataFrame | None = None
) -> dict[Cell, tuple[Draw, ...]]:
    return sample(
        planted.frame if train is None else train,
        quota,
        rows=planted.rows,
        ontologies=planted.ontologies,
        name=NAME,
        seed=0,
        frame=UCI_FRAME,
    )


@pytest.mark.parametrize("kind", KINDS)
def test_each_kind_fills_its_quota_and_every_record_shows_exactly_its_draw(kind):
    planted = plant(kind)
    drawn = draw(planted, {YW1: 300, YW0: 300, OM1: 300})
    following = label_only(planted.rows, frame=UCI_FRAME)
    for cell, draws in drawn.items():
        assert len(draws) == 300
        for d in draws:
            assert shown(dict(d.record), planted.rows) - following == d.concepts - following, cell
            assert d.concepts <= d.closed


def test_a_drawn_child_never_forces_its_is_a_parent():
    draws = draw(plant("narrow-without-broad"), {YW1: 300})[YW1]
    alone = [d for d in draws if NARROW in d.concepts and BROAD not in d.concepts]
    assert alone, "the cell's records show the child without its parent"
    assert all(BROAD in d.closed and d.record["exang"] == 0 for d in alone)


def test_an_unmatched_draw_falls_back_to_the_label_groups_records():
    draws = draw(plant("narrow-without-broad"), {YW1: 300})[YW1]
    broad = [d for d in draws if BROAD in d.concepts]
    assert broad, "the label group's share drew the parent the cell never shows"
    assert all("exang" in d.fallback and d.record["exang"] == 1 for d in broad)
    assert all("exang" not in d.fallback for d in draws if BROAD not in d.concepts)


def test_a_draw_no_record_matches_reads_the_label_groups_nearest_pattern(caplog):
    """Without the overlap code `ca` 2, no record shows both overlapping concepts, yet both draw."""
    caplog.set_level(logging.INFO)
    planted = plant("code-overlap")
    train = planted.frame.loc[planted.frame["ca"].ne(2)]
    draws = draw(planted, {YW1: 300}, train)[YW1]
    following = label_only(planted.rows, frame=UCI_FRAME)
    assert all(d.record["ca"] != 2 for d in draws)
    for d in draws:
        assert shown(dict(d.record), planted.rows) - following == d.concepts - following
    assert any(
        m.startswith("widen holdout=-1 fill=none key=<55/female/1 field=ca step=nearest draws=")
        for m in caplog.messages
    )


def test_an_empty_label_group_raises_gap_error_once_before_any_draw(caplog):
    """An empty label group, not an empty cell: any kind does once label 1 is dropped."""
    caplog.set_level(logging.INFO)
    planted = plant("empty-cell")
    train = planted.frame.loc[planted.frame[UCI_FRAME.label].eq(0)]
    with pytest.raises(GapError, match=r"^uci-test/target=1 holds no record"):
        draw(planted, {YW0: 5, YW1: 5, OM1: 5}, train)
    assert not [m for m in caplog.messages if m.startswith("direct ")]


def test_an_empty_cell_reads_its_label_group_inside_its_band():
    draws = draw(plant("empty-cell"), {YW1: 50})[YW1]
    assert len(draws) == 50
    assert all(d.record["age"] < 55 and "age" in d.fallback for d in draws)


def test_a_child_share_above_its_two_row_parents_draws_each_record_once(monkeypatch):
    """Each record draws its concepts once and picks each field once: no draw is retried."""
    planted = plant("child-share-above-parent")
    assert len([row for row in planted.rows if row.concept == BROAD]) == 2
    calls: Counter[str] = Counter()
    concepts, pick = direct._Plan._concepts, direct._pick

    def counted_concepts(self: direct._Plan, *args: Any) -> set[str]:
        calls["concepts"] += 1
        return concepts(self, *args)

    def counted_pick(*args: Any) -> tuple[tuple[int, dict[str, float]], bool]:
        calls["pick"] += 1
        return pick(*args)

    monkeypatch.setattr(direct._Plan, "_concepts", counted_concepts)
    monkeypatch.setattr(direct, "_pick", counted_pick)
    draw(planted, {YW1: 1})
    once = calls["pick"]
    assert once > 0
    calls.clear()
    first = draw(planted, {YW1: 300})[YW1]
    assert calls == {"concepts": 300, "pick": 300 * once}
    assert len(first) == 300
    assert first == draw(planted, {YW1: 300})[YW1]
    broad = [d for d in first if BROAD in d.concepts]
    assert broad
    assert all(d.record["exang"] == 1 or d.record["thal"] == 7 for d in broad)
