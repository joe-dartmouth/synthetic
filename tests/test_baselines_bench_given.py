"""`bko.baselines.bench_given`: a stratum's conditions, and the fill's row ceiling.

Each band's range runs from its edge to one step below the next, the step 1 for a whole field and
one place of the frame's precision for a fractional one, rounded to that precision; the label's
condition names the frame's own label column (ADR `tooling/out-of-lock-comparator-arms`).
"""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from bko.baselines.bench_given import fill_given, given_fields, given_of
from bko.baselines.errors import BaselineError
from bko.baselines.request import Request, Strata
from bko.datasets.uci import UCI_FRAME


BANDED = dataclasses.replace(UCI_FRAME, edges=(40, 60))
"""UCI's frame with three age bands, so one band sits between two edges."""


def test_a_middle_band_runs_from_its_edge_to_one_below_the_next():
    request = Request(quota={("40-59", "female", 1): 1}, seed=0, frame=BANDED)
    assert given_of(("40-59", "female", 1), request) == {
        "age": {"range": [40, 59]},
        "sex": {"in": [0]},
        UCI_FRAME.label: {"in": [1]},
    }


def test_a_fractional_fields_band_ends_one_place_of_precision_below_the_next_edge():
    frame = dataclasses.replace(BANDED, fractional=(*BANDED.fractional, "age"), fraction_digits=2)
    request = Request(quota={("<40", "male", 0): 1}, seed=0, frame=frame)
    given = given_of(("<40", "male", 0), request)
    assert given["age"] == {"range": [18, 39.99]}
    request = Request(quota={("40-59", "male", 0): 1}, seed=0, frame=frame)
    assert given_of(("40-59", "male", 0), request)["age"] == {"range": [40, 59.99]}


def test_a_request_past_the_limit_is_refused_before_any_draw():
    request = Request(quota={("<40", "male", 0): 5}, seed=0, frame=BANDED)
    drawn: list[int] = []

    def draw(rows: int, given: object) -> pd.DataFrame:
        drawn.append(rows)
        return pd.DataFrame()

    with pytest.raises(BaselineError, match="cannot add 5 rows; it draws at most 4"):
        fill_given(draw, request, method="fake", limit=4)
    assert drawn == []


def test_the_given_fields_are_each_strata_conditions_fields_in_order():
    request = Request(quota={("40-59", "female", 1): 1}, seed=0, frame=BANDED)
    assert given_fields(request) == tuple(given_of(("40-59", "female", 1), request))
    assert given_fields(request) == ("age", "sex", UCI_FRAME.label)
    labels = Request(quota={(1,): 1}, seed=0, frame=BANDED, strata=Strata.LABEL)
    assert given_fields(labels) == (UCI_FRAME.label,)
