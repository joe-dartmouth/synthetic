"""`bench/cuts/fit.py` under the real CuTS on CUDA, run by `make cuts-test`.

Not part of the gate, which never imports torch: this drives the script through the in-lock
runner, `bko.baselines.bench`, with the interpreter of `bench/cuts/.venv` (`make cuts-env`), on
the common split every comparator is tested on, at the spec's device with its epochs cut and the
UCI frame's constraints, one implication among them, in place of the Diabetes frame's (ADR
`research/modern-comparators`). The script's refusals and its program and condition writing run
on fixtures.
"""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

from bko.baselines.bench import BENCH, FIT_SINK, bench_method
from bko.baselines.cuts_constraints import constraints
from bko.baselines.errors import ShortfallError
from bko.baselines.request import Method
from bko.datasets.uci import UCI_FRAME
from bko.ontology.mapping import FIELD_MAPPINGS
from tests._baselines_fixtures import EVALUATION_COLUMNS, QUOTA, cells_of, common_split


HERE = Path(__file__).resolve().parents[1]
PYTHON = HERE / ".venv" / "bin" / "python"
LOCK = HERE / "upstream.lock"
CUT = (("base_model_epochs", 3), ("finetuning_epochs", 2))
PAIRS = (("HP:0001681", "HP:0100749"),)
"""A pair over UCI's mapped fields, angina pectoris under chest pain, so the fit fine-tunes on an
implication as it does on the Diabetes frame's."""


def _fit_module() -> ModuleType:
    """`fit.py` loaded in the lock's interpreter; it imports only the standard library at load."""
    spec = importlib.util.spec_from_file_location("cuts_fit", HERE / "fit.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fill() -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """The kept rows of one real fill of the common split, epochs cut, and its fit records."""
    assert PYTHON.is_file(), "no bench/cuts/.venv; run make cuts-env"
    train, request = common_split()
    parameters = (*CUT, *constraints(FIELD_MAPPINGS, PAIRS, UCI_FRAME))
    records: list[dict[str, object]] = []
    token = FIT_SINK.set(lambda record: records.append(dict(record)))
    try:
        baseline = bench_method(replace(BENCH[Method.CUTS], parameters=parameters))(train, request)
    finally:
        FIT_SINK.reset(token)
    return baseline.added, records


def test_a_given_cell_is_the_samplers_row_constraint():
    fit = _fit_module()
    features = {"age": None, "sex": ["0", "1"], "target": ["0", "1"]}
    given = {"age": {"range": [40, 49]}, "sex": {"in": [1]}, "target": {"in": [0, 1]}}
    lines = [("ROW CONSTRAINT", fit._condition(name, c, features)) for name, c in given.items()]
    knowledge = [("IMPLICATION", "sex == 1 IMPLIES target == 1")]
    assert fit._program("uci", [*lines, *knowledge]) == (
        "SYNTHESIZE: uci;\n"
        "    ENFORCE: ROW CONSTRAINT: age >= 40 AND age <= 49;\n"
        "    ENFORCE: ROW CONSTRAINT: sex == 1;\n"
        "    ENFORCE: ROW CONSTRAINT: (target == 0 OR target == 1);\n"
        "    ENFORCE: IMPLICATION: sex == 1 IMPLIES target == 1;\n"
        "END;\n"
    )


def test_the_uci_fixture_carries_an_implication():
    found = dict(constraints(FIELD_MAPPINGS, PAIRS, UCI_FRAME))
    lines = _fit_module()._lines(found)
    assert lines[-1] == ("IMPLICATION", "((cp == 1) OR (exang == 1)) IMPLIES cp in {1, 2, 3}")
    assert [kind for kind, _ in lines[:-1]] == ["ROW CONSTRAINT"] * (len(lines) - 1)


@pytest.mark.parametrize(
    ("parameters", "problem"),
    [
        ({"frame": "uci", "row_constraints": []}, r"lack \['implications'\]"),
        ({"frame": "diabetes", "row_constraints": [], "implications": []}, "diabetes's, not uci's"),
    ],
    ids=["missing", "frame"],
)
def test_parameters_without_ks_constraints_or_for_another_frame_are_refused(parameters, problem):
    with pytest.raises(SystemExit, match=problem):
        _fit_module()._check(parameters, {"frame": "uci"})


SCHEMA = {
    "frame": "uci",
    "label": "target",
    "columns": [
        {"name": "target", "kind": "label", "codes": [0, 1]},
        {"name": "age", "kind": "whole", "range": [0, 120]},
        {"name": "sex", "kind": "categorical", "codes": [0, 1]},
    ],
}


def test_the_features_hold_codes_as_strings_and_the_label_last():
    assert _fit_module()._features(SCHEMA) == {
        "age": None,
        "sex": ["0", "1"],
        "target": ["0", "1"],
    }


def test_a_label_with_other_than_two_codes_is_refused():
    columns = [{**c, "codes": [0, 1, 2]} if c["kind"] == "label" else c for c in SCHEMA["columns"]]
    with pytest.raises(SystemExit, match="cuts needs a binary label"):
        _fit_module()._features({**SCHEMA, "columns": columns})


def test_a_numeric_code_set_is_written_as_its_values_and_a_code_must_be_whole():
    fit = _fit_module()
    features = {"age": None, "sex": ["0", "1"]}
    assert fit._condition("age", {"in": [40.0, 41.0]}, features) == ("(age == 40.0 OR age == 41.0)")
    assert fit._condition("sex", {"in": [1.0]}, features) == "sex == 1"
    with pytest.raises(SystemExit, match=r"whole number, not 1\.5"):
        fit._condition("sex", {"in": [1.5]}, features)


def test_the_same_seed_gives_equal_rows_on_this_device():
    first, [record] = fill()
    second, _ = fill()
    assert first.to_csv() == second.to_csv()
    assert record["device"] == BENCH[Method.CUTS].device
    url, commit = LOCK.read_text(encoding="utf-8").split()
    assert str(record["implementation"]).startswith(f"CuTS {url}@{commit}, ")
    assert record["error"] is None


def test_a_draw_returns_the_frames_columns():
    added, [record] = fill()
    assert list(added.columns) == EVALUATION_COLUMNS
    assert cells_of(added) == QUOTA
    assert record["kept_rows"] == sum(QUOTA.values())


def test_a_program_no_row_can_meet_draws_none_and_is_a_shortfall():
    train, request = common_split()
    found = dict(constraints(FIELD_MAPPINGS, PAIRS, UCI_FRAME))
    never = {
        **dict(CUT),
        **found,
        "row_constraints": (*found["row_constraints"], "sex == 0", "sex == 1"),
    }
    spec = replace(BENCH[Method.CUTS], parameters=tuple(never.items()), limit=request.rows)
    with pytest.raises(ShortfallError) as raised:
        bench_method(spec)(train, request)
    assert raised.value.added.empty
