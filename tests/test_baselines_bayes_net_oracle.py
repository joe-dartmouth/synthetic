"""The live Bayesian network returns the frozen oracle's information, network, rows and generator.

`tests/_bayes_net_oracle.py` holds `bko.baselines.bayes_net` as commit cf26f5c2f does. Each case
is checked at seeds 0-4 on a frame built to reach the paths a faster implementation could break:
duplicated columns (exact ties in mutual information), a column that differs in one row (a near
tie), a constant measured field and a coded field with one state, a fractional field, a state
whose donor pool holds one row, and states more than 16 training rows share (a heuristic: an
unstable sort tends to agree with a stable one on short runs, so a tie needs many rows to tell
them apart; `kind="stable"` is the guarantee). The draws add networks whose node arity differs
from its field's bins, and a zero-row draw.
"""

from __future__ import annotations

import ast
import builtins
import functools
import itertools
import re
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest

import bko.baselines.bayes_net as live
import tests._bayes_net_oracle as oracle
from bko.baselines.errors import ShortfallError
from bko.baselines.records import derived_seed
from bko.baselines.request import Request, Stratum
from bko.baselines.synthesizers import fill
from bko.datasets.frames import FrameSpec, RangeConstraint
from bko.datasets.uci import UCI_FRAME
from tests._baselines_fixtures import EDGE, full_records


SEEDS = range(5)
DRAWN = 300
MODULES: tuple[ModuleType, ...] = (live, oracle)
"""The live network, then the oracle, typed alike so a loop calls either."""


def _range(field: str, low: float, high: float) -> RangeConstraint:
    return RangeConstraint(field=field, unit="u", low=low, high=high, source="test", limits="test")


MIXED = FrameSpec(
    name="mixed",
    features=("age", "sex", "dup_a", "dup_b", "near", "const", "one", "level", "rare"),
    numeric=("age", "const", "level"),
    fractional=("level",),
    fraction_digits=2,
    categorical=("sex", "dup_a", "dup_b", "near", "one", "rare"),
    codebook={
        "sex": {0: "female", 1: "male"},
        "dup_a": {0: "a0", 1: "a1", 2: "a2"},
        "dup_b": {0: "b0", 1: "b1", 2: "b2"},
        "near": {0: "n0", 1: "n1", 2: "n2"},
        "one": {0: "o0", 1: "o1", 2: "o2"},
        "rare": {0: "r0", 1: "r1", 2: "r2", 3: "r3"},
    },
    descriptions={
        "age": "age",
        "sex": "sex",
        "dup_a": "a coded field",
        "dup_b": "a copy of dup_a",
        "near": "dup_a but for one row",
        "const": "one value",
        "one": "a coded field that holds one code",
        "level": "a fractional level",
        "rare": "a coded field one row holds code 3 of",
        "target": "the label",
    },
    ranges=(_range("age", 30, 90), _range("const", 0, 10), _range("level", 0, 10)),
    label_codes=(0, 1),
    label_meanings={0: "absent", 1: "present"},
    edges=(45, 70),
    study="network oracle checks",
    cohort="test record",
)
"""A frame whose fields reach every tie, one-state, fractional and thin-pool path."""


def _mixed_train(seed: int) -> pd.DataFrame:
    """Up to 1,000 rows of `MIXED` drawn at `seed`."""
    rng = np.random.default_rng(seed)
    rows = 600 + 80 * seed
    age = rng.integers(30, 90, rows)
    sex = rng.integers(0, 2, rows)
    dup_a = (age // 20 + sex + (rng.random(rows) < 0.3)) % 3
    near = dup_a.copy()
    near[0] = (near[0] + 1) % 3
    target = ((dup_a + (rng.random(rows) < 0.2)) % 2).astype(int)
    rare = rng.integers(0, 3, rows)
    rare[0] = 3
    return pd.DataFrame(
        {
            "age": age,
            "sex": sex,
            "dup_a": dup_a,
            "dup_b": dup_a.copy(),
            "near": near,
            "const": np.full(rows, 5),
            "one": np.ones(rows, dtype=int),
            "level": np.round(rng.uniform(0.5, 4.5, rows) + 0.5 * target, 2),
            "rare": rare,
            "target": target,
        }
    ).astype(dict(MIXED.dtypes))


@functools.cache
def _cases(seed: int) -> dict[str, tuple[pd.DataFrame, FrameSpec, str]]:
    """Each case's training rows, frame and first field at `seed`."""
    mixed = _mixed_train(seed)
    uci = full_records(20)
    # Every row of `ca` 3 but the first moves to 2, so state 3's donor pool holds one row.
    threes = uci.index[uci["ca"] == 3]
    uci.loc[threes[1:], "ca"] = 2
    return {
        "mixed": (mixed, MIXED, MIXED.columns[seed % len(MIXED.columns)]),
        "uci": (uci, UCI_FRAME, UCI_FRAME.columns[seed % len(UCI_FRAME.columns)]),
    }


CASES = [(name, seed) for name in ("mixed", "uci") for seed in SEEDS]
IDS = [f"{name}-{seed}" for name, seed in CASES]


def test_the_mixed_frame_reaches_every_path():
    for seed in SEEDS:
        train, frame, _ = _cases(seed)["mixed"]
        assert len(train) <= 1000
        bins = live.discretize(train, frame)
        assert bins.arity("const") == 1
        assert bins.arity("one") == 1
        assert bins.arity("level") > 1
        assert train["level"].ne(train["level"].round()).any()
        assert (bins.states["rare"] == 3).sum() == 1
        assert bins.states["age"].value_counts().max() > 16
        tie = [live.mutual_information(bins.states, f, ["sex", "age"]) for f in ("dup_a", "dup_b")]
        assert tie[0] == tie[1]
        near = live.mutual_information(bins.states, "near", ["sex", "age"])
        assert near != tie[0]
        assert abs(near - tie[0]) < 0.01


@pytest.mark.parametrize(("name", "seed"), CASES, ids=IDS)
def test_every_mutual_information_has_equal_float_hex(name: str, seed: int):
    train, frame, _ = _cases(seed)[name]
    states = live.discretize(train, frame).states
    fields = list(frame.columns)
    for field in fields:
        others = [other for other in fields if other != field]
        for size in range(1, live.K + 1):
            for parents in itertools.permutations(others, size):
                want = oracle.mutual_information(states, field, parents)
                got = live.mutual_information(states, field, parents)
                assert float(got).hex() == float(want).hex(), (field, parents)


def _bins_equal(got: live.Bins, want: oracle.Bins) -> None:
    assert dict(got.cuts) == dict(want.cuts)
    assert all(type(cut) is float for cuts in got.cuts.values() for cut in cuts)
    assert dict(got.codes) == dict(want.codes)
    pd.testing.assert_frame_equal(got.states, want.states)


def _tables(network: live.Network | oracle.Network) -> list[tuple]:
    return [
        (
            node.field,
            node.parents,
            node.arity,
            {key: tuple(float(p).hex() for p in chances) for key, chances in node.table.items()},
        )
        for node in network.nodes
    ]


@pytest.mark.parametrize(("name", "seed"), CASES, ids=IDS)
def test_networks_equal(name: str, seed: int):
    train, frame, first = _cases(seed)[name]
    got_bins = live.discretize(train, frame)
    want_bins = oracle.discretize(train, frame)
    _bins_equal(got_bins, want_bins)
    got = live.learn(got_bins, first=first)
    want = oracle.learn(want_bins, first=first)
    assert got.edges == want.edges
    assert _tables(got) == _tables(want)
    for node in got.nodes:
        assert all(type(state) is int for key in node.table for state in key), node.field
        assert all(type(p) is float for chances in node.table.values() for p in chances)


def _variants(
    network: live.Network | oracle.Network,
    bins: live.Bins | oracle.Bins,
    module: ModuleType,
    frame: FrameSpec,
) -> dict:
    """The learned network and three edits of it, built from `module`'s own classes.

    `narrow` draws `level` (UCI's `chol`) over fewer states than its bins hold, from
    an empty table, so every configuration takes the uniform prior; `wide` gives the first node
    two states more than its bins, at zero chance; `thin` draws `rare` (UCI's `ca`) uniformly
    with no parents, so a state whose donor pool holds one row is drawn many times.
    """
    nodes = list(network.nodes)
    narrow_field = "level" if "level" in frame.columns else "chol"
    thin_field = "rare" if "rare" in frame.columns else "ca"
    narrow, thin = list(nodes), list(nodes)
    for at, node in enumerate(nodes):
        if node.field == narrow_field:
            narrow[at] = module.Node(node.field, node.parents, {}, bins.arity(node.field) - 1)
        if node.field == thin_field:
            arity = bins.arity(node.field)
            thin[at] = module.Node(node.field, (), {(): tuple([1.0 / arity] * arity)}, arity)
    root = nodes[0]
    arity = bins.arity(root.field)
    chances = tuple([1.0 / arity] * arity + [0.0, 0.0])
    wide = [module.Node(root.field, (), {(): chances}, arity + 2), *nodes[1:]]
    return {
        "learned": network,
        "narrow": module.Network(tuple(narrow)),
        "wide": module.Network(tuple(wide)),
        "thin": module.Network(tuple(thin)),
    }


def _side(module: ModuleType, name: str, seed: int) -> dict[str, tuple[list, list]]:
    """Each variant's draws by `module`: 300 rows, none, then 300, and the generator after each."""
    train, frame, first = _cases(seed)[name]
    kept = train.copy()
    bins = module.discretize(train, frame)
    variants = _variants(module.learn(bins, first=first), bins, module, frame)
    out: dict[str, tuple[list, list]] = {}
    for variant, network in variants.items():
        rng = np.random.default_rng(seed)
        frames, states = [], []
        for rows in (DRAWN, 0, DRAWN):
            frames.append(module.draw(network, bins, train, rows, rng, frame))
            states.append(rng.bit_generator.state)
        out[variant] = (frames, states)
    pd.testing.assert_frame_equal(train, kept, check_exact=True)
    return out


@functools.cache
def _drawn(name: str, seed: int) -> dict[str, tuple]:
    """Each variant's live draws beside the oracle's."""
    got, want = _side(live, name, seed), _side(oracle, name, seed)
    return {variant: (got[variant], want[variant]) for variant in got}


@pytest.mark.parametrize(("name", "seed"), CASES, ids=IDS)
def test_rows_and_generator_state_equal_after_draw(name: str, seed: int):
    drawn = _drawn(name, seed)
    for variant, ((got, got_states), (want, want_states)) in drawn.items():
        for got_rows, want_rows in zip(got, want, strict=True):
            pd.testing.assert_frame_equal(got_rows, want_rows, check_exact=True)
        assert got_states == want_states, variant
        assert [len(rows) for rows in got] == [DRAWN, 0, DRAWN]
        assert list(got[1].columns) == list(_cases(seed)[name][1].columns)
        assert got_states[0] == got_states[1], variant
    (thin, _), _ = drawn["thin"]
    thin_field = "rare" if name == "mixed" else "ca"
    assert (_cases(seed)[name][0][thin_field] == 3).sum() == 1
    assert (pd.concat(thin)[thin_field] == 3).sum() > 1


SHORT_QUOTA: dict[Stratum, int] = {(f">={EDGE}", "female", 1): 10}


@pytest.mark.parametrize("seed", SEEDS)
def test_the_shortfall_path_keeps_equal_rows(monkeypatch: pytest.MonkeyPatch, seed: int):
    train = full_records(20)
    limited = functools.partial(fill, batch=10, limit=10)
    monkeypatch.setattr(live, "fill", limited)
    request = Request(quota=SHORT_QUOTA, seed=seed, frame=UCI_FRAME)
    with pytest.raises(ShortfallError) as got:
        live.bayes_net(train, request)
    rows = train.loc[:, list(UCI_FRAME.columns)].reset_index(drop=True)
    derived = derived_seed(seed, "bayes-net")
    bins = oracle.discretize(rows, UCI_FRAME)
    network = oracle.learn(bins, first=UCI_FRAME.columns[derived % len(UCI_FRAME.columns)])
    rng = np.random.default_rng(derived)
    with pytest.raises(ShortfallError) as want:
        limited(
            lambda size: oracle.draw(network, bins, rows, size, rng, UCI_FRAME),
            request,
            method="bayes-net",
        )
    assert got.value.short == want.value.short
    pd.testing.assert_frame_equal(got.value.added, want.value.added, check_exact=True)


def test_the_oracle_imports_nothing_from_bko():
    tree = ast.parse(Path(oracle.__file__).read_text(encoding="utf-8"))
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert names
    assert not any(name.split(".")[0] in {"bko", "tests"} for name in names)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_successful_fill_keeps_equal_rows_and_params(seed: int):
    train = full_records(20)
    quota: dict[Stratum, int] = {(f">={EDGE}", "female", 1): 3, (f"<{EDGE}", "male", 0): 2}
    request = Request(quota=quota, seed=seed, frame=UCI_FRAME)
    got = live.bayes_net(train, request)
    rows = train.loc[:, list(UCI_FRAME.columns)].reset_index(drop=True)
    derived = derived_seed(seed, "bayes-net")
    first = UCI_FRAME.columns[derived % len(UCI_FRAME.columns)]
    bins = oracle.discretize(rows, UCI_FRAME)
    network = oracle.learn(bins, first=first)
    rng = np.random.default_rng(derived)
    want = fill(
        lambda size: oracle.draw(network, bins, rows, size, rng, UCI_FRAME),
        request,
        method="bayes-net",
    )
    pd.testing.assert_frame_equal(got.added, want, check_exact=True)
    assert got.params["first"] == first
    assert got.params["edges"] == [list(edge) for edge in network.edges]
    assert got.params["states"] == {field: bins.arity(field) for field in UCI_FRAME.columns}


@pytest.mark.parametrize(("name", "seed"), CASES, ids=IDS)
def test_three_parents_learn_and_draw_equal(name: str, seed: int):
    train, frame, first = _cases(seed)[name]
    got_bins, want_bins = live.discretize(train, frame), oracle.discretize(train, frame)
    got = live.learn(got_bins, k=3, first=first)
    want = oracle.learn(want_bins, k=3, first=first)
    assert got.edges == want.edges
    assert max(len(node.parents) for node in got.nodes) == 3
    assert _tables(got) == _tables(want)
    got_rng, want_rng = np.random.default_rng(seed), np.random.default_rng(seed)
    got_rows = live.draw(got, got_bins, train, DRAWN, got_rng, frame)
    want_rows = oracle.draw(want, want_bins, train, DRAWN, want_rng, frame)
    pd.testing.assert_frame_equal(got_rows, want_rows, check_exact=True)
    assert got_rng.bit_generator.state == want_rng.bit_generator.state


def _spied(monkeypatch: pytest.MonkeyPatch, module: ModuleType) -> list[list[float]]:
    """Each call of `sum` in `module`, its terms as they arrived, through the builtin."""
    calls: list[list[float]] = []

    def recorder(terms: Iterable[float], /, start: float = 0) -> float:
        kept = list(terms)
        calls.append(kept)
        return builtins.sum(kept, start)

    monkeypatch.setattr(module, "sum", recorder, raising=False)
    return calls


@pytest.mark.parametrize(("name", "seed"), CASES, ids=IDS)
def test_information_terms_arrive_in_the_oracles_order(
    monkeypatch: pytest.MonkeyPatch, name: str, seed: int
):
    train, frame, _ = _cases(seed)[name]
    states = live.discretize(train, frame).states
    got_calls, want_calls = _spied(monkeypatch, live), _spied(monkeypatch, oracle)
    fields = list(frame.columns)
    for field in fields:
        for parents in itertools.permutations([f for f in fields if f != field], 2):
            before = len(got_calls)
            live.mutual_information(states, field, parents)
            oracle.mutual_information(states, field, parents)
            assert len(got_calls) == before + 1, (field, parents)
            got = [float(term).hex() for term in got_calls[-1]]
            assert got == [float(term).hex() for term in want_calls[-1]], (field, parents)


def _wide(
    network: live.Network | oracle.Network, bins: live.Bins | oracle.Bins, module: ModuleType
):
    """The network with its first node given two more states than its bins, each at even chance."""
    root, *rest = network.nodes
    arity = bins.arity(root.field) + 2
    widened = module.Node(root.field, (), {(): tuple([1.0 / arity] * arity)}, arity)
    return module.Network((widened, *rest))


@pytest.mark.parametrize(("name", "seed"), CASES, ids=IDS)
def test_a_drawn_state_past_the_bins_is_refused_as_the_oracle_refuses(name: str, seed: int):
    train, frame, first = _cases(seed)[name]
    raised: list[tuple[str, Mapping[str, Any]]] = []
    for module in MODULES:
        bins = module.discretize(train, frame)
        network = _wide(module.learn(bins, first=first), bins, module)
        assert network.nodes[1].parents == (network.nodes[0].field,)
        rng = np.random.default_rng(seed)
        with pytest.raises(ValueError, match="has no training donor in drawn state") as caught:
            module.draw(network, bins, train, DRAWN, rng, frame)
        raised.append((str(caught.value), rng.bit_generator.state))
    assert raised[0] == raised[1]


@pytest.mark.parametrize("state", [-1, 4])
def test_a_negative_or_unheld_donor_state_is_refused(state: int):
    train, frame, _ = _cases(0)["uci"]
    rows = 6
    drawn = {field: np.zeros(rows, dtype=int) for field in frame.columns}
    drawn["ca"] = np.array([0, state, 1, state, 2, 3])
    messages = []
    for module in MODULES:
        bins = module.discretize(train, frame)
        assert bins.arity("ca") == 4
        with pytest.raises(ValueError, match="has no training donor") as caught:
            module._copy_donors(drawn, bins, train, rows, np.random.default_rng(0), frame)
        messages.append(str(caught.value))
    assert messages[0] == messages[1] == f"field ca has no training donor in drawn state [{state}]"


def test_zero_rows_hold_no_information():
    empty = pd.DataFrame({"a": np.array([], dtype=int), "b": np.array([], dtype=int)})
    got = live.mutual_information(empty, "b", ["a"])
    assert got == oracle.mutual_information(empty, "b", ["a"])
    assert type(got) is float
    assert got.hex() == "0x0.0p+0"


def test_information_codes_up_to_two_to_the_62nd():
    top = 2**31 - 1
    states = pd.DataFrame({"a": [0, top, 5], "b": [top, 0, 5]})
    got = live.mutual_information(states, "b", ["a"])
    assert float(got).hex() == float(oracle.mutual_information(states, "b", ["a"])).hex()
    states.loc[2, "b"] = top + 1
    radices = [2**31, 2**31 + 1]
    msg = (
        f"the states of b and ['a'] need more than 2**62 codes: radices {radices}, "
        f"product {radices[0] * radices[1]}"
    )
    with pytest.raises(ValueError, match=re.escape(msg)):
        live.mutual_information(states, "b", ["a"])


def _given(arities: dict[str, int], table: dict[str, tuple[float, ...]]) -> live.Network:
    """`MIXED`'s fields as roots at state 0, but `arities` and `table`, then `target` given both."""
    nodes = [
        live.Node(field, (), {(): table.get(field, (1.0,))}, arities.get(field, 1))
        for field in MIXED.columns
        if field != MIXED.label
    ]
    return live.Network((*nodes, live.Node(MIXED.label, tuple(arities), {}, 2)))


def test_draw_codes_parent_states_up_to_two_to_the_62nd():
    train, frame, _ = _cases(0)["mixed"]
    bins = live.discretize(train, frame)
    rng = np.random.default_rng(0)
    rows = live.draw(_given({"sex": 2**31, "dup_a": 2**31}, {}), bins, train, 5, rng, frame)
    assert len(rows) == 5
    over = _given({"sex": 2**31, "dup_a": 2**31 + 1}, {})
    with pytest.raises(ValueError, match=r"target's parents .* need more than 2\*\*62 codes"):
        live.draw(over, bins, train, 5, np.random.default_rng(0), frame)


def test_draw_refuses_a_parent_state_at_its_arity():
    train, frame, _ = _cases(0)["mixed"]
    bins = live.discretize(train, frame)
    network = _given({"sex": 1, "dup_a": 3}, {"sex": (0.0, 1.0)})
    msg = "node target's parent sex drew state 1, at or past its arity 1"
    with pytest.raises(ValueError, match=msg):
        live.draw(network, bins, train, 5, np.random.default_rng(0), frame)


def test_donors_hold_each_states_rows_in_order():
    states = pd.DataFrame({"x": [2, 0, 2, 1, 0, 2, 0], "y": [0, 1, 0, 1, 1, 0, 0]})
    bins = live.Bins({}, {"x": (5, 6, 7, 8, 9), "y": (1, 2, 3)}, states)
    order, start = bins.donors["x"]
    assert order.tolist() == [1, 4, 6, 3, 0, 2, 5]
    assert start.tolist() == [0, 3, 4, 7, 7, 7]
    order, start = bins.donors["y"]
    assert order.tolist() == [0, 2, 5, 6, 1, 3, 4]
    assert start.tolist() == [0, 4, 7, 7]
    for array in (*bins.donors["x"], *bins.donors["y"]):
        assert not array.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 1


COMMIT = "cf26f5c2f"
COPIED = (
    *("BINS", "ESS", "K", "Bins", "Node", "Network", "discretize", "mutual_information", "learn"),
    *("_cdf", "_copy_donors", "draw", "_occupied", "_states", "_whole", "_node"),
)


def _segments(text: str) -> dict[str, str]:
    """Each top-level function, class and annotated constant of `text`, decorators included."""
    tree = ast.parse(text)
    lines = text.splitlines()
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            name = node.name
            first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name, first = node.target.id, node.lineno
        else:
            continue
        out[name] = "\n".join(lines[first - 1 : node.end_lineno])
    return out


def test_the_oracle_holds_the_commits_code_but_the_frame_annotation():
    try:
        done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            ["git", "show", f"{COMMIT}:src/bko/baselines/bayes_net.py"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        pytest.skip("git is not installed")
    if done.returncode != 0:
        pytest.skip(f"commit {COMMIT} is absent from this checkout")
    source = _segments(done.stdout)
    frozen = _segments(Path(oracle.__file__).read_text(encoding="utf-8"))
    assert set(frozen) == {*COPIED, "Frame"}
    for name in COPIED:
        assert frozen[name].replace("frame: Frame", "frame: FrameSpec") == source[name], name
