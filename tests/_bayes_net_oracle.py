"""The Bayesian network's discretization, learning and draw as commit cf26f5c2f holds them.

`BINS`, `ESS`, `K`, `Bins`, `Node`, `Network`, `discretize`, `mutual_information`, `learn`,
`_cdf`, `_copy_donors`, `draw`, `_occupied`, `_states`, `_whole` and `_node` are copied verbatim
from `src/bko/baselines/bayes_net.py` at that commit; only `frame`'s annotation changes, to the
attributes these functions read. It imports nothing from `bko`, so a change to the live network
is checked against these bytes rather than against itself
(`tests/test_baselines_bayes_net_oracle.py`). Never edit it to follow the live code: a deliberate
change to the network's rows is a change to that test, not to this reference.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from operator import itemgetter
from types import MappingProxyType
from typing import Final, Protocol

import numpy as np
import pandas as pd


class Frame(Protocol):
    """What the network reads of a frame: its columns, label, codes, band edges and dtypes."""

    @property
    def columns(self) -> tuple[str, ...]: ...

    @property
    def label(self) -> str: ...

    @property
    def categorical(self) -> tuple[str, ...]: ...

    @property
    def label_codes(self) -> tuple[int, ...]: ...

    @property
    def codebook(self) -> Mapping[str, Mapping[int, str]]: ...

    @property
    def edges(self) -> tuple[int, ...]: ...

    @property
    def dtypes(self) -> Mapping[str, str]: ...


BINS: Final = 5
"""The equal-frequency bins of a measured field, before the band edges are forced."""

ESS: Final = 1.0
"""BDeu's equivalent sample size."""

K: Final = 2
"""The most parents a field takes."""


@dataclass(frozen=True, slots=True, eq=False)
class Bins:
    """Each field's states over the training rows.

    Attributes:
        cuts: Each measured field's cut points, ascending; a value's state is the number of cuts at
            or below it.
        codes: Each coded field's codes; a value's state is its code's position.
        states: The training rows' states, one integer column per field, on their index.
    """

    cuts: Mapping[str, tuple[float, ...]]
    codes: Mapping[str, tuple[int, ...]]
    states: pd.DataFrame

    def arity(self, field: str) -> int:
        """How many states `field` has."""
        if field in self.codes:
            return len(self.codes[field])
        return len(self.cuts[field]) + 1


@dataclass(frozen=True, slots=True, eq=False)
class Node:
    """One field of the network: its parents and its distribution given each of their states.

    Attributes:
        field: The field.
        parents: The fields it is drawn given, in order.
        table: Each parent configuration's probabilities over the field's states.
        arity: How many states the field has.
    """

    field: str
    parents: tuple[str, ...]
    table: Mapping[tuple[int, ...], tuple[float, ...]]
    arity: int

    def chances(self, given: tuple[int, ...]) -> tuple[float, ...]:
        """The field's distribution at parent states `given`; the uniform prior if unseen."""
        return self.table.get(given, tuple([1.0 / self.arity] * self.arity))


@dataclass(frozen=True, slots=True, eq=False)
class Network:
    """The learned network, its nodes in drawing order."""

    nodes: tuple[Node, ...]

    @property
    def edges(self) -> list[tuple[str, str]]:
        """Each (parent, child) pair, in drawing order."""
        return [(parent, node.field) for node in self.nodes for parent in node.parents]


def discretize(train: pd.DataFrame, frame: Frame) -> Bins:
    """Each field of `frame` cut into states over `train`: bins when measured, codes when coded.

    A measured field's cuts are its `BINS - 1` interior quantiles, with each of `frame.edges` added
    for `age`, then each cut that would leave a bin empty removed; a coded field's states are the
    codes, in the frame's order, that `train` holds. Every state holds a training row, and each
    age state's rows lie in one band.
    """
    cuts: dict[str, tuple[float, ...]] = {}
    codes: dict[str, tuple[int, ...]] = {}
    for field in frame.columns:
        if field == frame.label or field in frame.categorical:
            known = frame.label_codes if field == frame.label else tuple(frame.codebook[field])
            present = set(train[field].astype(int))
            codes[field] = tuple(code for code in known if code in present)
        else:
            values = train[field].to_numpy(dtype="float64")
            quantiles = np.quantile(values, [i / BINS for i in range(1, BINS)])
            forced = [float(edge) for edge in frame.edges] if field == "age" else []
            cuts[field] = _occupied(values, sorted({*map(float, quantiles), *forced}))
    states = pd.DataFrame(
        {field: _states(train[field], field, cuts, codes) for field in frame.columns},
        index=train.index,
    )
    return Bins(MappingProxyType(cuts), MappingProxyType(codes), states)


def mutual_information(states: pd.DataFrame, field: str, parents: Sequence[str]) -> float:
    """The empirical mutual information, in nats, between `field` and the joint `parents`."""
    rows = len(states)
    child = states[field].to_numpy()
    joint = [tuple(row) for row in states.loc[:, list(parents)].to_numpy()]
    both = Counter(zip(joint, child, strict=True))
    left = Counter(joint)
    right = Counter(child)
    return sum(n / rows * math.log(n * rows / (left[p] * right[c])) for (p, c), n in both.items())


def learn(bins: Bins, *, k: int = K, first: str) -> Network:
    """GreedyBayes' order and parents over `bins`, each node's table the BDeu posterior mean.

    Raises:
        ValueError: If `first` is not a field of `bins`.
    """
    fields = list(bins.states.columns)
    if first not in fields:
        msg = f"the first field {first!r} is not one of {fields}"
        raise ValueError(msg)
    placed = [first]
    chosen: list[tuple[str, tuple[str, ...]]] = [(first, ())]
    # A (field, parents) pair's information never changes, and later rounds offer it again.
    known: dict[tuple[str, tuple[str, ...]], float] = {}

    def information(field: str, parents: tuple[str, ...]) -> float:
        key = (field, parents)
        if key not in known:
            known[key] = mutual_information(bins.states, field, parents)
        return known[key]

    while len(placed) < len(fields):
        candidates = [
            (information(field, parents), field, parents)
            for field in fields
            if field not in placed
            for parents in itertools.combinations(placed, min(k, len(placed)))
        ]
        # The first of the largest: frame order of fields, then placement order of parent sets.
        _, field, parents = max(candidates, key=itemgetter(0))
        placed.append(field)
        chosen.append((field, parents))
    return Network(tuple(_node(bins, field, parents) for field, parents in chosen))


def _cdf(node: Node, key: tuple[int, ...]) -> np.ndarray:
    """The normalized cumulative chances of `node` given `key`, refused unless drawable."""
    chances = np.asarray(node.chances(key), dtype=float)
    if not (np.isfinite(chances).all() and (chances >= 0).all() and chances.sum() > 0):
        msg = f"chances of {node.field} given {key} are not finite, non-negative and positive"
        raise ValueError(msg)
    cdf = chances.cumsum()
    return cdf / cdf[-1]


def _copy_donors(
    drawn: dict[str, np.ndarray],
    bins: Bins,
    train: pd.DataFrame,
    rows: int,
    rng: np.random.Generator,
    frame: Frame,
) -> pd.DataFrame:
    """Each field's value from a uniformly chosen training donor in its drawn state."""
    out = pd.DataFrame(index=range(rows))
    for field in frame.columns:
        values = train[field].to_numpy()
        held = bins.states[field].to_numpy()
        pools = {int(state): values[held == state] for state in np.unique(drawn[field])}
        empty = sorted(state for state, pool in pools.items() if len(pool) == 0)
        if empty:
            msg = f"field {field} has no training donor in drawn state {empty}"
            raise ValueError(msg)
        sizes = np.array([len(pools[int(state)]) for state in drawn[field]], dtype=np.int64)
        picks = rng.integers(0, sizes, dtype=np.int64)
        out[field] = [
            pools[int(state)][pick] for state, pick in zip(drawn[field], picks, strict=True)
        ]
    return out.astype(dict(frame.dtypes))


def draw(
    network: Network,
    bins: Bins,
    train: pd.DataFrame,
    rows: int,
    rng: np.random.Generator,
    frame: Frame,
) -> pd.DataFrame:
    """`rows` records sampled from `network`, each field's value a training donor's in its state.

    The draw reads `rng` as a row-by-row draw would, in the order ADR
    `research/bayesian-network-baseline` fixes, so the generator ends where a row-by-row draw
    leaves it.

    Raises:
        ValueError: A node's chances are not finite and non-negative with a positive sum, or a
            drawn state has no training donor.
    """
    drawn: dict[str, np.ndarray] = {}
    for node in network.nodes:
        uniforms = rng.random(rows)
        states = np.empty(rows, dtype=int)
        if node.parents:
            given = np.column_stack([drawn[parent] for parent in node.parents])
            configs, which = np.unique(given, axis=0, return_inverse=True)
            keys = [tuple(int(value) for value in config) for config in configs]
        else:
            which = np.zeros(rows, dtype=int)
            keys = [()]
        which = which.reshape(-1)
        for index, key in enumerate(keys):
            cdf = _cdf(node, key)
            mask = which == index
            states[mask] = cdf.searchsorted(uniforms[mask], side="right")
        drawn[node.field] = states
    return _copy_donors(drawn, bins, train, rows, rng, frame)


def _occupied(values: np.ndarray, cuts: list[float]) -> tuple[float, ...]:
    """`cuts` less each one that leaves its bin, the values from the cut before it, empty."""
    kept: list[float] = []
    for cut in cuts:
        low = kept[-1] if kept else -math.inf
        if np.any((values >= low) & (values < cut)) and np.any(values >= cut):
            kept.append(cut)
    return tuple(kept)


def _states(
    column: pd.Series,
    field: str,
    cuts: Mapping[str, tuple[float, ...]],
    codes: Mapping[str, tuple[int, ...]],
) -> np.ndarray:
    """Each value of `column`'s state: its code's place among `codes[field]`, else its bin.

    Raises:
        ValueError: If a coded field holds a missing value or one that is not a whole number.
        KeyError: If a coded field holds a code outside its states.
    """
    if field in codes:
        known = np.asarray(codes[field], dtype=np.int64)
        values = _whole(column, field)
        order = np.argsort(known, kind="stable")
        ranked = known[order]
        at = np.minimum(np.searchsorted(ranked, values), len(ranked) - 1)
        outside = ranked[at] != values if len(ranked) else np.ones(len(values), dtype=bool)
        if outside.any():
            msg = f"{field} holds codes {sorted(set(values[outside].tolist()))} outside its states"
            raise KeyError(msg)
        return order[at].astype(int)
    return np.searchsorted(np.asarray(cuts[field]), column.to_numpy(dtype="float64"), side="right")


def _whole(column: pd.Series, field: str) -> np.ndarray:
    """`column`'s values as whole-number codes.

    Raises:
        ValueError: If a value is missing or not a whole number.
    """
    values = pd.to_numeric(column, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
    if not np.isfinite(values).all() or not (values == np.floor(values)).all():
        msg = f"{field} holds values that are not whole codes"
        raise ValueError(msg)
    return pd.to_numeric(column).to_numpy(dtype=np.int64)


def _node(bins: Bins, field: str, parents: tuple[str, ...]) -> Node:
    """`field`'s BDeu posterior mean given `parents`, over every configuration the rows show."""
    arity = bins.arity(field)
    configurations = math.prod(bins.arity(parent) for parent in parents)
    prior = ESS / (configurations * arity)
    radices = [bins.arity(parent) for parent in parents]
    # Each row's parent configuration as one mixed-radix index, the last parent varying fastest.
    index = np.zeros(len(bins.states), dtype=np.int64)
    for parent, radix in zip(parents, radices, strict=True):
        index = index * radix + bins.states[parent].to_numpy(dtype=np.int64)
    cells = index * arity + bins.states[field].to_numpy(dtype=np.int64)
    counts = np.bincount(cells, minlength=configurations * arity).reshape(configurations, arity)
    table: dict[tuple[int, ...], tuple[float, ...]] = {}
    for at in np.flatnonzero(counts.sum(axis=1)):
        seen = [int(n) for n in counts[at]]
        configuration = tuple(int(v) for v in np.unravel_index(at, radices)) if radices else ()
        table[configuration] = tuple((n + prior) / (sum(seen) + prior * arity) for n in seen)
    return Node(field, parents, table, arity)
