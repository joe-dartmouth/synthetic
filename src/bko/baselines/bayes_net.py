"""A Bayesian network learned from the training rows and sampled ancestrally: PrivBayes, no noise.

Each measured field is cut into `BINS` equal-frequency bins, with every age band edge offered as a
cut, so each age state's training rows lie in one band; a coded field (the label included) keeps
as its states the codes its training rows hold. GreedyBayes (Zhang et al. 2014) orders the fields:
the first is given, and each next field is the one whose best parent set, `min(k, placed)` fields
already placed, shares the most mutual information with it; ties fall to the first field in the
frame's order, then to the first parent set in placement order. Each field's distribution given
its parents is the BDeu posterior mean at equivalent sample size `ESS`, so a parent configuration
no training row shows gets the uniform prior. A record is drawn field by field in that order, and
each field's value is copied from a training row whose state for that field is the drawn one. ADR
`research/bayesian-network-baseline` records the choices and where they depart from PrivBayes.
`tests/test_baselines_bayes_net_oracle.py` holds the rows and the generator against a frozen oracle.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from operator import itemgetter
from types import MappingProxyType
from typing import Final

import numpy as np
import pandas as pd

from bko.baselines.errors import ShortfallError
from bko.baselines.fills import fill_names
from bko.baselines.records import Baseline, derived_seed, unit_weights
from bko.baselines.request import Request
from bko.baselines.synthesizers import fill, holding
from bko.datasets.frames import FrameSpec


logger = logging.getLogger(__name__)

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
        states: The training rows' states, one integer column per field, on their index. They
            must not change after construction: `donors` is read from them once.
        donors: Each field's rows in a stable order of their states, and each state's offset into
            it: state `s` holds rows `order[start[s]:start[s + 1]]`, in row order, and `start`
            spans every state the field's arity names. Both arrays are read-only.
    """

    cuts: Mapping[str, tuple[float, ...]]
    codes: Mapping[str, tuple[int, ...]]
    states: pd.DataFrame
    donors: Mapping[str, tuple[np.ndarray, np.ndarray]] = dataclasses.field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Sort each field's rows by state once, so a donor copy reads them without masking."""
        donors: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name in self.states.columns:
            held = self.states[name].to_numpy(dtype=np.int64)
            counts = np.bincount(held, minlength=self.arity(name))
            start = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
            order = np.argsort(held, kind="stable")
            order.flags.writeable = False
            start.flags.writeable = False
            donors[name] = (order, start)
        object.__setattr__(self, "donors", MappingProxyType(donors))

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


def discretize(train: pd.DataFrame, frame: FrameSpec) -> Bins:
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
    """The empirical mutual information, in nats, between `field` and the joint `parents`.

    Each row's parents and field are one mixed-radix code, each radix the column's largest state
    plus one; the terms are summed in the order each (parents, field) pair first occurs.

    Raises:
        ValueError: If the product of the radices passes 2**62.
    """
    rows = len(states)
    if rows == 0:
        return 0.0
    columns = [states[name].to_numpy(dtype=np.int64) for name in (*parents, field)]
    radices = [int(column.max()) + 1 for column in columns]
    _refuse_overflow(radices, f"{field} and {list(parents)}")
    code = np.zeros(rows, dtype=np.int64)
    for column, radix in zip(columns, radices, strict=True):
        code = code * radix + column
    pairs, first, counts = np.unique(code, return_index=True, return_counts=True)
    joint, child = np.divmod(pairs, radices[-1])
    # Pairs sort by code, so each parent configuration's pairs are adjacent.
    starts = np.flatnonzero(np.concatenate(([True], joint[1:] != joint[:-1])))
    sizes = np.diff(np.concatenate((starts, [len(joint)])))
    left = np.repeat(np.add.reduceat(counts, starts), sizes)
    right = np.bincount(columns[-1], minlength=radices[-1])[child]
    order = np.argsort(first)
    return sum(
        n / rows * math.log(n * rows / (p * c))
        for n, p, c in zip(
            counts[order].tolist(), left[order].tolist(), right[order].tolist(), strict=True
        )
    )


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
    frame: FrameSpec,
) -> pd.DataFrame:
    """Each field's value from a uniformly chosen training donor in its drawn state."""
    out = pd.DataFrame(index=range(rows))
    for field in frame.columns:
        order, start = bins.donors[field]
        held = np.diff(start)
        states = np.asarray(drawn[field], dtype=np.int64)
        empty = [
            int(state)
            for state in np.unique(states)
            if state < 0 or state >= len(held) or held[state] == 0
        ]
        if empty:
            msg = f"field {field} has no training donor in drawn state {empty}"
            raise ValueError(msg)
        sizes = held[states].astype(np.int64)
        picks = rng.integers(0, sizes, dtype=np.int64)
        out[field] = train[field].to_numpy()[order[start[states] + picks]]
    return out.astype(dict(frame.dtypes))


def draw(
    network: Network,
    bins: Bins,
    train: pd.DataFrame,
    rows: int,
    rng: np.random.Generator,
    frame: FrameSpec,
) -> pd.DataFrame:
    """`rows` records sampled from `network`, each field's value a training donor's in its state.

    The draw reads `rng` as a row-by-row draw would, in the order ADR
    `research/bayesian-network-baseline` fixes, so the generator ends where a row-by-row draw
    leaves it.

    Raises:
        ValueError: A node's chances are not finite and non-negative with a positive sum, a
            parent's drawn state reaches that parent's arity, the product of a node's parent
            arities passes 2**62, or a drawn state has no training donor.
    """
    drawn: dict[str, np.ndarray] = {}
    arity = {node.field: node.arity for node in network.nodes}
    for node in network.nodes:
        uniforms = rng.random(rows)
        states = np.empty(rows, dtype=int)
        if node.parents:
            # Each row's parent states as one mixed-radix code, each parent node's arity its radix,
            # so ascending codes order the configurations as a lexicographic sort would.
            radices = [arity[parent] for parent in node.parents]
            _refuse_overflow(radices, f"{node.field}'s parents {list(node.parents)}")
            code = np.zeros(rows, dtype=np.int64)
            for parent, radix in zip(node.parents, radices, strict=True):
                past = drawn[parent][drawn[parent] >= radix]
                if past.size:
                    msg = (
                        f"node {node.field}'s parent {parent} drew state {int(past.min())}, "
                        f"at or past its arity {radix}"
                    )
                    raise ValueError(msg)
                code = code * radix + drawn[parent]
            present = np.unique(code)
            which = np.searchsorted(present, code)
            keys = [tuple(int(v) for v in np.unravel_index(at, radices)) for at in present]
        else:
            which = np.zeros(rows, dtype=int)
            keys = [()]
        for index, key in enumerate(keys):
            cdf = _cdf(node, key)
            mask = which == index
            states[mask] = cdf.searchsorted(uniforms[mask], side="right")
        drawn[node.field] = states
    return _copy_donors(drawn, bins, train, rows, rng, frame)


def bayes_net(train: pd.DataFrame, request: Request) -> Baseline:
    """The network learned on `train`, records drawn until each stratum holds its quota.

    The first field is `frame.columns[derived_seed(seed, "bayes-net") % len(frame.columns)]`, and
    every draw reads `default_rng(derived_seed(seed, "bayes-net"))`, so the seed alone decides the
    rows and no global generator is read or moved. Logs one
    `fit holdout=%d fill=%s method=bayes-net seconds=%.1f` line, naming the harness fill
    (`bko.baselines.fills`). The params name the request's seed, the first field, `k`, `BINS`, the
    equivalent sample size, each field's states and the learned edges, each `[parent, child]` in
    drawing order.

    Raises:
        BaselineError: As `fill`, if the draws cannot meet the quota.
        ShortfallError: As `fill`, holding the rows kept as the method's baseline, which a harness
            may score as a partial fill.
    """
    frame = request.frame
    rows = train.loc[:, list(frame.columns)].reset_index(drop=True)
    seed = derived_seed(request.seed, "bayes-net")
    first = frame.columns[seed % len(frame.columns)]
    start = time.perf_counter()
    bins = discretize(rows, frame)
    network = learn(bins, first=first)
    logger.info(
        "fit holdout=%d fill=%s method=bayes-net seconds=%.1f",
        *fill_names(),
        time.perf_counter() - start,
    )
    rng = np.random.default_rng(seed)
    params = {
        "seed": request.seed,
        "first": first,
        "k": K,
        "bins": BINS,
        "ess": ESS,
        "states": {field: bins.arity(field) for field in frame.columns},
        "edges": [list(edge) for edge in network.edges],
    }
    try:
        added = fill(
            lambda size: draw(network, bins, rows, size, rng, frame), request, method="bayes-net"
        )
    except ShortfallError as exc:
        raise holding(exc, train, params) from None
    return Baseline(added=added, weights=unit_weights(train), params=params)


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


def _refuse_overflow(radices: Sequence[int], what: str) -> None:
    """Refuse mixed-radix codes over `radices` that could pass 2**62, naming `what` they code.

    Raises:
        ValueError: If the product of `radices` passes 2**62.
    """
    product = math.prod(radices)
    if product > 2**62:
        msg = (
            f"the states of {what} need more than 2**62 codes: radices {list(radices)}, "
            f"product {product}"
        )
        raise ValueError(msg)


def _node(bins: Bins, field: str, parents: tuple[str, ...]) -> Node:
    """`field`'s BDeu posterior mean given `parents`, over every configuration the rows show.

    Raises:
        ValueError: If the product of the parents' arities and the field's passes 2**62.
    """
    arity = bins.arity(field)
    configurations = math.prod(bins.arity(parent) for parent in parents)
    prior = ESS / (configurations * arity)
    radices = [bins.arity(parent) for parent in parents]
    _refuse_overflow([*radices, arity], f"{field} and {list(parents)}")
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
