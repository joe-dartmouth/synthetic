"""The field-group match attack and the donor reuse of `python -m bko.evaluate privacy`.

The match attack reads verbatim copies. Its units are the frame's field groups
(`bko.generate.fields.field_groups`) plus a singleton for every column in no group but `sex` and
the label, the same for every arm. A record's score is the largest number of units on which one
added row equals it on every field, a missing value equal to a missing one. Its members,
non-members, scopes and statistics are the distance attack's (`bko.evaluate.attack_stats`).

Donor reuse reads an arm of `DONOR_ARMS` from a re-draw of its gap fill at its `arm` line's seed
(`bko.evaluate.redraw.redraw`) under `trace`'s identity checks: a direct arm's re-drawn rows hash
to the line's sha256, and a perturbation arm's stored rows are their draws outside the perturbed
fields. A training record donates to an added row when the row holds, verbatim, a unit every
field of which its draw read from that record. ADR `research/membership-inference-reading`
records both readings.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import time
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from typing import Final

import numpy as np
import pandas as pd

from bko.baselines.request import Request, Stratum
from bko.datasets.frames import FrameSpec
from bko.evaluate.attack_stats import RATES, SCOPE_FPRS, SCOPES, attack, scopes
from bko.evaluate.coherent import coherent_draws
from bko.evaluate.data import Data, digest
from bko.evaluate.errors import IdentityError
from bko.evaluate.experiment import COHERENT_ARMS, DIRECT_ARMS
from bko.evaluate.holdout_candidates import PERTURBS, Candidate
from bko.evaluate.perturb import unmapped
from bko.evaluate.redraw import redraw
from bko.evaluate.run_folder import fields
from bko.evaluate.scores import Measure
from bko.evaluate.shared import rebuilt
from bko.evaluate.trace_direct import redraw_spec
from bko.evaluate.trace_lines import Fill, ordered, returned_lines
from bko.evaluate.trace_perturb import kept_draws, line_draws
from bko.generate.direct import Draw
from bko.generate.fields import field_groups
from bko.ontology.schema import FieldMapping
from bko.ontology.terms import Ontology


logger = logging.getLogger("bko.evaluate")

CHUNK: Final = 1024
"""Records per chunk of `match_scores`' equalities, which take `CHUNK` times the added rows."""

ONE_HOT_CODES: Final = 128
"""The most codes a unit's records and rows share for the unit to join the one-hot product."""


def match(statistic: str, scope: str) -> Measure:
    """The match attack's measure of `statistic` (`auc`, `tpr01` or `tpr001`) at `scope`."""
    return Measure(f"match-{statistic}-{scope}")


MATCH_MEASURES: Final[tuple[Measure, ...]] = tuple(
    match(statistic, scope)
    for scope in SCOPES
    for statistic in ("auc", *(RATES[rate] for rate in SCOPE_FPRS[scope]))
)
"""The match attack's measures, by scope, as the distance attack's are."""


def match_groups(rows: Sequence[FieldMapping], *, frame: FrameSpec) -> tuple[tuple[str, ...], ...]:
    """The match attack's units, ordered by each unit's first column.

    They are `rows`' field groups, then each other column but `sex` and the label as a singleton.
    """
    grouped = [group.fields for group in field_groups(rows, frame=frame)]
    held = {name for group_fields in grouped for name in group_fields}
    single = [(name,) for name in frame.columns if name not in {*held, "sex", frame.label}]
    order = {name: index for index, name in enumerate(frame.columns)}
    return tuple(sorted([*grouped, *single], key=lambda unit: order[unit[0]]))


def match_scores(
    records: pd.DataFrame, added: pd.DataFrame, groups: Sequence[tuple[str, ...]]
) -> np.ndarray:
    """Each record's score: the most units of `groups` one row of `added` holds as it does.

    Each unit is coded once over records and rows together, and only the codes both sides hold
    can match. A unit sharing at most `ONE_HOT_CODES` codes joins a float32 product of one-hot
    blocks, whose entry counts such units a record and a row share, exactly below 2**24. Each
    other unit's equalities are summed as int64 and added to it. Records go a chunk at a time,
    sized by `chunk_rows`, so no records by rows by units array is built.
    """
    found = np.zeros(len(records), dtype=np.int64)
    if not len(added) or not len(records):
        return found
    hot: list[tuple[np.ndarray, np.ndarray]] = []
    compared: list[tuple[np.ndarray, np.ndarray]] = []
    width = 0
    for unit in groups:
        ours, theirs = _unit_codes(records, added, unit)
        shared = np.intersect1d(ours, theirs)
        if len(shared) <= ONE_HOT_CODES:
            hot.append((_offset(ours, shared, width), _offset(theirs, shared, width)))
            width += len(shared)
        else:
            compared.append((ours, theirs))
    if not width and not compared:
        return found
    theirs_hot = _one_hot([theirs for _, theirs in hot], width).T
    step = chunk_rows(len(added), width, compared=bool(compared))
    for start in range(0, len(records), step):
        stop = min(start + step, len(records))
        if width:
            ours_hot = _one_hot([ours[start:stop] for ours, _ in hot], width)
            held = ours_hot @ theirs_hot
        else:
            held = np.zeros((stop - start, len(added)), dtype=np.int64)
        if compared:
            held = held.astype(np.int64, copy=False)
            for ours, theirs in compared:
                held += ours[start:stop, None] == theirs[None, :]
        found[start:stop] = held.max(axis=1).astype(np.int64)
    return found


def chunk_rows(added: int, codes: int, *, compared: bool) -> int:
    """Records per chunk of `match_scores`, at least 1.

    A chunk's float32 product and one-hot block, `rows x (added + codes) x 4` bytes, with its
    int64 sums and boolean equalities when a unit is `compared`, `rows x added x 9` more, stay
    within the `CHUNK x added x 9` bytes `CHUNK` records' equalities take. The rows' one-hot
    block, `codes x added x 4` bytes, is built once for every chunk and sits outside that budget.
    """
    per_row = (4 * (added + codes) if codes else 0) + (9 * added if compared else 0)
    return max(1, CHUNK * added * 9 // per_row) if per_row else CHUNK


def _offset(codes: np.ndarray, shared: np.ndarray, width: int) -> np.ndarray:
    """Each code's column, `width` plus its place in sorted `shared`; -1 for a code not shared."""
    place = np.searchsorted(shared, codes)
    held = place < len(shared)
    held[held] = shared[place[held]] == codes[held]
    return np.where(held, place + width, -1)


def _one_hot(columns: Sequence[np.ndarray], width: int) -> np.ndarray:
    """A float32 block with a 1 at each row's column of each unit; none where a column is -1."""
    rows = len(columns[0]) if columns else 0
    block = np.zeros((rows, width), dtype=np.float32)
    for column in columns:
        held = column >= 0
        block[np.flatnonzero(held), column[held]] = 1
    return block


def _unit_codes(
    records: pd.DataFrame, added: pd.DataFrame, unit: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """One code per record and per row for `unit`'s values; equal values share a code."""
    joint = np.zeros(len(records) + len(added), dtype=np.int64)
    for name in unit:
        values = pd.concat([records[name], added[name]], ignore_index=True)
        column, uniques = pd.factorize(values, use_na_sentinel=False)
        joint, _ = pd.factorize(joint * len(uniques) + column)
    return joint[: len(records)], joint[len(records) :]


def match_measures(
    added: pd.DataFrame,
    *,
    train: pd.DataFrame,
    test: pd.DataFrame,
    cell: Stratum,
    frame: FrameSpec,
    groups: Sequence[tuple[str, ...]],
    holdout: int,
    arm: str,
) -> dict[Measure, float]:
    """One arm's `MATCH_MEASURES` on one holdout; every one NaN for an arm with no rows.

    Members are the training records and non-members the test records, read in the distance
    attack's scopes at its rates. An arm with rows whose attack is undefined in a scope logs
    `privacy holdout=%d arm=%s scope=match-%s undefined members=%d nonmembers=%d` at the level
    the distance attack's line takes (`bko.evaluate.membership.arm_measures`); a match score is
    never missing, so the line counts no missing one.
    """
    if not len(added):
        return dict.fromkeys(MATCH_MEASURES, math.nan)
    member_s = match_scores(train, added, groups).astype(float)
    nonmember_s = match_scores(test, added, groups).astype(float)
    members, nonmembers = (
        scopes(train, cell, edges=frame.edges),
        scopes(test, cell, edges=frame.edges),
    )
    found: dict[Measure, float] = {}
    for scope in SCOPES:
        ours, theirs = -member_s[members[scope]], -nonmember_s[nonmembers[scope]]
        read = attack(ours, theirs, fprs=SCOPE_FPRS[scope])
        found[match("auc", scope)] = read.auc
        found |= {match(RATES[rate], scope): value for rate, value in read.tpr.items()}
        if math.isnan(read.auc):
            expected = scope == "cell" and not len(ours)
            logger.log(
                logging.INFO if expected else logging.WARNING,
                "privacy holdout=%d arm=%s scope=match-%s undefined members=%d nonmembers=%d",
                holdout,
                arm,
                scope,
                len(ours),
                len(theirs),
            )
    return found


DONOR_ARMS: Final = frozenset({*DIRECT_ARMS, *PERTURBS})
"""The arms whose fills a re-draw reproduces, and so whose donors the reading names."""

DONOR_MEASURES: Final = (Measure.DONOR_MAX, Measure.DONOR_P95)
"""What `donor_measures` returns, in order."""

QUANTILE: Final = 0.95
"""The upper quantile of the donations `donor_measures` reads."""


def donor_counts(
    fill: Fill,
    stored: pd.DataFrame,
    train: pd.DataFrame,
    request: Request,
    *,
    lines: Sequence[Candidate],
    data: Data,
    ontologies: Mapping[str, Ontology],
    budget: int,
    groups: Sequence[tuple[str, ...]],
) -> Counter[int]:
    """How many of `stored`'s rows each training record donates a verbatim unit to.

    The fill is re-drawn at its `arm` line's seed and at its arm's spec
    (`bko.evaluate.trace_direct.redraw_spec`), and each stored row is aligned with its draw in the
    order `bko.evaluate.shared.rebuilt` places them. A direct arm's draws are the re-draw's kept
    ones; a perturbation arm's are those of its candidate `lines` that its own attempt kept, each
    returned line paired with its draw in generation order as `trace` pairs them
    (`bko.evaluate.trace_perturb.line_draws`). A draw of an arm of `COHERENT_ARMS` is first
    changed as the arm changes it (`bko.evaluate.coherent.coherent_draws`), so each free field
    donates from its leaf donor, and every column of its stored row must be the changed draw's.

    Raises:
        IdentityError: If a direct arm's re-drawn rows do not hash to its `arm` line's sha256; if
            a perturbation arm's `lines` rebuild rows that do not, are not one per draw or
            differ from their draws outside the perturbed fields; if the stored rows are not one
            per kept draw, or a perturbation arm's differ from their draws outside the perturbed
            fields, or a `COHERENT_ARMS` row from its changed draw in any field; or as
            `redraw_spec`, `ordered` and `rebuilt`.
        EvaluationError: As `redraw_spec` and `bko.evaluate.perturb.unmapped`.
    """
    where = f"holdout {fill.holdout}'s {fill.arm} fill"
    perturbed = fill.name in PERTURBS
    spec = redraw_spec(fill, data, ontologies)
    seeded = dataclasses.replace(request, seed=fill.seed)
    tag = (fill.holdout, fill.kind)
    redrawn = redraw(
        train, seeded, data=data, ontologies=ontologies, budget=budget, tag=tag, spec=spec
    )
    logged = fields(fill.line)["sha256"]
    free = set(unmapped(data.field_rows, frame=data.frame)) if perturbed else set()
    drawn, coherent = redrawn.drawn, fill.name in COHERENT_ARMS
    if coherent:
        # The change re-run gives each draw its stored values and leaf donors, so every column
        # of a stored row is checked against it below.
        drawn = tuple(coherent_draws(train, seeded, drawn, fields=sorted(free)))
    if perturbed:
        draws = _perturbed_draws(lines, drawn, seeded, logged=logged, where=where, free=free)
    else:
        if digest(redrawn.rows) != logged:
            msg = f"{where} re-drawn at seed {fill.seed} hashes to {digest(redrawn.rows)}, not"
            msg += f" its arm line's {logged}"
            raise IdentityError(msg)
        order = ordered([draw.record for draw in redrawn.kept], seeded, where=where)
        draws = [redrawn.kept[k] for k in order]
    if len(draws) != len(stored):
        msg = f"{where} holds {len(stored)} rows, not one per kept draw of {len(draws)}"
        raise IdentityError(msg)
    rows = [{str(name): value for name, value in row.items()} for row in stored.to_dict("records")]
    if perturbed:
        _refuse_moved(rows, draws, free=free, coherent=coherent, where=where)
    return donations(rows, draws, groups)


def _refuse_moved(
    rows: Sequence[Mapping[str, object]],
    draws: Sequence[Draw],
    *,
    free: Collection[str],
    coherent: bool,
    where: str,
) -> None:
    """Refuse a stored row that differs from its draw in a column the identity check reads.

    A perturbation arm's draws exempt the perturbed fields `free`; a draw of an arm of
    `COHERENT_ARMS` is its change re-run's, which gives every column, so none is exempt.

    Raises:
        IdentityError: If a row differs from its draw in a column that is not exempt.
    """
    exempt = set() if coherent else set(free)
    names = {
        name
        for row, draw in zip(rows, draws, strict=True)
        for name in draw.record
        if name not in exempt and not _same(row[name], draw.record[name])
    }
    if names:
        which = "columns" if coherent else "columns no perturbation changes"
        against = "its change re-run" if coherent else "the re-draw"
        msg = f"{where}: {which} differ from {against}: {','.join(sorted(names))}"
        raise IdentityError(msg)


def _perturbed_draws(
    lines: Sequence[Candidate],
    drawn: Sequence[Draw],
    request: Request,
    *,
    logged: str,
    where: str,
    free: Collection[str],
) -> list[Draw]:
    """The draws of a perturbation fill's kept lines, in row order, once `trace`'s checks hold.

    Raises:
        IdentityError: If `lines` rebuild rows that do not hash to `logged`, are not one per
            draw or differ from their draws outside `free`; or as `rebuilt` and `kept_draws`.
    """
    found = digest(rebuilt(lines, request, where=where))
    if found != logged:
        msg = f"{where}'s rows rebuilt from its lines hash to {found}, not its arm line's {logged}"
        raise IdentityError(msg)
    _, returned = returned_lines(lines)
    paired, differs = line_draws(returned, drawn, sorted(free))
    if differs:
        msg = f"{where}: {differs}"
        raise IdentityError(msg)
    return [draw for _, _, draw in kept_draws(paired, request, where=where)]


def donations(
    rows: Sequence[Mapping[str, object]], draws: Sequence[Draw], groups: Sequence[tuple[str, ...]]
) -> Counter[int]:
    """How many of `rows` each training record donates to, row i over draw i.

    A record donates to a row when the row holds, as drawn, every field of a unit of `groups`
    that the draw read from that record, and each donor id a `bko-micro` unit's averaged field
    names (`Draw.averaged`) donates with it; a field a perturbation changed stops counting.
    """
    found: Counter[int] = Counter()
    for row, draw in zip(rows, draws, strict=True):
        donors = set()
        for unit in groups:
            sources = {draw.sources.get(name) for name in unit}
            if len(sources) != 1:
                continue
            (source,) = sources
            if source is not None and all(_same(row[n], draw.record[n]) for n in unit):
                donors.add(source)
                donors.update(i for name in unit for i in draw.averaged.get(name, ()))
        found.update(donors)
    return found


def donor_measures(counts: Counter[int], *, rows: int) -> dict[Measure, float]:
    """The most of a fill's `rows` one record donates to, and the 95th percentile over donors.

    The percentile is linear, over the records that donate. A fill with rows but no donation
    reads a maximum of 0 and a NaN percentile, over no donor; a fill with no rows reads NaN for
    both.
    """
    if not counts:
        return {
            Measure.DONOR_MAX: 0.0 if rows else math.nan,
            Measure.DONOR_P95: math.nan,
        }
    values = np.fromiter(counts.values(), dtype=float)
    return {
        Measure.DONOR_MAX: float(values.max()),
        Measure.DONOR_P95: float(np.quantile(values, QUANTILE, method="linear")),
    }


def read_donors(
    fill: Fill,
    stored: pd.DataFrame,
    train: pd.DataFrame,
    request: Request,
    *,
    lines: Sequence[Candidate],
    data: Data,
    ontologies: Mapping[str, Ontology],
    budget: int,
    groups: Sequence[tuple[str, ...]],
) -> dict[Measure, float]:
    """`donor_measures` of `donor_counts`, logged with the values the CSV holds.

    The line is `privacy donor holdout=%d arm=%s donors=%d max=%.0f p95=%.2f seconds=%.1f`,
    `seconds` the time the re-draw and its reading took.

    Raises:
        IdentityError: As `donor_counts`.
        EvaluationError: As `donor_counts`.
    """
    started = time.perf_counter()
    counts = donor_counts(
        fill,
        stored,
        train,
        request,
        lines=lines,
        data=data,
        ontologies=ontologies,
        budget=budget,
        groups=groups,
    )
    found = donor_measures(counts, rows=len(stored))
    logger.info(
        "privacy donor holdout=%d arm=%s donors=%d max=%.0f p95=%.2f seconds=%.1f",
        fill.holdout,
        fill.arm,
        len(counts),
        found[Measure.DONOR_MAX],
        found[Measure.DONOR_P95],
        time.perf_counter() - started,
    )
    return found


def _same(ours: object, theirs: object) -> bool:
    """Whether two values are equal, a missing value equal to a missing one."""
    if _missing(ours) and _missing(theirs):
        return True
    return bool(ours == theirs)


def _missing(value: object) -> bool:
    """Whether `value` is a missing float."""
    return isinstance(value, float) and math.isnan(value)
