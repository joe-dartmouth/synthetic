"""What a comparator outside the lock is given: its stratum's conditions and its frame's schema.

`fill_given` fills a request stratum by stratum through a tool that conditions on record values,
asking each stratum's rows with `given_of`'s conditions and keeping only the rows whose own values
key them to it, as `bko.baselines.synthesizers.fill` keeps an unconditioned draw's. `schema` is the
frame as `schema.json` hands it to the tool, beside `given_fields`, the fields every stratum's
conditions name. ADR `tooling/out-of-lock-comparator-arms` records
the contract `bko.baselines.bench` runs.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence

import pandas as pd

from bko.baselines.errors import BaselineError, ShortfallError
from bko.baselines.fills import fill_names
from bko.baselines.records import no_rows, number, whole
from bko.baselines.request import Request, Stratum, stratum_keys
from bko.datasets.cells import BandedAxis, CodedAxis
from bko.datasets.frames import FrameSpec


logger = logging.getLogger(__name__)

IDLE_ASKS = 10
"""A WARNING follows each multiple of this many asks in a row that keep none of a stratum's rows."""

type Given = Mapping[str, Mapping[str, Sequence[float]]]
"""A stratum as conditions on record fields: `{"in": [codes]}` or `{"range": [low, high]}`."""


def given_of(stratum: Stratum, request: Request) -> Given:
    """`stratum` as the conditions on record fields a conditional tool is asked for.

    A coded axis gives its label's code, the frame's label column its code, and a banded axis the
    inclusive range of its band: from the band's edge to one step below the next edge, the open
    ends at the field's plausible range, a step being 1 for a whole field and one decimal place
    of the frame's precision for a fractional one, whose end is rounded to that precision.
    """
    frame = request.frame
    given: dict[str, Mapping[str, Sequence[float]]] = {}
    for axis, value in zip(_axes(request), stratum, strict=True):
        if isinstance(axis, CodedAxis):
            given[axis.field] = {"in": [axis.code(str(value))]}
        elif isinstance(axis, BandedAxis):
            given[axis.field] = {"range": _band(axis, str(value), frame)}
        else:
            given[frame.label] = {"in": [int(value)]}
    return given


def given_fields(request: Request) -> tuple[str, ...]:
    """The record fields `given_of` names for each stratum of `request`, in its order.

    A tool that conditions on a prefix of its columns, as REaLTabFormer does, puts them first.
    """
    label = request.frame.label
    return tuple(
        axis.field if isinstance(axis, CodedAxis | BandedAxis) else label for axis in _axes(request)
    )


def _axes(request: Request) -> list[CodedAxis | BandedAxis | None]:
    """The cell axis behind each of `request`'s stratum columns, in order; None for the label."""
    axes = request.frame.cell_axes
    return [
        next((a for a in (axes.first, axes.second) if a.name == column), None)
        for column in request.strata.columns(axes)
    ]


def _band(axis: BandedAxis, label: str, frame: FrameSpec) -> list[float]:
    """The inclusive range of `axis`'s band `label`, a fractional end rounded to the precision."""
    fractional = axis.field in frame.fractional
    step = 10.0**-frame.fraction_digits if fractional else 1
    plausible = next(r for r in frame.ranges if r.field == axis.field)
    at = axis.labels.index(label)
    edges = axis.edges
    low = plausible.low if at == 0 else edges[at - 1]
    high = plausible.high if at == len(edges) else edges[at] - step
    return [low, round(high, frame.fraction_digits) if fractional else high]


def fill_given(
    draw: Callable[[int, Given], pd.DataFrame],
    request: Request,
    *,
    method: str,
    limit: int,
) -> pd.DataFrame:
    """Ask for each stratum's rows in quota order with its `given`, keeping only its own rows.

    Each ask is for the rows the stratum still needs; a returned row is kept only if its own
    values key it to the stratum. Asking stops at `limit` rows over the whole fill. No time bounds
    the fill, so every `IDLE_ASKS` asks in a row that keep nothing log a WARNING naming the stratum.

    Raises:
        BaselineError: If the request exceeds `limit`.
        ShortfallError: If `limit` rows are asked for before every quota is met, holding the
            rows kept, as `bko.baselines.synthesizers.fill` does.
    """
    if request.rows > limit:
        msg = f"{method} cannot add {request.rows} rows; it draws at most {limit}"
        raise BaselineError(msg)
    needed = dict(request.quota)
    kept: dict[Stratum, list[pd.DataFrame]] = {stratum: [] for stratum in needed}
    asked = 0
    for stratum in request.quota:
        given = given_of(stratum, request)
        idle = 0
        while needed[stratum]:
            if asked >= limit:
                short = {"/".join(map(str, s)): n for s, n in needed.items() if n}
                lacks = ", ".join(f"{key}={n}" for key, n in short.items())
                msg = f"{method} asked for {asked} rows and still lacks {lacks}"
                raise ShortfallError(msg, short, _joined(kept, request.frame))
            ask = min(needed[stratum], limit - asked)
            rows = whole(draw(ask, given), request.frame)
            asked += ask
            keys = stratum_keys(rows, request.strata, axes=request.frame.cell_axes)
            hits = rows.loc[[key == stratum for key in keys]].head(needed[stratum])
            kept[stratum].append(hits)
            needed[stratum] -= len(hits)
            idle = 0 if len(hits) else idle + 1
            if idle and idle % IDLE_ASKS == 0:
                logger.warning(
                    "idle asks holdout=%d fill=%s method=%s stratum=%s asks=%d lacks=%d asked=%d "
                    "limit=%d",
                    *(*fill_names(), method, "/".join(map(str, stratum)), idle),
                    *(needed[stratum], asked, limit),
                )
    logger.info(
        "filled holdout=%d fill=%s method=%s drawn=%d added=%d",
        *fill_names(),
        method,
        asked,
        request.rows,
    )
    return _joined(kept, request.frame)


def _joined(kept: Mapping[Stratum, list[pd.DataFrame]], frame: FrameSpec) -> pd.DataFrame:
    """The kept rows in quota order, numbered; the frame's empty table when none was kept."""
    frames = [rows for parts in kept.values() for rows in parts]
    return number(pd.concat(frames)) if frames else no_rows(frame)


def schema(frame: FrameSpec) -> dict[str, object]:
    """`frame` for a tool: its name, label and each column's kind, codes or plausible range."""
    ranges = {r.field: [r.low, r.high] for r in frame.ranges}
    columns: list[dict[str, object]] = []
    for name in frame.columns:
        if name == frame.label:
            columns.append({"name": name, "kind": "label", "codes": list(frame.label_codes)})
        elif name in frame.categorical:
            columns.append(
                {"name": name, "kind": "categorical", "codes": sorted(frame.codebook[name])}
            )
        else:
            kind = "fractional" if name in frame.fractional else "whole"
            columns.append({"name": name, "kind": kind, "range": ranges[name]})
    return {
        "frame": frame.name,
        "label": frame.label,
        "fraction_digits": frame.fraction_digits,
        "columns": columns,
    }
