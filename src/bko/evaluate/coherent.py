"""The `COHERENT_ARMS`: a direct draw, its free fields redrawn by sequential CART.

`CoherentArm` draws exactly as its inner arm's spec does (`DIRECT_ARMS`: `bko-direct`'s for
`bko-coherent`, `bko-hier-w`'s for `bko-direct-2`, its own for `bko-draw` and each `bko-draw-` arm
among them), then redraws the free fields (`bko.evaluate.perturb.unmapped`) by
`bko.baselines.conditional.conditional_cart`: one tree per free field, fit once per fill on the
holdout's whole training split, given `age`, `sex`, the label and the mapped fields in frame order
and the free fields visited before it, in frame order.
Each value is copied from a training row drawn uniformly from the new row's leaf, its leaf donor.
The leaf draws come from `numpy.random.default_rng([seed, COHERENT_STREAM])` at the request's seed,
a stream apart from the inner arm's draw and from PRAM's. Each row's candidates line's `perturb`
says whether its record differs from its draw (`changed`) or not (`unchanged`). It makes no call.
An arm whose spec sets a donor floor with no reuse cap (`redraw_floor`) redraws apart the rows of
each cell holding at least one and fewer training records than the floor: their trees fit, and
their leaf donors are drawn, on the training split less that cell's records, so no free value of
the cell's fill is copied from one of the few records it keeps. A cell whose label no other
training record holds is not redrawn apart. The arm's `perturb coherent` line then ends with the
floor and the rows redrawn apart.
`coherent_records` is the one redraw both the arm and `coherent_draws`, which `trace` and donor
reuse read, run. ADR `research/free-field-synthesis` records the arm.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

import numpy as np
import pandas as pd

from bko.baselines.conditional import conditional_cart
from bko.baselines.fills import CURRENT_FILL
from bko.baselines.records import Baseline
from bko.baselines.request import Request, Stratum
from bko.datasets.cells import LABEL, cell_keys
from bko.evaluate.perturb import Changed, Perturbing, Record, native
from bko.generate.direct import Draw
from bko.generate.draw_spec import DrawSpec


if TYPE_CHECKING:
    from bko.evaluate.direct import DirectArm


logger = logging.getLogger(__name__)

COHERENT_STREAM: Final = 2
"""The second word of the leaf draws' seed, `[request.seed, COHERENT_STREAM]`, which sets their
stream apart from the inner arm's draw at `request.seed` and from PRAM's
(`bko.evaluate.pram.PRAM_STREAM`)."""


def redraw_floor(spec: DrawSpec) -> int:
    """The floor `coherent_records` redraws under for an arm drawing at `spec`.

    `spec.min_donors` when the spec sets no reuse cap, the specs whose draw reads a thinned cell
    and its label group as one pool (`bko.generate.donors`); else 1, which redraws no cell apart.
    """
    return spec.min_donors if spec.reuse_cap is None else 1


def coherent_records(
    train: pd.DataFrame,
    request: Request,
    records: Sequence[Record],
    *,
    fields: Sequence[str],
    cells: Sequence[Stratum] = (),
    floor: int = 1,
) -> tuple[list[Record], list[dict[str, int]]]:
    """`records`, in order, with `fields` redrawn by conditional CART, and each one's leaf donors.

    Every other column of the frame is a given predictor, in frame order; `fields` are visited
    in frame order. The trees fit on `train`, seeded by the request's seed, and the leaf draws read
    `default_rng([request.seed, COHERENT_STREAM])`.

    With `floor` above 1, the records of each cell of `request.quota` that holds at least one and
    fewer than `floor` rows of `train` are then redrawn apart: their trees fit on `train` less
    that cell's rows, which no leaf donor of theirs is then one of, and their leaf draws read
    `default_rng([request.seed, COHERENT_STREAM, position + 1])`, `position` the cell's place in
    the quota. The third word is never 0, since a generator seeded `[seed, COHERENT_STREAM, 0]` is
    the first redraw's own. Every other record is the record the first redraw gave it, so a cell
    `train` holds no row of, or `floor` or more of, keeps the bytes a `floor` of 1 gives it for
    the same `records`. A cell whose label no other row of `train` holds is not redrawn apart,
    for the rows left would all hold the other label, or be none.

    Args:
        train: The holdout's training split, indexed by record id.
        request: The fill's request: its frame, its seed and its quota's cell order.
        records: The drawn records.
        fields: The free fields to redraw.
        cells: Each record's cell, in `records`' order; read only with `floor` above 1.
        floor: The arm's `redraw_floor`.

    Returns:
        Each record redrawn, and the training record id each of its `fields` was copied from;
        with no `fields`, each record as given and one empty mapping per record.

    Raises:
        ValueError: If an entry of `fields` is not a column of the request's frame, or `floor` is
            above 1 and `cells` is not one cell per record.
    """
    redrawn, ids, _ = _floored(train, request, records, fields, cells, floor)
    return redrawn, ids


def _floored(
    train: pd.DataFrame,
    request: Request,
    records: Sequence[Record],
    fields: Sequence[str],
    cells: Sequence[Stratum],
    floor: int,
) -> tuple[list[Record], list[dict[str, int]], int]:
    """`coherent_records`, and how many of `records` it redrew apart.

    Raises:
        ValueError: As `coherent_records`.
    """
    frame = request.frame
    for name in fields:
        if name not in frame.columns:
            msg = f"field {name!r} is not a column of frame {frame.name!r}"
            raise ValueError(msg)
    redrawn, ids = _redraw(train, request, records, fields, [request.seed, COHERENT_STREAM])
    apart = 0
    if floor > 1 and fields and records:
        if len(cells) != len(records):
            msg = f"{len(cells)} cells for {len(records)} records under a floor of {floor}"
            raise ValueError(msg)
        keys = cell_keys(train, axes=frame.cell_axes)
        for position, cell in enumerate(request.quota):
            at = [k for k, own in enumerate(cells) if tuple(own) == tuple(cell)]
            inside = keys.eq(pd.Series(cell, index=keys.columns)).all(axis=1).to_numpy()
            labelled = keys[LABEL].eq(cell[-1]).to_numpy() & ~inside
            if not at or not 0 < int(inside.sum()) < floor or not labelled.any():
                continue
            seed = [request.seed, COHERENT_STREAM, position + 1]
            held = [records[k] for k in at]
            news, donors = _redraw(train.loc[~inside], request, held, fields, seed)
            for k, record, donor in zip(at, news, donors, strict=True):
                redrawn[k], ids[k] = record, donor
            apart += len(at)
    return redrawn, ids, apart


def _redraw(
    train: pd.DataFrame,
    request: Request,
    records: Sequence[Record],
    fields: Sequence[str],
    seed: Sequence[int],
) -> tuple[list[Record], list[dict[str, int]]]:
    """`records` with `fields` redrawn from trees fit on `train`, the leaf draws seeded by `seed`.

    Returns:
        As `coherent_records`.
    """
    frame = request.frame
    visit = [name for name in frame.columns if name in fields]
    given = [name for name in frame.columns if name not in fields]
    rows, donors = conditional_cart(
        train,
        pd.DataFrame(list(records), columns=list(frame.columns)).astype({**frame.dtypes}),
        given=given,
        visit=visit,
        frame=frame,
        rng=np.random.default_rng(seed),
        seed=request.seed,
    )
    redrawn = [native(row, frame) for row in rows.to_dict("records")]
    # Row by row through numpy: `to_dict("records")` of a frame with no column is [], not one
    # empty mapping per row, which a frame with no free field (Synthea's) would hit.
    names = [str(name) for name in donors.columns]
    ids = [dict(zip(names, map(int, row), strict=True)) for row in donors.to_numpy()]
    return redrawn, ids


def coherent_draws(
    train: pd.DataFrame,
    request: Request,
    draws: Sequence[Draw],
    *,
    fields: Sequence[str],
    floor: int = 1,
) -> list[Draw]:
    """Each of `draws`, in generation order, as the arm changes it: `coherent_records` of them.

    Each draw's record is its redrawn one, under `floor` as the arm's `redraw_floor` sets it, each
    of `fields` names its leaf donor as its source, and none of `fields` is a fallback or widened
    field.
    """
    records, donors = coherent_records(
        train,
        request,
        [dict(draw.record) for draw in draws],
        fields=fields,
        cells=[draw.cell for draw in draws],
        floor=floor,
    )
    return [
        dataclasses.replace(
            draw,
            record=record,
            sources={**draw.sources, **ids},
            fallback=draw.fallback - set(fields),
            widened={name: step for name, step in draw.widened.items() if name not in fields},
        )
        for draw, record, ids in zip(draws, records, donors, strict=True)
    ]


class CoherentArm(Perturbing):
    """An arm of `COHERENT_ARMS`: its inner arm's draw with its free fields redrawn by CART."""

    def __init__(self, inner: DirectArm, *, fields: Sequence[str]) -> None:
        """Hold the arm and log its configuration; nothing is drawn until it runs."""
        super().__init__(inner, fields=fields, configuration=f"stream={COHERENT_STREAM}")

    def __call__(self, train: pd.DataFrame, request: Request) -> Baseline:
        """Draw at the inner arm's spec and redraw the free fields, seeded by the request's seed.

        Raises:
            EvaluationError: As `bko.evaluate.perturb.Perturbing.refuse`.
            As `bko.evaluate.direct.DirectArm.fill`.
        """
        self.refuse(request.frame)
        params = {"perturb": "coherent"}
        return self.inner.fill(train, request, change=self._change, params=params)

    def _change(
        self, train: pd.DataFrame, request: Request, drawn: Mapping[Stratum, list[Record]]
    ) -> dict[Stratum, list[Changed]]:
        frame = request.frame
        cells = [cell for cell, records in drawn.items() for _ in records]
        floor = redraw_floor(self.inner.spec)
        apart = 0

        def redraw(records: list[Record]) -> list[Record]:
            nonlocal apart
            news, _, apart = _floored(train, request, records, self.fields, cells, floor)
            return news

        changed = self.changes(drawn, redraw)
        fill = CURRENT_FILL.get()
        # Only a floored arm's line names the floor: every other arm's line keeps its bytes.
        logger.info(
            "perturb coherent holdout=%d arm=%s rows=%d%s",
            -1 if fill is None else fill.holdout,
            self.name,
            sum(len(records) for records in drawn.values()),
            f" redraw_floor={floor} apart_rows={apart}" if floor > 1 else "",
        )
        self.read(train, drawn, changed, frame)
        return changed
