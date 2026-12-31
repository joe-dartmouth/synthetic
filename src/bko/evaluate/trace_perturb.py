"""A perturbation arm's fill rebuilt from its candidate lines, each record over its direct draw.

`bko-direct-pram`, `bko-direct-perturbed` and `bko-coherent` change the unmapped fields of a
`bko-direct` draw (`bko.evaluate.perturb.unmapped`), `bko-direct-2` those of a `bko-hier-w` draw,
and `bko-draw` and each `bko-draw-` arm of `COHERENT_ARMS` those of a draw at its own spec, so a
re-draw alone gives their unperturbed rows.
`trace_perturbation` rebuilds the fill's rows from its lines (`bko.evaluate.shared.rebuilt`) and
refuses (`IdentityError`, exit 3) unless they hash to the `arm` line's sha256. It refuses
(`EvaluationError`) an arm whose spec draws a tree or at `Presence.POOLED`: no perturbation arm
draws at one, so no scored fill exists to check such a trace against. It then re-draws the fill at
that line's seed and its arm's spec (`bko.evaluate.redraw.redraw`,
`bko.evaluate.trace_direct.redraw_spec`), aligns the returned attempt's lines with the draws in
generation order, and refuses unless every other column of every line is its draw's.
Each record carries its draw's facts, as `bko.evaluate.trace_direct` writes them for a draw at that
spec (`spec_facts`): its shares, with each broad concept's part for a conditional `is_a` draw,
its closed draw for a logic-only one, or none without the mapping table; and a `perturb`
object: the line's result, the fields that differ from the draw and the draw's values for them
(ADR `research/record-explainability`). A fill of an arm of `COHERENT_ARMS` re-runs its change
over the re-draw at its spec's redraw floor (`bko.evaluate.coherent.coherent_draws`), refuses
unless it gives every line's record, and names each free field's leaf donor as its source
(`leaf_sourced`). Its `trace arm` line's check is `coherent=`, which holds only when the
unperturbed check held and the re-run gives every line's record; when the unperturbed check fails,
the re-run is skipped, a `trace coherent` WARNING says so, and the check stays `unperturbed=`.

A schema-4 line holds its result. An older line's is read from the draw: a PRAM line is
`CHANGED` when a field differs, else `UNCHANGED`; a rewrite line that names its call is
`PERTURBED` when a field differs, else `UNCHANGED`; and a rewrite line that names no call kept its
draw, `KEPT`, for a reason the line does not hold. That `KEPT` is a result only `trace` writes;
it is none of the arm's `PERTURBS`.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Mapping, Sequence

import pandas as pd

from bko.baselines.request import Request
from bko.evaluate.call_prompts import Json
from bko.evaluate.coherent import coherent_draws, redraw_floor
from bko.evaluate.data import Data, digest
from bko.evaluate.errors import EvaluationError, IdentityError
from bko.evaluate.experiment import COHERENT_ARMS, PRAM_ARM
from bko.evaluate.holdout_candidates import CHANGED, KEPT, PERTURBED, UNCHANGED, Candidate
from bko.evaluate.perturb import unmapped
from bko.evaluate.redraw import redraw
from bko.evaluate.run_folder import fields
from bko.evaluate.shared import rebuilt
from bko.evaluate.trace_direct import redraw_spec, spec_facts
from bko.evaluate.trace_lines import (
    Fill,
    Trace,
    drawn_trace,
    json_value,
    log_arm,
    ordered,
    returned_lines,
)
from bko.generate.direct import Draw
from bko.generate.presence import Presence
from bko.ontology.terms import Ontology


logger = logging.getLogger(__name__)


def trace_perturbation(
    fill: Fill,
    lines: Sequence[Candidate],
    train: pd.DataFrame,
    request: Request,
    *,
    data: Data,
    ontologies: Mapping[str, Ontology],
    budget: int,
) -> list[Trace]:
    """Rebuild a perturbation arm's fill from its lines and explain each kept record.

    Raises:
        IdentityError: If the rebuilt rows' sha256 is not the `arm` line's, a returned line holds
            no record, the returned attempt's lines are not one per draw, a column no
            perturbation changes differs from its draw's, or a `COHERENT_ARMS` line's record is
            not its change re-run's; or as `bko.evaluate.shared.rebuilt` and
            `bko.evaluate.trace_direct.redraw_spec`.
        EvaluationError: If the arm's spec draws a tree or at `Presence.POOLED`; or as
            `bko.evaluate.perturb.unmapped` and `bko.evaluate.trace_direct.redraw_spec`.
    """
    where = f"holdout {fill.holdout}'s {fill.arm} fill"
    seeded = dataclasses.replace(request, seed=fill.seed)
    logged, found = fields(fill.line)["sha256"], digest(rebuilt(lines, seeded, where=where))
    attempt, returned = returned_lines(lines)
    # The re-draw comes before the sha256 refusal, so the `trace arm` line names both checks; a
    # spec `redraw_spec` refuses, or a tree or pooled one, stops the trace before that line.
    spec = redraw_spec(fill, data, ontologies)
    if spec.tree or spec.presence is Presence.POOLED:
        msg = f"{where} draws at {spec.params()}; a perturbation arm's trace"
        msg += " reads no tree or pooled draw"
        raise EvaluationError(msg)
    redrawn = redraw(
        train,
        seeded,
        data=data,
        ontologies=ontologies,
        budget=budget,
        tag=(fill.holdout, fill.kind),
        spec=spec,
        arm=fill.name,
    )
    free = unmapped(data.field_rows, frame=data.frame)
    paired, differs = line_draws(returned, redrawn.drawn, free)
    check, paired, differs = _coherent_rerun(
        fill,
        paired,
        differs,
        train=train,
        request=seeded,
        drawn=redrawn.drawn,
        free=free,
        floor=redraw_floor(spec),
    )
    log_arm(fill, logged=logged, rebuilt=found, check=check, held=not differs)
    if found != logged:
        msg = f"{where}'s rows rebuilt from its lines hash to {found}, not its arm line's {logged}"
        raise IdentityError(msg)
    if differs:
        msg = f"{where}: {differs}"
        raise IdentityError(msg)
    concepts = spec_facts(spec, train, seeded.quota, data=data, ontologies=ontologies)
    return _explained(fill, seeded, attempt, kept_draws(paired, seeded, where=where), concepts)


Paired = tuple[Candidate, Mapping[str, object], Draw]
"""A returned line, the record it holds, and the draw it was drawn as."""


def line_draws(
    returned: Sequence[Candidate], drawn: Sequence[Draw], free: Sequence[str]
) -> tuple[list[Paired], str]:
    """Each line of the returned attempt with its record over its draw, in generation order.

    The second value says why the records are not `drawn` outside `free`, with no pair; it is
    the empty string when they are.

    Raises:
        IdentityError: If a line holds no record.
    """
    records = [_record(line) for line in returned]
    differs = _unperturbed(records, drawn, free)
    if differs:
        return [], differs
    return list(zip(returned, records, drawn, strict=True)), ""


def _coherent_rerun(
    fill: Fill,
    paired: list[Paired],
    differs: str,
    *,
    train: pd.DataFrame,
    request: Request,
    drawn: Sequence[Draw],
    free: Sequence[str],
    floor: int,
) -> tuple[str, list[Paired], str]:
    """The `trace arm` line's check, with `paired` and `differs` after a `COHERENT_ARMS` re-run.

    Another arm's check is `unperturbed`, its pairs as given. A `COHERENT_ARMS` fill whose
    unperturbed check failed skips the re-run and logs a `trace coherent` WARNING; otherwise its
    check is `coherent` and its pairs are `leaf_sourced` from the re-run at `request`'s seed and
    the arm's `floor` (`bko.evaluate.coherent.redraw_floor`).
    """
    if fill.name not in COHERENT_ARMS:
        return "unperturbed", paired, differs
    if differs:
        logger.warning(
            "trace coherent holdout=%d arm=%s rerun=skipped failed=unperturbed",
            fill.holdout,
            fill.arm,
        )
        return "unperturbed", paired, differs
    changed = coherent_draws(train, request, drawn, fields=free, floor=floor)
    return "coherent", *leaf_sourced(paired, changed)


def leaf_sourced(paired: Sequence[Paired], changed: Sequence[Draw]) -> tuple[list[Paired], str]:
    """`paired`, each draw sourcing its changed fields as its change in `changed` does.

    `changed` holds each pair's draw as its `COHERENT_ARMS` change re-run left it
    (`bko.evaluate.coherent.coherent_draws`). Each draw keeps its own record, so the trace's
    `perturb` still names what the change moved, and takes the re-run's sources, fallback
    fields and widened fields. The second value says why the lines' records are not the
    re-run's, with no pair; it is the empty string when they are.
    """
    mismatched = sorted(
        {
            name
            for (_, record, _), draw in zip(paired, changed, strict=True)
            for name in _changed(record, draw)
        }
    )
    if mismatched:
        msg = f"the change re-run gives other values than the lines in: {','.join(mismatched)}"
        return [], msg
    return [
        (
            line,
            record,
            dataclasses.replace(
                draw, sources=new.sources, fallback=new.fallback, widened=new.widened
            ),
        )
        for (line, record, draw), new in zip(paired, changed, strict=True)
    ], ""


def kept_draws(paired: Sequence[Paired], request: Request, *, where: str) -> list[Paired]:
    """The kept lines of `paired`, in the order `bko.evaluate.shared.rebuilt` places their rows.

    Raises:
        IdentityError: As `ordered`.
    """
    kept = [pair for pair in paired if pair[0].outcome == KEPT]
    order = ordered([record for _, record, _ in kept], request, where=where)
    return [kept[k] for k in order]


def _explained(
    fill: Fill,
    request: Request,
    attempt: int,
    kept: Sequence[Paired],
    concepts: Callable[[Draw], tuple[Json, ...]],
) -> list[Trace]:
    """Each kept line's `Trace`, its record over its draw's facts with its `perturb`, in order."""
    traces = []
    for record_id, (line, record, draw) in enumerate(kept):
        traces.append(
            drawn_trace(
                fill,
                request,
                attempt=attempt,
                record_id=record_id,
                line=line,
                record=record,
                draw=draw,
                concepts=concepts(draw),
                perturb=_perturb(fill.name, line, record, draw),
            )
        )
    return traces


def _record(line: Candidate) -> Mapping[str, object]:
    """A line's candidate, which a drawn row's line always holds as a mapping.

    Raises:
        IdentityError: If it holds anything else.
    """
    candidate = line.candidate
    if not isinstance(candidate, Mapping):
        msg = f"holdout {line.holdout}'s {line.arm} line {line.position} holds no record"
        raise IdentityError(msg)
    return {str(name): value for name, value in candidate.items()}


def _changed(record: Mapping[str, object], draw: Draw) -> list[str]:
    """The fields of `draw`, in its order, whose value `record` does not hold."""
    return [name for name in draw.record if record.get(name) != draw.record[name]]


def _unperturbed(
    records: Sequence[Mapping[str, object]], drawn: Sequence[Draw], free: Sequence[str]
) -> str:
    """Why `records` are not `drawn` outside `free`, or the empty string when they are."""
    if len(records) != len(drawn):
        return f"{len(records)} lines in the returned attempt, not one per draw of {len(drawn)}"
    names = {
        name
        for record, draw in zip(records, drawn, strict=True)
        for name in _changed(record, draw)
        if name not in free
    }
    if names:
        return f"columns no perturbation changes differ from the re-draw: {','.join(sorted(names))}"
    return ""


def _perturb(
    arm: str, line: Candidate, record: Mapping[str, object], draw: Draw
) -> dict[str, object]:
    """A line's `perturb` object: its result, the fields its draw differs in, and their values."""
    changed = _changed(record, draw)
    if line.perturb is not None:
        result = line.perturb
    elif arm == PRAM_ARM:
        result = CHANGED if changed else UNCHANGED
    elif line.call is None:
        result = KEPT
    else:
        result = PERTURBED if changed else UNCHANGED
    return {
        "result": result,
        "fields": changed,
        "drawn": {name: json_value(draw.record[name]) for name in changed},
    }
