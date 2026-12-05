"""The BKO arms: each reads a holdout's gaps under its definition and generates the request's rows.

A `GuidedArm` is a `bko.baselines.methods.Runner`. Given a holdout's training rows and a request,
the gap request or the replica request alike, it observes the rows' cells, finds their gaps under
its definition and guides each requested cell by them. It then asks the Messages API for each cell's
shortfall, round by round in quota order; a curating arm's call asks a full call, capped by its
cell's limit (`bko.evaluate.waves.asks`). Each round goes out in waves: a wave is the longest run of
the round's short cells whose (sex, label) chains are distinct, its calls are in flight together
(`bko.generate.flight`), and its batches are taken in call order before the next wave is read, so
the calls are those a one-call-at-a-time run makes (ADR `research/concurrent-call-waves`). Every
reply's candidates are validated (`bko.validate`).
Each accepted one that `check` would refuse is dropped by `bko.baselines.records.drops`, and the
rest count toward the cell their own values name. A ranking arm (`Curation.LIKELIHOOD`) asks each
cell for `over_ask` times its quota and keeps each call cell's rows its BKB likelihood
(`bko.evaluate.ranking.Scorers`) ranks highest (`bko.evaluate.attempts.Attempt.rows`). An attempt
asks for at most `budget` times the request's rows, and refuses with a plain `BaselineError` as soon
as the rest of its budget cannot cover the rows still short. The arm keeps its validity counts
itself, since a refused attempt returns no `Baseline`, and writes every candidate it saw, with its
outcome, to the run's candidates file when the harness drains it
(`bko.evaluate.holdout_candidates`). An arm given a prescribe step (`bko.evaluate.skeleton`) draws
each attempt's lines once, hands each planned call its cell's next lines at wave planning, drops a
record outside the call's cell or matching no line of the call left unconsumed, and returns every
line no kept record consumed to its cell's queue. ADR `research/e1-evaluation-protocol` records the
rule. `bko.evaluate.guided_run.guided_arms` builds a run's BKO arms over one call log and one
candidates file, for the evaluate command and the app alike.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import pandas as pd

from bko.baselines.errors import BaselineError
from bko.baselines.fills import fill_names
from bko.baselines.records import Baseline, Drop, check, unit_weights
from bko.baselines.request import Request, Strata
from bko.bkb.structure import BKB
from bko.datasets.frames import FrameSpec
from bko.evaluate.attempts import Attempt, Rank, Tally
from bko.evaluate.cllm import SHOW, Shower
from bko.evaluate.curation import classifier_scores
from bko.evaluate.errors import EvaluationError, StopRuleError
from bko.evaluate.experiment import Curation
from bko.evaluate.holdout_candidates import FILLS, Candidate, CandidateFile, Seen
from bko.evaluate.ranking import Scorers, over_ask_error, record
from bko.evaluate.scores import Measure, Source
from bko.evaluate.skeleton import Prescribe, Queues
from bko.evaluate.waves import asks, committer, give_up, lines_requeued, next_wave
from bko.gaps.definitions import Definition, gaps
from bko.gaps.observe import Cell, cell_key, record_cells
from bko.generate.errors import IdleError
from bko.generate.flight import Flight, Limits, Planned
from bko.generate.guidance import Guidance, cell_guidance, guide
from bko.generate.log import CallLog
from bko.generate.skeleton import skeleton
from bko.ontology.schema import FieldMapping
from bko.ontology.terms import Ontology


logger = logging.getLogger(__name__)

SEQUENTIAL: Final = Limits(in_flight=1, idle=None)
"""One call at a time with no idle limit."""


@dataclass(frozen=True, slots=True, eq=False)
class Knowledge:
    """What every holdout's gap detection reads, loaded once per run.

    Attributes:
        name: The dataset's source name; each cell's fragment takes it.
        ontologies: The loaded ontologies, by concept prefix.
        fragments: The ontology fragments the field mappings' concepts reach.
        field_rows: The field mappings.
    """

    name: str
    ontologies: Mapping[str, Ontology]
    fragments: tuple[BKB, ...]
    field_rows: tuple[FieldMapping, ...]


class GuidedArm:
    """One BKO arm: a `Runner` that keeps its validity counts over every attempt it makes.

    Attributes:
        name: The arm's name.
        totals: Every attempt's counts over the run.
        spent: The run's spend on the arm's attempts, in USD, summed from each attempt's change in
            the call log's spend.
    """

    def __init__(  # ruff: ignore[too-many-arguments]  (one per `MessagesArm` field, all keywords)
        self,
        name: str,
        definition: Definition | None,
        knowledge: Knowledge,
        *,
        log: CallLog,
        budget: int,
        flight: Flight,
        candidates: CandidateFile | None = None,
        prescribe: Prescribe | None = None,
        shows: bool = False,
        curation: Curation | None = None,
        over_ask: int = 1,
    ) -> None:
        """Hold what each attempt needs; nothing is called until the arm runs.

        Args:
            name: The arm's name.
            definition: The gap definition that guides it; None guides each cell by itself alone
                (`bko.generate.guidance.cell_guidance`), reading no gap and no ontology.
            knowledge: The run's releases and field mappings.
            log: The run's call log, shared by every BKO arm.
            budget: The records an attempt may ask for, as a multiple of the request's rows.
            flight: The run's `Flight` over its send and `log`, which makes each call and holds
                it to the run's ceiling and idle limit, shared by every BKO arm, so an async
                client's calls stay on the one event loop its connections are bound to.
            candidates: The run's candidates file, shared by every BKO arm; None keeps no lines.
            prescribe: Draws each attempt's lines, one per requested record, which its calls
                carry; None for an arm that prescribes nothing.
            shows: Whether each call shows training records (`bko.evaluate.cllm`).
            curation: How each call's accepted rows are curated before they count
                (`bko.evaluate.curation`), or ranked once the rounds end
                (`bko.evaluate.ranking`); None keeps every one.
            over_ask: The multiple of each cell's quota a ranking arm asks for; 1 for any other.

        Raises:
            EvaluationError: If `over_ask` breaks `bko.evaluate.ranking.over_ask_error`'s rule
                for likelihood curation.
        """
        error = over_ask_error(over_ask, ranks=curation is Curation.LIKELIHOOD)
        if error is not None:
            msg = f"{name}: {error}"
            raise EvaluationError(msg)
        self.name = name
        self._prescribe = prescribe
        self._shows = shows
        self._curation = curation
        self._over_ask = over_ask
        self.totals = self._tally()
        self.spent = 0.0
        self._definition = definition
        self._knowledge = knowledge
        self._log = log
        self._budget = budget
        self._candidates = candidates
        self._flight = flight
        self._pending = self._tally()
        self._attempts = 0
        self._seen: list[tuple[int, bool, Seen]] = []

    def __call__(self, train: pd.DataFrame, request: Request) -> Baseline:
        """Fill `request` from the API, guided by `train`'s gaps under the arm's definition.

        A classifier-curating arm may return fewer rows than the quota: it gives up a cell its own
        budget cannot cover, logs the attempt as `partial` and records each such cell's missing
        rows under `short` in the params. A ranking arm ranks its rows once its rounds end, before
        its candidates are kept for the file.

        Raises:
            BaselineError: Plain, for an arm that does not curate by classifier, when the rest of
                the budget cannot cover the rows still short.
            EvaluationError: If the request is not by cell, or, for a ranking arm, `train` holds
                no record of a requested cell, before any call; a `StopRuleError` if the run's
                spend reached the ceiling, or if a call got no reply within the idle limit.
            GenerationError: As `bko.generate.flight.Flight.wave`: a call with no response.
            WaveError: If a reply kept a record in a cell a later call of its wave asked for.
        """
        if request.strata is not Strata.CELL:
            msg = f"{self.name} fills cells only, not {request.strata}"
            raise EvaluationError(msg)
        named = fill_names()
        guidance = self._guidance(train, request.frame)
        attempt = self._attempt(train, request, holdout=named[0])
        shower = Shower(train, frame=request.frame, seed=request.seed) if self._shows else None
        self._attempts += 1
        first = self._log.calls + 1
        before = self._log.usd
        outcome = "failed"
        queues: Queues | None = None
        try:
            queues = None if self._prescribe is None else Queues(self._prescribe(train, request))
            short = self._rounds(attempt, guidance, request.frame, queues, shower, named=named)
            if attempt.rank is not None:
                # Ranking marks each ranked candidate, so it runs before they are kept below.
                self._log_ranked(attempt, named=named)
            outcome = "partial" if short else "returned"
        except BaselineError:
            outcome = "refused"
            raise
        finally:
            self._pending.add(attempt.tally)
            self.totals.add(attempt.tally)
            self.spent += self._log.usd - before
            returned = outcome in {"returned", "partial"}
            self._seen += [(self._attempts, returned, seen) for seen in attempt.seen]
            last = self._log.calls
            requeued = "" if self._prescribe is None else f" requeued={lines_requeued(queues)}"
            logger.info(
                "guided holdout=%d fill=%s arm=%s seed=%d outcome=%s calls=%s %s%s usd=%.4f",
                *named,
                self.name,
                request.seed,
                outcome,
                f"{first}-{last}" if last >= first else "none",
                attempt.line(),
                requeued,
                self._log.usd,
            )
        return self._baseline(attempt, train, first, short)

    def _log_ranked(self, attempt: Attempt, *, named: tuple[int, str]) -> None:
        """Rank `attempt`'s rows, then log one `ranked` line per cell it ranked, in quota order.

        A cell with no valid row is not ranked, so it gets no line.
        """
        attempt.rows()
        for ranked in attempt.ranking:
            logger.info(
                "ranked holdout=%d fill=%s arm=%s seed=%d cell=%s rows=%d kept=%d tied=%d "
                "minus_infinity=%d",
                *named,
                self.name,
                attempt.request.seed,
                cell_key(ranked.cell),
                ranked.rows,
                ranked.kept,
                ranked.tied,
                ranked.minus_infinity,
            )

    def _attempt(self, train: pd.DataFrame, request: Request, *, holdout: int) -> Attempt:
        """A new attempt at `request`, curating or ranking as the arm does."""
        curating = self._curation is Curation.CLASSIFIER
        ranking = self._curation is Curation.LIKELIHOOD
        return Attempt(
            train,
            request,
            self._budget * request.rows,
            prescribing=self._prescribe is not None,
            curator=classifier_scores(train, frame=request.frame) if curating else None,
            rank=self._rank(train, request) if ranking else None,
            over_ask=self._over_ask,
            holdout=holdout,
        )

    def _baseline(
        self, attempt: Attempt, train: pd.DataFrame, first: int, short: Mapping[Cell, int]
    ) -> Baseline:
        """The attempt's rows as a `Baseline`, checked against its quota less `short`."""
        params: dict[str, object] = {
            "definition": None if self._definition is None else self._definition.value,
            "budget": self._budget,
            "calls": [first, self._log.calls],
        }
        if self._shows:
            params["shows"] = SHOW
        if self._curation is not None:
            params["curation"] = self._curation.value
        if self._over_ask > 1:
            params["over_ask"] = self._over_ask
        if short:
            params["short"] = {cell_key(cell): rows for cell, rows in short.items()}
        request = attempt.request
        baseline = Baseline(attempt.rows(), unit_weights(train), params)
        filled = {
            cell: rows - short.get(cell, 0)
            for cell, rows in request.quota.items()
            if rows > short.get(cell, 0)
        }
        check(baseline, train, dataclasses.replace(request, quota=filled) if short else request)
        return baseline

    def drain(self, holdout: int, source: Source) -> dict[Measure, float]:
        """The counts since the last drain, as candidate measures; then start again.

        The harness drains after each fill, since the arm cannot tell a gap request from a replica
        request. The fill's candidates go to the candidates file as lines of `holdout` and the fill
        `source` counts, each attempt numbered from 1 within the fill.
        """
        if self._candidates is not None:
            fill = FILLS[source]
            self._candidates.write(
                Candidate(holdout, self.name, fill, attempt, returned, seen)
                for attempt, returned, seen in self._seen
            )
        measures = self._pending.measures()
        self._pending = self._tally()
        self._attempts = 0
        self._seen = []
        return measures

    def summary(self) -> None:
        """Log the run's sums over every fill.

        They are the validity rate's numerator and denominator, every drop, and the arm's spend.
        """
        logger.info("validity arm=%s %s usd=%.4f", self.name, self.totals.line(), self.spent)

    def _tally(self) -> Tally:
        return Attempt.tally_for(
            prescribing=self._prescribe is not None,
            curating=self._curation is Curation.CLASSIFIER,
            ranking=self._curation is Curation.LIKELIHOOD,
        )

    def _rank(self, train: pd.DataFrame, request: Request) -> Rank:
        """Each candidate's BKB likelihood at its call cell's shares on `train`.

        One scorer per requested cell, every one built here in quota order through one
        `Scorers` over `train`, before the attempt's first call.

        Raises:
            EvaluationError: If `train` holds no record of a requested cell, so no call is sent.
        """
        frame = request.frame
        build = Scorers(train, self._knowledge, frame)
        scorers: dict[str, Callable[[Mapping[str, float]], float]] = {
            cell_key(cell): build(cell) for cell in request.quota
        }

        def rank(seen: Sequence[Seen]) -> list[float]:
            return [scorers[item.cell](record(item.candidate, frame.columns)) for item in seen]

        return rank

    def _guidance(self, train: pd.DataFrame, frame: FrameSpec) -> dict[Cell, Guidance]:
        known = self._knowledge
        if self._definition is None:
            cells = record_cells(train, (), name=known.name, axes=frame.cell_axes)
            return cell_guidance(train, cells, frame=frame)
        cells = record_cells(train, known.field_rows, name=known.name, axes=frame.cell_axes)
        found = gaps(self._definition, known.fragments, cells)
        return guide(
            train,
            cells,
            found,
            definition=self._definition,
            fragments=known.fragments,
            ontologies=known.ontologies,
            rows=known.field_rows,
            frame=frame,
        )

    def _rounds(
        self,
        attempt: Attempt,
        guidance: Mapping[Cell, Guidance],
        frame: FrameSpec,
        queues: Queues | None,
        shower: Shower | None = None,
        *,
        named: tuple[int, str] = (-1, "none"),
    ) -> dict[Cell, int]:
        """Ask for each short cell round by round until the quota is filled.

        Each round's calls are sized by `bko.evaluate.waves.asks`; `named` is the harness fill's
        holdout and kind, which each `prescribed` line names.

        Returns:
            Each cell a curating arm leaves short, with its missing rows, once that cell's own
            budget cannot cover them (`bko.evaluate.waves.give_up`); empty when the quota is filled.

        Raises:
            BaselineError: Plain, for an arm that does not curate by classifier, when the rest of
                the attempt's budget cannot cover the rows still short.
        """
        per_call = self._log.settings.per_call
        curating = self._curation is Curation.CLASSIFIER
        budget = self._budget if curating else None
        waves = 0
        given_up: dict[Cell, int] = {}
        while short := {c: n for c, n in attempt.short().items() if c not in given_up}:
            if curating:
                if self._budget * attempt.request.rows != attempt.limit:
                    msg = f"{self.name}'s cell budgets do not sum to its limit {attempt.limit}"
                    raise EvaluationError(msg)
                given_up |= give_up(attempt, short, name=self.name, budget=self._budget)
                short = {c: n for c, n in short.items() if c not in given_up}
                if not short:
                    break
            elif attempt.asked + sum(short.values()) > attempt.limit:
                msg = (
                    f"{self.name} cannot fill {len(short)} cells inside its budget of "
                    f"{attempt.limit} records: {attempt.line()}"
                )
                raise BaselineError(msg)
            cells = list(short)
            while cells:
                wave = next_wave(cells, guidance)
                cells = cells[len(wave) :]
                # Read from committed state: the cells of one wave cannot change each other's.
                rows = {cell: attempt.short().get(cell, 0) for cell in wave}
                # Lines are taken in plan order, so every in-flight count asks the same calls.
                planned = [
                    self._planned(guidance[cell], ask, frame, queues, shower)
                    for cell, count in rows.items()
                    for ask in asks(attempt, cell, count, per_call=per_call, budget=budget)
                ]
                if not planned:
                    continue
                commit = committer(attempt, planned, queues)
                waves += 1
                kept, concepts = sum(attempt.held().values()), attempt.tally.dropped[Drop.CONCEPTS]
                requeued = lines_requeued(queues)
                try:
                    self._flight.wave(planned, frame=frame, on_batch=commit)
                except IdleError as exc:
                    raise StopRuleError(str(exc), "idle", retryable=exc.retryable) from None
                if queues is not None:
                    logger.info(
                        "prescribed holdout=%d fill=%s arm=%s seed=%d wave=%d asked=%d kept=%d "
                        "dropped_concepts=%d requeued=%d",
                        *named,
                        self.name,
                        attempt.request.seed,
                        waves,
                        sum(item.rows for item in planned),
                        sum(attempt.held().values()) - kept,
                        attempt.tally.dropped[Drop.CONCEPTS] - concepts,
                        queues.requeued - requeued,
                    )
        # A row kept in a given-up cell from another cell's call shrinks its shortfall.
        return {cell: rows for cell, rows in attempt.short().items() if cell in given_up}

    def _planned(
        self,
        guidance: Guidance,
        rows: int,
        frame: FrameSpec,
        queues: Queues | None,
        shower: Shower | None,
    ) -> Planned:
        if shower is not None:
            return Planned(guidance, rows, shown=shower.take(guidance.cell))
        if queues is None:
            return Planned(guidance, rows)
        lines = queues.take(guidance.cell, rows)
        return Planned(guidance, rows, skeleton(lines, self._knowledge.field_rows, frame=frame))
