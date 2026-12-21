"""`compare --beside`: one run's arm read beside an arm of another scores file, with no verdict.

Each reading pairs the two arms' scores holdout by holdout, ours minus theirs, under Nadeau and
Bengio's corrected interval at the run's confidence with family 1. A holdout pairs only when both
files record the same held-out rows' scores on it and flag the same cells (`pairable` holds the
rule), and no arm in either file copied a test record there: under E1's rule `score` drops every
copied record from the test split, so a copy in either run would put the two arms' classifiers on
different test records. A run that keeps copies (`Experiment.decontaminate` false) scores every arm
on the whole split and writes a `copies-kept` held-out row per holdout, so a copy excludes nothing
on a holdout where both files hold that row. A holdout scored on a split shared with other runs
(`bko.evaluate.shared`) writes a `shared-split` held-out row, and a copy excludes nothing on a
holdout where both files hold bitwise-equal ones: both scored every arm on the same records. A
series either arm lacks, or that fewer than 2 paired holdouts define, is skipped rather than
refused.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from bko.evaluate.classifier import Model
from bko.evaluate.criteria import Interval, Key, corrected_interval, series_of
from bko.evaluate.errors import EvaluationError
from bko.evaluate.scores import Measure, Scope, Score, Source, is_held_out, suffixed


_UTILITY: Final = tuple(
    (measure, scope)
    for measure in (Measure.RECALL, Measure.AUC_PR)
    for scope in (Scope.ALL, Scope.FLAGGED)
)

PAIRED: Final = (
    *((Source.AUGMENTED, measure, scope) for measure, scope in _UTILITY),
    (Source.ADDED, Measure.DCR_P5, Scope.ALL),
    *((Source.REPLICA, measure, scope) for measure, scope in _UTILITY),
    *(
        (Source.REPLICA, measure, Scope.ALL)
        for measure in (Measure.QUALITY, Measure.COLUMN_SHAPES, Measure.COLUMN_PAIR_TRENDS)
    ),
    *((Source.AUGMENTED, suffixed(measure, Model.HGB), scope) for measure, scope in _UTILITY),
)
"""The series a reading pairs, in the order it reads them: the model-free and regression series,
then the boosting model's augmented utility, which a replica's utility does not read."""


@dataclass(frozen=True, slots=True)
class Beside:
    """One series of an arm read beside another file's arm.

    Attributes:
        source: The rows the scores describe.
        measure: The measure paired.
        scope: The test records it covers.
        interval: Ours minus theirs over the holdouts where both are defined.
        differing: The holdouts of the interval where the two scores differ.
        undefined: The paired holdouts left out because either score is NaN or absent.
    """

    source: Source
    measure: Measure
    scope: Scope
    interval: Interval
    differing: int
    undefined: int


@dataclass(frozen=True, slots=True)
class Skipped:
    """A series of `PAIRED` the reading leaves out.

    Attributes:
        source: The rows the scores describe.
        measure: The measure.
        scope: The test records it covers.
        reason: `absent` when either arm lacks the series, `undefined` when fewer than 2 paired
            holdouts define both scores.
        defined: The paired holdouts where both scores are defined.
    """

    source: Source
    measure: Measure
    scope: Scope
    reason: str
    defined: int


@dataclass(frozen=True, slots=True)
class Pairing:
    """The holdouts a reading pairs, and why the other shared holdouts do not.

    Attributes:
        holdouts: The holdouts that pair.
        shared: The holdouts both files hold; a holdout one file holds is not counted.
        copied: The shared holdouts excluded because an arm in either file copied a test record.
        mismatched: The other excluded shared holdouts, whose held-out rows or flagged cells do
            not match.
        copies_excluded: False when a copy excludes no shared holdout under the rule, since on
            every one of them both files hold equal `shared-split` rows, or `allow_copies` is set
            and both hold `copies-kept`.
        flagged: Each mismatched holdout whose two `flagged-fingerprint` scores differ, with ours
            and theirs read as integers, in holdout order.
    """

    holdouts: frozenset[int]
    shared: int
    copied: int
    mismatched: int
    copies_excluded: bool = True
    flagged: tuple[tuple[int, int, int], ...] = ()

    @property
    def excluded(self) -> int:
        """The shared holdouts that do not pair."""
        return self.shared - len(self.holdouts)


def pairable(
    ours: Sequence[Score], theirs: Sequence[Score], *, allow_copies: bool = False
) -> Pairing:
    """The shared holdouts whose held-out rows and flagged cells match, and where no arm copied.

    The held-out rows match on a holdout when the `none` arm's `held-out` scores other than the
    flagged fingerprint and `copies-kept` (the held-out ratio, `dcr-p5` and `dcr-median`) are
    present in both files with equal keys and bitwise-equal values, NaN equal to NaN. Bitwise,
    because a replay reproduces them bit for bit. The scores file records no row identity, so
    equal summaries are the evidence that the two splits match. The flagged cells match when the
    two `flagged-fingerprint` scores are bitwise equal, or either file lacks one. An arm copied a
    test record when any `test-copies` score of either file, of any arm, added or replica, is not
    0; NaN counts as a copy. With `allow_copies`, a copy excludes nothing on a holdout where both
    files hold a `copies-kept` row, since both scored every arm on the whole test split there; on
    any other holdout a copy excludes it as without `allow_copies`, since the file that does not
    keep copies scored its arms on a split without the copied records. A copy also excludes
    nothing on a holdout where both files hold bitwise-equal `shared-split` rows, whatever
    `allow_copies` says; the row is a held-out score to match, so a file that holds it never
    pairs with one that does not.

    Returns:
        The holdouts that pair, the shared holdouts excluded for a copy and for a mismatch,
        whether a copy can exclude a shared holdout, and the mismatched holdouts whose flagged
        cells differ.
    """
    shared = {s.holdout for s in ours} & {s.holdout for s in theirs}
    held_ours, held_theirs = _held_out(ours), _held_out(theirs)
    copied = shared & {
        s.holdout for s in (*ours, *theirs) if s.measure is Measure.TEST_COPIES and s.value != 0
    }
    kept = _keeps(held_ours) & _keeps(held_theirs) if allow_copies else set()
    kept |= _sharing(held_ours, held_theirs)
    copied -= kept
    paired = frozenset(
        holdout
        for holdout in shared - copied
        if holdout in held_ours and _same(held_ours[holdout], held_theirs.get(holdout, {}))
    )
    flagged = tuple(
        (holdout, int(held_ours[holdout][_FINGERPRINT]), int(held_theirs[holdout][_FINGERPRINT]))
        for holdout in sorted(shared - copied)
        if _FINGERPRINT in held_ours.get(holdout, {})
        and _FINGERPRINT in held_theirs.get(holdout, {})
        and not _bitwise(held_ours[holdout][_FINGERPRINT], held_theirs[holdout][_FINGERPRINT])
    )
    return Pairing(
        paired,
        len(shared),
        len(copied),
        len(shared) - len(copied) - len(paired),
        copies_excluded=not shared <= kept,
        flagged=flagged,
    )


def check(
    ours: Sequence[Score],
    theirs: Sequence[Score],
    *,
    arm: str,
    against: str,
    holdouts: frozenset[int],
    source: Source = Source.AUGMENTED,
) -> None:
    """Refuse a reading `pair` cannot make.

    Raises:
        EvaluationError: If fewer than 2 holdouts pair, or either file holds no scores of its arm
            from `source`.
    """
    if len(holdouts) < 2:
        msg = f"a reading beside another run needs 2 or more paired holdouts; got {len(holdouts)}"
        raise EvaluationError(msg)
    for scores, name in ((ours, arm), (theirs, against)):
        if not any(s.arm == name and s.source is source for s in scores):
            msg = f"the scores hold no {source} scores of {name!r}"
            raise EvaluationError(msg)


def pair(
    ours: Sequence[Score],
    theirs: Sequence[Score],
    *,
    arm: str,
    against: str,
    holdouts: frozenset[int],
    ratio: float,
    confidence: float,
) -> tuple[Beside | Skipped, ...]:
    """Ours minus theirs, family 1, over each series of `PAIRED`, in its order.

    A series either arm lacks, or that fewer than 2 paired holdouts define, is `Skipped`.

    Args:
        ours: The run's scores.
        theirs: The other file's scores.
        arm: Our arm.
        against: Their arm.
        holdouts: The holdouts `pairable` found.
        ratio: n2/n1 of the corrected interval, held-out over training records.
        confidence: The two-sided level of each interval.

    Raises:
        EvaluationError: As `check`.
    """
    check(ours, theirs, arm=arm, against=against, holdouts=holdouts)
    left, right = series_of(ours), series_of(theirs)
    found: list[Beside | Skipped] = []
    for source, measure, scope in PAIRED:
        mine, others = (
            left.get(Key(arm, source, measure, scope)),
            right.get(Key(against, source, measure, scope)),
        )
        if mine is None or others is None:
            found.append(Skipped(source, measure, scope, "absent", 0))
            continue
        pairs = [
            (mine.get(holdout, math.nan), others.get(holdout, math.nan))
            for holdout in sorted(holdouts)
        ]
        defined = [(a, b) for a, b in pairs if math.isfinite(a) and math.isfinite(b)]
        if len(defined) < 2:
            found.append(Skipped(source, measure, scope, "undefined", len(defined)))
            continue
        interval = corrected_interval(
            [a - b for a, b in defined], ratio=ratio, confidence=confidence, family=1
        )
        differing = sum(a != b for a, b in defined)
        found.append(Beside(source, measure, scope, interval, differing, len(pairs) - len(defined)))
    return tuple(found)


def _held_out(scores: Sequence[Score]) -> dict[int, dict[tuple[Measure, Scope], float]]:
    found: dict[int, dict[tuple[Measure, Scope], float]] = {}
    for s in scores:
        if is_held_out(s):
            found.setdefault(s.holdout, {})[s.measure, s.scope] = s.value
    return found


_FINGERPRINT: Final = (Measure.FLAGGED_FINGERPRINT, Scope.ALL)

_KEPT: Final = (Measure.COPIES_KEPT, Scope.ALL)

_SHARED: Final = (Measure.SHARED_SPLIT, Scope.ALL)

_UNMATCHED: Final = frozenset({_FINGERPRINT, _KEPT})
"""The held-out keys left out of the summaries' equality: the fingerprint is compared on its own,
and `copies-kept` says how the arms were scored, not which split they were scored on.
`shared-split` stays in: it names the split."""


def _keeps(held: dict[int, dict[tuple[Measure, Scope], float]]) -> set[int]:
    """The holdouts whose held-out rows hold a `copies-kept` row."""
    return {holdout for holdout, values in held.items() if _KEPT in values}


def _sharing(
    ours: dict[int, dict[tuple[Measure, Scope], float]],
    theirs: dict[int, dict[tuple[Measure, Scope], float]],
) -> set[int]:
    """The holdouts where both files hold bitwise-equal `shared-split` rows."""
    return {
        holdout
        for holdout, values in ours.items()
        if _SHARED in values
        and _SHARED in theirs.get(holdout, {})
        and _bitwise(values[_SHARED], theirs[holdout][_SHARED])
    }


def _same(a: dict[tuple[Measure, Scope], float], b: dict[tuple[Measure, Scope], float]) -> bool:
    """Whether two holdouts' held-out scores match.

    The scores but the fingerprint and `copies-kept` have equal keys and bitwise-equal values, NaN
    equal to NaN, and the fingerprints are equal when both hold one.
    """
    if _FINGERPRINT in a and _FINGERPRINT in b and not _bitwise(a[_FINGERPRINT], b[_FINGERPRINT]):
        return False
    rest_a = {key: value for key, value in a.items() if key not in _UNMATCHED}
    rest_b = {key: value for key, value in b.items() if key not in _UNMATCHED}
    return rest_a.keys() == rest_b.keys() and all(
        _bitwise(rest_a[key], rest_b[key]) for key in rest_a
    )


def _bitwise(a: float, b: float) -> bool:
    return float(a).hex() == float(b).hex()
