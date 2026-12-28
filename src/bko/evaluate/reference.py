"""Each privacy run family's reference arm, which every other arm's privacy is read against.

`reference_of` finds a run's family, by its own entry or the entries of the runs it slices, and
returns the family's reference arm with the cell its experiment removes, or else flags by name;
`applies` says whether a run has a family and a cell scope at all, so a reader that skips a run
without them still sees a misregistered one refused. ADR `research/membership-inference-reading`
records the rule.
"""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from types import MappingProxyType
from typing import Final

from bko.baselines.request import Stratum
from bko.evaluate.direct_arms import CAPPED_ARM
from bko.evaluate.errors import EvaluationError
from bko.evaluate.experiment import DIRECT_ARM, REAL_ARM, Experiment
from bko.evaluate.named_runs import NamedRun, wholes_of
from bko.evaluate.runs_comparators import FAMILIES
from bko.evaluate.runs_confirmatory import CONFIRMATORY_REFERENCE
from bko.evaluate.runs_direct import E18_SHARES, E21, E22
from bko.evaluate.runs_draw import E24, E25


REFERENCE: Final[Mapping[str, str]] = MappingProxyType(
    {"e6-thin": REAL_ARM, "e6-empty": REAL_ARM, "e6-curated": REAL_ARM}
    | {"e12-thin": REAL_ARM, "e12-empty": REAL_ARM, "e13": REAL_ARM, "e13-controls": REAL_ARM}
    | {"e14-thin": DIRECT_ARM, "e14-empty": DIRECT_ARM}
    | {"e20-thin": CAPPED_ARM, "e20-empty": CAPPED_ARM}
    | {f"e21-{name}": REAL_ARM for name in E21}
    | {"e15-thin": DIRECT_ARM, "e15-empty": DIRECT_ARM}
    | {"e16-thin": DIRECT_ARM, "e16-empty": DIRECT_ARM}
    | {"e17-thin": DIRECT_ARM, "e17-empty": DIRECT_ARM}
    | {"e23-thin": DIRECT_ARM, "e23-empty": DIRECT_ARM, "e23-synthea": DIRECT_ARM}
    | {f"e24-{name}": DIRECT_ARM for name in E24}
    | {f"e25-{name}": DIRECT_ARM for name in E25}
    | dict(CONFIRMATORY_REFERENCE)
    | dict.fromkeys(FAMILIES, DIRECT_ARM)
    | {f"e18-{share}": DIRECT_ARM for share in E18_SHARES}
    | {f"e22-{name}": DIRECT_ARM for name in E22}
    | {
        f"e19-{family}": REAL_ARM
        for family in ("thin", "empty", "supported-thin", "supported-empty")
    }
    | {
        f"e10-{family}-{cell}": DIRECT_ARM
        for family in ("pilot", "pram")
        for cell in ("thin", "empty")
    }
)
"""Each run family's reference arm, which every other arm's privacy is read against: `real`, as
for the quota sweep, whose arms are E12's, or
`bko-direct` for the perturbation runs, the coherent free-field runs, the composite and
reduced-pairs arms' runs and the core ablations' runs, whose arms perturb its rows or one of its
variants', for the tree-ensemble comparators' runs, whose one tool is read beside it, for the
donor-limit, tree-share and conditional `is_a` runs, whose arms change who donates them or what they
draw, and for the synthetic-share runs, whose comparators each read against `bko-direct`, and for
the automatic-mapping runs, whose families change the rows it draws from; or `bko-capped` for the
microaggregation runs, whose candidate `bko-micro` refines `bko-capped`'s draw, so `bko-micro` and
`bko-direct` each read against it; or, for the confirmatory runs, none of which holds `bko-direct`,
the candidate `bko-draw`, and `bko-draw-base`, which draws `bko-direct`'s bytes, for their appendix
variants."""


def _families(run: str, runs: Mapping[str, NamedRun]) -> AbstractSet[str]:
    """`run`'s own `REFERENCE` entry, or else the entries of the runs it slices."""
    return {run} if run in REFERENCE else wholes_of(run, runs) & REFERENCE.keys()


def applies(run: str, experiment: Experiment, runs: Mapping[str, NamedRun]) -> bool:
    """Whether `run` has a reference family and its experiment a cell scope.

    A run for which this holds gets its reference from `reference_of`, which still refuses a
    misregistration: several reference arms, or an experiment that lacks its family's.
    """
    scoped = experiment.removal is not None or experiment.flagged_cell is not None
    return bool(_families(run, runs)) and scoped


def reference_of(
    run: str, experiment: Experiment, runs: Mapping[str, NamedRun]
) -> tuple[str, Stratum]:
    """The reference arm of `run`'s family, and the cell its experiment removes or flags by name.

    The family is `run`'s own `REFERENCE` entry, or else the entries of the runs it slices,
    which must name one arm.

    Raises:
        EvaluationError: If the family has no reference arm or names several, the experiment
            lacks the reference arm, or the experiment neither removes a cell nor flags one by
            name, which leaves no cell scope.
    """
    families = _families(run, runs)
    references = {REFERENCE[family] for family in families}
    if not references:
        msg = f"run {run!r} has no reference arm; the families read are {sorted(REFERENCE)}"
        raise EvaluationError(msg)
    if len(references) > 1:
        msg = f"run {run!r} slices {sorted(families)}, whose reference arms differ"
        msg += f": {sorted(references)}"
        raise EvaluationError(msg)
    (reference,) = references
    if reference not in experiment.arms:
        msg = f"run {run!r} lacks its reference arm {reference!r}; its arms are"
        msg += f" {list(experiment.arms)}"
        raise EvaluationError(msg)
    if experiment.removal is not None:
        return reference, experiment.removal.cell
    if experiment.flagged_cell is not None:
        return reference, experiment.flagged_cell
    msg = f"run {run!r} removes no cell and flags none by name, so its attack has no cell scope"
    raise EvaluationError(msg)
