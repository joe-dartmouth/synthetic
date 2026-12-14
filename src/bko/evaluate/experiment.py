"""E1's configuration, fixed before any run, and the requests it gives every arm.

ADR `research/e1-evaluation-protocol` records the protocol and `docs/EVIDENCE.md` (E1) states how
each criterion is read. `bko.evaluate.named_runs` holds every named run built from it. No
command-line flag changes a value here. `bko.evaluate.requests` builds the requests, and this
module re-exports them.
"""

from __future__ import annotations

import enum
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Final

from bko.baselines.request import SEED_LIMIT, Method, Stratum
from bko.datasets.cells import UNDERREPRESENTED_BELOW
from bko.datasets.split import require_share
from bko.evaluate.direct_arms import (
    COHERENT_ARM,  # ruff: ignore[unused-import]  (re-exported)
    COHERENT_ARMS,  # ruff: ignore[unused-import]  (re-exported)
    DIRECT_2_ARM,  # ruff: ignore[unused-import]  (re-exported)
    DIRECT_ARM,  # ruff: ignore[unused-import]  (re-exported)
    DIRECT_ARMS,  # ruff: ignore[unused-import]  (re-exported)
    LOGIC_ARM,  # ruff: ignore[unused-import]  (re-exported)
    NOMAP_ARM,  # ruff: ignore[unused-import]  (re-exported)
    PRAM_ARM,  # ruff: ignore[unused-import]  (re-exported)
    TREE_ARM,
)
from bko.evaluate.ranking import over_ask_error
from bko.evaluate.requests import (
    flagged,  # ruff: ignore[unused-import]  (re-exported)
    gap_request,  # ruff: ignore[unused-import]  (re-exported)
    replica_request,  # ruff: ignore[unused-import]  (re-exported)
)
from bko.evaluate.utility import THRESHOLD
from bko.gaps.definitions import Definition
from bko.gaps.quota import QuotaRule


CRITERION_NAMES: Final = ("primary", "secondary", "privacy", "validity")
"""The criteria `compare` can judge, by name; `docs/EVIDENCE.md` (E1) states how each is read."""


@dataclass(frozen=True, slots=True)
class Removal:
    """A share of one cell's training rows that leaves every holdout's training split.

    Attributes:
        cell: The cell's age band, sex label and label.
        fraction: The share of its training rows removed, drawn per holdout at the holdout's seed
            (`bko.datasets.ablation.thinned`); 1 removes every row of the cell.
    """

    cell: Stratum
    fraction: float

    def __post_init__(self) -> None:
        """Refuse a fraction outside (0, 1].

        Raises:
            ValueError: If the fraction is not above 0 and at most 1.
        """
        if not 0 < self.fraction <= 1:
            msg = f"removal fraction {self.fraction} must lie in (0, 1]"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class Experiment:
    """What a run of the harness fixes before it starts.

    Attributes:
        holdout_seeds: One cell-stratified split per seed (`bko.datasets.split`); every request on
            a split takes its seed.
        arms: The arms scored on every split, by name.
        candidate: The arm the criteria judge.
        comparators: The arms the candidate must beat.
        replica_arms: The row-adding arms also asked for a replica of the training split's cells.
        threshold: Each cell holding fewer training records than this is flagged (`docs/RESEARCH.md`
            section 2); it decides the flagged subgroups the measures read.
        fill_to: The training records each flagged cell is filled up to; at least `threshold`.
        quota_rule: How many rows each flagged cell is asked for: `QuotaRule.FILL_TO` asks
            `fill_to` less its count; any other rule asks the count `bko.gaps.quota` reads from
            the cell's fused shares and its neighbours' counts (ADR `research/share-based-quota`).
            It is `FILL_TO` beside `flagged_cell` or `synthetic_share`.
        margin: What the candidate must beat each comparator by, in the measure's own units.
        privacy_margin: The share of the test rows' 5th-percentile distance the added rows' must
            reach.
        confidence: The two-sided level of every interval; not met reads each of a criterion's k
            intervals at 1 - (1 - confidence)/k.
        attempts: Each arm's tries at one request; a retry follows a refusal and takes a seed
            derived from the request's seed and the attempt.
        budget: The records a BKO arm's attempt may ask for, as a multiple of the request's rows.
        validity: The share of generated candidates that must pass every check, read as a point.
        spend_ceiling: The call log's spend in USD at which a run stops.
        criteria: The criteria `compare` judges, of `CRITERION_NAMES`; none reports every measure
            with no verdict.
        projection_after: The holdouts after which a paid run's spend, scaled to every holdout, is
            read against the ceiling (`bko.evaluate.watch`).
        idle_limit: The seconds a paid run's call may go without a reply, its retries included,
            before the run stops.
        removal: The training rows each holdout loses before any arm runs; None removes none.
        decontaminate: Whether the test records an arm copies leave the test split (E1's rule);
            E3 keeps them and counts them.
        training_fraction: The share of each cell's training rows every holdout keeps before any
            arm runs (`bko.datasets.split.subsampled`); 1 keeps them all.
        cutoff: The probability at or above which utility calls a record positive; a float in
            (0, 1).
        replica_rows: The rows a replica asks for in all, split across cells in proportion to their
            training counts (`bko.datasets.split.kept_count`), each cell's count rounded, so the
            cells may sum to a few rows off it; None asks for every training row.
        partial_replica: Whether a replica fill a generator still cannot complete on its last
            attempt fills partially, as a gap fill does (`bko.evaluate.filling.fill_arm`), and is
            marked by a `replica-short` score; False refuses it. It needs a replica arm.
        flagged_cell: The one cell flagged whatever its count, which the gap request restores to
            `fill_to` alone. It may be set without a removal; beside one it must be the removal's
            cell. Setting it also writes each model's `auc-roc` on both scopes
            (`bko.evaluate.utility.utility`'s `roc`). None flags each cell below `threshold`.
        synthetic_share: The share of each cell's training rows every holdout replaces with
            synthetic rows (`bko.datasets.split.dropped`): the gap request asks each cell for its
            dropped count, each arm fits on the whole training split, and each classifier trains
            on the kept rows plus the fill. It needs `flagged_cell`, admits no removal, no
            training fraction below 1, and no arm whose maths reads the whole training split
            (`PRIOR_SHIFT_ARM`, class weighting, any replica arm) or the removed rows
            (`TREE_ARM`). None replaces no row.
    """

    holdout_seeds: tuple[int, ...]
    arms: tuple[str, ...]
    candidate: str
    comparators: tuple[str, ...]
    replica_arms: tuple[str, ...]
    threshold: int = UNDERREPRESENTED_BELOW
    fill_to: int = UNDERREPRESENTED_BELOW
    quota_rule: QuotaRule = QuotaRule.FILL_TO
    margin: float = 0.0
    privacy_margin: float = 0.9
    confidence: float = 0.95
    attempts: int = 5
    budget: int = 3
    validity: Fraction = Fraction(19, 20)
    spend_ceiling: float = 25.0
    criteria: tuple[str, ...] = CRITERION_NAMES
    projection_after: int = 5
    idle_limit: float = 900.0
    removal: Removal | None = None
    decontaminate: bool = True
    training_fraction: Fraction = Fraction(1)
    cutoff: float = THRESHOLD
    replica_rows: int | None = None
    partial_replica: bool = False
    flagged_cell: Stratum | None = None
    synthetic_share: Fraction | None = None

    def __post_init__(self) -> None:
        """Refuse a configuration the harness cannot run or judge.

        Raises:
            ValueError: If there are fewer than 2 holdout seeds, a seed repeats or leaves
                `[0, SEED_LIMIT)`, an arm is named twice, a comparator or replica arm is not an arm,
                a replica arm adds no rows, the candidate is not an arm or is among its comparators,
                the confidence is not in (0, 1), there is no attempt, the fill target is below the
                threshold, the budget is below 1, the validity is not in (0, 1], the spend ceiling
                is not above 0 USD, a criterion is unknown or named twice, the projection is not
                read after at least one holdout, the idle limit is not above 0 seconds, the
                training fraction is not in (0, 1] or is below 1 beside a removal, or
                `REAL_ARM` is an arm with no removal, a replica arm, or an arm of an experiment that
                removes copies, or the cutoff is not a float strictly between 0 and 1 (NaN and
                bool among them), or the replica rows are below 1, or `partial_replica` is set
                with no replica arm, or a flagged cell set beside a removal is not the removal's
                cell, or the synthetic share is not a Fraction in (0, 1], is set beside a removal
                or a training fraction below 1, names no flagged cell, or stands beside
                `PRIOR_SHIFT_ARM` or class weighting, whose offsets and weights read the whole
                training split, or beside a replica arm, whose replica scores read it too, or
                beside `TREE_ARM`, whose code-share error reads the removed rows, or a quota rule
                other than `QuotaRule.FILL_TO` stands beside a flagged cell or a synthetic share,
                or the quota rule names no `QuotaRule`; a rule given by its value is stored as the
                `QuotaRule`.
            TypeError: If `partial_replica` is not a bool.
        """
        object.__setattr__(self, "quota_rule", QuotaRule(self.quota_rule))
        seeds = self.holdout_seeds
        if len(seeds) < 2 or len(set(seeds)) != len(seeds):
            msg = f"holdout seeds {seeds} must be 2 or more distinct seeds"
            raise ValueError(msg)
        if not all(0 <= seed < SEED_LIMIT for seed in seeds):
            msg = f"every holdout seed must lie in [0, {SEED_LIMIT})"
            raise ValueError(msg)
        if len(set(self.arms)) != len(self.arms):
            msg = f"arms {self.arms} name an arm twice"
            raise ValueError(msg)
        stray = sorted((set(self.comparators) | set(self.replica_arms)) - set(self.arms))
        if stray:
            msg = f"{stray} are not arms of this experiment"
            raise ValueError(msg)
        controls = sorted(
            name
            for name in self.replica_arms
            if name == PRIOR_SHIFT_ARM or (name in Method and not Method(name).adds_rows)
        )
        if controls:
            msg = f"{controls} add no rows, so they have no replica to fit"
            raise ValueError(msg)
        if self.candidate not in self.arms:
            msg = f"the candidate {self.candidate} is not an arm of this experiment"
            raise ValueError(msg)
        if self.candidate in self.comparators:
            msg = f"the candidate {self.candidate} cannot be one of its comparators"
            raise ValueError(msg)
        if not 0 < self.confidence < 1:
            msg = f"confidence {self.confidence} must lie strictly between 0 and 1"
            raise ValueError(msg)
        self._check_replica_rows()
        self._check_cutoff()
        self._check_attempts()
        self._check_fill()
        self._check_training()
        self._check_flagged_cell()
        if not 0 < self.validity <= 1:
            msg = f"validity {self.validity} must lie in (0, 1]"
            raise ValueError(msg)
        if len(set(self.criteria)) != len(self.criteria) or not set(self.criteria) <= set(
            CRITERION_NAMES
        ):
            msg = f"criteria {self.criteria} must be distinct names among {CRITERION_NAMES}"
            raise ValueError(msg)
        self._check_stop_rules()
        self._check_real()

    def _check_real(self) -> None:
        """Refuse `REAL_ARM` where the harness cannot score it.

        Its added rows are the removal's rows, or a synthetic share's dropped rows, so it needs
        one of them; it has no runner, so it fills no replica; and its rows are real training
        rows, so E3's copy rule, which keeps copies, is the one it is read under.
        """
        if REAL_ARM in self.replica_arms:
            msg = f"the reference arm {REAL_ARM!r} has no runner, so it has no replica"
            raise ValueError(msg)
        if REAL_ARM not in self.arms:
            return
        if self.removal is None and self.synthetic_share is None:
            msg = f"the reference arm {REAL_ARM!r} needs a removal or a synthetic share: its rows"
            msg += " are the removed or dropped rows"
            raise ValueError(msg)
        if self.decontaminate:
            msg = f"the reference arm {REAL_ARM!r} needs an experiment that keeps copies"
            raise ValueError(msg)

    def _check_attempts(self) -> None:
        if self.attempts < 1:
            msg = f"attempts {self.attempts}: an arm needs at least one attempt"
            raise ValueError(msg)

    def _check_replica_rows(self) -> None:
        if self.replica_rows is not None and self.replica_rows < 1:
            msg = f"replica rows {self.replica_rows} must be 1 or more"
            raise ValueError(msg)
        if not isinstance(self.partial_replica, bool):
            msg = f"partial_replica {self.partial_replica!r} must be a bool"
            raise TypeError(msg)
        if self.partial_replica and not self.replica_arms:
            msg = "partial_replica needs a replica arm: it changes only how a replica fill ends"
            raise ValueError(msg)

    def _check_cutoff(self) -> None:
        if not isinstance(self.cutoff, float) or not 0 < self.cutoff < 1:
            msg = f"cutoff {self.cutoff!r} must be a float strictly between 0 and 1"
            raise ValueError(msg)

    def _check_training(self) -> None:
        fraction = self.training_fraction
        if not isinstance(fraction, Fraction | int) or not 0 < fraction <= 1:
            msg = f"training fraction {fraction!r} must be a Fraction in (0, 1]"
            raise ValueError(msg)
        if self.training_fraction < 1 and self.removal is not None:
            msg = "a training fraction below 1 and a removal cannot both thin the training rows"
            raise ValueError(msg)
        self._check_share()

    def _check_flagged_cell(self) -> None:
        cell, removal = self.flagged_cell, self.removal
        if cell is not None and removal is not None and cell != removal.cell:
            msg = f"flagged cell {cell} is not the removal's cell {removal.cell}"
            raise ValueError(msg)

    def _check_share(self) -> None:
        share = self.synthetic_share
        if share is None:
            return
        require_share(share)
        if self.removal is not None or self.training_fraction < 1:
            msg = "a synthetic share cannot stand beside a removal or a training fraction below 1"
            raise ValueError(msg)
        if self.flagged_cell is None:
            msg = "a synthetic share needs a flagged cell: its margin reads that cell's recall"
            raise ValueError(msg)
        whole = sorted({PRIOR_SHIFT_ARM, str(Method.CLASS_WEIGHT)} & set(self.arms))
        if whole:
            msg = f"{whole} read the whole training split, which a synthetic share does not keep"
            raise ValueError(msg)
        if self.replica_arms:
            msg = f"replica arms {list(self.replica_arms)} score a replica fill on the whole"
            msg += " training split, which a synthetic share does not keep"
            raise ValueError(msg)
        if TREE_ARM in self.arms:
            msg = f"{TREE_ARM} reads the removed rows' code shares, and a synthetic share"
            msg += " removes none"
            raise ValueError(msg)

    def _check_fill(self) -> None:
        named = self.flagged_cell is not None or self.synthetic_share is not None
        if self.quota_rule is not QuotaRule.FILL_TO and named:
            msg = f"quota rule {self.quota_rule} reads the cells the threshold flags, so it cannot"
            msg += " stand beside a flagged cell or a synthetic share"
            raise ValueError(msg)
        if self.fill_to < self.threshold:
            msg = f"fill target {self.fill_to} is below the threshold {self.threshold}"
            raise ValueError(msg)
        if self.budget < 1:
            msg = f"budget {self.budget}: an attempt must be able to ask for its request's rows"
            raise ValueError(msg)

    def _check_stop_rules(self) -> None:
        if not self.spend_ceiling > 0:
            msg = f"spend ceiling {self.spend_ceiling} must be above 0 USD"
            raise ValueError(msg)
        if self.projection_after < 1:
            msg = f"projection after {self.projection_after} holdouts: read it after one at least"
            raise ValueError(msg)
        if not self.idle_limit > 0:
            msg = f"idle limit {self.idle_limit} must be above 0 seconds"
            raise ValueError(msg)


HOLDOUTS: Final = 100
"""E1's holdout count; its seeds are 0 to 99."""

METHOD_ARMS: Final[tuple[str, ...]] = tuple(
    map(
        str,
        (
            Method.NONE,
            Method.CLASS_WEIGHT,
            Method.SMOTE,
            Method.ADASYN,
            Method.CTGAN,
            Method.TVAE,
        ),
    )
)
"""docs/RESEARCH.md section 4's comparison set, by name. A method `bko.baselines` adds later joins
`bko.evaluate.run.ARMS` alone, so E1 and E3 keep these six."""

ADDS_ROWS: Final = tuple(name for name in METHOD_ARMS if Method(name).adds_rows)
"""The comparison methods that add rows, by name: each also fills a replica."""

BKO_ARMS: Final[Mapping[str, Definition]] = MappingProxyType(
    {
        "bko": Definition.SUBGROUP,
        "bko-population": Definition.POPULATION,
        "bko-frequency": Definition.FREQUENCY,
    }
)
"""The BKO arms, each with the gap definition that guides it; `bko` is E1's candidate."""

SKELETON_ARM: Final = "bko-skeleton"
"""The prescribing arm: a Messages arm guided by per-subgroup gaps, as `bko` is, whose every
request carries each record's concepts drawn from the fused BKB (`bko.evaluate.skeleton`). It is
not in `BKO_ARMS`, the three gap definitions' arms."""

REAL_ARM: Final = "real"
"""The reference arm: its added rows are the training rows the experiment's removal took, so its
augmented training set is the un-ablated training split. It has no runner and no `check`."""

PRIOR_SHIFT_ARM: Final = "prior-shift"
"""The control that adds no rows and scores `none`'s fit with each requested subgroup's test logits
offset to its prevalence after the gap fill (`bko.evaluate.shift`)."""


class Curation(enum.StrEnum):
    """How a Messages arm curates its accepted rows before they count toward its quota."""

    CLASSIFIER = "classifier"
    LIKELIHOOD = "likelihood"


@dataclass(frozen=True, slots=True)
class MessagesArm:
    """How a Messages arm builds its requests and keeps its rows.

    Attributes:
        definition: The gap definition that guides it; None for guidance by cell alone, which
            reads no gap.
        prescribes: Whether each request carries every record's concepts drawn from the fused BKB
            (`bko.evaluate.skeleton`).
        shows: Whether each request shows training records.
        curation: How accepted rows are curated before they count; None keeps every one.
        over_ask: The multiple of a cell's shortfall a ranked curation asks for.
        budget: The records an attempt may ask for, as a multiple of the request's rows; None reads
            `Experiment.budget`.
    """

    definition: Definition | None
    prescribes: bool = False
    shows: bool = False
    curation: Curation | None = None
    over_ask: int = 1
    budget: int | None = None

    def __post_init__(self) -> None:
        """Refuse an inconsistent over-ask, prescribing beside showing, or a budget under 1.

        Raises:
            ValueError: If the spec is inconsistent.
        """
        msg = over_ask_error(self.over_ask, ranks=self.curation is Curation.LIKELIHOOD)
        if msg is not None:
            raise ValueError(msg)
        if self.prescribes and self.shows:
            msg = "a Messages arm prescribes concepts or shows records, not both"
            raise ValueError(msg)
        if self.budget is not None and self.budget < 1:
            msg = f"budget {self.budget} must be 1 or more"
            raise ValueError(msg)


CLLM_ARM: Final = "cllm"
"""The CLLM baseline (Seedat et al. 2024): each call shows training records of its cell's groups and
reads no gap, and a classifier fit on the training rows drops what it confidently puts at the other
label (`bko.evaluate.cllm`, `bko.evaluate.curation`)."""

CLLM_RAW_ARM: Final = "cllm-uncurated"
"""`cllm` with every accepted row kept: the same prompt, no curation."""

CLLM_BUDGET: Final = 22
"""The CLLM arms' attempt budget, `max(3, ceil(1.5 / s))` for the least curator keep share `s`
measured: B3's `cllm` on Synthea kept 0.0707 of replica `<65/female/1`'s rows reaching its curator
(ADR `research/cllm-arm-design`, Budget)."""

E1: Final = Experiment(
    holdout_seeds=tuple(range(HOLDOUTS)),
    arms=(*METHOD_ARMS, *BKO_ARMS),
    candidate="bko",
    comparators=METHOD_ARMS,
    replica_arms=(*ADDS_ROWS, *BKO_ARMS),
)
"""E1's configuration; `docs/EVIDENCE.md` (E1) names it."""

CURATED_ARM: Final = "bko-curated"
"""`bko` ranked by its BKB likelihood: each attempt asks every cell for twice its quota and keeps
each call cell's highest-scoring rows (ADR `research/bkb-candidate-curation`, Arm), at twice E1's
budget, so it asks per record kept what `bko` asks."""

MESSAGES_ARMS: Final[Mapping[str, MessagesArm]] = MappingProxyType(
    {
        **{name: MessagesArm(definition) for name, definition in BKO_ARMS.items()},
        SKELETON_ARM: MessagesArm(Definition.SUBGROUP, prescribes=True),
        CLLM_ARM: MessagesArm(None, shows=True, curation=Curation.CLASSIFIER, budget=CLLM_BUDGET),
        CLLM_RAW_ARM: MessagesArm(None, shows=True, budget=CLLM_BUDGET),
        CURATED_ARM: MessagesArm(
            BKO_ARMS["bko"], curation=Curation.LIKELIHOOD, over_ask=2, budget=E1.budget * 2
        ),
    }
)
"""Every arm that calls the Messages API for new records, by name, with how it builds requests
and keeps rows."""

PERTURBED_ARM: Final = "bko-direct-perturbed"
"""The arm that sends `DIRECT_ARM`'s rows to the Messages API to rewrite their unmapped fields
(`bko.evaluate.perturbed`; ADR `research/identifier-perturbation`)."""

PAID_ARMS: Final = frozenset({*MESSAGES_ARMS, PERTURBED_ARM})
"""Every arm that calls the Messages API: a run holding one needs a call log and may spend."""
