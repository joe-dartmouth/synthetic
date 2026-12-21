"""Each comparator outside the lock: its tool, device, timeouts, draw sizes and settings.

`BENCH` holds one `BenchSpec` per method; `bko.baselines.bench` runs a spec's tool. The tree
ensembles run at their authors' defaults (ADR `research/tree-ensemble-comparators`), TabSyn and
CuTS at their published configurations (ADR `research/modern-comparators`), GReaT and
REaLTabFormer at theirs (ADR `research/language-model-comparators`). ADR
`tooling/out-of-lock-comparator-arms` records the contract.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, Literal

from bko.baselines.bench_weights import GPT2_MEDIUM
from bko.baselines.cuts_constraints import DIABETES_PAIRS, constraints
from bko.baselines.request import Method
from bko.baselines.synthesizers import MAX_DRAWN_ROWS
from bko.datasets.sources import Source
from bko.ontology.frames import DIABETES_FIELD_ROWS, DIABETES_FRAME


@dataclass(frozen=True, slots=True)
class BenchSpec:
    """One comparator's tool, device, timeouts and draw sizes.

    Attributes:
        tool: The directory under `bench/`, and the arm's name.
        device: `cpu` or `cuda`; fixed per arm, never by a flag.
        fit_timeout: The longest the fit may run before `ready`, in seconds: the tool's ceiling,
            set from its quiet-machine pilot (its ADR, Decision), so it assumes the tool holds its
            device alone.
        draw_timeout: The longest one draw may run, in seconds.
        batch: Rows asked per unconditioned draw.
        limit: Rows asked per fill before a quota still short is a shortfall; at most
            `MAX_DRAWN_ROWS`.
        threads: The thread caps the tool runs under.
        conditional: Whether the tool is asked per stratum with its `given` (`fill_given`).
        parameters: The tool's settings, passed in `parameters.json`.
        weights: Each pinned weights file the tool loads, by local path.
    """

    tool: str
    device: Literal["cpu", "cuda"]
    fit_timeout: float
    draw_timeout: float
    batch: int
    limit: int
    threads: int = 1
    conditional: bool = False
    parameters: tuple[tuple[str, object], ...] = ()
    weights: tuple[Source, ...] = field(default=())

    def __post_init__(self) -> None:
        """Refuse sizes and timeouts no fill can run under.

        Raises:
            ValueError: If a timeout is not positive, `batch` or `threads` is below 1, or `limit`
                is below 1 or above `MAX_DRAWN_ROWS`.
        """
        if not (self.fit_timeout > 0 and self.draw_timeout > 0):
            msg = f"{self.tool}: timeouts must be positive"
            raise ValueError(msg)
        if self.batch < 1 or self.threads < 1:
            msg = f"{self.tool}: batch {self.batch} and threads {self.threads} must be at least 1"
            raise ValueError(msg)
        if not 1 <= self.limit <= MAX_DRAWN_ROWS:
            msg = f"{self.tool}: limit {self.limit} is outside [1, {MAX_DRAWN_ROWS}]"
            raise ValueError(msg)


BENCH: Final[Mapping[Method, BenchSpec]] = MappingProxyType(
    {
        Method.ARF: BenchSpec(
            "arf", "cpu", fit_timeout=3600, draw_timeout=600, batch=10_000, limit=MAX_DRAWN_ROWS
        ),
        Method.FOREST_DIFFUSION: BenchSpec(
            "forest-diffusion",
            "cpu",
            fit_timeout=36000,
            draw_timeout=3600,
            batch=10_000,
            limit=MAX_DRAWN_ROWS,
            threads=8,
            parameters=(
                ("n_t", 50),
                ("duplicate_K", 100),
                ("max_depth", 7),
                ("n_estimators", 100),
                ("eta", 0.3),
            ),
        ),
        Method.TABSYN: BenchSpec(
            "tabsyn",
            "cuda",
            fit_timeout=14400,
            draw_timeout=3600,
            batch=10_000,
            limit=MAX_DRAWN_ROWS,
            parameters=(("vae_epochs", 4000), ("diffusion_epochs", 10001), ("steps", 50)),
        ),
        Method.CUTS: BenchSpec(
            "cuts",
            "cuda",
            fit_timeout=68400,
            draw_timeout=3600,
            batch=10_000,
            limit=MAX_DRAWN_ROWS,
            conditional=True,
            parameters=(
                ("base_model_epochs", 2000),
                ("finetuning_epochs", 200),
                *constraints(DIABETES_FIELD_ROWS, DIABETES_PAIRS, DIABETES_FRAME),
            ),
        ),
        Method.GREAT: BenchSpec(
            "great",
            "cuda",
            fit_timeout=176400,
            draw_timeout=14400,
            batch=10_000,
            limit=200_000,
            conditional=True,
            parameters=(
                ("epochs", 85),
                ("batch_size", 32),
                ("learning_rate", 5e-5),
                ("temperature", 0.7),
            ),
            weights=GPT2_MEDIUM,
        ),
        Method.REALTABFORMER: BenchSpec(
            "realtabformer",
            "cuda",
            fit_timeout=295200,
            draw_timeout=7200,
            batch=10_000,
            limit=MAX_DRAWN_ROWS,
            conditional=True,
            parameters=(("epochs", 1000), ("batch_size", 8), ("n_critic", 5), ("n_critic_stop", 2)),
        ),
    }
)
"""Each comparator outside the lock, by method; its `tool` is the method's value. The tree
ensembles run at their authors' defaults (ADR `research/tree-ensemble-comparators`); TabSyn at
its published epochs and sampling steps, written out, and CuTS at its class's default epochs,
asked per stratum, with K's constraints on the Diabetes frame, the frame its arm runs on
(`bko.baselines.cuts_constraints`; `bench/cuts/fit.py` refuses another frame; ADR
`research/modern-comparators`); GReaT fine-tunes GPT-2 medium at the paper's Diabetes settings and
REaLTabFormer trains at its defaults, both written out and asked per stratum (ADR
`research/language-model-comparators`)."""
