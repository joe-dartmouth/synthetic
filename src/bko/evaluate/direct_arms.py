"""The direct arms by name, each with the draw spec it reads: a light module the run table imports.

`bko.evaluate.experiment` re-exports `DIRECT_ARM`, `DIRECT_ARMS`, `LOGIC_ARM`, `NOMAP_ARM`,
`PRAM_ARM`, `COHERENT_ARM`, `DIRECT_2_ARM` and `COHERENT_ARMS`, the last read through it by
`bko.evaluate.holdout_candidates`, `bko.evaluate.direct`, `bko.evaluate.attribution`,
`bko.evaluate.donor_attacks` and `bko.evaluate.trace_perturb`; every other name here is imported
from here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Final

from bko.datasets.cells import UNDERREPRESENTED_BELOW
from bko.gaps.shares import GROUP_WEIGHT
from bko.generate.draw_spec import DEFAULT_SPEC, DrawSpec, Pool
from bko.generate.presence import Presence


DIRECT_ARM: Final = "bko-direct"
"""The free arm that draws records from the fused BKB with no API call (`bko.evaluate.direct`)."""

LOGIC_ARM: Final = "bko-logic"
"""The free arm that draws as `DIRECT_ARM` does with each concept's presence from logic alone, no
data prior (ADR `research/logic-only-ablation`)."""

PRAM_ARM: Final = "bko-direct-pram"
"""The free arm that redraws `DIRECT_ARM`'s unmapped fields by PRAM toward each field's label-group
training marginal (`bko.evaluate.pram`; ADR `research/identifier-perturbation`)."""

NOMAP_ARM: Final = "bko-nomap"
"""The free arm that draws as `DIRECT_ARM` does with an empty mapping table: no concept, and every
column but `age`, `sex` and the label a free field (ADR `research/no-mapping-ablation`)."""

CAPPED_ARM: Final = "bko-capped"
"""The free arm that draws as `DIRECT_ARM` does under a donor floor of 2 and a reuse cap of 1 per
unit (ADR `research/sampler-donor-limits`)."""

MICRO_ARM: Final = "bko-micro"
"""The free arm that draws as `CAPPED_ARM` does with each numeric field but `age` the mean of 3
distinct donors of one key class (`bko.generate.micro`; ADR `research/microaggregated-donors`)."""

TREE_ARM: Final = "bko-tree"
"""The free arm that draws as `DIRECT_ARM` does with each tree field drawn as one leaf of its
ontology tree at its ancestor-shrunk share (ADR `research/ancestor-shrunk-shares`)."""

HIER_0_ARM: Final = "bko-hier-0"
"""The free arm that draws as `DIRECT_ARM` does with each `is_a` pair's broad concept drawn given
its narrow one at the data's conditional, pseudo-count 0 (ADR `research/bkb-direct-generation`,
Decision 12)."""

HIER_W_ARM: Final = "bko-hier-w"
"""As `HIER_0_ARM`, the conditional shrunk toward 1 at pseudo-count `GROUP_WEIGHT`."""

HIER_CLOSED_ARM: Final = "bko-hier-closed"
"""As `HIER_0_ARM`, the conditional set to 1, so each pair's closure is forced: an ablation arm."""

COHERENT_ARM: Final = "bko-coherent"
"""The free arm that draws as `DIRECT_ARM` does, then redraws its free fields by sequential CART
given the cell, the label and the mapped fields (`bko.evaluate.coherent`; ADR
`research/free-field-synthesis`)."""

DIRECT_2_ARM: Final = "bko-direct-2"
"""The composite free arm: it draws as `HIER_W_ARM` does, then changes its free fields as
`COHERENT_ARM` does (ADR `research/bko-direct-candidate`)."""

DRAW_FLOOR: Final = UNDERREPRESENTED_BELOW
"""`DRAW_ARM`'s donor floor, `DrawSpec.min_donors`: the gap threshold, the count below which a cell
is a count gap. A unit whose cell holds at least one and fewer records showing its drawn pattern is
copied from one pool of the cell's records and the label group's others that show it, so a thinned
cell's fill draws on the few records left only as members of that pool. The floor counts the
cell's matching records, not the pool's: the pool itself may hold fewer than the floor (ADR
`research/sampler-donor-limits`). The coherent redraw reads the floor too: the rows of a cell
holding at least one and fewer training records take their free fields from trees fit on the
training split less that cell's records, so none is copied from a record of the cell, unless no
other training record holds the cell's label (`bko.evaluate.coherent.redraw_floor`)."""

DRAW_ARM: Final = "bko-draw"
"""As `DIRECT_2_ARM` over the reduced pairs, under the donor floor `DRAW_FLOOR`: each broad
concept drawn given whether any of its narrow ones is present, its conditional capped so it keeps
its share but in the cases ADR `research/bkb-direct-generation`'s Decision 13 names, and a frame
with no pair drawn as `COHERENT_ARM` draws it under the floor (`bko.generate.reduced_hierarchy`).
Each field whose concepts exclude each other is drawn as one category (`bko.generate.exclusive`)."""

DRAW_BASE_ARM: Final = "bko-draw-base"
"""`DRAW_ARM` without its hierarchy draw, its coherent free fields, its donor floor and its one
category per exclusive field:
`DIRECT_ARM`'s bytes. Each `bko-draw-` arm is a core ablation, `DRAW_ARM` with the part its name
says off (ADR `research/bko-direct-candidate`)."""

DRAW_NOHIER_ARM: Final = "bko-draw-nohier"
"""`DRAW_ARM` without its hierarchy draw: `COHERENT_ARM`'s draw under the donor floor with each
exclusive field one category, so its bytes on a frame with no such field and a fill none of whose
picks the floor redirects."""

DRAW_NOCOHERENT_ARM: Final = "bko-draw-nocoherent"
"""`DRAW_ARM` without its coherent free fields: `HIER_W_ARM`'s bytes on a fill whose conditional
`HIER_W_ARM` does not clamp and none of whose picks the floor redirects, where the reduced
selection keeps every pair, and a draw on the mappings `HIER_W_ARM` refuses."""

DRAW_NOFLOOR_ARM: Final = "bko-draw-nofloor"
"""`DRAW_ARM` without its donor floor: each unit copied from a cell record showing its drawn
pattern whenever the cell holds one, and every free field redrawn from trees fit on the whole
training split."""

DRAW_NOEXCLUSIVE_ARM: Final = "bko-draw-noexclusive"
"""`DRAW_ARM` with each concept drawn on its own where a field's concepts exclude each other:
`DRAW_ARM`'s bytes on a frame with no such field."""

DRAW_NOMAP_ARM: Final = "bko-draw-nomap"
"""`DRAW_ARM` without the mapping table, so without its hierarchy draw too: `NOMAP_ARM`'s draw
under the donor floor with the frame's unmapped fields redrawn, the same fields `DRAW_ARM`
redraws."""

DRAW_LOGIC_ARM: Final = "bko-draw-logic"
"""`DRAW_ARM` without the data prior on presence, so without its hierarchy draw too: `LOGIC_ARM`'s
draw under the donor floor with its free fields redrawn."""

DRAW_KB_ARM: Final = "bko-draw-kb"
"""`DRAW_ARM` without donor records, so without its hierarchy draw, data prior and donor floor too:
`KB_ARM`'s bytes, on a frame with no free field alone."""

COHERENT_ARMS: Final = (
    COHERENT_ARM,
    DIRECT_2_ARM,
    DRAW_ARM,
    DRAW_NOHIER_ARM,
    DRAW_NOMAP_ARM,
    DRAW_LOGIC_ARM,
    DRAW_NOFLOOR_ARM,
    DRAW_NOEXCLUSIVE_ARM,
)
"""The arms whose draw `bko.evaluate.coherent.CoherentArm` changes, each at its own spec."""

DONOR_ARM: Final = "bko-donor"
"""The free arm that draws `NOMAP_ARM`'s record with each mapping group copied whole by the pooled
rule: a cell record with probability n/(n + `GROUP_WEIGHT`), else a label-group record (ADR
`research/matched-knowledge-controls`)."""

POOL_RANDOM_ARM: Final = "bko-pool-random"
"""As `DONOR_ARM`, the pooled rule on as many fields as the mapping's groups hold, drawn at random
once per fill: the arm `DIRECT_ARM` is read against for the mapping's choice of fields."""

POOL_ALL_ARM: Final = "bko-pool-all"
"""As `DONOR_ARM`, the pooled rule on every feature but `age` and `sex`."""

KB_ARM: Final = "bko-kb"
"""The free arm that draws from K alone, copying no training value: presence as `LOGIC_ARM` draws
it, each mapping group's codes uniform over the codebook tuples showing the drawn pattern, and
`age` inside the training split's range (`bko.generate.knowledge_draw`; ADR
`research/matched-knowledge-controls`)."""

DRAW_SPEC: Final = DrawSpec(
    hierarchy=float(GROUP_WEIGHT), reduced=True, min_donors=DRAW_FLOOR, exclusive=True
)
"""`DRAW_ARM`'s spec, and `DRAW_NOCOHERENT_ARM`'s; `DRAW_NOFLOOR_ARM` draws at it with no floor and
`DRAW_NOEXCLUSIVE_ARM` with no `exclusive`. `DRAW_NOMAP_ARM` and `DRAW_LOGIC_ARM` draw no concept
at a share, so neither can set it."""

DIRECT_ARMS: Final[Mapping[str, DrawSpec]] = MappingProxyType(
    {
        DIRECT_ARM: DEFAULT_SPEC,
        LOGIC_ARM: DrawSpec(presence=Presence.LOGIC),
        PRAM_ARM: DEFAULT_SPEC,
        NOMAP_ARM: DrawSpec(mapped=False),
        CAPPED_ARM: DrawSpec(min_donors=2, reuse_cap=1),
        MICRO_ARM: DrawSpec(min_donors=2, reuse_cap=1, microaggregate=3),
        TREE_ARM: DrawSpec(tree=True),
        HIER_0_ARM: DrawSpec(hierarchy=0.0),
        HIER_W_ARM: DrawSpec(hierarchy=float(GROUP_WEIGHT)),
        HIER_CLOSED_ARM: DrawSpec(closed=True),
        COHERENT_ARM: DEFAULT_SPEC,
        DIRECT_2_ARM: DrawSpec(hierarchy=float(GROUP_WEIGHT)),
        DRAW_ARM: DRAW_SPEC,
        DONOR_ARM: DrawSpec(presence=Presence.POOLED),
        POOL_RANDOM_ARM: DrawSpec(presence=Presence.POOLED, pool=Pool.RANDOM),
        POOL_ALL_ARM: DrawSpec(presence=Presence.POOLED, pool=Pool.ALL),
        KB_ARM: DrawSpec(presence=Presence.LOGIC, donors=False),
        DRAW_BASE_ARM: DEFAULT_SPEC,
        DRAW_NOHIER_ARM: DrawSpec(min_donors=DRAW_FLOOR, exclusive=True),
        DRAW_NOCOHERENT_ARM: DRAW_SPEC,
        DRAW_NOMAP_ARM: DrawSpec(mapped=False, min_donors=DRAW_FLOOR),
        DRAW_LOGIC_ARM: DrawSpec(presence=Presence.LOGIC, min_donors=DRAW_FLOOR),
        DRAW_KB_ARM: DrawSpec(presence=Presence.LOGIC, donors=False),
        DRAW_NOFLOOR_ARM: replace(DRAW_SPEC, min_donors=1),
        DRAW_NOEXCLUSIVE_ARM: replace(DRAW_SPEC, exclusive=False),
    }
)
"""Every direct arm, with the spec its draw reads (`bko.generate.draw_spec.DrawSpec`)."""
