"""What a direct draw reads, as one value: a light module the run table imports.

`bko.generate.direct.sample` takes a `DrawSpec`. Its default is `bko-direct`'s draw; each other
field value names an ablation or a variant (ADRs `research/logic-only-ablation`,
`research/no-mapping-ablation`, `research/sampler-donor-limits`, `research/ancestor-shrunk-shares`,
`research/bkb-direct-generation`, `research/matched-knowledge-controls` and
`research/microaggregated-donors`).
`params` and `tokens` hold only the fields that differ from their defaults, so the default spec's
sampler lines and `arm` params keep their bytes; `values` holds every field, so
`attribution spec=` gains each field the spec gains.
"""

from __future__ import annotations

import dataclasses
import enum
import math
from dataclasses import dataclass
from typing import Final

from bko.generate.presence import Presence


class Pool(enum.StrEnum):
    """Which fields a `Presence.POOLED` draw copies by the pooled rule (`bko.generate.pooling`)."""

    MAPPED = "mapped"
    """Each mapping group, whole."""

    RANDOM = "random"
    """As many fields as the mapping's groups hold, drawn at random once per fill."""

    ALL = "all"
    """Every feature but `age` and `sex`."""


@dataclass(frozen=True, slots=True)
class DrawSpec:
    """How a direct draw decides presence, reads the mapping table, picks donors and codes.

    Attributes:
        presence: How each concept's presence is drawn.
        mapped: Whether the draw reads the mapping table; without it there is no concept and
            every column but `age`, `sex` and the label is a free field.
        min_donors: The count of cell records showing a unit's drawn pattern from which the unit
            is copied from the cell alone. A cell showing the pattern in fewer reads one pool:
            the label group's records that show it, the cell's among them, or under a
            `reuse_cap` the label group's less the cell's. A draw without the mapping table, or
            by logic, takes it too; a pooled one and one with no donors do not.
        reuse_cap: The most times one record may give one unit's values in a fill attempt; None
            sets no cap.
        tree: Whether each tree field (`bko.generate.tree.tree_fields`) is drawn as one leaf of
            its ontology tree at its ancestor-shrunk share, from a donor of that column alone.
        hierarchy: The pseudo-count that shrinks each `is_a` pair's conditional toward 1, the broad
            concept drawn given its narrow one (`bko.generate.hierarchy`); None draws each concept
            at its share.
        closed: Whether each `is_a` pair's broad concept is drawn present whenever its narrow
            one is, the conditional set to 1.
        pool: Which fields a `Presence.POOLED` draw pools; off its default it needs that presence.
        donors: Whether the draw copies fields from training records; false draws every field
            from the mapping table and the codebook alone (`bko.generate.knowledge_draw`) and
            needs `Presence.LOGIC`.
        microaggregate: How many distinct donors of one key class each numeric field but `age`
            is averaged over (`bko.generate.micro`); None copies it from one donor.
        reduced: Whether the conditional draw reads the transitive reduction of the pairs some
            record can show, each broad concept drawn given whether any of its narrow ones is
            present (`bko.generate.reduced_hierarchy`); it needs `hierarchy`.
        exclusive: Whether a field whose concepts hold disjoint codes of it alone is drawn as one
            category, each concept at its share and none at the rest (`bko.generate.exclusive`).
    """

    presence: Presence = Presence.SHARES
    mapped: bool = True
    min_donors: int = 1
    reuse_cap: int | None = None
    tree: bool = False
    hierarchy: float | None = None
    closed: bool = False
    pool: Pool = Pool.MAPPED
    donors: bool = True
    microaggregate: int | None = None
    reduced: bool = False
    exclusive: bool = False

    def __post_init__(self) -> None:
        """Refuse a field combination the draw cannot read.

        Raises:
            ValueError: If `presence` is not `Presence.SHARES` and `mapped` is false (pooled
                reads rows through `pool` alone, so it keeps `mapped` true); if a limit is below
                1; if `microaggregate` is not an int, a bool or a float among them, is below
                2, or is set beside a `min_donors` above 1 with no `reuse_cap`, whose pool an
                averaged unit does not read;
                if `hierarchy` is not a finite non-negative float, or is set beside `closed`;
                if `reduced` is set without `hierarchy`;
                if `exclusive` is set beside `tree`, or beside `hierarchy` or `closed` without
                `reduced`;
                if `tree` is set beside `hierarchy` or `closed`; if a field of `_VARIANTS` is off
                its default without the mapping table or at a presence other than shares; if
                `min_donors` is off its default at presence pooled or without donors; if
                `pool` is off its default at a presence other than pooled; or if `donors` is
                false at a presence other than logic.
        """
        if self.presence is Presence.POOLED and not self.mapped:
            msg = "presence pooled keeps mapped true: pool, not mapped, says which rows it reads"
            raise ValueError(msg)
        if self.presence is not Presence.SHARES and not self.mapped:
            msg = f"presence {self.presence.value} has no meaning without the mapping table"
            raise ValueError(msg)
        for name, value in (("min_donors", self.min_donors), ("reuse_cap", self.reuse_cap)):
            if value is not None and value < 1:
                msg = f"{name} {value} must be at least 1"
                raise ValueError(msg)
        self._refuse_microaggregate()
        pseudo = self.hierarchy
        if pseudo is not None and (
            type(pseudo) is not float or not math.isfinite(pseudo) or pseudo < 0
        ):
            msg = f"hierarchy {pseudo!r} must be a finite non-negative float"
            raise ValueError(msg)
        if pseudo is not None and self.closed:
            msg = "closed sets the conditional to 1, so it takes no hierarchy pseudo-count"
            raise ValueError(msg)
        if self.reduced and pseudo is None:
            msg = "reduced chooses the pairs of a hierarchy pseudo-count, so it needs hierarchy"
            raise ValueError(msg)
        if self.tree and self.conditional:
            msg = "tree draws each tree field as one leaf, so it takes no conditional is_a draw"
            raise ValueError(msg)
        if self.exclusive and self.tree:
            msg = "tree draws each tree field as one leaf, so it takes no exclusive draw"
            raise ValueError(msg)
        if self.exclusive and self.conditional and not self.reduced:
            msg = "exclusive beside a conditional is_a draw needs reduced"
            raise ValueError(msg)
        defaults = {field.name: field.default for field in dataclasses.fields(self)}
        changed = [name for name in _VARIANTS if getattr(self, name) != defaults[name]]
        if changed and (self.presence is not Presence.SHARES or not self.mapped):
            msg = f"{', '.join(changed)} needs the mapping table and presence shares"
            raise ValueError(msg)
        if self.min_donors != 1 and (self.presence is Presence.POOLED or not self.donors):
            msg = "min_donors needs presence shares or logic, and donors"
            raise ValueError(msg)
        if self.pool is not Pool.MAPPED and self.presence is not Presence.POOLED:
            msg = f"pool {self.pool.value} needs presence pooled"
            raise ValueError(msg)
        if not self.donors and self.presence is not Presence.LOGIC:
            msg = "donors false needs presence logic"
            raise ValueError(msg)

    def _refuse_microaggregate(self) -> None:
        """Refuse a `microaggregate` as `__post_init__` names it."""
        k = self.microaggregate
        if k is None:
            return
        if type(k) is not int:
            msg = f"microaggregate {k!r} must be an int"
            raise ValueError(msg)
        if k < 2:
            msg = f"microaggregate {k} must be at least 2"
            raise ValueError(msg)
        if self.min_donors > 1 and self.reuse_cap is None:
            msg = f"microaggregate {k} beside min_donors {self.min_donors} needs a reuse_cap"
            raise ValueError(msg)

    @property
    def limited(self) -> bool:
        """Whether the draw sets a donor floor above 1 or a reuse cap."""
        return self.min_donors > 1 or self.reuse_cap is not None

    @property
    def reads_concepts(self) -> bool:
        """Whether the draw reads concepts from the mapping table: mapped, and not pooled."""
        return self.mapped and self.presence is not Presence.POOLED

    @property
    def conditional(self) -> bool:
        """Whether the draw reads each `is_a` pair's conditional: `hierarchy` set, or `closed`."""
        return self.hierarchy is not None or self.closed

    def values(self) -> dict[str, object]:
        """Every field, an enum as its value, in field order: what `params` logs it as."""
        return {field.name: _plain(getattr(self, field.name)) for field in dataclasses.fields(self)}

    def params(self) -> dict[str, object]:
        """Each field that differs from its default, an enum as its value, in field order."""
        return {name: _plain(value) for name, value in self._changed()}

    def tokens(self) -> str:
        """A ` name=value` token per changed field but `presence`, a bool in lower case.

        The sampler's lines name `presence` in their own field, after these tokens.
        """
        return "".join(
            f" {name}={_text(value)}" for name, value in self._changed() if name != "presence"
        )

    def _changed(self) -> list[tuple[str, object]]:
        default = type(self)()
        return [
            (field.name, getattr(self, field.name))
            for field in dataclasses.fields(self)
            if getattr(self, field.name) != getattr(default, field.name)
        ]


_VARIANTS: Final = (
    "reuse_cap",
    "tree",
    "hierarchy",
    "closed",
    "microaggregate",
    "reduced",
    "exclusive",
)
"""The fields that need `mapped=True` and `Presence.SHARES` off their defaults."""


def _plain(value: object) -> object:
    return value.value if isinstance(value, enum.Enum) else value


def _text(value: object) -> str:
    plain = _plain(value)
    return str(plain).lower() if isinstance(plain, bool) else str(plain)


DEFAULT_SPEC: Final[DrawSpec] = DrawSpec()
"""`bko-direct`'s draw: concepts at their shares, read through the mapping table."""
