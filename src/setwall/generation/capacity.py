"""What "K" actually is, once you look at more than one provider.

A scalar reference budget is the shape the registry has assumed since the
beginning, and it is wrong for a growing share of the catalogue. Five distinct
shapes appear in the live field:

1. **Scalar.** ``fal/seedance_2_5_ref2v`` takes 30 images. One number.
2. **Conditional.** ``fal/vidu_q2_ref2v`` takes 7 alone and 4 once a plate is
   attached — the same model, two numbers, chosen by the request.
3. **Shared budget across classes.** Kling spends one budget of 7 across
   elements, reference images and a start frame, and the classes compete.
4. **Independent sub-caps.** Nano Banana Pro carries 6 object + 5 character +
   3 style slots that do *not* compete; filling style does not cost the
   character budget.
5. **Single canvas.** Flux Klein exposes one image input, so N references are
   tiled onto one picture and position becomes reading order.

The trap is a type system with five branches. **One structure covers all five**,
and it degenerates to today's integer without ceremony:

    a capacity is a list of named slot groups, each with its own ceiling,
    optionally sharing a total.

Scalar is one anonymous group. Conditional is that group re-read with the
request. Shared budget is several groups with a total. Independent sub-caps are
several groups with no total. Single canvas is one group of one, plus a packing
mode. Nothing else is modelled here on purpose: mode exclusivity, positional
requirements and ordinal token formats stay adapter concerns, because they are
call-shape rather than budget.

**And the allocator is one we already have.** ``selection.facets.allocate``
splits a budget across a prompt's facets by how well the corpus serves each.
Slot groups are the same problem from the other side: facets are what the user
asked for, groups are what the model offers, and allocation is the match. The
practical ceiling that matters is not the advertised number anyway — measured
work puts useful returns at three to four references *per role*, so a budget of
thirty is better spent covering more roles than piling references onto one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class PackMode(StrEnum):
    """How the chosen references reach the model."""

    LIST = "list"
    """Separate slots. The normal case."""

    CANVAS = "canvas"
    """One image input; references are tiled onto a single picture and their
    position becomes reading order rather than a slot index."""


@dataclass(frozen=True, slots=True)
class SlotGroup:
    """One class of reference slot, with its own ceiling.

    ``name`` is the model's own vocabulary — ``element``, ``character``,
    ``style``, ``keyframe`` — not ours. It is what the adapter needs to build
    the request and what the slot map reports back, so translating it here would
    only lose information.
    """

    name: str
    max_slots: int
    role_hint: str | None = None
    """Which selection role naturally fills this group, when there is one."""

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "max_slots": self.max_slots, "role": self.role_hint}


@dataclass(frozen=True, slots=True)
class Capacity:
    """Everything a model will accept, in one shape.

    Attributes:
        groups: Named slot classes, in the order the adapter should fill them.
        total: Shared ceiling across all groups. ``None`` means the groups are
            independent and the real ceiling is their sum.
        pack_mode: How the references reach the model.
    """

    groups: tuple[SlotGroup, ...]
    total: int | None = None
    pack_mode: PackMode = PackMode.LIST

    def __post_init__(self) -> None:
        # Capacities are built from TOML as often as from code, so the mode
        # arrives as a bare string. Coerce once here rather than defending
        # against it at every read site.
        if not isinstance(self.pack_mode, PackMode):
            object.__setattr__(self, "pack_mode", PackMode(str(self.pack_mode)))

    @classmethod
    def scalar(cls, k: int, *, pack_mode: PackMode | str = PackMode.LIST) -> Capacity:
        """The degenerate case: one anonymous group of ``k``.

        Every profile that has never heard of slot classes gets this, which is
        why adding the concept breaks nothing.
        """
        return cls(groups=(SlotGroup(name="reference", max_slots=max(0, k)),),
                   pack_mode=PackMode(str(pack_mode)))

    @property
    def ceiling(self) -> int:
        """The most references this model will accept, however they are split."""
        summed = sum(g.max_slots for g in self.groups)
        return min(summed, self.total) if self.total is not None else summed

    @property
    def is_scalar(self) -> bool:
        """Whether this is a single undifferentiated budget."""
        return len(self.groups) == 1 and self.groups[0].name == "reference"

    @property
    def competes(self) -> bool:
        """Whether filling one group costs another.

        The distinction that decides allocation: Kling's classes compete for one
        budget of 7; Nano Banana Pro's do not, so spending its style slots is
        free with respect to character.
        """
        return self.total is not None and self.total < sum(g.max_slots for g in self.groups)

    def group(self, name: str) -> SlotGroup | None:
        return next((g for g in self.groups if g.name == name), None)

    def describe(self) -> dict[str, Any]:
        return {
            "ceiling": self.ceiling,
            "shared_total": self.total,
            "competes": self.competes,
            "pack_mode": self.pack_mode.value,
            "groups": [g.describe() for g in self.groups],
        }


@dataclass(slots=True)
class SlotAllocation:
    """How many references each group gets, and what could not be served."""

    per_group: dict[str, int] = field(default_factory=dict)
    unfilled: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return sum(self.per_group.values())

    def describe(self) -> dict[str, Any]:
        return {
            "per_group": dict(self.per_group),
            "total": self.total,
            "unfilled_groups": list(self.unfilled),
        }


def allocate_slots(
    capacity: Capacity,
    demand: dict[str, float],
    *,
    requested: int | None = None,
) -> SlotAllocation:
    """Split a model's capacity across its groups by how much each is wanted.

    Args:
        capacity: What the model offers.
        demand: Group name to a non-negative weight — typically the coverage
            score of the facet routed to that group, so a group nothing can fill
            does not consume slots a filled group could use. Groups absent from
            ``demand`` are treated as unwanted rather than as zero-weighted, so
            a request that names no style reference does not reserve style
            slots.
        requested: Cap below the model's ceiling, for callers who want fewer
            references than the model will take.

    Returns:
        Slots per group, never exceeding any group's own ceiling nor the shared
        total, and never exceeding ``requested``.
    """
    budget = capacity.ceiling if requested is None else min(requested, capacity.ceiling)
    allocation = SlotAllocation()
    wanted = [g for g in capacity.groups if demand.get(g.name, 0.0) > 0.0]

    if budget <= 0 or not wanted:
        allocation.unfilled = [g.name for g in capacity.groups]
        return allocation

    # Breadth before depth, exactly as facet allocation does it: every wanted
    # group is represented before any group gets a second slot. A pack that
    # covers three roles once beats one that covers a single role three times.
    for group in wanted:
        if allocation.total < budget:
            allocation.per_group[group.name] = 1

    while allocation.total < budget:
        room = [
            g for g in wanted
            if allocation.per_group.get(g.name, 0) < g.max_slots
        ]
        if not room:
            break
        # Award the next slot to whoever is furthest below their share of demand.
        weight_total = sum(demand[g.name] for g in room) or 1.0
        deficit = max(
            room,
            key=lambda g: demand[g.name] / weight_total
            - allocation.per_group.get(g.name, 0) / max(allocation.total, 1),
        )
        allocation.per_group[deficit.name] = allocation.per_group.get(deficit.name, 0) + 1

    allocation.unfilled = [
        g.name for g in capacity.groups if not allocation.per_group.get(g.name)
    ]
    return allocation


def capacity_from_profile(profile: Any, *, with_video: bool = False) -> Capacity:
    """Read a model profile's capacity in whichever shape it declared.

    A profile that says nothing about slot classes gets a scalar capacity from
    ``image_capacity``, so this is safe to call on every profile in the registry
    including the twenty-odd that predate the concept.
    """
    raw_groups = getattr(profile, "slot_groups", None)
    if not raw_groups:
        return Capacity.scalar(profile.image_capacity(with_video=with_video))

    groups = tuple(
        SlotGroup(
            name=str(g["name"]),
            max_slots=int(g["max"]),
            role_hint=g.get("role"),
        )
        for g in raw_groups
    )
    total = getattr(profile, "slot_total", None)
    if with_video and getattr(profile, "max_images_with_video", None) is not None:
        # A plate shrinks the shared budget rather than any single group's
        # ceiling — Kling drops from 7 to 4 across all classes at once.
        total = min(total or profile.max_images_with_video, profile.max_images_with_video)
    mode = PackMode(getattr(profile, "pack_mode", None) or PackMode.LIST)
    return Capacity(groups=groups, total=total, pack_mode=mode)
