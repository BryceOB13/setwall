"""Tests for refusal routing, propensity logging, and capacity shapes."""

from __future__ import annotations

import aiosqlite
import pytest

from setwall.exceptions import ContentRejectedError
from setwall.generation.capacity import (
    Capacity,
    PackMode,
    SlotGroup,
    allocate_slots,
    capacity_from_profile,
)
from setwall.generation.narrowing import generate_with_routing
from setwall.generation.registry import get_registry
from setwall.selection import propensity as prop


class _Profile:
    def __init__(self, key): self.key = key


# ─── capacity: one structure, five shapes ───

def test_scalar_is_the_degenerate_case_so_nothing_breaks():
    c = Capacity.scalar(30)
    assert c.is_scalar and c.ceiling == 30 and not c.competes


def test_every_shipped_profile_still_reads_as_scalar():
    """23 profiles predate slot classes; adding the concept must not touch them."""
    reg = get_registry()
    for key in ("fal/seedance_2_5_ref2v", "runway/seedance2_5", "runway/aleph2"):
        assert capacity_from_profile(reg.get(key)).is_scalar


def test_conditional_capacity_shrinks_with_a_plate():
    """The conditional shape itself, on a synthetic profile.

    Vidu Q2 was the shipped exemplar until the 2026-08-19 evening schema
    re-fetch showed its reference-to-video endpoint takes no video at all —
    the 7-to-4 conditional was removed from the profile as fiction. The
    capacity harness still has to carry the shape for whatever model exhibits
    it next.
    """
    from setwall.generation.capabilities import Capability
    from setwall.generation.registry import ModelProfile

    profile = ModelProfile(
        key="test/conditional", provider="test", endpoint="t",
        capabilities=frozenset({Capability.IMAGE_TO_VIDEO}),
        max_images=7, max_images_with_video=4,
    )
    assert capacity_from_profile(profile).ceiling == 7
    assert capacity_from_profile(profile, with_video=True).ceiling == 4


def test_vidu_carries_no_video_capability_because_its_schema_has_no_video_field():
    """Regression guard on the corrected fact: routing a restyle here would
    silently discard the plate (the luma failure)."""
    from setwall.generation.capabilities import Capability

    profile = get_registry().get("fal/vidu_q2_ref2v")
    assert not profile.supports(Capability.VIDEO_TO_VIDEO_WITH_IMAGE_REFS)
    assert profile.video_arg is None
    assert profile.max_images_with_video is None


def test_shared_budget_competes_and_independent_subcaps_do_not():
    """The distinction that decides allocation."""
    shared = Capacity(groups=(SlotGroup("a", 4), SlotGroup("b", 7)), total=7)
    independent = Capacity(groups=(SlotGroup("a", 6), SlotGroup("b", 5)))
    assert shared.competes and shared.ceiling == 7
    assert not independent.competes and independent.ceiling == 11


def test_pack_mode_coerces_from_a_string_because_toml_hands_us_strings():
    assert Capacity.scalar(1, pack_mode="canvas").pack_mode is PackMode.CANVAS


def test_allocation_covers_every_wanted_group_before_deepening_any():
    cap = Capacity(groups=(SlotGroup("a", 4), SlotGroup("b", 4), SlotGroup("c", 4)), total=7)
    alloc = allocate_slots(cap, {"a": 0.5, "b": 0.5, "c": 0.5})
    assert all(v >= 1 for v in alloc.per_group.values())
    assert alloc.total == 7


def test_an_unwanted_group_reserves_no_slots():
    """Asking for no style reference must not strand the style budget."""
    cap = Capacity(groups=(SlotGroup("subject", 4), SlotGroup("style", 3)), total=7)
    alloc = allocate_slots(cap, {"subject": 0.6})
    assert "style" not in alloc.per_group
    assert "style" in alloc.unfilled


def test_allocation_respects_a_caller_asking_for_fewer():
    cap = Capacity(groups=(SlotGroup("a", 6), SlotGroup("b", 5)))
    assert allocate_slots(cap, {"a": 0.5, "b": 0.5}, requested=4).total == 4


def test_no_group_exceeds_its_own_ceiling():
    cap = Capacity(groups=(SlotGroup("a", 2), SlotGroup("b", 9)), total=11)
    assert allocate_slots(cap, {"a": 0.9, "b": 0.1}).per_group["a"] <= 2


# ─── fallback when a provider declines ───

@pytest.mark.asyncio
async def test_refusal_routes_to_the_next_provider():
    """The measured case: Seedance refuses at every rung, Vidu takes it whole."""
    async def call(profile, subset):
        if profile.key == "seedance":
            raise ContentRejectedError("refused", detail="policy")
        return f"ok:{len(subset)}"

    result, report = await generate_with_routing(
        [f"i{n}" for n in range(8)], [_Profile("seedance"), _Profile("vidu")], call
    )
    assert result == "ok:8", "the fallback should get the FULL reference set, not a narrowed one"
    assert report.rerouted and report.succeeded_with == "vidu"


@pytest.mark.asyncio
async def test_the_first_provider_is_exhausted_before_the_second_is_tried():
    """Shrinking is cheaper than switching, so spend every rung first."""
    seen: list[int] = []

    async def call(profile, subset):
        if profile.key == "a":
            seen.append(len(subset))
            raise ContentRejectedError("refused")
        return "ok"

    await generate_with_routing([f"i{n}" for n in range(8)],
                                [_Profile("a"), _Profile("b")], call)
    assert len(seen) > 1, "the ladder must run before routing"


@pytest.mark.asyncio
async def test_every_provider_refusing_names_the_whole_path():
    async def refuse(profile, subset):
        raise ContentRejectedError("refused")

    with pytest.raises(ContentRejectedError, match="every provider tried"):
        await generate_with_routing(["i"], [_Profile("a"), _Profile("b")], refuse)


@pytest.mark.asyncio
async def test_a_non_policy_failure_is_not_rerouted():
    """Routing around a bug would spend money on the same bug, twice."""
    async def boom(profile, subset):
        raise RuntimeError("transport died")

    with pytest.raises(RuntimeError):
        await generate_with_routing(["i"], [_Profile("a"), _Profile("b")], boom)


def test_the_measured_refusal_is_encoded_as_data():
    profile = get_registry().get("fal/seedance_2_5_ref2v")
    assert "fal/vidu_q2_ref2v" in profile.fallbacks


# ─── propensity logging ───

@pytest.fixture
async def db():
    async with aiosqlite.connect(":memory:") as conn:
        await prop.init_schema(conn)
        yield conn


@pytest.mark.asyncio
async def test_a_serve_records_its_slots_with_positions(db):
    event = prop.SelectionEvent(
        board_url="b", scene="a woman in a red coat", embedder="cohere/embed-v4",
        dimensions=1536, pool_size=200, k_resolved=2, diversity=0.7,
        order_strategy="relevance", relevance_best=0.44,
        slots=[
            prop.ServedSlot(1, "hash-a", 0.44, propensity=0.9),
            prop.ServedSlot(2, "hash-b", 0.31, propensity=0.5),
        ],
    )
    event_id = await prop.record(db, event)
    assert event_id > 0
    cur = await db.execute("SELECT COUNT(*) FROM selection_slots WHERE event_id=?", (event_id,))
    assert (await cur.fetchone())[0] == 2


@pytest.mark.asyncio
async def test_outcomes_key_on_position_not_content(db):
    """An outcome without its slot is the contaminated data this prevents."""
    event = prop.SelectionEvent(
        board_url="b", scene="s", embedder="e", dimensions=1536, pool_size=10,
        k_resolved=1, diversity=0.7, order_strategy="relevance",
        slots=[prop.ServedSlot(1, "h", 0.5, propensity=0.8)],
    )
    event_id = await prop.record(db, event)
    await prop.record_outcome(db, event_id, 1, kept=True)
    pairs = await prop.training_pairs(db)
    assert pairs[0]["position"] == 1
    assert pairs[0]["propensity"] == 0.8
    assert pairs[0]["kept"] is True


@pytest.mark.asyncio
async def test_a_deterministic_serve_reads_as_propensity_one(db):
    """It was always going to be shown, so its evidence needs no correction."""
    event = prop.SelectionEvent(
        board_url="b", scene="s", embedder="e", dimensions=1536, pool_size=10,
        k_resolved=1, diversity=1.0, order_strategy="relevance",
        slots=[prop.ServedSlot(1, "h", 0.5, propensity=None)],
    )
    event_id = await prop.record(db, event)
    await prop.record_outcome(db, event_id, 1, kept=False)
    assert (await prop.training_pairs(db))[0]["propensity"] == 1.0


@pytest.mark.asyncio
async def test_the_schema_stores_no_verdict_column(db):
    """Log facts, never labels: a verdict bakes today's constants in permanently."""
    cur = await db.execute("PRAGMA table_info(selection_events)")
    columns = {r[1] for r in await cur.fetchall()}
    assert not columns & {"verdict", "coverage_band", "quality", "label"}
    assert {"pool_size", "relevance_best", "rng_seed", "scene_hash"} <= columns


@pytest.mark.asyncio
async def test_logging_failure_never_takes_the_selection_down(db):
    """Losing a log row is recoverable; losing the user's result is not."""
    await db.execute("DROP TABLE selection_slots")
    event = prop.SelectionEvent(
        board_url="b", scene="s", embedder="e", dimensions=1536, pool_size=1,
        k_resolved=1, diversity=0.7, order_strategy="relevance",
        slots=[prop.ServedSlot(1, "h", 0.5)],
    )
    assert await prop.record(db, event) == 0


@pytest.mark.asyncio
async def test_a_fallback_smaller_than_the_primary_gets_a_fitted_set():
    """Found by empirical audit: seedance packs 30 where vidu takes 7, and
    handing the fallback the primary-sized list crashed on the capacity check
    instead of routing — a recoverable refusal converted into a hard failure."""
    sizes_seen: dict[str, int] = {}

    class _Cap:
        def __init__(self, key, max_images): self.key, self.max_images = key, max_images

    async def call(profile, subset):
        sizes_seen[profile.key] = max(sizes_seen.get(profile.key, 0), len(subset))
        if profile.key == "big":
            raise ContentRejectedError("refused")
        if len(subset) > profile.max_images:
            raise RuntimeError("capacity overflow reached the adapter")
        return "ok"

    result, report = await generate_with_routing(
        [f"i{n}" for n in range(8)], [_Cap("big", 30), _Cap("small", 7)], call
    )
    assert result == "ok"
    assert sizes_seen["small"] == 7, "fallback must receive a set fitted to ITS capacity"
    assert report.succeeded_with == "small"
