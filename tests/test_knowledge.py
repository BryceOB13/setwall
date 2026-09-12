"""Knowledge plane: registry validation, locked-block integrity, namesake guard."""

from __future__ import annotations

from typing import TYPE_CHECKING

import aiosqlite
import pytest

from setwall.database import init_db
from setwall.knowledge import (
    BlockIntegrityError,
    BlockStore,
    BlockType,
    BuildStatus,
    KnowledgeRegistry,
    StepKind,
    TosPosture,
    get_knowledge,
)

if TYPE_CHECKING:
    from pathlib import Path

# ─── shipped knowledge: the real TOMLs must load and cross-validate ───


def test_registry_loads_shipped_files():
    reg = get_knowledge(reload=True)
    assert len(reg.recipes) >= 12
    assert len(reg.destinations) >= 10
    assert reg.advisory.effective_k_default == 4
    assert reg.advisory.max_identities_default == 2


# ─── the price list is the step taxonomy ───


def test_credit_cost_counts_judge_steps_only():
    reg = get_knowledge(reload=True)
    for recipe in reg.recipes.values():
        judges = [s for s in recipe.steps if s.kind is StepKind.JUDGE]
        assert recipe.credit_cost == len(judges), recipe.key
        # Deterministic and generate steps are never billed by Setwall:
        # the first is local compute, the second runs on the caller's keys.
        assert recipe.credit_cost <= len(recipe.steps)


def test_pure_sequencing_recipes_are_free_to_run():
    """Most community pain is dialect and ordering — that must cost nothing."""
    reg = get_knowledge(reload=True)
    free = [r for r in reg.recipes.values() if r.credit_cost == 0]
    assert len(free) >= len(reg.recipes) / 2, "most of the library should be free"
    # The two already-shipped recipes are both free: fallback-on-decline is
    # deterministic, and resolve_frame_first only spends the caller's keys.
    assert reg.recipes["moderation_reroute"].credit_cost == 0
    assert reg.recipes["resolve_frame_first"].credit_cost == 0


def test_no_recipe_is_priced_above_a_curation_pass_per_judgment():
    """One judge step is one credit — the same unit curate=true already uses."""
    reg = get_knowledge(reload=True)
    assert max(r.credit_cost for r in reg.recipes.values()) <= 3


def test_every_recipe_carries_provenance_and_typed_steps():
    reg = get_knowledge()
    for recipe in reg.recipes.values():
        assert recipe.source, recipe.key
        assert recipe.steps, recipe.key
        for step in recipe.steps:
            assert isinstance(step.kind, StepKind)


def test_emissions_only_target_known_destinations():
    reg = get_knowledge()
    for recipe in reg.recipes.values():
        for em in recipe.emissions:
            assert em.destination in reg.destinations, (
                f"{recipe.key} -> {em.destination}"
            )


def test_hostile_destinations_never_have_automated_transport():
    """The posture rule as a test: a hostile row must not gain automation later."""
    reg = get_knowledge()
    automated = {"api_url", "mcp", "http_post"}
    for dest in reg.destinations.values():
        if dest.tos_posture is TosPosture.HOSTILE:
            assert dest.transport.value not in automated, dest.key


def test_shipped_recipes_reference_real_gaps_honestly():
    """status='shipped' is a claim about the codebase; keep the set small and known."""
    reg = get_knowledge()
    shipped = {k for k, r in reg.recipes.items() if r.status is BuildStatus.SHIPPED}
    assert shipped == {"resolve_frame_first", "moderation_reroute"}


def _write_recipes(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "recipes.toml"
    p.write_text(body)
    return p


_MINIMAL_DEST = """
schema_version = 1

[destination.export_bundle]
title = "Bundle"
transport = "folder_drag"
sanctioned = true
verified = true
tos_posture = "clean"
source = "test"
"""

_ADVISORY = """
schema_version = 1

[advisory]
effective_k_default = 4
max_identities_default = 2
confidence = "high"
source = "test"
"""


def _dest_path(tmp_path: Path) -> Path:
    p = tmp_path / "destinations.toml"
    p.write_text(_MINIMAL_DEST)
    return p


def test_bad_step_kind_raises(tmp_path):
    rp = _write_recipes(
        tmp_path,
        _ADVISORY
        + """
[recipe.bad]
title = "Bad"
intent = ["x"]
confidence = "high"
provenance = "owner"
source = "test"
status = "close"
popularity = "known"
steps = [ { kind = "magic", does = "nope" } ]
""",
    )
    with pytest.raises(ValueError, match="kind must be one of"):
        KnowledgeRegistry.load(recipes_path=rp, destinations_path=_dest_path(tmp_path))


def test_missing_provenance_raises(tmp_path):
    rp = _write_recipes(
        tmp_path,
        _ADVISORY
        + """
[recipe.bad]
title = "Bad"
intent = ["x"]
confidence = "high"
source = "test"
status = "close"
popularity = "known"
steps = [ { kind = "deterministic", does = "ok" } ]
""",
    )
    with pytest.raises(ValueError, match="provenance"):
        KnowledgeRegistry.load(recipes_path=rp, destinations_path=_dest_path(tmp_path))


def test_unknown_emission_destination_raises(tmp_path):
    rp = _write_recipes(
        tmp_path,
        _ADVISORY
        + """
[recipe.bad]
title = "Bad"
intent = ["x"]
confidence = "high"
provenance = "owner"
source = "test"
status = "close"
popularity = "known"
steps = [ { kind = "deterministic", does = "ok" } ]
[recipe.bad.emission.narnia]
kind = "url_weight_string"
shape = "wardrobe door"
""",
    )
    with pytest.raises(ValueError, match="unknown destination"):
        KnowledgeRegistry.load(recipes_path=rp, destinations_path=_dest_path(tmp_path))


def test_unknown_produced_block_raises(tmp_path):
    rp = _write_recipes(
        tmp_path,
        _ADVISORY
        + """
[recipe.bad]
title = "Bad"
intent = ["x"]
confidence = "high"
provenance = "owner"
source = "test"
status = "close"
popularity = "known"
produces_block = "vibe"
steps = [ { kind = "deterministic", does = "ok" } ]
""",
    )
    with pytest.raises(ValueError, match="unknown block type"):
        KnowledgeRegistry.load(recipes_path=rp, destinations_path=_dest_path(tmp_path))


def test_refuted_recipe_excluded_from_active(tmp_path):
    rp = _write_recipes(
        tmp_path,
        _ADVISORY
        + """
[recipe.dead]
title = "Dead"
intent = ["x"]
confidence = "low"
provenance = "owner"
source = "test"
status = "close"
popularity = "fringe"
refuted = true
refuted_note = "measured wrong 2026-08-30"
steps = [ { kind = "deterministic", does = "ok" } ]
""",
    )
    reg = KnowledgeRegistry.load(
        recipes_path=rp, destinations_path=_dest_path(tmp_path)
    )
    assert "dead" in reg.recipes
    assert reg.active_recipes() == []


# ─── user state: locked blocks ───


@pytest.fixture
async def db(tmp_path):
    conn = await init_db(str(tmp_path / "t.sqlite"))
    yield conn
    await conn.close()


async def test_lock_versions_are_immutable_inserts(db):
    store = BlockStore(db)
    v1 = await store.lock(
        project="film-a",
        block_type=BlockType.CHARACTER,
        name="Audrey",
        content="mid-20s woman, jaw-length black bob, oxblood leather coat",
        derived_from=("pin:41", "asset:7"),
        recipe_key="locked_block",
    )
    v2 = await store.lock(
        project="film-a",
        block_type=BlockType.CHARACTER,
        name="Audrey",
        content="mid-20s woman, jaw-length black bob, oxblood leather coat, silver ring",
    )
    assert (v1.version, v2.version) == (1, 2)
    latest = await store.latest(
        project="film-a", block_type=BlockType.CHARACTER, name="Audrey"
    )
    assert latest is not None and latest.version == 2
    history = await store.history(
        project="film-a", block_type=BlockType.CHARACTER, name="Audrey"
    )
    assert [b.version for b in history] == [1, 2]
    assert history[0].content == v1.content  # v1 untouched by v2


async def test_content_returned_byte_identical(db):
    store = BlockStore(db)
    gnarly = "café — 35mm Kodak 500T…  trailing spaces  \n\ttab, emoji 🎞️, 'quotes'"
    await store.lock(
        project="p", block_type=BlockType.STYLE, name="look", content=gnarly
    )
    got = await store.latest(project="p", block_type=BlockType.STYLE, name="look")
    assert got is not None and got.content == gnarly


async def test_tampered_content_refuses_to_serve(db):
    store = BlockStore(db)
    block = await store.lock(
        project="p", block_type=BlockType.WARDROBE, name="fit", content="navy chore coat"
    )
    await db.execute(
        "UPDATE locked_blocks SET content = ? WHERE id = ?",
        ("navy chore coat, sunglasses", block.id),
    )
    await db.commit()
    with pytest.raises(BlockIntegrityError, match="modified outside the store"):
        await store.latest(project="p", block_type=BlockType.WARDROBE, name="fit")


async def test_owner_scoping_isolates_tenants(db):
    store = BlockStore(db)
    await store.lock(
        project="p", block_type=BlockType.CHARACTER, name="A", content="mine"
    )
    await store.lock(
        project="p",
        block_type=BlockType.CHARACTER,
        name="A",
        content="theirs",
        owner_id="acct_2",
    )
    mine = await store.latest(project="p", block_type=BlockType.CHARACTER, name="A")
    theirs = await store.latest(
        project="p", block_type=BlockType.CHARACTER, name="A", owner_id="acct_2"
    )
    assert mine.content == "mine" and mine.version == 1
    assert theirs.content == "theirs" and theirs.version == 1


async def test_bible_returns_latest_of_each_in_assembly_order(db):
    store = BlockStore(db)
    await store.lock(project="p", block_type=BlockType.STYLE, name="look", content="s1")
    await store.lock(
        project="p", block_type=BlockType.CHARACTER, name="Audrey", content="c1"
    )
    await store.lock(
        project="p", block_type=BlockType.CHARACTER, name="Audrey", content="c2"
    )
    await store.lock(
        project="p", block_type=BlockType.LOCATION, name="chapel", content="l1"
    )
    bible = await store.bible(project="p")
    assert [(b.block_type.value, b.version) for b in bible] == [
        ("character", 2),
        ("location", 1),
        ("style", 1),
    ]


async def test_empty_content_rejected(db):
    store = BlockStore(db)
    with pytest.raises(ValueError, match="empty"):
        await store.lock(
            project="p", block_type=BlockType.GUARD, name="g", content="   "
        )


# ─── the namesake trap: a legacy locked_blocks with alien columns ───


async def test_legacy_locked_blocks_table_is_archived(tmp_path):
    path = tmp_path / "legacy.sqlite"
    conn = await aiosqlite.connect(path)
    await conn.execute("CREATE TABLE locked_blocks (foo TEXT, bar INTEGER)")
    await conn.execute("INSERT INTO locked_blocks VALUES ('old', 1)")
    await conn.commit()
    await conn.close()

    db = await init_db(str(path))
    try:
        # New shape usable...
        store = BlockStore(db)
        await store.lock(
            project="p", block_type=BlockType.CHARACTER, name="A", content="new"
        )
        # ...and the alien table preserved aside, not destroyed.
        cursor = await db.execute(
            "SELECT name FROM sqlite_master WHERE name = 'locked_blocks_legacy'"
        )
        assert await cursor.fetchone() is not None
        cursor = await db.execute("SELECT foo FROM locked_blocks_legacy")
        assert (await cursor.fetchone())[0] == "old"
    finally:
        await db.close()


# ─── review round 1 (2026-08-30): regressions for the confirmed findings ───


async def test_concurrent_locks_get_distinct_versions(db):
    """The read-then-insert race: 8 concurrent locks must yield versions 1..8,
    not one winner and seven raw IntegrityErrors."""
    import asyncio

    store = BlockStore(db)
    results = await asyncio.gather(
        *(
            store.lock(
                project="race",
                block_type=BlockType.CHARACTER,
                name="A",
                content=f"take {i}",
            )
            for i in range(8)
        )
    )
    assert sorted(b.version for b in results) == list(range(1, 9))


async def test_bad_lineage_entry_rejected(db):
    store = BlockStore(db)
    with pytest.raises(ValueError, match="kind:identifier"):
        await store.lock(
            project="p",
            block_type=BlockType.CHARACTER,
            name="A",
            content="x",
            derived_from=("vibes-only",),
        )


def test_quoted_boolean_raises_not_coerces(tmp_path):
    """sanctioned = "false" is a one-keystroke TOML mistake that bool() would
    silently flip to True."""
    p = tmp_path / "destinations.toml"
    p.write_text(
        _MINIMAL_DEST.replace("sanctioned = true", 'sanctioned = "false"')
    )
    rp = _write_recipes(
        tmp_path,
        _ADVISORY
        + """
[recipe.ok]
title = "Ok"
intent = ["x"]
confidence = "high"
provenance = "owner"
source = "test"
status = "close"
popularity = "known"
steps = [ { kind = "deterministic", does = "ok" } ]
""",
    )
    with pytest.raises(ValueError, match="must be a TOML boolean"):
        KnowledgeRegistry.load(recipes_path=rp, destinations_path=p)


def test_quoted_refuted_raises(tmp_path):
    rp = _write_recipes(
        tmp_path,
        _ADVISORY
        + """
[recipe.bad]
title = "Bad"
intent = ["x"]
confidence = "high"
provenance = "owner"
source = "test"
status = "close"
popularity = "known"
refuted = "false"
steps = [ { kind = "deterministic", does = "ok" } ]
""",
    )
    with pytest.raises(ValueError, match="must be a TOML boolean"):
        KnowledgeRegistry.load(recipes_path=rp, destinations_path=_dest_path(tmp_path))


def test_unknown_recipe_field_raises(tmp_path):
    """A typo'd 'guard' (for 'guards') must be loud, not silently dropped."""
    rp = _write_recipes(
        tmp_path,
        _ADVISORY
        + """
[recipe.bad]
title = "Bad"
intent = ["x"]
confidence = "high"
provenance = "owner"
source = "test"
status = "close"
popularity = "known"
guard = ["never feed the whole sheet"]
steps = [ { kind = "deterministic", does = "ok" } ]
""",
    )
    with pytest.raises(ValueError, match="unknown field"):
        KnowledgeRegistry.load(recipes_path=rp, destinations_path=_dest_path(tmp_path))


def test_missing_schema_version_raises(tmp_path):
    rp = _write_recipes(
        tmp_path,
        _ADVISORY.replace("schema_version = 1\n", "")
        + """
[recipe.ok]
title = "Ok"
intent = ["x"]
confidence = "high"
provenance = "owner"
source = "test"
status = "close"
popularity = "known"
steps = [ { kind = "deterministic", does = "ok" } ]
""",
    )
    with pytest.raises(ValueError, match="schema_version"):
        KnowledgeRegistry.load(recipes_path=rp, destinations_path=_dest_path(tmp_path))


def test_future_schema_version_raises(tmp_path):
    p = tmp_path / "destinations.toml"
    p.write_text(_MINIMAL_DEST.replace("schema_version = 1", "schema_version = 9"))
    rp = _write_recipes(tmp_path, _ADVISORY)
    with pytest.raises(ValueError, match="not supported"):
        KnowledgeRegistry.load(recipes_path=rp, destinations_path=p)


def test_hostile_plus_automated_transport_raises_at_load(tmp_path):
    """The Freepik rule enforced by the LOADER, not only by this test file."""
    p = tmp_path / "destinations.toml"
    p.write_text(
        _MINIMAL_DEST.replace('transport = "folder_drag"', 'transport = "mcp"').replace(
            'tos_posture = "clean"', 'tos_posture = "hostile"'
        )
    )
    rp = _write_recipes(
        tmp_path,
        _ADVISORY
        + """
[recipe.ok]
title = "Ok"
intent = ["x"]
confidence = "high"
provenance = "owner"
source = "test"
status = "close"
popularity = "known"
steps = [ { kind = "deterministic", does = "ok" } ]
""",
    )
    with pytest.raises(ValueError, match="hostile"):
        KnowledgeRegistry.load(recipes_path=rp, destinations_path=p)


def test_emission_over_destination_cap_raises(tmp_path):
    p = tmp_path / "destinations.toml"
    p.write_text(_MINIMAL_DEST + "max_refs = 2\n")
    rp = _write_recipes(
        tmp_path,
        _ADVISORY
        + """
[recipe.bad]
title = "Bad"
intent = ["x"]
confidence = "high"
provenance = "owner"
source = "test"
status = "close"
popularity = "known"
steps = [ { kind = "deterministic", does = "ok" } ]
[recipe.bad.emission.export_bundle]
kind = "ranked_file_bundle"
shape = "too many"
max_refs = 5
""",
    )
    with pytest.raises(ValueError, match="above the destination"):
        KnowledgeRegistry.load(recipes_path=rp, destinations_path=p)


def test_advisory_boolean_masquerading_as_int_raises(tmp_path):
    rp = _write_recipes(
        tmp_path,
        _ADVISORY.replace("effective_k_default = 4", "effective_k_default = true"),
    )
    with pytest.raises(ValueError, match="positive integers"):
        KnowledgeRegistry.load(recipes_path=rp, destinations_path=_dest_path(tmp_path))


async def test_namesake_guard_catches_column_subset(tmp_path):
    """Review finding: a namesake with only the 7 originally-guarded columns
    slipped past the guard and then broke every insert. The guard now requires
    every column the code touches."""
    path = tmp_path / "subset.sqlite"
    conn = await aiosqlite.connect(path)
    await conn.execute(
        """CREATE TABLE locked_blocks (
            id INTEGER PRIMARY KEY, owner_id TEXT, project TEXT,
            block_type TEXT, name TEXT, version INTEGER,
            content TEXT, content_sha256 TEXT)"""
    )
    await conn.commit()
    await conn.close()

    db2 = await init_db(str(path))
    try:
        store = BlockStore(db2)
        block = await store.lock(
            project="p", block_type=BlockType.CHARACTER, name="A", content="works"
        )
        assert block.version == 1
        cursor = await db2.execute(
            "SELECT name FROM sqlite_master WHERE name = 'locked_blocks_legacy'"
        )
        assert await cursor.fetchone() is not None
    finally:
        await db2.close()


async def test_runs_and_assets_gain_owner_column(db):
    for table in ("workflow_runs", "assets"):
        cursor = await db.execute(f"PRAGMA table_info({table})")
        cols = {row[1] for row in await cursor.fetchall()}
        assert "owner_id" in cols, table
