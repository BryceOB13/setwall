"""Tests for worlds: suggested by the wall, named by a person, stored explicitly."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from setwall.database import init_db
from setwall.exceptions import SetwallError
from setwall.projects import (
    LOCAL_OWNER_ID,
    ProjectStore,
    Role,
    WorldSuggestion,
    add_to_world,
    create_world,
    get_world,
    list_worlds,
    remove_from_world,
    rename_world,
    scope_hashes,
    suggest_worlds,
)

OWNER = SimpleNamespace(id=LOCAL_OWNER_ID, is_owner=True)


@pytest.fixture
async def store(tmp_path):
    db = await init_db(str(tmp_path / "w.sqlite"))
    s = ProjectStore(db, OWNER)
    await s.init_schema()
    yield s
    await db.close()


@pytest.fixture
async def project(store):
    return (await store.create("Fairy Tale Film")).slug


def _synthetic():
    """Three well-separated directions, five images each, plus hashes."""
    rng = np.random.default_rng(7)  # test fixture only — the code under test has no RNG
    centers = np.eye(3)
    vecs, hashes = [], []
    for c in range(3):
        for i in range(5):
            vecs.append(centers[c] + rng.normal(0, 0.05, 3))
            hashes.append(f"{c}{i}" + "ab" * 31)
    return np.array(vecs, dtype=np.float32), hashes


# ─── Creation, rename, membership ───


async def test_create_world_round_trips(store, project):
    made = await create_world(store, project, "Night market", ["h2", "h1"])
    assert made.name == "Night market"
    assert made.hashes == ("h1", "h2")  # canonical hash order, not insertion order
    loaded = await get_world(store, project, "Night market")
    assert loaded == made


async def test_world_is_a_collection_with_the_world_role(store, project):
    """Worlds reuse the collection tables; the role is what marks them."""
    await create_world(store, project, "Night market", ["h1"])
    collections = (await store.get(project)).collections
    assert [c.role for c in collections] == [Role.WORLD]


async def test_create_world_requires_a_name(store, project):
    with pytest.raises(SetwallError, match="needs a name"):
        await create_world(store, project, "   ", ["h1"])


async def test_creating_a_world_twice_unions_membership(store, project):
    await create_world(store, project, "Night market", ["h1"])
    again = await create_world(store, project, "Night market", ["h2", "h1", ""])
    assert again.hashes == ("h1", "h2")
    assert len(await list_worlds(store, project)) == 1


async def test_create_world_refuses_to_hijack_a_role_collection(store, project):
    """The store's upsert would otherwise turn a character slot into a world."""
    await store.create_collection(project, "Leads", Role.CHARACTER)
    with pytest.raises(SetwallError, match="already a character collection"):
        await create_world(store, project, "Leads", ["h1"])
    assert (await store.get(project)).collections[0].role is Role.CHARACTER


async def test_rename_world_keeps_membership(store, project):
    await create_world(store, project, "Night market", ["h1", "h2"])
    renamed = await rename_world(store, project, "Night market", "The chase")
    assert renamed.name == "The chase"
    assert renamed.hashes == ("h1", "h2")
    assert [w.name for w in await list_worlds(store, project)] == ["The chase"]
    with pytest.raises(SetwallError, match="No world named 'Night market'"):
        await get_world(store, project, "Night market")


async def test_rename_world_refuses_a_taken_name(store, project):
    await create_world(store, project, "A", ["h1"])
    await create_world(store, project, "B", ["h2"])
    with pytest.raises(SetwallError, match="already has a collection named 'B'"):
        await rename_world(store, project, "A", "B")
    assert (await get_world(store, project, "A")).hashes == ("h1",)


async def test_list_worlds_excludes_role_collections(store, project):
    await store.create_collection(project, "Leads", Role.CHARACTER)
    await create_world(store, project, "Night market", ["h1"])
    assert [w.name for w in await list_worlds(store, project)] == ["Night market"]


async def test_add_and_remove_membership(store, project):
    await create_world(store, project, "Night market", ["h1"])
    grown = await add_to_world(store, project, "Night market", ["h2", "h3"])
    assert grown.hashes == ("h1", "h2", "h3")
    shrunk = await remove_from_world(store, project, "Night market", ["h2", "never-there"])
    assert shrunk.hashes == ("h1", "h3")


async def test_an_image_may_belong_to_several_worlds(store, project):
    """A lantern-lit alley is both the market and the chase. No exclusivity."""
    await create_world(store, project, "Night market", ["alley", "stall"])
    await create_world(store, project, "The chase", ["alley", "rooftop"])
    market = await get_world(store, project, "Night market")
    chase = await get_world(store, project, "The chase")
    assert "alley" in market.hashes and "alley" in chase.hashes
    await remove_from_world(store, project, "The chase", ["alley"])
    assert "alley" in (await get_world(store, project, "Night market")).hashes


async def test_unknown_world_lists_what_exists(store, project):
    await create_world(store, project, "Night market", ["h1"])
    with pytest.raises(SetwallError, match="Worlds: Night market"):
        await add_to_world(store, project, "Nigt market", ["h2"])


# ─── Scoping a selection ───


async def test_scope_hashes_unions_named_worlds(store, project):
    await create_world(store, project, "Night market", ["b", "a"])
    await create_world(store, project, "The chase", ["c", "a"])
    await create_world(store, project, "Unrelated", ["z"])
    pool = await scope_hashes(store, project, ["Night market", "The chase"])
    assert pool == ["a", "b", "c"]


async def test_scope_hashes_empty_means_the_whole_wall(store, project):
    await create_world(store, project, "Night market", ["a"])
    wall = ["c", "a", "b"]
    assert await scope_hashes(store, project, [], wall=wall) == wall
    assert await scope_hashes(store, project, None, wall=wall) == wall
    assert await scope_hashes(store, project, [" "], wall=wall) == wall
    assert await scope_hashes(store, project, ["Night market"], wall=wall) == ["a"]


async def test_scope_hashes_keeps_the_walls_order(store, project):
    await create_world(store, project, "Night market", ["a", "b", "c"])
    assert await scope_hashes(store, project, ["Night market"], wall=["c", "a"]) == ["c", "a"]


async def test_scope_hashes_never_widens_the_wall(store, project):
    """Membership rows must not override what tenancy let the caller load."""
    await create_world(store, project, "Night market", ["mine", "someone-elses"])
    assert await scope_hashes(store, project, ["Night market"], wall=["mine"]) == ["mine"]


async def test_scope_hashes_unknown_world_is_an_error_not_everything(store, project):
    await create_world(store, project, "Night market", ["a"])
    with pytest.raises(SetwallError, match="No world named 'Nigt market'"):
        await scope_hashes(store, project, ["Nigt market"], wall=["a", "b"])


async def test_scope_hashes_without_a_wall_and_without_names_is_empty(store, project):
    """Nothing to fall back on: this module never reads pins to invent a wall."""
    assert await scope_hashes(store, project, []) == []


# ─── Suggestions ───


def test_suggest_worlds_is_deterministic_across_runs():
    matrix, hashes = _synthetic()
    a = suggest_worlds(matrix, hashes, 3)
    b = suggest_worlds(matrix, hashes, 3)
    assert a == b
    perm = list(reversed(range(len(hashes))))
    shuffled = suggest_worlds(matrix[perm], [hashes[i] for i in perm], 3)
    assert shuffled == a


def test_suggestions_cover_every_image_once():
    matrix, hashes = _synthetic()
    suggestions = suggest_worlds(matrix, hashes, 3)
    assert len(suggestions) == 3
    assert sorted(h for s in suggestions for h in s.hashes) == sorted(hashes)
    for s in suggestions:
        assert s.medoid_hash in s.hashes


def test_suggest_worlds_refuses_more_groups_than_images():
    matrix, hashes = _synthetic()
    with pytest.raises(SetwallError, match="Cannot form"):
        suggest_worlds(matrix[:2], hashes[:2], 3)


async def test_nothing_is_auto_assigned(store, project):
    """A suggestion carries no name and writes nothing; only a person makes a world."""
    matrix, hashes = _synthetic()
    suggestions = suggest_worlds(matrix, hashes, 3)
    assert not hasattr(WorldSuggestion, "name")
    assert all(not hasattr(s, "name") for s in suggestions)
    assert all(s.describe()["name"] is None for s in suggestions)
    assert await list_worlds(store, project) == []
    assert (await store.get(project)).collections == ()

    # The only route from suggestion to world goes through a person's name.
    chosen = suggestions[0]
    made = await create_world(store, project, "Blue hour", list(chosen.hashes))
    assert made.hashes == tuple(sorted(chosen.hashes))
    assert [w.name for w in await list_worlds(store, project)] == ["Blue hour"]


def test_suggestion_describe_says_what_it_is():
    matrix, hashes = _synthetic()
    shown = suggest_worlds(matrix, hashes, 3)[0].describe()
    assert shown["images"] == len(shown["hashes"])
    assert "create_world" in shown["provenance"]
    assert "no LLM" in shown["provenance"]


# ─── Store helpers the worlds API leans on ───


async def test_projects_with_source_finds_the_project_for_a_board(store):
    from setwall.projects import SourceType

    a = await store.create("Film A")
    b = await store.create("Film B")
    await store.add_source(a.slug, SourceType.PINTEREST, "https://pin/shared/")
    await store.add_source(b.slug, SourceType.PINTEREST, "https://pin/shared/")
    await store.add_source(b.slug, SourceType.PINTEREST, "https://pin/only-b/")
    assert await store.projects_with_source("https://pin/shared/") == ["film-a", "film-b"]
    assert await store.projects_with_source("https://pin/only-b/") == ["film-b"]
    assert await store.projects_with_source("https://pin/nobody/") == []
