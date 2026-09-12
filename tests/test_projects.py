"""Tests for projects, sources, collections, and role ranking."""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from setwall.database import init_db
from setwall.embedding import normalize
from setwall.exceptions import SetwallError
from setwall.projects import (
    LOCAL_OWNER_ID,
    ProjectStore,
    Role,
    RoleTagger,
    SourceType,
    slugify,
)

DIM = 8
OWNER = SimpleNamespace(id=LOCAL_OWNER_ID, is_owner=True)
TENANT = SimpleNamespace(id="acct-1", is_owner=False)


@pytest.fixture
async def db(tmp_path):
    db = await init_db(str(tmp_path / "p.sqlite"))
    yield db
    await db.close()


@pytest.fixture
async def store(db):
    s = ProjectStore(db, OWNER)
    await s.init_schema()
    return s


# ─── Projects and sources ───


@pytest.mark.parametrize(
    "name,expected",
    [("Fairy Tale Film", "fairy-tale-film"), ("Q3  Brand   Refresh!", "q3-brand-refresh")],
)
def test_slugify(name, expected):
    assert slugify(name) == expected


def test_slugify_rejects_unusable_names():
    with pytest.raises(SetwallError, match="empty identifier"):
        slugify("!!!")


async def test_create_and_load(store):
    created = await store.create("Fairy Tale Film")
    assert created.slug == "fairy-tale-film"
    assert (await store.get("fairy-tale-film")).name == "Fairy Tale Film"


async def test_create_is_idempotent(store):
    await store.create("Same Name")
    await store.create("Same Name")
    assert await store.list_slugs() == ["same-name"]


async def test_unknown_project_lists_what_exists(store):
    await store.create("Real One")
    with pytest.raises(SetwallError, match="real-one"):
        await store.get("nope")


async def test_sources_attach_and_dedupe(store):
    p = await store.create("Film")
    await store.add_source(p.slug, SourceType.PINTEREST, "https://pin/board/")
    p = await store.add_source(p.slug, SourceType.PINTEREST, "https://pin/board/")
    assert len(p.sources) == 1


async def test_a_project_holds_several_source_types(store):
    p = await store.create("Film")
    await store.add_source(p.slug, SourceType.PINTEREST, "https://pin/b/")
    p = await store.add_source(p.slug, SourceType.FOLDER, "/refs/stills")
    assert {t for t, _ in p.sources} == {SourceType.PINTEREST, SourceType.FOLDER}


def test_source_type_marks_the_privacy_boundary():
    """Public sources may share a dedup pool; user content may not."""
    assert SourceType.PINTEREST.is_public and SourceType.URL.is_public
    assert not SourceType.UPLOAD.is_public and not SourceType.FOLDER.is_public


# ─── Collections ───


async def test_collections_carry_roles_and_counts(store):
    p = await store.create("Film")
    c = await store.create_collection(p.slug, "Leads", Role.CHARACTER)
    await store.assign(c.id, ["h1", "h2"])
    loaded = (await store.get(p.slug)).collections[0]
    assert loaded.role is Role.CHARACTER
    assert loaded.size == 2


async def test_assignment_is_idempotent(store):
    p = await store.create("Film")
    c = await store.create_collection(p.slug, "Leads", Role.CHARACTER)
    await store.assign(c.id, ["h1"])
    await store.assign(c.id, ["h1"], assigned_by="auto", confidences=[0.9])
    assert await store.hashes_in(c.id) == ["h1"]


async def test_an_image_can_serve_two_roles(store):
    """A costume reference is both wardrobe and character; don't force a choice."""
    p = await store.create("Film")
    wardrobe = await store.create_collection(p.slug, "Costume", Role.WARDROBE)
    character = await store.create_collection(p.slug, "Leads", Role.CHARACTER)
    await store.assign(wardrobe.id, ["shared"])
    await store.assign(character.id, ["shared"])
    assert "shared" in await store.hashes_in(wardrobe.id)
    assert "shared" in await store.hashes_in(character.id)


async def test_recreating_a_collection_updates_its_role(store):
    p = await store.create("Film")
    await store.create_collection(p.slug, "Refs", Role.PROP)
    again = await store.create_collection(p.slug, "Refs", Role.SETTING)
    assert again.role is Role.SETTING


# ─── Role ranking ───


class _FakeEmbedder:
    """Puts each role prototype on its own axis so expectations are exact."""

    def __init__(self, mapping: dict[str, int]):
        self._mapping = mapping

    async def embed_text(self, text: str) -> np.ndarray:
        v = np.zeros(DIM, dtype=np.float32)
        for needle, axis in self._mapping.items():
            if needle in text:
                v[axis] = 1.0
                return v
        v[DIM - 1] = 1.0
        return v


def _tagger():
    roles = {Role.CHARACTER: "portrait person", Role.SETTING: "environment location"}
    return RoleTagger(_FakeEmbedder({"portrait": 0, "environment": 1}), roles=roles)


async def test_rank_for_role_orders_by_fit():
    tagger = _tagger()
    vectors = normalize(np.array([
        [1, 0, 0, 0, 0, 0, 0, 0],   # character-like
        [0, 1, 0, 0, 0, 0, 0, 0],   # setting-like
        [0.6, 0.6, 0, 0, 0, 0, 0, 0],
    ], dtype=np.float32))
    ranked = await tagger.rank_for_role(Role.SETTING, ["a", "b", "c"], vectors, limit=3)
    assert ranked[0][0] == "b"


async def test_calibration_defeats_a_hub_image():
    """An image close to everything must not win every role."""
    tagger = _tagger()
    vectors = normalize(np.array([
        [0.7, 0.7, 0, 0, 0, 0, 0, 0],   # hub: near both prototypes
        [1.0, 0.0, 0, 0, 0, 0, 0, 0],   # clearly a character
        [0.0, 1.0, 0, 0, 0, 0, 0, 0],   # clearly a setting
    ], dtype=np.float32))
    top_char = (await tagger.rank_for_role(Role.CHARACTER, ["hub", "ch", "set"], vectors))[0][0]
    top_set = (await tagger.rank_for_role(Role.SETTING, ["hub", "ch", "set"], vectors))[0][0]
    assert top_char == "ch"
    assert top_set == "set"
    assert "hub" not in (top_char, top_set)


async def test_unknown_role_rejected():
    with pytest.raises(ValueError, match="No prototype"):
        await _tagger().rank_for_role(Role.PROP, ["a"], np.eye(DIM, dtype=np.float32)[:1])


async def test_empty_input_is_harmless():
    assert await _tagger().rank_for_role(Role.SETTING, [], np.zeros((0, DIM), np.float32)) == []
    assert await _tagger().suggest([], np.zeros((0, DIM), np.float32)) == []


async def test_ambiguous_image_gets_no_role():
    """Sitting between two roles should return None, not a coin flip."""
    tagger = _tagger()
    vectors = normalize(np.array([
        [0.707, 0.707, 0, 0, 0, 0, 0, 0],
        [0.708, 0.706, 0, 0, 0, 0, 0, 0],
    ], dtype=np.float32))
    assert all(s.role is None for s in await tagger.suggest(["a", "b"], vectors))


# ─── Schema: ownership column and the one-time rebuild ───


async def test_projects_table_carries_its_owner(db, store):
    cursor = await db.execute("PRAGMA table_info(projects)")
    assert {r[1] for r in await cursor.fetchall()} == {
        "id", "slug", "name", "owner_id", "created_at",
    }
    cursor = await db.execute("PRAGMA index_list(projects)")
    unique = {r[1] for r in await cursor.fetchall() if r[2]}
    assert "idx_projects_owner_slug" in unique


async def test_init_schema_is_idempotent_on_the_new_shape(db, store):
    p = await store.create("Film")
    await store.init_schema()
    await store.init_schema()
    assert (await store.get("film")).id == p.id


# The table as it shipped before ownership: slug unique across every account.
_PRE_TENANCY_SQL = """
CREATE TABLE projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE project_sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    source_type TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    added_at TEXT NOT NULL,
    UNIQUE(project_id, source_type, source_ref)
);
CREATE TABLE collections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    role TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(project_id, name)
);
CREATE TABLE collection_images (
    collection_id INTEGER NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL,
    confidence REAL,
    assigned_by TEXT NOT NULL DEFAULT 'user',
    PRIMARY KEY (collection_id, content_hash)
);
INSERT INTO projects (id, slug, name, created_at) VALUES (7, 'film', 'Film', 't0');
INSERT INTO project_sources (project_id, source_type, source_ref, added_at)
    VALUES (7, 'pinterest', 'https://pin/b/', 't0');
INSERT INTO collections (id, project_id, name, role, created_at)
    VALUES (3, 7, 'Cast', 'world', 't0');
INSERT INTO collection_images (collection_id, content_hash) VALUES (3, 'h1');
"""


async def test_pre_tenancy_projects_table_is_rebuilt_with_its_children(db):
    await db.executescript(_PRE_TENANCY_SQL)
    with pytest.raises(sqlite3.IntegrityError):  # the old shape: one 'film' for everyone
        await db.execute(
            "INSERT INTO projects (slug, name, created_at) VALUES ('film', 'Again', 't1')"
        )
    await db.rollback()

    owner = ProjectStore(db, OWNER)
    await owner.init_schema()

    cursor = await db.execute("PRAGMA table_info(projects)")
    assert "owner_id" in {r[1] for r in await cursor.fetchall()}
    legacy = await owner.get("film")
    assert legacy.id == 7
    assert legacy.owner_id == LOCAL_OWNER_ID
    assert legacy.sources == ((SourceType.PINTEREST, "https://pin/b/"),)
    assert [(c.id, c.name, c.role, c.size) for c in legacy.collections] == [
        (3, "Cast", Role.WORLD, 1)
    ]
    assert await owner.hashes_in(3) == ["h1"]
    cursor = await db.execute("PRAGMA foreign_key_check")
    assert await cursor.fetchall() == []
    cursor = await db.execute("PRAGMA foreign_keys")
    assert (await cursor.fetchone())[0] == 1  # switched back on after the rebuild
    cursor = await db.execute(
        "SELECT name FROM sqlite_master WHERE name LIKE 'projects%' ORDER BY name"
    )
    assert [r[0] for r in await cursor.fetchall()] == ["projects"]

    # Now two accounts may share the slug, the owner's row untouched.
    tenant = await ProjectStore(db, TENANT).create("Film")
    assert tenant.id != 7
    assert tenant.owner_id == "acct-1"
    assert (await ProjectStore(db, TENANT).get("film")).collections == ()
    await owner.init_schema()  # a second pass finds the new shape and does nothing
    assert (await owner.get("film", owner_id=LOCAL_OWNER_ID)).id == 7
