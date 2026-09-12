"""Projects and worlds belong to accounts.

A token account sees, renames and attaches to its own projects and worlds
only; the owner sees every account's; rows written before ownership existed
belong to the owner. The tools hand the resolved account to the store, so the
same scope holds over MCP and HTTP.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from setwall import pipeline, server
from setwall.database import init_db
from setwall.exceptions import SetwallError
from setwall.projects import (
    LOCAL_OWNER_ID,
    ProjectStore,
    Role,
    SourceType,
    add_to_world,
    create_world,
    get_world,
    list_worlds,
    remove_from_world,
    rename_world,
    scope_hashes,
)

OWNER = SimpleNamespace(id=LOCAL_OWNER_ID, is_owner=True)
ACCT_A = SimpleNamespace(id="acct-a", is_owner=False)
ACCT_B = SimpleNamespace(id="acct-b", is_owner=False)


@pytest.fixture
async def db(tmp_path):
    db = await init_db(str(tmp_path / "t.sqlite"))
    await ProjectStore(db, OWNER).init_schema()
    yield db
    await db.close()


@pytest.fixture
async def film_of_a(db) -> str:
    """Account A's project 'film' with a board source and a world 'Cast'."""
    a = ProjectStore(db, ACCT_A)
    p = await a.create("Film")
    await a.add_source(p.slug, SourceType.PINTEREST, "https://pin/a/")
    await create_world(a, p.slug, "Cast", ["h1", "h2"])
    return p.slug


# ─── Store scope ───


async def test_same_slug_on_two_accounts_is_two_projects(db):
    a = await ProjectStore(db, ACCT_A).create("Film")
    b = await ProjectStore(db, ACCT_B).create("Film")
    assert a.slug == b.slug == "film"
    assert a.id != b.id
    assert (a.owner_id, b.owner_id) == ("acct-a", "acct-b")
    await ProjectStore(db, ACCT_A).add_source("film", SourceType.PINTEREST, "https://pin/a/")
    assert (await ProjectStore(db, ACCT_B).get("film")).sources == ()
    assert await ProjectStore(db, ACCT_A).list_slugs() == ["film"]
    assert await ProjectStore(db, ACCT_B).list_slugs() == ["film"]


async def test_a_tenant_cannot_see_another_tenants_project(db, film_of_a):
    b = ProjectStore(db, ACCT_B)
    with pytest.raises(SetwallError, match="No project 'film'") as info:
        await b.get(film_of_a)
    assert "acct-a" not in str(info.value)
    assert "Known projects: none yet" in str(info.value)
    assert await b.list_slugs() == []
    assert await b.list_projects() == []
    assert await b.projects_with_source("https://pin/a/") == []
    with pytest.raises(SetwallError, match="No project"):
        await b.get(film_of_a, owner_id="acct-a")  # naming the owner does not help
    with pytest.raises(SetwallError, match="No project"):
        await b.add_source(film_of_a, SourceType.PINTEREST, "https://pin/b/")
    with pytest.raises(SetwallError, match="No project"):
        await b.create_collection(film_of_a, "Leads", Role.CHARACTER)
    a_project = await ProjectStore(db, ACCT_A).get("film")
    assert a_project.sources == ((SourceType.PINTEREST, "https://pin/a/"),)
    assert [c.name for c in a_project.collections] == ["Cast"]


async def test_a_tenant_cannot_touch_another_tenants_world(db, film_of_a):
    b = ProjectStore(db, ACCT_B)
    for call in (
        lambda: list_worlds(b, "film"),
        lambda: get_world(b, "film", "Cast"),
        lambda: create_world(b, "film", "Cast", ["h9"]),
        lambda: rename_world(b, "film", "Cast", "Crew"),
        lambda: add_to_world(b, "film", "Cast", ["h9"]),
        lambda: remove_from_world(b, "film", "Cast", ["h1"]),
        lambda: scope_hashes(b, "film", ["Cast"], wall=["h1", "h2"]),
    ):
        with pytest.raises(SetwallError, match="No project 'film'"):
            await call()
    untouched = await get_world(ProjectStore(db, ACCT_A), "film", "Cast")
    assert untouched.name == "Cast"
    assert untouched.hashes == ("h1", "h2")


async def test_a_leaked_collection_id_is_refused(db, film_of_a):
    """Membership methods take ids; an id from another account's project is no key."""
    a = ProjectStore(db, ACCT_A)
    cast = await get_world(a, "film", "Cast")
    b = ProjectStore(db, ACCT_B)
    for call in (
        lambda: b.assign(cast.id, ["h9"]),
        lambda: b.hashes_in(cast.id),
        lambda: b.unassign(cast.id, ["h1"]),
        lambda: b.rename_collection(cast.id, "Crew"),
        lambda: b.hashes_in_any([cast.id]),
    ):
        with pytest.raises(SetwallError, match="not in a project on this account"):
            await call()
    assert await b.collections((await a.get("film")).id) == []
    assert (await get_world(a, "film", "Cast")).hashes == ("h1", "h2")


async def test_a_tenants_own_world_works_end_to_end(db, film_of_a):
    """The scope confines; it does not cripple. Same calls, own project."""
    a = ProjectStore(db, ACCT_A)
    grown = await add_to_world(a, "film", "Cast", ["h3"])
    assert grown.hashes == ("h1", "h2", "h3")
    renamed = await rename_world(a, "film", "Cast", "Crew")
    assert renamed.name == "Crew"
    assert await scope_hashes(a, "film", ["Crew"], wall=["h3", "zz", "h1"]) == ["h3", "h1"]
    assert await a.projects_with_source("https://pin/a/") == ["film"]


async def test_the_owner_sees_every_account(db, film_of_a):
    b = ProjectStore(db, ACCT_B)
    await create_world(b, (await b.create("Film")).slug, "Crew", ["h5"])
    owner = ProjectStore(db, OWNER)
    assert await owner.list_slugs() == ["film"]
    assert await owner.list_projects() == [("film", "acct-a"), ("film", "acct-b")]
    assert await owner.projects_with_source("https://pin/a/") == ["film"]
    # Two accounts, same slug, neither the owner's: refuse to guess.
    with pytest.raises(SetwallError, match="exists on 2 accounts"):
        await owner.get("film")
    a_project = await owner.get("film", owner_id="acct-a")
    assert a_project.owner_id == "acct-a"
    assert [c.name for c in a_project.collections] == ["Cast"]
    assert (await owner.get("film", owner_id="acct-b")).owner_id == "acct-b"
    assert await owner.hashes_in(a_project.collections[0].id) == ["h1", "h2"]
    # The owner's own project of that name wins once it exists.
    mine = await owner.create("Film")
    assert mine.owner_id == LOCAL_OWNER_ID
    assert (await owner.get("film")).id == mine.id
    assert await list_worlds(owner, "film") == []


async def test_legacy_rows_belong_to_the_owner(db):
    await db.execute(
        "INSERT INTO projects (slug, name, owner_id, created_at) "
        "VALUES ('old-film', 'Old Film', NULL, 't0')"
    )
    await db.commit()
    owner = ProjectStore(db, OWNER)
    legacy = await owner.get("old-film")
    assert legacy.owner_id == LOCAL_OWNER_ID
    assert (await owner.create("Old Film")).id == legacy.id  # the owner gets no duplicate
    assert await owner.list_projects() == [("old-film", LOCAL_OWNER_ID)]
    with pytest.raises(SetwallError, match="No project 'old-film'"):
        await ProjectStore(db, ACCT_A).get("old-film")
    assert (await ProjectStore(db, ACCT_A).create("Old Film")).id != legacy.id


# ─── The tools hand the account to the store ───


def test_the_owner_only_gate_is_gone():
    assert not hasattr(pipeline, "_require_project_owner")


async def test_world_tools_run_on_the_callers_own_projects(db, film_of_a, monkeypatch):
    current = {"account": ACCT_A}
    resolved = AsyncMock(side_effect=lambda ctx: current["account"])
    monkeypatch.setattr(pipeline, "resolve_cached", resolved)
    monkeypatch.setattr(server, "resolve_cached", resolved)
    monkeypatch.setattr(pipeline, "_get_lifespan_context", lambda ctx: {"db": db})

    out = await pipeline.create_world(project="film", name="Extras", hashes=["h7"])
    assert not out.get("error"), out
    assert out["world"]["name"] == "Extras"
    assert list(out["world"]["hashes"]) == ["h7"]
    out = await pipeline.list_worlds(project="film")
    assert [w["name"] for w in out["worlds"]] == ["Cast", "Extras"]
    out = await pipeline.rename_world(project="film", name="Extras", new_name="Background")
    assert out["world"]["name"] == "Background"

    current["account"] = ACCT_B
    for call in (
        lambda: pipeline.list_worlds(project="film"),
        lambda: pipeline.create_world(project="film", name="Cast", hashes=["h9"]),
        lambda: pipeline.rename_world(project="film", name="Cast", new_name="X"),
    ):
        out = await call()
        assert out["error"]
        assert "No project 'film'" in out["message"]
        assert "acct-a" not in out["message"]
        assert "Cast" not in out["message"]
    a_worlds = await list_worlds(ProjectStore(db, ACCT_A), "film")
    assert [w.name for w in a_worlds] == ["Cast", "Background"]

    current["account"] = OWNER
    out = await pipeline.list_worlds(project="film")
    assert [w["name"] for w in out["worlds"]] == ["Cast", "Background"]
