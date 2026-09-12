"""The craft corpus: schema, seed, search (FTS5 and LIKE), notes, brief, tools."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from setwall.database import init_db
from setwall.knowledge import craft

# No transcript seed ships with the repository. These tests point the module at
# a small synthetic fixture (tests/fixtures/craft_transcripts.jsonl, written
# for the suite) so search, paging and stats run against known rows.
FIXTURE_TRANSCRIPTS = Path(__file__).parent / "fixtures" / "craft_transcripts.jsonl"
SEED_TRANSCRIPTS = 5
SEED_NOTES = 285
SEED_DIRECTORS = 27
SEED_DIRECTOR_NOTES = 60


# ─── Fixtures ───


@pytest.fixture(autouse=True)
def _synthetic_transcript_seed(monkeypatch):
    monkeypatch.setattr(craft, "TRANSCRIPT_SEED", FIXTURE_TRANSCRIPTS)


@pytest.fixture
async def db(tmp_path):
    conn = await init_db(str(tmp_path / "craft.sqlite"))
    await craft.init_craft_schema(conn)
    yield conn
    await conn.close()


@pytest.fixture
async def seeded(db):
    counts = await craft.seed_if_empty(db)
    assert counts["transcripts"] == SEED_TRANSCRIPTS
    assert counts["notes"] == SEED_NOTES
    return db


def _ctx(db) -> SimpleNamespace:
    """A stdio-shaped Context: no request, so auth resolves to the local owner."""
    return SimpleNamespace(
        request_context=SimpleNamespace(lifespan_context={"db": db}, request=None)
    )


# ─── Seed and schema ───


async def test_seed_counts_and_idempotence(seeded):
    stats = await craft.craft_stats(seeded)
    assert stats["transcripts"] == SEED_TRANSCRIPTS
    assert stats["notes"] == SEED_NOTES
    assert stats["directors"] == SEED_DIRECTORS
    assert stats["by_kind"] == {"summary": 3, "transcript": 2}
    assert len(stats["by_topic"]) == 4
    assert stats["by_provider"]["director"] == SEED_DIRECTOR_NOTES
    assert set(stats["by_category"]) <= craft.CATEGORIES
    assert stats["fts_enabled"] is True

    again = await craft.seed_if_empty(seeded)
    assert again["transcripts"] == 0
    assert again["notes"] == 0
    assert again["total_transcripts"] == SEED_TRANSCRIPTS
    assert again["total_notes"] == SEED_NOTES


async def test_missing_transcript_seed_is_an_empty_table_not_an_error(db, tmp_path, monkeypatch):
    monkeypatch.setattr(craft, "TRANSCRIPT_SEED", tmp_path / "absent.jsonl.gz")
    assert list(craft.iter_transcript_seed()) == []
    counts = await craft.seed_if_empty(db)
    assert counts["transcripts"] == 0 and counts["total_transcripts"] == 0
    assert counts["notes"] == SEED_NOTES
    assert await craft.search_transcripts(db, "dolly") == []
    assert (await craft.craft_stats(db))["transcripts"] == 0


async def test_init_schema_is_repeatable_and_shape_guarded(tmp_path):
    conn = await init_db(str(tmp_path / "shape.sqlite"))
    try:
        # An alien table under our name (the deleted-backend trap) is archived.
        await conn.execute("CREATE TABLE craft_notes (id INTEGER PRIMARY KEY, blob TEXT)")
        await conn.commit()
        await craft.init_craft_schema(conn)
        await craft.init_craft_schema(conn)  # second run is a no-op
        cursor = await conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'craft_notes%'"
        )
        names = {row[0] for row in await cursor.fetchall()}
        assert names == {"craft_notes", "craft_notes_legacy"}
        cursor = await conn.execute("PRAGMA table_info(craft_notes)")
        cols = {row[1] for row in await cursor.fetchall()}
        assert cols >= craft._NOTES_REQUIRED
    finally:
        await conn.close()


def test_directors_roster_is_copied():
    roster = craft.directors()
    assert len(roster) == SEED_DIRECTORS
    assert all(d["name"] and d["known_for"] for d in roster)
    roster[0]["name"] = "mutated"
    assert craft.directors()[0]["name"] != "mutated"


# ─── Search ───


def test_build_fts_query_neutralises_operators():
    assert (
        craft.build_fts_query('dolly "in" AND NOT (zoom)')
        == '"dolly" OR "in" OR "AND" OR "NOT" OR "zoom"'
    )
    assert craft.build_fts_query("!!") == ""
    assert craft.build_fts_query("") == ""


async def test_fts_search_finds_dolly(seeded):
    assert await craft.has_fts(seeded)
    hits = await craft.search_transcripts(seeded, "dolly", limit=5)
    assert hits, "expected at least one caption mentioning a dolly"
    top = hits[0]
    assert "dolly" in top["snippet"].lower()
    assert "[" in top["snippet"]  # hit marker from FTS5 snippet()
    assert isinstance(top["score"], float)
    assert {"id", "external_id", "url", "title", "channel", "topic", "kind"} <= set(top)
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)


async def test_fts_search_topic_filter_and_phrase(seeded):
    hits = await craft.search_transcripts(
        seeded, "one camera move", topic="film-grammar-directors", limit=5
    )
    assert hits
    assert all(h["topic"] == "film-grammar-directors" for h in hits)
    assert await craft.search_transcripts(seeded, "one camera move", topic="no-such-topic") == []
    assert await craft.search_transcripts(seeded, "!!!") == []


async def test_like_fallback_when_fts_missing(seeded, monkeypatch):
    async def _no_fts(_db):
        return False

    monkeypatch.setattr(craft, "has_fts", _no_fts)
    hits = await craft.search_transcripts(seeded, "dolly zoom", limit=5)
    assert hits
    assert all("dolly" in h["snippet"].lower() or "zoom" in h["snippet"].lower() for h in hits)
    assert all(h["score"] >= 1.0 for h in hits)
    assert "text" not in hits[0]
    topical = await craft.search_transcripts(seeded, "dolly", topic="film-grammar-directors")
    assert all(h["topic"] == "film-grammar-directors" for h in topical)


async def test_schema_without_fts5_builds_and_searches(tmp_path, monkeypatch):
    monkeypatch.setattr(craft, "fts_available", lambda: False)
    conn = await init_db(str(tmp_path / "nofts.sqlite"))
    try:
        await craft.init_craft_schema(conn)
        assert not await craft.has_fts(conn)
        await craft.seed_if_empty(conn)
        hits = await craft.search_transcripts(conn, "dolly", limit=3)
        assert hits and "dolly" in hits[0]["snippet"].lower()
        assert (await craft.craft_stats(conn))["fts_enabled"] is False
    finally:
        await conn.close()


async def test_get_transcript_pages(seeded):
    hit = (await craft.search_transcripts(seeded, "dolly", limit=1))[0]
    first = await craft.get_transcript(seeded, hit["id"], max_chars=500)
    assert first is not None
    assert first["id"] == hit["id"]
    assert len(first["text"]) == 500
    assert first["has_more"] is True
    assert first["next_offset"] == 500
    second = await craft.get_transcript(seeded, hit["id"], offset=500, max_chars=20000)
    assert second["offset"] == 500
    assert second["has_more"] is False and second["next_offset"] is None
    assert len(first["text"]) + len(second["text"]) == first["char_count"]
    assert await craft.get_transcript(seeded, 10**9) is None


# ─── Notes ───


async def test_list_notes_filters(seeded):
    director = await craft.list_notes(seeded, provider="director", limit=200)
    assert len(director) == SEED_DIRECTOR_NOTES
    assert all(n["provider"] == "director" for n in director)
    confidences = [n["confidence"] for n in director]
    assert confidences == sorted(confidences, reverse=True)
    assert isinstance(director[0]["source_video_ids"], list)

    camera = await craft.list_notes(seeded, provider="Director", category="camera", limit=200)
    assert camera and all(n["category"] == "camera" for n in camera)

    # Guidance is principle-level by the distill rule (specifics only in
    # example_prompt), so a LIKE over technique/guidance finds "camera move"
    # and not a model-specific token like "dolly".
    matched = await craft.list_notes(seeded, query="camera move", limit=200)
    assert matched
    assert all("camera move" in (n["technique"] + n["guidance"]).lower() for n in matched)
    assert await craft.list_notes(seeded, query="dolly", limit=200) == []
    assert await craft.list_notes(seeded, provider="no-such-provider") == []


async def test_save_note_normalizes_and_dedupes(seeded):
    before = (await craft.craft_stats(seeded))["notes"]
    note_id = await craft.save_note(
        seeded,
        {
            "provider": " Runway ",
            "category": "bogus",
            "technique": "Anchor the move to a subject",
            "guidance": "Name what the camera is moving toward, not just the move.",
            "confidence": 5,
            "example_prompt": "",
        },
    )
    saved = await craft.list_notes(seeded, provider="runway", query="anchor the move")
    assert [n["id"] for n in saved] == [note_id]
    assert saved[0]["category"] == "workflow"
    assert saved[0]["confidence"] == 1.0
    assert saved[0]["example_prompt"] is None
    assert saved[0]["source_video_ids"] == []

    duplicate = await craft.save_note(
        seeded,
        {
            "provider": "runway",
            "technique": "anchor the MOVE to a subject",
            "guidance": "different words, same technique",
            "confidence": -3,
        },
    )
    assert duplicate == note_id
    assert (await craft.craft_stats(seeded))["notes"] == before + 1

    with pytest.raises(craft.SetwallError):
        await craft.save_note(seeded, {"provider": "runway", "technique": "no guidance"})


def test_normalize_doc_rejects_bad_rows():
    doc = craft.normalize_doc({"video_id": "abc", "text": " hello ", "kind": "Summary"})
    assert doc["external_id"] == "abc"
    assert doc["url"].endswith("v=abc")
    assert doc["kind"] == "summary"
    assert doc["char_count"] == 5
    assert doc["query"] is None
    with pytest.raises(craft.SetwallError):
        craft.normalize_doc({"external_id": "abc", "text": ""})
    with pytest.raises(craft.SetwallError):
        craft.normalize_doc({"external_id": "abc", "text": "x", "kind": "poem"})


# ─── Brief ───


async def test_craft_brief_leads_with_director_and_stays_compact(seeded):
    brief = await craft.craft_brief(seeded, provider="runway", categories=("camera", "motion"))
    lines = brief.splitlines()
    assert lines[0].startswith("Craft notes (runway; camera, motion)")
    body = lines[1:]
    assert body[0].startswith("- [director/camera] ")
    providers = [line.split("/", 1)[0].removeprefix("- [") for line in body]
    first_runway = providers.index("runway")
    assert set(providers[:first_runway]) == {"director"}
    assert "runway" in providers
    assert len(body) <= 8
    assert len(brief) <= 2500

    wide = await craft.craft_brief(seeded, provider="runway", categories=("camera",), limit=20)
    assert len(wide) <= 2500

    no_director = await craft.craft_brief(seeded, provider="runway", categories=("style",))
    assert "[director/" not in no_director
    assert no_director.splitlines()[1].startswith("- [runway/style] ")

    assert await craft.craft_brief(seeded, provider="no-such", categories=("style",)) == ""


# ─── Tools ───


async def test_tools_lazily_initialise_and_answer(tmp_path, monkeypatch):
    monkeypatch.delenv("SETWALL_TRANSPORT", raising=False)
    conn = await init_db(str(tmp_path / "tools.sqlite"))  # no craft schema yet
    try:
        ctx = _ctx(conn)
        stats = await craft.craft_stats_tool(ctx=ctx)
        assert stats["transcripts"] == SEED_TRANSCRIPTS
        assert stats["notes"] == SEED_NOTES
        assert stats["directors"] == SEED_DIRECTORS
        assert await craft.ensure_ready(conn) is None  # second call is a no-op

        found = await craft.search_craft("dolly", ctx=ctx)
        assert found["count"] >= 1 and found["search_mode"] == "fts5"
        hit_id = found["hits"][0]["id"]

        page = await craft.read_craft_transcript(hit_id, max_chars=300, ctx=ctx)
        assert page["id"] == hit_id and len(page["text"]) == 300
        missing = await craft.read_craft_transcript(10**9, ctx=ctx)
        assert missing["error"] is True and missing["error_type"] == "SetwallError"

        notes = await craft.craft_notes(provider="director", category="camera", ctx=ctx)
        assert notes["count"] >= 1
        assert all(n["provider"] == "director" for n in notes["notes"])

        roster = await craft.ai_directors(ctx=ctx)
        assert roster["count"] == SEED_DIRECTORS
    finally:
        await conn.close()


def test_tools_are_registered_on_the_server():
    from setwall.server import mcp

    names = {tool.name for tool in mcp._tool_manager.list_tools()}
    assert {
        "search_craft",
        "read_craft_transcript",
        "craft_notes",
        "ai_directors",
        "craft_stats",
    } <= names
