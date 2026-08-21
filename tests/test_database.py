"""Tests for the database module — schema initialization, WAL mode, and CRUD operations."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from setwall.database import (
    get_board_analysis,
    get_board_by_url,
    get_pin_analysis,
    get_pins_by_board,
    get_unanalyzed_pins,
    init_db,
    list_all_boards,
    search_pin_analyses,
    upsert_board,
    upsert_board_analysis,
    upsert_pin,
    upsert_pin_analysis,
)

if TYPE_CHECKING:
    import aiosqlite


@pytest.fixture
async def db(tmp_path):
    """Provide an initialized database in a temp directory."""
    db_path = str(tmp_path / "test.sqlite")
    conn = await init_db(db_path)
    yield conn
    await conn.close()


# ─── Helper to seed a board + pin ───


async def _seed_board(db: aiosqlite.Connection) -> int:
    """Insert a board and return its id."""
    return await upsert_board(
        db,
        url="https://www.pinterest.com/user/test-board/",
        title="Test Board",
        pin_count=2,
        scraped_at="2024-01-15T10:00:00Z",
    )


async def _seed_pin(
    db: aiosqlite.Connection,
    board_id: int,
    pin_url: str = "https://www.pinterest.com/pin/123/",
) -> int:
    """Insert a pin and return its id."""
    return await upsert_pin(
        db,
        board_id=board_id,
        pin_url=pin_url,
        title="Sunset photo",
        description="Beautiful sunset over the ocean",
        image_url="https://i.pinimg.com/originals/abc.jpg",
        local_image_path="/tmp/images/abc123.jpg",
        content_hash="abc123hash",
        image_width=1920,
        image_height=1080,
        mime_type="image/jpeg",
    )


async def test_init_db_creates_file(tmp_path):
    """init_db should create the database file and parent dirs."""
    db_path = str(tmp_path / "sub" / "deep" / "test.sqlite")
    conn = await init_db(db_path)
    try:
        from pathlib import Path

        assert Path(db_path).exists()
    finally:
        await conn.close()


async def test_init_db_wal_mode(db):
    """Database should use WAL journal mode."""
    cursor = await db.execute("PRAGMA journal_mode")
    row = await cursor.fetchone()
    assert row is not None
    assert row[0] == "wal"


async def test_init_db_foreign_keys_enabled(db):
    """Foreign key enforcement should be on."""
    cursor = await db.execute("PRAGMA foreign_keys")
    row = await cursor.fetchone()
    assert row is not None
    assert row[0] == 1


async def test_boards_table_exists(db):
    """The boards table should exist with expected columns."""
    cursor = await db.execute("PRAGMA table_info(boards)")
    columns = {row[1] for row in await cursor.fetchall()}
    assert columns == {
        "id", "url", "title", "pin_count", "scraped_at", "analysis_status",
        "owner_id",  # multi-account tenancy: boards carry their owner
        # board sync (2026-09-02): source and reconciliation state
        "source_type", "source_board_id", "source_signature", "source_modified_at",
        "last_synced_at", "sync_cursor", "privacy", "retention",
    }


async def test_pins_table_exists(db):
    """The pins table should exist with expected columns."""
    cursor = await db.execute("PRAGMA table_info(pins)")
    columns = {row[1] for row in await cursor.fetchall()}
    expected = {
        "id", "board_id", "pin_url", "title", "description",
        "image_url", "local_image_path", "content_hash",
        "image_width", "image_height", "mime_type", "created_at",
        "source_pin_id", "last_seen_at", "removed_at",  # the board<->pin edge (sync)
    }
    assert columns == expected


async def test_pin_analyses_table_exists(db):
    """The pin_analyses table should exist with expected columns."""
    cursor = await db.execute("PRAGMA table_info(pin_analyses)")
    columns = {row[1] for row in await cursor.fetchall()}
    expected = {
        "id", "pin_id", "analysis_json", "mood", "style",
        "color_temperature", "composition", "saturation_level",
        "era_aesthetic", "status", "error_message", "model_used", "analyzed_at",
    }
    assert columns == expected


async def test_board_analyses_table_exists(db):
    """The board_analyses table should exist with expected columns."""
    cursor = await db.execute("PRAGMA table_info(board_analyses)")
    columns = {row[1] for row in await cursor.fetchall()}
    assert columns == {"id", "board_id", "analysis_json", "computed_at"}


async def test_indexes_created(db):
    """All required indexes should be present."""
    cursor = (
        await db.execute("SELECT name FROM sqlite_master WHERE type='index' AND name LIKE 'idx_%'")
    )
    indexes = {row[0] for row in await cursor.fetchall()}
    expected = {
        "idx_pins_board_id",
        "idx_pins_content_hash",
        "idx_pins_board_live",
        "idx_pins_source_pin",
        "idx_boards_source",
        "idx_sync_runs_board",
        "idx_pin_analyses_mood",
        "idx_pin_analyses_style",
        "idx_pin_analyses_color_temp",
        "idx_assets_board",
        "idx_assets_kind",
        "idx_assets_workflow",
        "idx_workflow_runs_preset",
        "idx_workflow_runs_status",
        "idx_locked_blocks_scope",
    }
    assert indexes == expected


async def test_init_db_idempotent(tmp_path):
    """Calling init_db twice on the same path should not error."""
    db_path = str(tmp_path / "test.sqlite")
    conn1 = await init_db(db_path)
    await conn1.close()
    conn2 = await init_db(db_path)
    try:
        cursor = await conn2.execute("SELECT count(*) FROM boards")
        row = await cursor.fetchone()
        assert row is not None
        assert row[0] == 0
    finally:
        await conn2.close()


async def test_foreign_key_cascade(db):
    """Deleting a board should cascade-delete its pins."""
    await db.execute(
        "INSERT INTO boards (url, scraped_at) VALUES (?, datetime('now'))",
        ("https://pinterest.com/test/board/",),
    )
    cursor = await db.execute("SELECT id FROM boards")
    board_id = (await cursor.fetchone())[0]

    await db.execute(
        "INSERT INTO pins (board_id, pin_url, image_url) VALUES (?, ?, ?)",
        (board_id, "https://pinterest.com/pin/1/", "https://i.pinimg.com/1.jpg"),
    )
    await db.commit()

    await db.execute("DELETE FROM boards WHERE id = ?", (board_id,))
    await db.commit()

    cursor = await db.execute("SELECT count(*) FROM pins")
    assert (await cursor.fetchone())[0] == 0



# ─── upsert_board tests ───


async def test_upsert_board_insert(db):
    """upsert_board should insert a new board and return its id."""
    board_id = await _seed_board(db)
    assert board_id is not None
    assert board_id > 0


async def test_upsert_board_update_on_conflict(db):
    """Upserting the same URL should update fields, not create a duplicate."""
    url = "https://www.pinterest.com/user/test-board/"
    await upsert_board(db, url, "Old Title", 5, "2024-01-01T00:00:00Z")
    await upsert_board(db, url, "New Title", 10, "2024-02-01T00:00:00Z")

    board = await get_board_by_url(db, url)
    assert board is not None
    assert board["title"] == "New Title"
    assert board["pin_count"] == 10

    # Verify only one row exists
    cursor = await db.execute("SELECT count(*) FROM boards WHERE url = ?", (url,))
    assert (await cursor.fetchone())[0] == 1


# ─── upsert_pin tests ───


async def test_upsert_pin_insert(db):
    """upsert_pin should insert a new pin and return its id."""
    board_id = await _seed_board(db)
    pin_id = await _seed_pin(db, board_id)
    assert pin_id is not None
    assert pin_id > 0


async def test_upsert_pin_update_on_conflict(db):
    """Upserting the same pin_url should update fields."""
    board_id = await _seed_board(db)
    pin_url = "https://www.pinterest.com/pin/999/"

    await upsert_pin(db, board_id, pin_url, "Old", None, "https://img.com/old.jpg")
    await upsert_pin(db, board_id, pin_url, "New", "desc", "https://img.com/new.jpg")

    pins = await get_pins_by_board(db, board_id)
    matching = [p for p in pins if p["pin_url"] == pin_url]
    assert len(matching) == 1
    assert matching[0]["title"] == "New"
    assert matching[0]["image_url"] == "https://img.com/new.jpg"


# ─── upsert_pin_analysis tests ───


async def test_upsert_pin_analysis_insert(db):
    """upsert_pin_analysis should insert a new analysis record."""
    board_id = await _seed_board(db)
    pin_id = await _seed_pin(db, board_id)

    analysis_id = await upsert_pin_analysis(
        db,
        pin_id=pin_id,
        analysis_json='{"mood": "serene"}',
        mood="serene",
        style="minimalist",
        color_temperature="warm",
        composition="rule of thirds",
        status="success",
        model_used="claude-sonnet-4-20250514",
        analyzed_at="2024-01-15T12:00:00Z",
    )
    assert analysis_id is not None
    assert analysis_id > 0


async def test_upsert_pin_analysis_update_on_conflict(db):
    """Re-analyzing a pin should update the existing analysis row."""
    board_id = await _seed_board(db)
    pin_id = await _seed_pin(db, board_id)

    await upsert_pin_analysis(db, pin_id, '{"mood": "serene"}', mood="serene", status="success")
    await upsert_pin_analysis(db, pin_id, '{"mood": "dramatic"}', mood="dramatic", status="success")

    analysis = await get_pin_analysis(db, pin_id)
    assert analysis is not None
    assert analysis["mood"] == "dramatic"

    # Only one row for this pin
    cursor = await db.execute("SELECT count(*) FROM pin_analyses WHERE pin_id = ?", (pin_id,))
    assert (await cursor.fetchone())[0] == 1


# ─── upsert_board_analysis tests ───


async def test_upsert_board_analysis_insert(db):
    """upsert_board_analysis should insert a new board analysis."""
    board_id = await _seed_board(db)
    analysis_json = json.dumps({"dominant_colors": ["#FF0000"], "primary_mood": "serene"})

    analysis_id = await upsert_board_analysis(db, board_id, analysis_json, "2024-01-15T12:00:00Z")
    assert analysis_id is not None
    assert analysis_id > 0


async def test_upsert_board_analysis_update_on_conflict(db):
    """Re-computing board analysis should update the existing row."""
    board_id = await _seed_board(db)

    await upsert_board_analysis(db, board_id, '{"v": 1}', "2024-01-01T00:00:00Z")
    await upsert_board_analysis(db, board_id, '{"v": 2}', "2024-02-01T00:00:00Z")

    result = await get_board_analysis(db, board_id)
    assert result is not None
    assert json.loads(result["analysis_json"]) == {"v": 2}
    assert result["computed_at"] == "2024-02-01T00:00:00Z"


# ─── get_board_by_url tests ───


async def test_get_board_by_url_found(db):
    """Should return the board dict when the URL exists."""
    await _seed_board(db)
    board = await get_board_by_url(db, "https://www.pinterest.com/user/test-board/")
    assert board is not None
    assert board["title"] == "Test Board"
    assert board["pin_count"] == 2


async def test_get_board_by_url_not_found(db):
    """Should return None for a URL that doesn't exist."""
    result = await get_board_by_url(db, "https://www.pinterest.com/nobody/nothing/")
    assert result is None


# ─── get_pins_by_board tests ───


async def test_get_pins_by_board_returns_pins(db):
    """Should return all pins for a given board."""
    board_id = await _seed_board(db)
    await _seed_pin(db, board_id, "https://www.pinterest.com/pin/1/")
    await _seed_pin(db, board_id, "https://www.pinterest.com/pin/2/")

    pins = await get_pins_by_board(db, board_id)
    assert len(pins) == 2
    urls = {p["pin_url"] for p in pins}
    assert "https://www.pinterest.com/pin/1/" in urls
    assert "https://www.pinterest.com/pin/2/" in urls


async def test_get_pins_by_board_empty(db):
    """Should return empty list for a board with no pins."""
    board_id = await _seed_board(db)
    pins = await get_pins_by_board(db, board_id)
    assert pins == []


# ─── get_unanalyzed_pins tests ───


async def test_get_unanalyzed_pins_all_unanalyzed(db):
    """Pins with no analysis record should be returned."""
    board_id = await _seed_board(db)
    await _seed_pin(db, board_id, "https://www.pinterest.com/pin/1/")
    await _seed_pin(db, board_id, "https://www.pinterest.com/pin/2/")

    unanalyzed = await get_unanalyzed_pins(db, board_id)
    assert len(unanalyzed) == 2


async def test_get_unanalyzed_pins_excludes_success(db):
    """Pins with status='success' should be excluded."""
    board_id = await _seed_board(db)
    pin_id_1 = await _seed_pin(db, board_id, "https://www.pinterest.com/pin/1/")
    await _seed_pin(db, board_id, "https://www.pinterest.com/pin/2/")

    # Mark pin 1 as successfully analyzed
    await upsert_pin_analysis(db, pin_id_1, '{"mood": "serene"}', status="success")

    unanalyzed = await get_unanalyzed_pins(db, board_id)
    assert len(unanalyzed) == 1
    assert unanalyzed[0]["pin_url"] == "https://www.pinterest.com/pin/2/"


async def test_get_unanalyzed_pins_includes_failed(db):
    """Pins with status='failed' should still be returned as unanalyzed."""
    board_id = await _seed_board(db)
    pin_id = await _seed_pin(db, board_id)

    await upsert_pin_analysis(db, pin_id, '{}', status="failed", error_message="API error")

    unanalyzed = await get_unanalyzed_pins(db, board_id)
    assert len(unanalyzed) == 1


# ─── get_pin_analysis tests ───


async def test_get_pin_analysis_found(db):
    """Should return the analysis dict when it exists."""
    board_id = await _seed_board(db)
    pin_id = await _seed_pin(db, board_id)
    await upsert_pin_analysis(
        db, pin_id, '{"mood": "dramatic"}',
        mood="dramatic", style="cinematic", status="success",
    )

    analysis = await get_pin_analysis(db, pin_id)
    assert analysis is not None
    assert analysis["mood"] == "dramatic"
    assert analysis["style"] == "cinematic"
    assert analysis["status"] == "success"


async def test_get_pin_analysis_not_found(db):
    """Should return None when no analysis exists for the pin."""
    board_id = await _seed_board(db)
    pin_id = await _seed_pin(db, board_id)

    result = await get_pin_analysis(db, pin_id)
    assert result is None


# ─── get_board_analysis tests ───


async def test_get_board_analysis_found(db):
    """Should return the board analysis dict when it exists."""
    board_id = await _seed_board(db)
    data = json.dumps({"primary_mood": "serene"})
    await upsert_board_analysis(db, board_id, data, "2024-01-15T12:00:00Z")

    result = await get_board_analysis(db, board_id)
    assert result is not None
    assert json.loads(result["analysis_json"]) == {"primary_mood": "serene"}


async def test_get_board_analysis_not_found(db):
    """Should return None when no board analysis exists."""
    board_id = await _seed_board(db)
    result = await get_board_analysis(db, board_id)
    assert result is None


# ─── search_pin_analyses tests ───


async def test_search_pin_analyses_by_mood(db):
    """Should find analyses matching mood."""
    board_id = await _seed_board(db)
    pin_id = await _seed_pin(db, board_id)
    await upsert_pin_analysis(
        db, pin_id, '{}',
        mood="serene", style="minimalist",
        composition="centered", era_aesthetic="contemporary",
        status="success",
    )

    results = await search_pin_analyses(db, "serene")
    assert len(results) == 1
    assert results[0]["mood"] == "serene"


async def test_search_pin_analyses_by_style(db):
    """Should find analyses matching style."""
    board_id = await _seed_board(db)
    pin_id = await _seed_pin(db, board_id)
    await upsert_pin_analysis(
        db, pin_id, '{}',
        mood="dramatic", style="brutalist architecture",
        status="success",
    )

    results = await search_pin_analyses(db, "brutalist")
    assert len(results) == 1


async def test_search_pin_analyses_no_match(db):
    """Should return empty list when nothing matches."""
    results = await search_pin_analyses(db, "nonexistent_style_xyz")
    assert results == []


async def test_search_pin_analyses_filtered_by_board(db):
    """Should filter results to a specific board when board_url is given."""
    board_id_1 = (
        await upsert_board(db, "https://pinterest.com/u/board1/", "B1", 1, "2024-01-01T00:00:00Z")
    )
    board_id_2 = (
        await upsert_board(db, "https://pinterest.com/u/board2/", "B2", 1, "2024-01-01T00:00:00Z")
    )

    pin_id_1 = await upsert_pin(db, board_id_1, "https://pinterest.com/pin/a/", None, None, "https://img/a.jpg")
    pin_id_2 = await upsert_pin(db, board_id_2, "https://pinterest.com/pin/b/", None, None, "https://img/b.jpg")

    await upsert_pin_analysis(db, pin_id_1, '{}', mood="serene", status="success")
    await upsert_pin_analysis(db, pin_id_2, '{}', mood="serene", status="success")

    # Without filter: both
    all_results = await search_pin_analyses(db, "serene")
    assert len(all_results) == 2

    # With filter: only board 1
    filtered = await search_pin_analyses(db, "serene", board_url="https://pinterest.com/u/board1/")
    assert len(filtered) == 1


# ─── list_all_boards tests ───


async def test_list_all_boards_empty(db):
    """Should return empty list when no boards exist."""
    boards = await list_all_boards(db)
    assert boards == []


async def test_list_all_boards_with_data(db):
    """Should return boards with pin counts and analysis status."""
    board_id = await _seed_board(db)
    pin_id = await _seed_pin(db, board_id, "https://www.pinterest.com/pin/1/")
    await _seed_pin(db, board_id, "https://www.pinterest.com/pin/2/")

    # Analyze one pin
    await upsert_pin_analysis(db, pin_id, '{}', mood="serene", status="success")

    # Add board analysis
    await upsert_board_analysis(db, board_id, '{}', "2024-01-15T12:00:00Z")

    boards = await list_all_boards(db)
    assert len(boards) == 1
    board = boards[0]
    assert board["total_pins"] == 2
    assert board["analyzed_pins"] == 1
    assert board["has_board_analysis"] == 1
