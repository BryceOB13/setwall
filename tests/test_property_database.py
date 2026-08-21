"""Property-based tests for database upsert idempotence.

Feature: setwall-mcp, Property 4: Database upsert idempotence

**Validates: Requirements 5.2**

For any board and its pins, upserting the same board data twice should result
in exactly the same database state as upserting it once (no duplicate rows,
same field values).
"""

from __future__ import annotations

import json

import aiosqlite
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from setwall.database import (
    init_db,
    upsert_board,
    upsert_board_analysis,
    upsert_pin,
    upsert_pin_analysis,
)

# ─── Strategies ───

# Board URLs: unique Pinterest-style URLs
board_url_st = st.from_regex(
    r"\Ahttps://www\.pinterest\.com/user[0-9]{1,4}/board-[0-9]{1,4}/\Z",
    fullmatch=True,
)

# Timestamps in ISO-8601 format
timestamp_st = st.from_regex(
    r"\A2024-0[1-9]-[012][0-9]T[01][0-9]:[0-5][0-9]:[0-5][0-9]Z\Z",
    fullmatch=True,
)

# Board titles
board_title_st = st.one_of(st.none(), st.text(min_size=1, max_size=50).filter(str.strip))

# Pin count
pin_count_st = st.integers(min_value=0, max_value=500)

# Pin URLs: unique Pinterest-style pin URLs
pin_url_st = st.from_regex(
    r"\Ahttps://www\.pinterest\.com/pin/[0-9]{6,12}/\Z",
    fullmatch=True,
)

# Image URLs
image_url_st = st.from_regex(
    r"\Ahttps://i\.pinimg\.com/originals/[a-f0-9]{6}\.jpg\Z",
    fullmatch=True,
)

# Optional text fields for pins
optional_text_st = st.one_of(st.none(), st.text(min_size=1, max_size=100).filter(str.strip))

# Content hash (SHA-256 hex)
content_hash_st = st.one_of(
    st.none(),
    st.from_regex(r"\A[a-f0-9]{64}\Z", fullmatch=True),
)

# Image dimensions
dimension_st = st.one_of(st.none(), st.integers(min_value=1, max_value=4096))

# MIME types
mime_type_st = st.one_of(st.none(), st.sampled_from(["image/jpeg", "image/png", "image/webp"]))

# Analysis JSON
analysis_json_st = st.fixed_dictionaries({
    "mood": st.sampled_from(["serene", "dramatic", "energetic", "playful"]),
    "style": st.text(min_size=1, max_size=30).filter(str.strip),
}).map(json.dumps)

# Mood/style/composition for indexed fields
mood_st = st.sampled_from(["serene", "dramatic", "energetic", "playful", "mysterious"])
style_st = st.text(min_size=1, max_size=30).filter(str.strip)
color_temp_st = st.sampled_from(["warm", "cool", "neutral", "mixed"])
composition_st = st.text(min_size=1, max_size=40).filter(str.strip)
saturation_st = st.sampled_from(["desaturated", "natural", "vibrant", "hyper-saturated"])
era_st = st.text(min_size=1, max_size=30).filter(str.strip)
analysis_status_st = st.sampled_from(["pending", "success", "failed"])
model_used_st = st.one_of(st.none(), st.just("claude-sonnet-4-20250514"))

# Composite strategy for a pin record
pin_data_st = st.fixed_dictionaries({
    "pin_url": pin_url_st,
    "title": optional_text_st,
    "description": optional_text_st,
    "image_url": image_url_st,
    "local_image_path": optional_text_st,
    "content_hash": content_hash_st,
    "image_width": dimension_st,
    "image_height": dimension_st,
    "mime_type": mime_type_st,
})

# Composite strategy for a pin analysis record
pin_analysis_data_st = st.fixed_dictionaries({
    "analysis_json": analysis_json_st,
    "mood": st.one_of(st.none(), mood_st),
    "style": st.one_of(st.none(), style_st),
    "color_temperature": st.one_of(st.none(), color_temp_st),
    "composition": st.one_of(st.none(), composition_st),
    "saturation_level": st.one_of(st.none(), saturation_st),
    "era_aesthetic": st.one_of(st.none(), era_st),
    "status": analysis_status_st,
    "error_message": optional_text_st,
    "model_used": model_used_st,
    "analyzed_at": st.one_of(st.none(), timestamp_st),
})


# ─── Helpers ───


async def _snapshot_table(db: aiosqlite.Connection, table: str) -> list[dict]:
    """Take a snapshot of all rows in a table as sorted list of dicts."""
    db.row_factory = aiosqlite.Row
    cursor = await db.execute(f"SELECT * FROM {table} ORDER BY id")
    rows = await cursor.fetchall()
    return [dict(row) for row in rows]


async def _count_rows(db: aiosqlite.Connection, table: str) -> int:
    """Count rows in a table."""
    cursor = await db.execute(f"SELECT count(*) FROM {table}")
    row = await cursor.fetchone()
    assert row is not None
    return row[0]


async def _fresh_db() -> aiosqlite.Connection:
    """Create a fresh in-memory database for each hypothesis example."""
    return await init_db(":memory:")


# ─── Property Tests ───


class TestDatabaseUpsertIdempotence:
    """Property 4: Database upsert idempotence.

    **Validates: Requirements 5.2**

    For any board and its pins, upserting the same board data twice should
    result in exactly the same database state as upserting it once (no
    duplicate rows, same field values).
    """

    @given(
        url=board_url_st,
        title=board_title_st,
        pin_count=pin_count_st,
        scraped_at=timestamp_st,
    )
    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    async def test_board_upsert_idempotent(
        self, url: str, title: str | None, pin_count: int, scraped_at: str
    ) -> None:
        """Upserting the same board twice produces identical state to upserting once."""
        db = await _fresh_db()
        try:
            # First upsert
            await upsert_board(db, url, title, pin_count, scraped_at)
            snapshot_after_first = await _snapshot_table(db, "boards")
            count_after_first = await _count_rows(db, "boards")

            # Second upsert with identical data
            await upsert_board(db, url, title, pin_count, scraped_at)
            snapshot_after_second = await _snapshot_table(db, "boards")
            count_after_second = await _count_rows(db, "boards")

            # No duplicate rows
            assert count_after_first == count_after_second, (
                f"Board row count changed: {count_after_first} -> {count_after_second}"
            )

            # Same field values
            for row1, row2 in zip(snapshot_after_first, snapshot_after_second, strict=True):
                for key in row1:
                    assert row1[key] == row2[key], (
                        f"Board field '{key}' changed: {row1[key]!r} -> {row2[key]!r}"
                    )
        finally:
            await db.close()

    @given(pin_data=pin_data_st)
    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    async def test_pin_upsert_idempotent(self, pin_data: dict) -> None:
        """Upserting the same pin twice produces identical state to upserting once."""
        db = await _fresh_db()
        try:
            # Seed a board first
            board_id = await upsert_board(
                db,
                url="https://www.pinterest.com/testuser/testboard/",
                title="Test Board",
                pin_count=1,
                scraped_at="2024-01-15T10:00:00Z",
            )

            # First upsert
            await upsert_pin(db, board_id, **pin_data)
            snapshot_after_first = await _snapshot_table(db, "pins")
            count_after_first = await _count_rows(db, "pins")

            # Second upsert with identical data
            await upsert_pin(db, board_id, **pin_data)
            snapshot_after_second = await _snapshot_table(db, "pins")
            count_after_second = await _count_rows(db, "pins")

            # No duplicate rows
            assert count_after_first == count_after_second, (
                f"Pin row count changed: {count_after_first} -> {count_after_second}"
            )

            # Same field values
            for row1, row2 in zip(snapshot_after_first, snapshot_after_second, strict=True):
                for key in row1:
                    assert row1[key] == row2[key], (
                        f"Pin field '{key}' changed: {row1[key]!r} -> {row2[key]!r}"
                    )
        finally:
            await db.close()

    @given(analysis_data=pin_analysis_data_st)
    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    async def test_pin_analysis_upsert_idempotent(self, analysis_data: dict) -> None:
        """Upserting the same pin analysis twice produces identical state."""
        db = await _fresh_db()
        try:
            # Seed board + pin
            board_id = await upsert_board(
                db,
                url="https://www.pinterest.com/testuser/testboard/",
                title="Test Board",
                pin_count=1,
                scraped_at="2024-01-15T10:00:00Z",
            )
            pin_id = await upsert_pin(
                db,
                board_id=board_id,
                pin_url="https://www.pinterest.com/pin/999999/",
                title="Test Pin",
                description=None,
                image_url="https://i.pinimg.com/originals/test.jpg",
            )

            # First upsert
            await upsert_pin_analysis(db, pin_id, **analysis_data)
            snapshot_after_first = await _snapshot_table(db, "pin_analyses")
            count_after_first = await _count_rows(db, "pin_analyses")

            # Second upsert with identical data
            await upsert_pin_analysis(db, pin_id, **analysis_data)
            snapshot_after_second = await _snapshot_table(db, "pin_analyses")
            count_after_second = await _count_rows(db, "pin_analyses")

            # No duplicate rows
            assert count_after_first == count_after_second, (
                f"Pin analysis row count changed: {count_after_first} -> {count_after_second}"
            )

            # Same field values
            for row1, row2 in zip(snapshot_after_first, snapshot_after_second, strict=True):
                for key in row1:
                    assert row1[key] == row2[key], (
                        f"Pin analysis field '{key}' changed: {row1[key]!r} -> {row2[key]!r}"
                    )
        finally:
            await db.close()

    @given(
        analysis_json=analysis_json_st,
        computed_at=timestamp_st,
    )
    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    async def test_board_analysis_upsert_idempotent(
        self, analysis_json: str, computed_at: str
    ) -> None:
        """Upserting the same board analysis twice produces identical state."""
        db = await _fresh_db()
        try:
            # Seed a board
            board_id = await upsert_board(
                db,
                url="https://www.pinterest.com/testuser/testboard/",
                title="Test Board",
                pin_count=1,
                scraped_at="2024-01-15T10:00:00Z",
            )

            # First upsert
            await upsert_board_analysis(db, board_id, analysis_json, computed_at)
            snapshot_after_first = await _snapshot_table(db, "board_analyses")
            count_after_first = await _count_rows(db, "board_analyses")

            # Second upsert with identical data
            await upsert_board_analysis(db, board_id, analysis_json, computed_at)
            snapshot_after_second = await _snapshot_table(db, "board_analyses")
            count_after_second = await _count_rows(db, "board_analyses")

            # No duplicate rows
            assert count_after_first == count_after_second, (
                f"Board analysis row count changed: {count_after_first} -> {count_after_second}"
            )

            # Same field values
            for row1, row2 in zip(snapshot_after_first, snapshot_after_second, strict=True):
                for key in row1:
                    assert row1[key] == row2[key], (
                        f"Board analysis field '{key}' changed: {row1[key]!r} -> {row2[key]!r}"
                    )
        finally:
            await db.close()

    @given(
        board_title=board_title_st,
        pin_count=pin_count_st,
        scraped_at=timestamp_st,
        pins=st.lists(pin_data_st, min_size=1, max_size=5, unique_by=lambda p: p["pin_url"]),
    )
    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    async def test_full_board_with_pins_upsert_idempotent(
        self, board_title: str | None, pin_count: int, scraped_at: str, pins: list[dict]
    ) -> None:
        """Upserting a full board with multiple pins twice produces identical state."""
        db = await _fresh_db()
        try:
            board_url = "https://www.pinterest.com/testuser/fullboard/"

            # First pass: upsert board + all pins
            board_id = await upsert_board(db, board_url, board_title, pin_count, scraped_at)
            for pin_data in pins:
                await upsert_pin(db, board_id, **pin_data)

            boards_snap_1 = await _snapshot_table(db, "boards")
            pins_snap_1 = await _snapshot_table(db, "pins")
            board_count_1 = await _count_rows(db, "boards")
            pin_count_1 = await _count_rows(db, "pins")

            # Second pass: upsert same board + same pins
            # Note: we reuse board_id from the first pass because SQLite's
            # lastrowid returns 0 on ON CONFLICT UPDATE (no new row inserted).
            # In real usage the caller already has the board_id from the first
            # upsert or from a get_board_by_url lookup.
            await upsert_board(db, board_url, board_title, pin_count, scraped_at)
            for pin_data in pins:
                await upsert_pin(db, board_id, **pin_data)

            boards_snap_2 = await _snapshot_table(db, "boards")
            pins_snap_2 = await _snapshot_table(db, "pins")
            board_count_2 = await _count_rows(db, "boards")
            pin_count_2 = await _count_rows(db, "pins")

            # No duplicate rows
            assert board_count_1 == board_count_2
            assert pin_count_1 == pin_count_2

            # Same field values for boards
            for row1, row2 in zip(boards_snap_1, boards_snap_2, strict=True):
                for key in row1:
                    assert row1[key] == row2[key], (
                        f"Board field '{key}' changed: {row1[key]!r} -> {row2[key]!r}"
                    )

            # Same field values for pins
            for row1, row2 in zip(pins_snap_1, pins_snap_2, strict=True):
                for key in row1:
                    assert row1[key] == row2[key], (
                        f"Pin field '{key}' changed: {row1[key]!r} -> {row2[key]!r}"
                    )
        finally:
            await db.close()
