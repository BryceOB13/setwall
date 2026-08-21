"""Async SQLite database layer for setwall-mcp.

Provides schema initialization, WAL mode configuration, CRUD operations,
and the database connection lifecycle. All I/O uses aiosqlite for async
access.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import aiosqlite

from .exceptions import DatabaseError

logger = logging.getLogger(__name__)

DEFAULT_DATABASE_PATH = "./data/setwall.sqlite"

# ─── SQL Schema ───

_CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS boards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    url TEXT UNIQUE NOT NULL,
    title TEXT,
    pin_count INTEGER DEFAULT 0,
    scraped_at TEXT NOT NULL,
    analysis_status TEXT DEFAULT 'pending'
);

CREATE TABLE IF NOT EXISTS pins (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    board_id INTEGER NOT NULL REFERENCES boards(id) ON DELETE CASCADE,
    pin_url TEXT UNIQUE NOT NULL,
    title TEXT,
    description TEXT,
    image_url TEXT NOT NULL,
    local_image_path TEXT,
    content_hash TEXT,
    image_width INTEGER,
    image_height INTEGER,
    mime_type TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS pin_analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pin_id INTEGER UNIQUE NOT NULL REFERENCES pins(id) ON DELETE CASCADE,
    analysis_json TEXT NOT NULL,
    mood TEXT,
    style TEXT,
    color_temperature TEXT,
    composition TEXT,
    saturation_level TEXT,
    era_aesthetic TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    error_message TEXT,
    model_used TEXT,
    analyzed_at TEXT
);

CREATE TABLE IF NOT EXISTS board_analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    board_id INTEGER UNIQUE NOT NULL REFERENCES boards(id) ON DELETE CASCADE,
    analysis_json TEXT NOT NULL,
    computed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    local_path TEXT NOT NULL,
    mime_type TEXT,
    width INTEGER,
    height INTEGER,
    duration_seconds REAL,
    source_model TEXT,
    prompt TEXT,
    board_id INTEGER REFERENCES boards(id) ON DELETE SET NULL,
    pin_id INTEGER REFERENCES pins(id) ON DELETE SET NULL,
    parent_asset_id INTEGER REFERENCES assets(id) ON DELETE SET NULL,
    workflow_run_id INTEGER,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS workflow_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    preset TEXT NOT NULL,
    board_id INTEGER REFERENCES boards(id) ON DELETE SET NULL,
    inputs_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending',
    steps_json TEXT NOT NULL DEFAULT '[]',
    asset_ids_json TEXT NOT NULL DEFAULT '[]',
    error TEXT,
    started_at TEXT,
    finished_at TEXT
);

-- Columns are mirrored in _LOCKED_BLOCKS_REQUIRED below; keep in sync.
CREATE TABLE IF NOT EXISTS locked_blocks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_id TEXT NOT NULL DEFAULT '',
    project TEXT NOT NULL,
    block_type TEXT NOT NULL,
    name TEXT NOT NULL,
    version INTEGER NOT NULL,
    content TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    derived_from_json TEXT NOT NULL DEFAULT '[]',
    recipe_key TEXT,
    notes TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(owner_id, project, block_type, name, version)
);
"""

# Every column BlockStore writes or reads. The shape guard checks THIS set —
# a namesake table missing any of them gets archived, not silently reused.
# A guard listing fewer columns than the code touches recreates the exact
# trap ensure_table_shape exists to prevent (found by review 2026-08-30).
_LOCKED_BLOCKS_REQUIRED = {
    "owner_id",
    "project",
    "block_type",
    "name",
    "version",
    "content",
    "content_sha256",
    "derived_from_json",
    "recipe_key",
    "notes",
    "created_at",
}

# Columns added after the CREATE statements shipped; the init loop ALTERs any
# that are missing. Keep the CREATE and this table in step for new columns.
_ADDITIVE_COLUMNS: dict[str, dict[str, str]] = {
    "boards": {
        "owner_id": "TEXT",
        "source_type": "TEXT",
        "source_board_id": "TEXT",
        "source_signature": "TEXT",
        "source_modified_at": "TEXT",
        "last_synced_at": "TEXT",
        "sync_cursor": "TEXT",
        "privacy": "TEXT",
        "retention": "TEXT",
    },
    "pins": {"source_pin_id": "TEXT", "last_seen_at": "TEXT", "removed_at": "TEXT"},
    "workflow_runs": {"owner_id": "TEXT"},
    "assets": {"owner_id": "TEXT"},
}

_CREATE_SYNC_INDEXES_SQL = """
CREATE INDEX IF NOT EXISTS idx_pins_board_live ON pins(board_id, removed_at);
CREATE INDEX IF NOT EXISTS idx_pins_source_pin ON pins(board_id, source_pin_id);
CREATE INDEX IF NOT EXISTS idx_boards_source ON boards(source_type, source_board_id);
"""

# One row per reconciliation of a board against its source (sync.py). Its own
# table rather than workflow_runs: typed counters a status query aggregates
# without unpacking JSON, a board cascade, and usage_report's
# `preset LIKE 'agent:%'` filter never sees it.
_CREATE_SYNC_RUNS_SQL = """
CREATE TABLE IF NOT EXISTS sync_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    board_id INTEGER REFERENCES boards(id) ON DELETE CASCADE,
    board_url TEXT NOT NULL,
    owner_id TEXT,
    trigger TEXT NOT NULL,
    source TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    pins_added INTEGER NOT NULL DEFAULT 0,
    pins_removed INTEGER NOT NULL DEFAULT 0,
    pins_refetched INTEGER NOT NULL DEFAULT 0,
    pins_skipped_foreign INTEGER NOT NULL DEFAULT 0,
    embedded INTEGER NOT NULL DEFAULT 0,
    requests INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_sync_runs_board ON sync_runs(board_id, id);
"""

_SYNC_RUNS_REQUIRED = {
    "board_id", "board_url", "owner_id", "trigger", "source", "status", "pins_added",
    "pins_removed", "pins_refetched", "pins_skipped_foreign", "embedded", "requests",
    "error", "started_at", "finished_at",
}

_CREATE_INDEXES_SQL = """
CREATE INDEX IF NOT EXISTS idx_pins_board_id ON pins(board_id);
CREATE INDEX IF NOT EXISTS idx_pins_content_hash ON pins(content_hash);
CREATE INDEX IF NOT EXISTS idx_pin_analyses_mood ON pin_analyses(mood);
CREATE INDEX IF NOT EXISTS idx_pin_analyses_style ON pin_analyses(style);
CREATE INDEX IF NOT EXISTS idx_pin_analyses_color_temp ON pin_analyses(color_temperature);
CREATE INDEX IF NOT EXISTS idx_assets_kind ON assets(kind);
CREATE INDEX IF NOT EXISTS idx_assets_board ON assets(board_id);
CREATE INDEX IF NOT EXISTS idx_assets_workflow ON assets(workflow_run_id);
CREATE INDEX IF NOT EXISTS idx_workflow_runs_status ON workflow_runs(status);
CREATE INDEX IF NOT EXISTS idx_locked_blocks_scope
    ON locked_blocks(owner_id, project, block_type, name);
CREATE INDEX IF NOT EXISTS idx_workflow_runs_preset ON workflow_runs(preset);
"""


async def init_db(db_path: str | None = None) -> aiosqlite.Connection:
    """Initialize the SQLite database and return an open connection.

    Creates the database file and parent directories if they don't exist,
    enables WAL journal mode for better read concurrency, creates all
    required tables and indexes, and enables foreign key enforcement.

    Args:
        db_path: Path to the SQLite database file. Falls back to the
            ``DATABASE_PATH`` environment variable, then to
            ``./data/setwall.sqlite``.

    Returns:
        An open ``aiosqlite.Connection`` ready for use. The caller is
        responsible for closing it when done.
    """
    if db_path is None:
        db_path = os.environ.get("DATABASE_PATH", DEFAULT_DATABASE_PATH)

    # Ensure parent directory exists
    db_dir = Path(db_path).parent
    db_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Initializing database at %s", db_path)

    db = await aiosqlite.connect(db_path)

    # A concurrent holder of the write lock (another process, a backup tool)
    # otherwise turns startup into an immediate 'database is locked' crash;
    # five seconds of patience is degradation instead.
    await db.execute("PRAGMA busy_timeout=5000")

    # Enable WAL mode for better read concurrency
    await db.execute("PRAGMA journal_mode=WAL")
    logger.debug("WAL journal mode enabled")

    # Enable foreign key enforcement (off by default in SQLite)
    await db.execute("PRAGMA foreign_keys=ON")

    # The deleted backend left same-named tables with alien shapes behind, and
    # CREATE IF NOT EXISTS then no-ops onto them. Guard every table added
    # since that lesson before creating it.
    await ensure_table_shape(db, "locked_blocks", _LOCKED_BLOCKS_REQUIRED)

    # Create tables
    await db.executescript(_CREATE_TABLES_SQL)
    logger.debug("Tables created")

    # Create indexes
    await db.executescript(_CREATE_INDEXES_SQL)

    # Additive columns, so every existing database upgrades in place:
    #   owner_id      multi-account tenancy (NULL = the machine's owner)
    #   boards.source_* / last_synced_at / sync_cursor / privacy / retention
    #                 board sync (sync.py, 2026-09-02): where the board came
    #                 from, the last change signature seen, when it was last
    #                 reconciled against its source
    #   pins.source_pin_id / last_seen_at / removed_at
    #                 the board<->pin edge: a pin that left its board is
    #                 marked removed (vector and cached file kept), never deleted
    for table, columns in _ADDITIVE_COLUMNS.items():
        cursor = await db.execute(f"PRAGMA table_info({table})")
        have = {row[1] for row in await cursor.fetchall()}
        for column, ddl in columns.items():
            if column not in have:
                await db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")
                logger.info("%s.%s added", table, column)
    # Indexes on ALTER'd columns cannot ride _CREATE_INDEXES_SQL (it runs first).
    await db.executescript(_CREATE_SYNC_INDEXES_SQL)
    await ensure_table_shape(db, "sync_runs", _SYNC_RUNS_REQUIRED)
    await db.executescript(_CREATE_SYNC_RUNS_SQL)
    logger.debug("Indexes created")

    await db.commit()
    logger.info("Database initialized successfully")

    return db


def _row_to_dict(row: aiosqlite.Row) -> dict[str, Any]:
    """Convert an aiosqlite.Row to a plain dictionary.

    Args:
        row: A row returned from a query with row_factory set to
            ``aiosqlite.Row``.

    Returns:
        A dictionary mapping column names to values.
    """
    return dict(row)


# ─── Board CRUD ───


async def upsert_board(
    db: aiosqlite.Connection,
    url: str,
    title: str | None,
    pin_count: int,
    scraped_at: str,
    owner_id: str | None = None,
    *,
    source_type: str | None = None,
    source_board_id: str | None = None,
    privacy: str | None = None,
    retention: str | None = None,
) -> int:
    """Insert or update a board record.

    Uses ``ON CONFLICT(url)`` to update existing boards when the same URL
    is scraped again. The sync columns (``source_type``, ``source_board_id``,
    ``privacy``, ``retention``) are COALESCEd so a writer that does not know
    them never blanks a value another path set.

    Args:
        db: Open aiosqlite connection.
        url: The Pinterest board URL (unique key).
        title: Board title, if available.
        pin_count: Number of pins found on the board.
        scraped_at: ISO-8601 timestamp of when the board was scraped.

    Returns:
        The ``id`` of the inserted or updated board row.
    """
    cursor = await db.execute(
        """
        INSERT INTO boards (url, title, pin_count, scraped_at, owner_id,
                            source_type, source_board_id, privacy, retention)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(url) DO UPDATE SET
            title = excluded.title,
            pin_count = excluded.pin_count,
            scraped_at = excluded.scraped_at,
            owner_id = COALESCE(boards.owner_id, excluded.owner_id),
            source_type = COALESCE(excluded.source_type, boards.source_type),
            source_board_id = COALESCE(excluded.source_board_id, boards.source_board_id),
            privacy = COALESCE(excluded.privacy, boards.privacy),
            retention = COALESCE(excluded.retention, boards.retention)
        """,
        (url, title, pin_count, scraped_at, owner_id,
         source_type, source_board_id, privacy, retention),
    )
    await db.commit()
    # lastrowid is 0 on the ON CONFLICT DO UPDATE path, not the existing row's
    # id. Returning it means every re-scrape of a known board hands callers
    # board_id=0, and every upsert_pin against it then fails its foreign key --
    # so a board refresh silently stores nothing. Read the id back instead.
    board_id = cursor.lastrowid
    if not board_id:
        row = await (await db.execute("SELECT id FROM boards WHERE url = ?", (url,))).fetchone()
        if row is None:
            raise DatabaseError(f"Upserted board {url} but could not read its id back")
        board_id = row[0]
    logger.debug("Upserted board %s (id=%d)", url, board_id)
    return board_id


async def upsert_pin(
    db: aiosqlite.Connection,
    board_id: int,
    pin_url: str,
    title: str | None,
    description: str | None,
    image_url: str,
    local_image_path: str | None = None,
    content_hash: str | None = None,
    image_width: int | None = None,
    image_height: int | None = None,
    mime_type: str | None = None,
    *,
    source_pin_id: str | None = None,
    last_seen_at: str | None = None,
) -> int:
    """Insert or update a pin record.

    Uses ``ON CONFLICT(pin_url)`` to update existing pins when the same
    pin URL is encountered again. A re-seen pin is alive again: the conflict
    clears ``removed_at`` and keeps the sync columns it already had.

    Args:
        db: Open aiosqlite connection.
        board_id: Foreign key to the parent board.
        pin_url: The Pinterest pin URL (unique key).
        title: Pin title, if available.
        description: Pin description, if available.
        image_url: URL of the pin's image.
        local_image_path: Path to the locally cached image file.
        content_hash: SHA-256 hash of the image bytes.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        mime_type: MIME type of the image file.

    Returns:
        The ``id`` of the inserted or updated pin row.
    """
    cursor = await db.execute(
        """
        INSERT INTO pins (board_id, pin_url, title, description, image_url,
                          local_image_path, content_hash, image_width,
                          image_height, mime_type, source_pin_id, last_seen_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(pin_url) DO UPDATE SET
            board_id = excluded.board_id,
            title = excluded.title,
            description = excluded.description,
            image_url = excluded.image_url,
            local_image_path = excluded.local_image_path,
            content_hash = excluded.content_hash,
            image_width = excluded.image_width,
            image_height = excluded.image_height,
            mime_type = excluded.mime_type,
            source_pin_id = COALESCE(excluded.source_pin_id, pins.source_pin_id),
            last_seen_at = COALESCE(excluded.last_seen_at, pins.last_seen_at),
            removed_at = NULL
        """,
        (
            board_id,
            pin_url,
            title,
            description,
            image_url,
            local_image_path,
            content_hash,
            image_width,
            image_height,
            mime_type,
            source_pin_id,
            last_seen_at,
        ),
    )
    await db.commit()
    # Same ON CONFLICT DO UPDATE trap as upsert_board: lastrowid is 0 when the
    # pin already existed, so a re-scrape would hand callers a bogus pin id.
    pin_id = cursor.lastrowid
    if not pin_id:
        row = (
            await (await db.execute("SELECT id FROM pins WHERE pin_url = ?", (pin_url,))).fetchone()
        )
        if row is None:
            raise DatabaseError(f"Upserted pin {pin_url} but could not read its id back")
        pin_id = row[0]
    logger.debug("Upserted pin %s (id=%d)", pin_url, pin_id)
    return pin_id


# ─── Analysis CRUD ───


async def upsert_pin_analysis(
    db: aiosqlite.Connection,
    pin_id: int,
    analysis_json: str,
    mood: str | None = None,
    style: str | None = None,
    color_temperature: str | None = None,
    composition: str | None = None,
    saturation_level: str | None = None,
    era_aesthetic: str | None = None,
    status: str = "pending",
    error_message: str | None = None,
    model_used: str | None = None,
    analyzed_at: str | None = None,
) -> int:
    """Insert or update a pin analysis record.

    Uses ``ON CONFLICT(pin_id)`` to replace the analysis when a pin is
    re-analyzed.

    Args:
        db: Open aiosqlite connection.
        pin_id: Foreign key to the analyzed pin.
        analysis_json: Full analysis result serialized as JSON.
        mood: Primary emotional tone (indexed field).
        style: Artistic or photographic style (indexed field).
        color_temperature: Warm/cool/neutral/mixed (indexed field).
        composition: Compositional technique.
        saturation_level: Saturation classification.
        era_aesthetic: Time period or design era evoked.
        status: Analysis status (pending, success, failed).
        error_message: Error description if analysis failed.
        model_used: Claude model identifier used for analysis.
        analyzed_at: ISO-8601 timestamp of when analysis completed.

    Returns:
        The ``id`` of the inserted or updated pin_analyses row.
    """
    cursor = await db.execute(
        """
        INSERT INTO pin_analyses (pin_id, analysis_json, mood, style,
                                  color_temperature, composition,
                                  saturation_level, era_aesthetic,
                                  status, error_message, model_used,
                                  analyzed_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(pin_id) DO UPDATE SET
            analysis_json = excluded.analysis_json,
            mood = excluded.mood,
            style = excluded.style,
            color_temperature = excluded.color_temperature,
            composition = excluded.composition,
            saturation_level = excluded.saturation_level,
            era_aesthetic = excluded.era_aesthetic,
            status = excluded.status,
            error_message = excluded.error_message,
            model_used = excluded.model_used,
            analyzed_at = excluded.analyzed_at
        """,
        (
            pin_id,
            analysis_json,
            mood,
            style,
            color_temperature,
            composition,
            saturation_level,
            era_aesthetic,
            status,
            error_message,
            model_used,
            analyzed_at,
        ),
    )
    await db.commit()
    analysis_id = cursor.lastrowid
    logger.debug("Upserted pin analysis for pin_id=%d (id=%d)", pin_id, analysis_id)
    return analysis_id  # type: ignore[return-value]


async def upsert_board_analysis(
    db: aiosqlite.Connection,
    board_id: int,
    analysis_json: str,
    computed_at: str,
) -> int:
    """Insert or update a board-level aggregate analysis.

    Uses ``ON CONFLICT(board_id)`` to replace the analysis when a board
    is re-analyzed.

    Args:
        db: Open aiosqlite connection.
        board_id: Foreign key to the analyzed board.
        analysis_json: Full aggregate analysis serialized as JSON.
        computed_at: ISO-8601 timestamp of when the analysis was computed.

    Returns:
        The ``id`` of the inserted or updated board_analyses row.
    """
    cursor = await db.execute(
        """
        INSERT INTO board_analyses (board_id, analysis_json, computed_at)
        VALUES (?, ?, ?)
        ON CONFLICT(board_id) DO UPDATE SET
            analysis_json = excluded.analysis_json,
            computed_at = excluded.computed_at
        """,
        (board_id, analysis_json, computed_at),
    )
    await db.commit()
    analysis_id = cursor.lastrowid
    logger.debug(
        "Upserted board analysis for board_id=%d (id=%d)", board_id, analysis_id
    )
    return analysis_id  # type: ignore[return-value]


# ─── Query Functions ───


async def get_board_by_url(
    db: aiosqlite.Connection,
    url: str,
) -> dict[str, Any] | None:
    """Look up a board by its URL.

    Args:
        db: Open aiosqlite connection.
        url: The Pinterest board URL to search for.

    Returns:
        A dictionary of the board row, or ``None`` if not found.
    """
    db.row_factory = aiosqlite.Row
    cursor = await db.execute("SELECT * FROM boards WHERE url = ?", (url,))
    row = await cursor.fetchone()
    if row is None:
        return None
    return _row_to_dict(row)


async def get_pins_by_board(
    db: aiosqlite.Connection,
    board_id: int,
    *,
    include_removed: bool = False,
) -> list[dict[str, Any]]:
    """Retrieve the pins belonging to a board.

    Args:
        db: Open aiosqlite connection.
        board_id: The board's primary key.
        include_removed: Also return pins a sync marked as gone from the
            board (``removed_at`` set). Default: the live membership.

    Returns:
        A list of pin row dictionaries, ordered by creation time.
    """
    db.row_factory = aiosqlite.Row
    where = "" if include_removed else " AND removed_at IS NULL"
    cursor = await db.execute(
        f"SELECT * FROM pins WHERE board_id = ?{where} ORDER BY created_at",
        (board_id,),
    )
    rows = await cursor.fetchall()
    return [_row_to_dict(row) for row in rows]


async def get_unanalyzed_pins(
    db: aiosqlite.Connection,
    board_id: int,
) -> list[dict[str, Any]]:
    """Retrieve pins that don't have a successful analysis.

    Returns pins that either have no analysis record at all, or whose
    analysis status is not ``'success'``.

    Args:
        db: Open aiosqlite connection.
        board_id: The board's primary key.

    Returns:
        A list of pin row dictionaries needing analysis.
    """
    db.row_factory = aiosqlite.Row
    cursor = await db.execute(
        """
        SELECT p.* FROM pins p
        LEFT JOIN pin_analyses pa ON p.id = pa.pin_id
        WHERE p.board_id = ?
          AND (pa.id IS NULL OR pa.status != 'success')
        ORDER BY p.created_at
        """,
        (board_id,),
    )
    rows = await cursor.fetchall()
    return [_row_to_dict(row) for row in rows]


async def get_pin_analysis(
    db: aiosqlite.Connection,
    pin_id: int,
) -> dict[str, Any] | None:
    """Retrieve the analysis for a specific pin.

    Args:
        db: Open aiosqlite connection.
        pin_id: The pin's primary key.

    Returns:
        A dictionary of the pin_analyses row, or ``None`` if not found.
    """
    db.row_factory = aiosqlite.Row
    cursor = await db.execute(
        "SELECT * FROM pin_analyses WHERE pin_id = ?", (pin_id,)
    )
    row = await cursor.fetchone()
    if row is None:
        return None
    return _row_to_dict(row)


async def get_board_analysis(
    db: aiosqlite.Connection,
    board_id: int,
) -> dict[str, Any] | None:
    """Retrieve the aggregate analysis for a board.

    Args:
        db: Open aiosqlite connection.
        board_id: The board's primary key.

    Returns:
        A dictionary of the board_analyses row, or ``None`` if not found.
    """
    db.row_factory = aiosqlite.Row
    cursor = await db.execute(
        "SELECT * FROM board_analyses WHERE board_id = ?", (board_id,)
    )
    row = await cursor.fetchone()
    if row is None:
        return None
    return _row_to_dict(row)


async def search_pin_analyses(
    db: aiosqlite.Connection,
    query: str,
    board_url: str | None = None,
) -> list[dict[str, Any]]:
    """Search pin analyses by mood, style, composition, or era aesthetic.

    Performs a ``LIKE`` search across the indexed analysis fields. Optionally
    filters results to pins belonging to a specific board.

    Args:
        db: Open aiosqlite connection.
        query: Search term to match against mood, style, composition,
            and era_aesthetic fields.
        board_url: If provided, restrict results to pins from this board.

    Returns:
        A list of dictionaries containing pin and analysis data for
        each match.
    """
    db.row_factory = aiosqlite.Row
    like_pattern = f"%{query}%"

    if board_url is not None:
        cursor = await db.execute(
            """
            SELECT p.*, pa.analysis_json, pa.mood, pa.style,
                   pa.color_temperature, pa.composition,
                   pa.saturation_level, pa.era_aesthetic,
                   pa.status AS analysis_status,
                   pa.model_used, pa.analyzed_at
            FROM pins p
            JOIN pin_analyses pa ON p.id = pa.pin_id
            JOIN boards b ON p.board_id = b.id
            WHERE b.url = ?
              AND (pa.mood LIKE ?
                   OR pa.style LIKE ?
                   OR pa.composition LIKE ?
                   OR pa.era_aesthetic LIKE ?)
            ORDER BY p.created_at
            """,
            (board_url, like_pattern, like_pattern, like_pattern, like_pattern),
        )
    else:
        cursor = await db.execute(
            """
            SELECT p.*, pa.analysis_json, pa.mood, pa.style,
                   pa.color_temperature, pa.composition,
                   pa.saturation_level, pa.era_aesthetic,
                   pa.status AS analysis_status,
                   pa.model_used, pa.analyzed_at
            FROM pins p
            JOIN pin_analyses pa ON p.id = pa.pin_id
            WHERE pa.mood LIKE ?
               OR pa.style LIKE ?
               OR pa.composition LIKE ?
               OR pa.era_aesthetic LIKE ?
            ORDER BY p.created_at
            """,
            (like_pattern, like_pattern, like_pattern, like_pattern),
        )

    rows = await cursor.fetchall()
    return [_row_to_dict(row) for row in rows]


async def get_pin_by_url(
    db: aiosqlite.Connection,
    pin_url: str,
) -> dict[str, Any] | None:
    """Look up a single pin by its Pinterest pin URL."""
    db.row_factory = aiosqlite.Row
    cursor = await db.execute("SELECT * FROM pins WHERE pin_url = ?", (pin_url,))
    row = await cursor.fetchone()
    return _row_to_dict(row) if row else None


# ─── Asset / Workflow CRUD ───


async def insert_asset(
    db: aiosqlite.Connection,
    kind: str,
    local_path: str,
    mime_type: str | None = None,
    width: int | None = None,
    height: int | None = None,
    duration_seconds: float | None = None,
    source_model: str | None = None,
    prompt: str | None = None,
    board_id: int | None = None,
    pin_id: int | None = None,
    parent_asset_id: int | None = None,
    workflow_run_id: int | None = None,
    metadata_json: str = "{}",
    owner_id: str | None = None,
) -> int:
    """Insert a new generated asset row and return its id.

    ``owner_id`` is the tenancy column ``init_db`` adds; the byte-serving
    route (``serving.py``) scopes hosted reads on it, so every writer that
    knows its account should pass it.
    """
    cursor = await db.execute(
        """
        INSERT INTO assets (kind, local_path, mime_type, width, height,
                            duration_seconds, source_model, prompt,
                            board_id, pin_id, parent_asset_id,
                            workflow_run_id, metadata_json, owner_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            kind, local_path, mime_type, width, height, duration_seconds,
            source_model, prompt, board_id, pin_id,
            parent_asset_id, workflow_run_id, metadata_json, owner_id,
        ),
    )
    await db.commit()
    return cursor.lastrowid  # type: ignore[return-value]


async def get_asset(
    db: aiosqlite.Connection,
    asset_id: int,
) -> dict[str, Any] | None:
    """Look up an asset by id."""
    db.row_factory = aiosqlite.Row
    cursor = await db.execute("SELECT * FROM assets WHERE id = ?", (asset_id,))
    row = await cursor.fetchone()
    return _row_to_dict(row) if row else None


async def list_assets(
    db: aiosqlite.Connection,
    kind: str | None = None,
    board_id: int | None = None,
    workflow_run_id: int | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """List assets with optional filters."""
    db.row_factory = aiosqlite.Row
    clauses: list[str] = []
    params: list[Any] = []
    if kind is not None:
        clauses.append("kind = ?")
        params.append(kind)
    if board_id is not None:
        clauses.append("board_id = ?")
        params.append(board_id)
    if workflow_run_id is not None:
        clauses.append("workflow_run_id = ?")
        params.append(workflow_run_id)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    cursor = await db.execute(
        f"SELECT * FROM assets {where} ORDER BY created_at DESC LIMIT ?",
        tuple(params),
    )
    rows = await cursor.fetchall()
    return [_row_to_dict(row) for row in rows]


async def create_workflow_run(
    db: aiosqlite.Connection,
    preset: str,
    inputs_json: str,
    board_id: int | None,
    started_at: str,
) -> int:
    """Create a new workflow_runs row in running state and return its id."""
    cursor = await db.execute(
        """
        INSERT INTO workflow_runs (preset, board_id, inputs_json, status, started_at)
        VALUES (?, ?, ?, 'running', ?)
        """,
        (preset, board_id, inputs_json, started_at),
    )
    await db.commit()
    return cursor.lastrowid  # type: ignore[return-value]


async def update_workflow_run(
    db: aiosqlite.Connection,
    workflow_run_id: int,
    *,
    status: str | None = None,
    steps_json: str | None = None,
    asset_ids_json: str | None = None,
    error: str | None = None,
    finished_at: str | None = None,
) -> None:
    """Patch fields on a workflow_runs row."""
    sets: list[str] = []
    params: list[Any] = []
    for col, val in (
        ("status", status),
        ("steps_json", steps_json),
        ("asset_ids_json", asset_ids_json),
        ("error", error),
        ("finished_at", finished_at),
    ):
        if val is not None:
            sets.append(f"{col} = ?")
            params.append(val)
    if not sets:
        return
    params.append(workflow_run_id)
    await db.execute(
        f"UPDATE workflow_runs SET {', '.join(sets)} WHERE id = ?",
        tuple(params),
    )
    await db.commit()


async def get_workflow_run(
    db: aiosqlite.Connection,
    workflow_run_id: int,
) -> dict[str, Any] | None:
    """Look up a workflow run by id."""
    db.row_factory = aiosqlite.Row
    cursor = await db.execute(
        "SELECT * FROM workflow_runs WHERE id = ?", (workflow_run_id,)
    )
    row = await cursor.fetchone()
    return _row_to_dict(row) if row else None


async def list_workflow_runs(
    db: aiosqlite.Connection,
    preset: str | None = None,
    status: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """List workflow runs with optional filters."""
    db.row_factory = aiosqlite.Row
    clauses: list[str] = []
    params: list[Any] = []
    if preset is not None:
        clauses.append("preset = ?")
        params.append(preset)
    if status is not None:
        clauses.append("status = ?")
        params.append(status)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    cursor = await db.execute(
        f"SELECT * FROM workflow_runs {where} ORDER BY started_at DESC LIMIT ?",
        tuple(params),
    )
    rows = await cursor.fetchall()
    return [_row_to_dict(row) for row in rows]


async def list_all_boards(
    db: aiosqlite.Connection,
) -> list[dict[str, Any]]:
    """List all boards with their analysis status.

    Returns each board along with counts of total pins, analyzed pins,
    and whether a board-level analysis exists.

    Args:
        db: Open aiosqlite connection.

    Returns:
        A list of board summary dictionaries.
    """
    db.row_factory = aiosqlite.Row
    cursor = await db.execute(
        """
        SELECT b.*,
               COUNT(p.id) AS total_pins,
               COUNT(CASE WHEN pa.status = 'success' THEN 1 END)
                   AS analyzed_pins,
               CASE WHEN ba.id IS NOT NULL THEN 1 ELSE 0 END
                   AS has_board_analysis
        FROM boards b
        LEFT JOIN pins p ON b.id = p.board_id AND p.removed_at IS NULL
        LEFT JOIN pin_analyses pa ON p.id = pa.pin_id
        LEFT JOIN board_analyses ba ON b.id = ba.board_id
        GROUP BY b.id
        ORDER BY b.scraped_at DESC
        """
    )
    rows = await cursor.fetchall()
    return [_row_to_dict(row) for row in rows]

# ─── Board sync (sync.py) ───


async def mark_pins_seen(db: aiosqlite.Connection, pin_ids: list[int], at: str) -> None:
    if pin_ids:
        await db.executemany(
            "UPDATE pins SET last_seen_at = ?, removed_at = NULL WHERE id = ?",
            [(at, pid) for pid in pin_ids],
        )


async def mark_pins_removed(db: aiosqlite.Connection, pin_ids: list[int], at: str) -> None:
    """Drop the board<->pin edge; the row, its vector and its cached file stay."""
    if pin_ids:
        await db.executemany(
            "UPDATE pins SET removed_at = ? WHERE id = ? AND removed_at IS NULL",
            [(at, pid) for pid in pin_ids],
        )


async def update_board_sync(
    db: aiosqlite.Connection, board_id: int, **fields: Any
) -> None:
    """Set sync columns on a board (``pin_count``, ``source_signature``, ...)."""
    allowed = {
        "title", "pin_count", "source_type", "source_board_id", "source_signature",
        "source_modified_at", "last_synced_at", "sync_cursor", "privacy", "retention",
    }
    bad = set(fields) - allowed
    if bad:
        raise DatabaseError(f"Not a sync column: {', '.join(sorted(bad))}")
    if not fields:
        return
    sets = ", ".join(f"{k} = ?" for k in fields)
    await db.execute(f"UPDATE boards SET {sets} WHERE id = ?", (*fields.values(), board_id))


async def list_boards_for_sync(
    db: aiosqlite.Connection, *, include_hosted: bool = False, source_types: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Boards a scheduler pass reconciles: owner boards first, least recently synced first."""
    db.row_factory = aiosqlite.Row
    clauses = ["source_type IS NOT NULL"]
    params: list[Any] = []
    if source_types:
        clauses.append(f"source_type IN ({','.join('?' * len(source_types))})")
        params.extend(source_types)
    if not include_hosted:
        clauses.append("(owner_id IS NULL OR owner_id = 'local-owner')")
    cursor = await db.execute(
        f"SELECT * FROM boards WHERE {' AND '.join(clauses)} "
        "ORDER BY (owner_id IS NULL OR owner_id = 'local-owner') DESC, "
        "COALESCE(last_synced_at, scraped_at) ASC",
        params,
    )
    return [_row_to_dict(r) for r in await cursor.fetchall()]


async def record_sync_run(
    db: aiosqlite.Connection, *, board_id: int | None, board_url: str, owner_id: str | None,
    trigger: str, source: str, started_at: str,
) -> int:
    cursor = await db.execute(
        "INSERT INTO sync_runs (board_id, board_url, owner_id, trigger, source, started_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (board_id, board_url, owner_id, trigger, source, started_at),
    )
    await db.commit()
    return int(cursor.lastrowid or 0)


async def finish_sync_run(db: aiosqlite.Connection, run_id: int, **fields: Any) -> None:
    allowed = {
        "status", "pins_added", "pins_removed", "pins_refetched", "pins_skipped_foreign",
        "embedded", "requests", "error", "finished_at",
    }
    bad = set(fields) - allowed
    if bad:
        raise DatabaseError(f"Not a sync_runs column: {', '.join(sorted(bad))}")
    if not fields:
        return
    sets = ", ".join(f"{k} = ?" for k in fields)
    await db.execute(f"UPDATE sync_runs SET {sets} WHERE id = ?", (*fields.values(), run_id))
    await db.commit()


async def list_sync_runs(
    db: aiosqlite.Connection, *, board_id: int | None = None, owner_id: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    db.row_factory = aiosqlite.Row
    clauses: list[str] = []
    params: list[Any] = []
    if board_id is not None:
        clauses.append("board_id = ?")
        params.append(board_id)
    if owner_id is not None:
        clauses.append("owner_id = ?")
        params.append(owner_id)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    cursor = await db.execute(
        f"SELECT * FROM sync_runs {where} ORDER BY id DESC LIMIT ?", params
    )
    return [_row_to_dict(r) for r in await cursor.fetchall()]


async def ensure_table_shape(
    db: aiosqlite.Connection, table: str, required: set[str]
) -> str | None:
    """Move a same-named table aside when its columns are not ours.

    ``CREATE TABLE IF NOT EXISTS`` silently does nothing when a table of that
    name already exists, even with a completely different shape — so a database
    carrying tables from an earlier version of this project accepts the create
    and then fails on every insert. This repo has exactly that history: the
    deleted backend left ``pin_embeddings`` and ``projects`` behind.

    Rather than dropping data we did not write, the old table is renamed with a
    ``_legacy`` suffix and left in place.

    Args:
        db: Open connection.
        table: Table we are about to create.
        required: Columns our code depends on.

    Returns:
        The archive name if a rename happened, else None.
    """
    cursor = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name = ?", (table,)
    )
    if await cursor.fetchone() is None:
        return None

    cursor = await db.execute(f"PRAGMA table_info({table})")
    existing = {row[1] for row in await cursor.fetchall()}
    if required <= existing:
        return None

    archive = f"{table}_legacy"
    suffix = 1
    while True:
        cursor = await db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name = ?", (archive,)
        )
        if await cursor.fetchone() is None:
            break
        suffix += 1
        archive = f"{table}_legacy{suffix}"

    await db.execute(f"ALTER TABLE {table} RENAME TO {archive}")
    await db.commit()
    logger.warning(
        "Table %r existed with an incompatible shape (missing %s) and was renamed to "
        "%r. Its data is preserved but unused.",
        table, ", ".join(sorted(required - existing)), archive,
    )
    return archive
