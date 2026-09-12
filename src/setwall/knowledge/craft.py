"""The craft corpus: what practitioners say about prompting, sound, agents, film.

Setwall moves pixels; it never describes an image in words. This module is
the one place words are the product — a searchable body of *how-to* craft
that an agent (or the owner) consults while writing a prompt, planning a
shot, or wiring a workflow. It is advisory. Nothing here is executed.

What is in it
-------------
* ``craft_transcripts`` — long-form source documents, one row per video or
  essay, each either ``kind='transcript'`` or ``kind='summary'`` and tagged
  with a topic (video prompting per model family, image prompting, audio
  and sound design, film grammar from working directors, agent and
  workflow patterns). No transcript seed ships with the repository: the
  table starts empty and search over it returns nothing until an operator
  supplies ``seed/transcripts.jsonl.gz`` (one JSON object per line with the
  ``normalize_doc`` keys). A missing seed file is not an error.
* ``craft_notes`` — 285 notes distilled from that source material under one
  rule: **guidance states a transferable principle; specifics live only in
  ``example_prompt``**. Each note carries a provider (``runway``, ``kling``,
  ``midjourney``, ``elevenlabs``, ``claude``, ``agent``, ``general`` ...), a
  category (camera, lighting, structure, style, motion, negative, audio,
  workflow, agent), the source video ids, and a confidence. 60 notes have
  provider ``director``: film-grammar principles (one camera move per shot,
  motivate the cut, light for the subject) that outrank any single model's
  prompt syntax — ``craft_brief`` puts them first whenever camera or
  structure is in play. Seed: ``seed/craft_recipes.json``.
* ``ai_directors`` — a roster of 27 AI-native directors (name, known_for,
  channels_or_links, video_ids) whose work the film-grammar topic draws on.
  Seed: ``seed/ai_directors.json``; served straight from the file.

How it relates to the knowledge schema
--------------------------------------
``docs/KNOWLEDGE_SCHEMA.md`` describes the *executable* plane: TOML recipes
with typed steps, emissions and destinations that ``export_selection`` and
the bridges perform on the user's behalf. Craft notes are a different plane
entirely — prompting craft an agent reads and paraphrases into its own
prompt. They have no emissions, no destinations, no steps, and no
validation beyond shape; a wrong note is a wrong sentence, not a broken
pipeline. Keep the two apart: a craft note never becomes a recipe step, a
recipe never cites a craft note as provenance.

Storage
-------
Tables live in the same SQLite file as everything else and are created
lazily on first tool use (the server lifespan is not this module's to
edit). Search uses an FTS5 external-content index with bm25 ranking when
the SQLite build has FTS5, and degrades to LIKE matching when it does not —
the detection is a real probe, not an assumption. Seeding is idempotent
(``INSERT OR IGNORE`` on ``external_id`` / ``(provider, technique)``).

Every tool below is read-only, free, and available to every account.
"""

from __future__ import annotations

import asyncio
import copy
import gzip
import json
import logging
import re
import sqlite3
import weakref
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..database import ensure_table_shape
from ..exceptions import SetwallError

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import aiosqlite

logger = logging.getLogger(__name__)

SEED_DIR = Path(__file__).parent / "seed"
TRANSCRIPT_SEED = SEED_DIR / "transcripts.jsonl.gz"
NOTES_SEED = SEED_DIR / "craft_recipes.json"
DIRECTORS_SEED = SEED_DIR / "ai_directors.json"

CATEGORIES: frozenset[str] = frozenset(
    {"camera", "lighting", "structure", "style", "motion", "negative", "audio", "workflow", "agent"}
)
DEFAULT_CATEGORY = "workflow"
DEFAULT_PROVIDER = "general"
DEFAULT_CONFIDENCE = 0.6
KINDS: tuple[str, ...] = ("transcript", "summary")
# Categories where film grammar outranks model syntax; craft_brief leads
# with director notes whenever one of these is requested.
DIRECTOR_FIRST_CATEGORIES: frozenset[str] = frozenset({"camera", "structure"})

_YOUTUBE_WATCH = "https://www.youtube.com/watch?v={id}"
_MAX_QUERY_TOKENS = 12
_MAX_LIKE_TOKENS = 6
_SNIPPET_TOKENS = 32  # FTS5 snippet budget (~220 chars of caption prose)
_SNIPPET_CHARS = 220
_BRIEF_MAX_CHARS = 2500
_BRIEF_GUIDANCE_CHARS = 220
_MAX_TRANSCRIPT_CHARS = 20_000

# ─── Schema ───

_TRANSCRIPTS_REQUIRED: set[str] = {
    "external_id",
    "url",
    "title",
    "channel",
    "published_at",
    "topic",
    "kind",
    "query",
    "text",
    "char_count",
    "ingested_at",
}
_NOTES_REQUIRED: set[str] = {
    "provider",
    "category",
    "technique",
    "guidance",
    "example_prompt",
    "source_video_ids_json",
    "confidence",
    "created_at",
}

_CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS craft_transcripts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    external_id TEXT UNIQUE NOT NULL,
    url TEXT NOT NULL DEFAULT '',
    title TEXT,
    channel TEXT,
    published_at TEXT,
    topic TEXT,
    kind TEXT NOT NULL DEFAULT 'transcript',
    query TEXT,
    text TEXT NOT NULL,
    char_count INTEGER NOT NULL DEFAULT 0,
    ingested_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_craft_transcripts_topic ON craft_transcripts(topic);

CREATE TABLE IF NOT EXISTS craft_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    provider TEXT NOT NULL,
    category TEXT NOT NULL,
    technique TEXT NOT NULL COLLATE NOCASE,
    guidance TEXT NOT NULL,
    example_prompt TEXT,
    source_video_ids_json TEXT NOT NULL DEFAULT '[]',
    confidence REAL NOT NULL DEFAULT 0.6,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(provider, technique)
);
CREATE INDEX IF NOT EXISTS idx_craft_notes_provider ON craft_notes(provider, category);
"""

# External-content FTS5 index; the triggers keep it in step with the base
# table so ingest code never touches it directly.
_CREATE_FTS_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS craft_transcripts_fts USING fts5(
    title, channel, topic, text,
    content='craft_transcripts', content_rowid='id',
    tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS craft_transcripts_ai AFTER INSERT ON craft_transcripts BEGIN
    INSERT INTO craft_transcripts_fts(rowid, title, channel, topic, text)
    VALUES (new.id, new.title, new.channel, new.topic, new.text);
END;
CREATE TRIGGER IF NOT EXISTS craft_transcripts_ad AFTER DELETE ON craft_transcripts BEGIN
    INSERT INTO craft_transcripts_fts(craft_transcripts_fts, rowid, title, channel, topic, text)
    VALUES ('delete', old.id, old.title, old.channel, old.topic, old.text);
END;
CREATE TRIGGER IF NOT EXISTS craft_transcripts_au AFTER UPDATE ON craft_transcripts BEGIN
    INSERT INTO craft_transcripts_fts(craft_transcripts_fts, rowid, title, channel, topic, text)
    VALUES ('delete', old.id, old.title, old.channel, old.topic, old.text);
    INSERT INTO craft_transcripts_fts(rowid, title, channel, topic, text)
    VALUES (new.id, new.title, new.channel, new.topic, new.text);
END;
"""

_DROP_FTS_SQL = """
DROP TRIGGER IF EXISTS craft_transcripts_ai;
DROP TRIGGER IF EXISTS craft_transcripts_ad;
DROP TRIGGER IF EXISTS craft_transcripts_au;
DROP TABLE IF EXISTS craft_transcripts_fts;
"""


@lru_cache(maxsize=1)
def fts_available() -> bool:
    """Probe the linked SQLite for FTS5 once per process.

    A real probe rather than a version check: distributions ship SQLite
    with and without the extension at the same version number.
    """
    try:
        conn = sqlite3.connect(":memory:")
        try:
            conn.execute("CREATE VIRTUAL TABLE _probe USING fts5(x)")
        finally:
            conn.close()
    except sqlite3.OperationalError as exc:
        logger.warning("FTS5 unavailable (%s); craft search will use LIKE", exc)
        return False
    return True


async def has_fts(db: aiosqlite.Connection) -> bool:
    """True when this database carries the FTS5 transcript index."""
    cursor = await db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'craft_transcripts_fts'"
    )
    return await cursor.fetchone() is not None


async def init_craft_schema(db: aiosqlite.Connection) -> None:
    """Create the craft tables (and the FTS5 index when the build has it).

    Both base tables go through ``ensure_table_shape`` first: a same-named
    table with an alien shape is archived, never silently reused. If the
    transcripts table was archived, a stale FTS index pointing at it is
    dropped so the rebuilt one is created against the fresh table.
    """
    archived = await ensure_table_shape(db, "craft_transcripts", _TRANSCRIPTS_REQUIRED)
    await ensure_table_shape(db, "craft_notes", _NOTES_REQUIRED)
    if archived is not None:
        await db.executescript(_DROP_FTS_SQL)
    await db.executescript(_CREATE_TABLES_SQL)

    if fts_available():
        existed = await has_fts(db)
        try:
            await db.executescript(_CREATE_FTS_SQL)
        except sqlite3.OperationalError as exc:  # pragma: no cover - probe said yes
            logger.warning("FTS5 index creation failed (%s); craft search will use LIKE", exc)
        else:
            if not existed:
                # A database populated by an FTS-less build now gains an
                # index; the rebuild command reads the content table.
                await db.execute(
                    "INSERT INTO craft_transcripts_fts(craft_transcripts_fts) VALUES ('rebuild')"
                )
    await db.commit()


# ─── Normalization ───


def normalize_doc(raw: dict[str, Any]) -> dict[str, Any]:
    """Coerce a raw transcript dict into the ``craft_transcripts`` row shape.

    Accepts the ingest shape (``video_id``/``text``) and rows exported
    from the table alike.

    Raises:
        SetwallError: If the id or text is missing, or ``kind`` is unknown.
    """
    external_id = str(raw.get("external_id") or raw.get("video_id") or "").strip()
    text = str(raw.get("text") or "").strip()
    if not external_id or not text:
        raise SetwallError("transcript needs an external_id/video_id and non-empty text")

    kind = str(raw.get("kind") or "transcript").lower().strip()
    if kind not in KINDS:
        raise SetwallError(f"kind must be one of {KINDS}, got {kind!r}")

    url = str(raw.get("url") or "").strip() or _YOUTUBE_WATCH.format(id=external_id)
    query = raw.get("query")
    return {
        "external_id": external_id,
        "url": url,
        "title": raw.get("title"),
        "channel": raw.get("channel"),
        "published_at": raw.get("published_at"),
        "topic": raw.get("topic"),
        "kind": kind,
        "query": str(query).strip() if query else None,
        "text": text,
        "char_count": len(text),
    }


def normalize_note(raw: dict[str, Any]) -> dict[str, Any]:
    """Coerce a distilled note dict into the ``craft_notes`` row shape.

    Provider is lowercased, unknown categories fall back to ``workflow``,
    confidence is clamped to [0, 1], technique is capped at 120 chars.

    Raises:
        SetwallError: If technique or guidance is missing.
    """
    technique = str(raw.get("technique") or "").strip()
    guidance = str(raw.get("guidance") or "").strip()
    if not technique or not guidance:
        raise SetwallError("craft note needs technique and guidance")
    category = str(raw.get("category") or DEFAULT_CATEGORY).lower().strip()
    if category not in CATEGORIES:
        category = DEFAULT_CATEGORY
    try:
        confidence = float(raw.get("confidence", DEFAULT_CONFIDENCE))
    except (TypeError, ValueError):
        confidence = DEFAULT_CONFIDENCE
    example = raw.get("example_prompt")
    example_prompt = str(example).strip() if example else ""
    return {
        "provider": str(raw.get("provider") or DEFAULT_PROVIDER).lower().strip(),
        "category": category,
        "technique": technique[:120],
        "guidance": guidance,
        "example_prompt": example_prompt or None,
        "source_video_ids": [str(v) for v in (raw.get("source_video_ids") or [])],
        "confidence": max(0.0, min(1.0, confidence)),
    }


# ─── Seed files ───


def iter_transcript_seed(path: Path | None = None) -> Iterator[dict[str, Any]]:
    """Yield raw transcript dicts from a ``.jsonl.gz`` (or plain ``.jsonl``) seed.

    The transcript seed is optional. With no file at ``path`` (default
    ``TRANSCRIPT_SEED``, read at call time) this yields nothing, and the
    transcript table simply stays empty.
    """
    path = TRANSCRIPT_SEED if path is None else path
    if not path.exists():
        logger.info("No craft transcript seed at %s; transcript search starts empty", path)
        return
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_note_seed(path: Path = NOTES_SEED) -> list[dict[str, Any]]:
    """Read the note seed: a JSON list or ``{"recipes": [...]}`` / ``{"notes": [...]}``."""
    if not path.exists():
        raise SetwallError(f"craft note seed not found: {path}")
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        data = data.get("notes", data.get("recipes", []))
    if not isinstance(data, list):
        raise SetwallError("craft note seed must be a JSON list")
    return [d for d in data if isinstance(d, dict)]


@lru_cache(maxsize=1)
def _load_directors() -> tuple[dict[str, Any], ...]:
    if not DIRECTORS_SEED.exists():
        raise SetwallError(f"AI directors seed not found: {DIRECTORS_SEED}")
    with DIRECTORS_SEED.open(encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        data = data.get("directors", [])
    if not isinstance(data, list):
        raise SetwallError("AI directors seed must be a JSON list")
    return tuple(
        {
            "name": str(d.get("name") or "").strip(),
            "known_for": str(d.get("known_for") or "").strip(),
            "channels_or_links": [str(c) for c in (d.get("channels_or_links") or [])],
            "video_ids": [str(v) for v in (d.get("video_ids") or [])],
        }
        for d in data
        if isinstance(d, dict) and d.get("name")
    )


def directors() -> list[dict[str, Any]]:
    """The AI-native directors roster, from the JSON seed (fresh copies)."""
    return [copy.deepcopy(d) for d in _load_directors()]


async def _count(db: aiosqlite.Connection, table: str) -> int:
    cursor = await db.execute(f"SELECT COUNT(*) FROM {table}")  # fixed table names only
    row = await cursor.fetchone()
    return int(row[0]) if row else 0


async def seed_if_empty(db: aiosqlite.Connection) -> dict[str, int]:
    """Load the shipped seeds into empty tables. Idempotent.

    A populated table is left alone (no file is even opened); an empty one
    is filled with ``INSERT OR IGNORE`` so a partial earlier load completes
    rather than duplicates.

    Returns:
        ``transcripts`` / ``notes``: rows inserted by this call;
        ``total_transcripts`` / ``total_notes``: rows now in the tables.
    """
    inserted_t = inserted_n = 0

    # Inserted counts come from the cursor, not ``total_changes``: the FTS
    # triggers write shadow tables and would inflate the count many times over.
    if await _count(db, "craft_transcripts") == 0:
        rows = [normalize_doc(raw) for raw in iter_transcript_seed()]
        cursor = await db.executemany(
            """INSERT OR IGNORE INTO craft_transcripts
               (external_id, url, title, channel, published_at, topic, kind, query,
                text, char_count)
               VALUES (:external_id, :url, :title, :channel, :published_at, :topic, :kind,
                       :query, :text, :char_count)""",
            rows,
        )
        await db.commit()
        inserted_t = max(0, int(cursor.rowcount))
        logger.info("Seeded %d craft transcripts from %s", inserted_t, TRANSCRIPT_SEED)

    if await _count(db, "craft_notes") == 0:
        notes = [normalize_note(raw) for raw in load_note_seed()]
        cursor = await db.executemany(
            """INSERT OR IGNORE INTO craft_notes
               (provider, category, technique, guidance, example_prompt,
                source_video_ids_json, confidence)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    n["provider"],
                    n["category"],
                    n["technique"],
                    n["guidance"],
                    n["example_prompt"],
                    json.dumps(n["source_video_ids"]),
                    n["confidence"],
                )
                for n in notes
            ],
        )
        await db.commit()
        inserted_n = max(0, int(cursor.rowcount))
        logger.info("Seeded %d craft notes from %s", inserted_n, NOTES_SEED)

    return {
        "transcripts": inserted_t,
        "notes": inserted_n,
        "total_transcripts": await _count(db, "craft_transcripts"),
        "total_notes": await _count(db, "craft_notes"),
    }


# ─── Search ───


def build_fts_query(query: str) -> str:
    """Turn free text into a recall-oriented FTS5 MATCH expression.

    Tokens are quoted (so punctuation and FTS operators in user input are
    inert) and OR-ed; bm25 then favours documents matching more of them.
    """
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", query or "")
    tokens = [t.replace('"', "") for t in tokens if len(t) > 1][:_MAX_QUERY_TOKENS]
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"' for t in tokens)


def _like_tokens(query: str) -> list[str]:
    return [t.lower() for t in re.findall(r"[A-Za-z0-9']+", query or "") if len(t) > 1][
        :_MAX_LIKE_TOKENS
    ]


def _like_snippet(text: str, tokens: Sequence[str], width: int = _SNIPPET_CHARS) -> str:
    """~``width`` chars around the first token that occurs in ``text``."""
    lowered = text.lower()
    idx = -1
    for tok in tokens:
        idx = lowered.find(tok)
        if idx >= 0:
            break
    if idx < 0:
        return text[:width].strip() + (" …" if len(text) > width else "")
    start = max(0, idx - width // 2)
    end = min(len(text), idx + width // 2)
    prefix = "… " if start > 0 else ""
    suffix = " …" if end < len(text) else ""
    return prefix + text[start:end].strip() + suffix


def _row_dict(row: Any) -> dict[str, Any]:
    return {key: row[key] for key in row.keys()}  # noqa: SIM118 - sqlite3.Row is not a dict


_HIT_COLUMNS = (
    "t.id, t.external_id, t.url, t.title, t.channel, t.published_at, t.topic, t.kind, t.char_count"
)


async def search_transcripts(
    db: aiosqlite.Connection,
    query: str,
    *,
    topic: str | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Ranked full-text search over the transcripts.

    Under FTS5: bm25 with title/channel/topic weighted above body text, and
    a snippet with ``[hit]`` markers. Under the LIKE fallback: documents
    ranked by how many query tokens they contain, snippet cut around the
    first token found. ``score`` is higher-is-better in both modes.
    """
    import aiosqlite as _aiosqlite

    limit = max(1, min(int(limit), 50))
    db.row_factory = _aiosqlite.Row
    topic = topic.strip() if topic else None

    if await has_fts(db):
        match = build_fts_query(query)
        if not match:
            return []
        params: list[Any] = [match]
        topic_sql = ""
        if topic:
            topic_sql = "AND t.topic = ?"
            params.append(topic)
        params.append(limit)
        cursor = await db.execute(
            f"""
            SELECT {_HIT_COLUMNS},
                   snippet(craft_transcripts_fts, -1, '[', ']', ' … ', {_SNIPPET_TOKENS})
                       AS snippet,
                   bm25(craft_transcripts_fts, 8.0, 3.0, 3.0, 1.0) AS score
            FROM craft_transcripts_fts
            JOIN craft_transcripts t ON t.id = craft_transcripts_fts.rowid
            WHERE craft_transcripts_fts MATCH ? {topic_sql}
            ORDER BY score
            LIMIT ?
            """,
            params,
        )
        hits = []
        for row in await cursor.fetchall():
            hit = _row_dict(row)
            hit["score"] = -float(hit["score"])
            hits.append(hit)
        return hits

    tokens = _like_tokens(query)
    if not tokens:
        return []
    score_sql = " + ".join("(lower(t.title) LIKE ?) + (lower(t.text) LIKE ?)" for _ in tokens)
    like_params: list[Any] = []
    for tok in tokens:
        like_params += [f"%{tok}%", f"%{tok}%"]
    topic_sql = ""
    if topic:
        topic_sql = "AND t.topic = ?"
        like_params.append(topic)
    like_params.append(limit)
    cursor = await db.execute(
        f"""
        SELECT {_HIT_COLUMNS}, t.text, ({score_sql}) AS score
        FROM craft_transcripts t
        WHERE score > 0 {topic_sql}
        ORDER BY score DESC, t.id
        LIMIT ?
        """,
        like_params,
    )
    hits = []
    for row in await cursor.fetchall():
        hit = _row_dict(row)
        text = hit.pop("text")
        hit["snippet"] = _like_snippet(text, tokens)
        hit["score"] = float(hit["score"])
        hits.append(hit)
    return hits


async def get_transcript(
    db: aiosqlite.Connection,
    transcript_id: int,
    *,
    offset: int = 0,
    max_chars: int = 6000,
) -> dict[str, Any] | None:
    """One transcript's metadata plus a window of its text, or ``None``.

    The window is ``text[offset:offset+max_chars]``; ``next_offset`` is set
    when more text follows so a caller can page through a 16k caption dump
    without pulling it all into context at once.
    """
    import aiosqlite as _aiosqlite

    db.row_factory = _aiosqlite.Row
    cursor = await db.execute("SELECT * FROM craft_transcripts WHERE id = ?", (int(transcript_id),))
    row = await cursor.fetchone()
    if row is None:
        return None
    record = _row_dict(row)
    text = record.pop("text")
    offset = max(0, min(int(offset), len(text)))
    max_chars = max(200, min(int(max_chars), _MAX_TRANSCRIPT_CHARS))
    end = min(len(text), offset + max_chars)
    record["text"] = text[offset:end]
    record["offset"] = offset
    record["next_offset"] = end if end < len(text) else None
    record["has_more"] = end < len(text)
    return record


# ─── Notes ───


def _note_from_row(row: Any) -> dict[str, Any]:
    note = _row_dict(row)
    try:
        note["source_video_ids"] = json.loads(note.pop("source_video_ids_json") or "[]")
    except (TypeError, ValueError):
        note["source_video_ids"] = []
    return note


async def _select_notes(
    db: aiosqlite.Connection,
    *,
    provider: str | None,
    categories: Sequence[str],
    query: str | None,
    limit: int,
) -> list[dict[str, Any]]:
    import aiosqlite as _aiosqlite

    db.row_factory = _aiosqlite.Row
    clauses: list[str] = []
    params: list[Any] = []
    if provider:
        clauses.append("provider = ?")
        params.append(provider.lower().strip())
    if categories:
        clauses.append(f"category IN ({', '.join('?' for _ in categories)})")
        params.extend(categories)
    if query and query.strip():
        needle = f"%{query.strip().lower()}%"
        clauses.append("(lower(technique) LIKE ? OR lower(guidance) LIKE ?)")
        params += [needle, needle]
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    cursor = await db.execute(
        f"""
        SELECT id, provider, category, technique, guidance, example_prompt,
               source_video_ids_json, confidence, created_at
        FROM craft_notes {where}
        ORDER BY confidence DESC, provider, technique
        LIMIT ?
        """,
        params,
    )
    return [_note_from_row(r) for r in await cursor.fetchall()]


async def list_notes(
    db: aiosqlite.Connection,
    *,
    provider: str | None = None,
    category: str | None = None,
    query: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Craft notes, highest confidence first.

    ``provider`` and ``category`` are exact (case-insensitive) filters;
    ``query`` is a substring match over technique and guidance.
    """
    limit = max(1, min(int(limit), 200))
    cats = [category.lower().strip()] if category and category.strip() else []
    return await _select_notes(
        db, provider=provider, categories=cats, query=query, limit=limit
    )


async def save_note(db: aiosqlite.Connection, note: dict[str, Any]) -> int:
    """Insert a normalized note; on a ``(provider, technique)`` collision
    return the existing row's id instead of duplicating it."""
    doc = normalize_note(note)
    cursor = await db.execute(
        """INSERT OR IGNORE INTO craft_notes
           (provider, category, technique, guidance, example_prompt,
            source_video_ids_json, confidence)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            doc["provider"],
            doc["category"],
            doc["technique"],
            doc["guidance"],
            doc["example_prompt"],
            json.dumps(doc["source_video_ids"]),
            doc["confidence"],
        ),
    )
    await db.commit()
    if cursor.rowcount and cursor.lastrowid:
        return int(cursor.lastrowid)
    cursor = await db.execute(
        "SELECT id FROM craft_notes WHERE provider = ? AND technique = ?",
        (doc["provider"], doc["technique"]),
    )
    row = await cursor.fetchone()
    if row is None:  # pragma: no cover - IGNORE fired, so the row exists
        raise SetwallError("craft note vanished between insert and lookup")
    return int(row[0])


# ─── Aggregates and the brief ───


async def craft_stats(db: aiosqlite.Connection) -> dict[str, Any]:
    """Counts by topic, kind, provider and category, plus the search mode."""
    import aiosqlite as _aiosqlite

    db.row_factory = _aiosqlite.Row
    cursor = await db.execute(
        "SELECT COUNT(*) AS n, COALESCE(SUM(char_count), 0) AS chars FROM craft_transcripts"
    )
    trow = await cursor.fetchone()
    cursor = await db.execute(
        "SELECT COALESCE(topic, '') AS topic, COUNT(*) AS n FROM craft_transcripts "
        "GROUP BY topic ORDER BY n DESC, topic"
    )
    by_topic = {r["topic"]: int(r["n"]) for r in await cursor.fetchall()}
    cursor = await db.execute(
        "SELECT kind, COUNT(*) AS n FROM craft_transcripts GROUP BY kind ORDER BY kind"
    )
    by_kind = {r["kind"]: int(r["n"]) for r in await cursor.fetchall()}
    cursor = await db.execute(
        "SELECT provider, COUNT(*) AS n FROM craft_notes "
        "GROUP BY provider ORDER BY n DESC, provider"
    )
    by_provider = {r["provider"]: int(r["n"]) for r in await cursor.fetchall()}
    cursor = await db.execute(
        "SELECT category, COUNT(*) AS n FROM craft_notes "
        "GROUP BY category ORDER BY n DESC, category"
    )
    by_category = {r["category"]: int(r["n"]) for r in await cursor.fetchall()}
    return {
        "transcripts": int(trow["n"]) if trow else 0,
        "transcript_chars": int(trow["chars"]) if trow else 0,
        "by_topic": by_topic,
        "by_kind": by_kind,
        "notes": sum(by_provider.values()),
        "by_provider": by_provider,
        "by_category": by_category,
        "directors": len(_load_directors()),
        "fts_enabled": await has_fts(db),
        "refs": await _refs_stats(db),
    }


async def _refs_stats(db: aiosqlite.Connection) -> dict[str, Any]:
    from . import craft_refs

    await craft_refs.ensure_refs_ready(db)
    return await craft_refs.refs_stats(db)


def _trim(text: str, width: int) -> str:
    text = " ".join(text.split())
    if len(text) <= width:
        return text
    cut = text[:width].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:") + " …"


def _brief_line(note: dict[str, Any]) -> str:
    return (
        f"- [{note['provider']}/{note['category']}] {note['technique']}: "
        f"{_trim(note['guidance'], _BRIEF_GUIDANCE_CHARS)}"
    )


async def craft_brief(
    db: aiosqlite.Connection,
    *,
    provider: str,
    categories: Sequence[str] = (),
    query: str | None = None,
    limit: int = 8,
    refs: bool = False,
) -> str:
    """A compact plain-text block of craft notes an agent prompt can paste.

    Lines read ``- [provider/category] technique: guidance``. When the
    requested categories include camera or structure, film-grammar notes
    (provider ``director``) come first — they outrank model syntax — and the
    named provider fills the rest. Guidance is trimmed per line and the
    whole block stays under ~2500 chars. Empty string when nothing matches.
    ``refs=True`` appends up to three "Reference films:" lines from the
    craft references (``craft_refs``) that match ``query``, inside the same
    budget — metadata a director can cite, never pixels.
    """
    provider = (provider or DEFAULT_PROVIDER).lower().strip()
    limit = max(1, min(int(limit), 20))
    cats = [c.lower().strip() for c in categories if c and c.strip()]
    cats = [c for c in cats if c in CATEGORIES]

    notes: list[dict[str, Any]] = []
    seen: set[int] = set()

    def take(batch: list[dict[str, Any]], budget: int) -> None:
        for note in batch:
            if budget <= 0:
                return
            if note["id"] in seen:
                continue
            seen.add(note["id"])
            notes.append(note)
            budget -= 1

    lead_director = provider != "director" and bool(DIRECTOR_FIRST_CATEGORIES & set(cats))
    if lead_director:
        director_cats = [c for c in cats if c in DIRECTOR_FIRST_CATEGORIES]
        share = max(1, limit // 2)
        take(
            await _select_notes(
                db, provider="director", categories=director_cats, query=query, limit=share
            ),
            share,
        )
    take(
        await _select_notes(db, provider=provider, categories=cats, query=query, limit=limit),
        limit - len(notes),
    )
    if lead_director and len(notes) < limit:
        # The provider had fewer notes than its share; let director fill.
        take(
            await _select_notes(
                db, provider="director", categories=cats, query=query, limit=limit
            ),
            limit - len(notes),
        )
    ref_lines: list[str] = []
    if refs and query:
        from . import craft_refs

        await craft_refs.ensure_refs_ready(db)
        matches = await craft_refs.search_refs(db, query, limit=3)
        ref_lines = craft_refs.brief_lines(matches, budget=_BRIEF_MAX_CHARS // 3)
    if not notes:
        return "\n".join(ref_lines) if ref_lines else ""

    header = f"Craft notes ({provider}"
    if cats:
        header += f"; {', '.join(cats)}"
    header += "):"
    lines = [header]
    total = len(header)
    reserve = sum(len(line) + 1 for line in ref_lines)
    for note in notes:
        line = _brief_line(note)
        if total + 1 + len(line) > _BRIEF_MAX_CHARS - reserve:
            break
        lines.append(line)
        total += 1 + len(line)
    lines.extend(ref_lines)
    return "\n".join(lines)


# ─── Lazy readiness ───
# The server lifespan is not this module's to edit, so the first tool call
# creates the tables and loads the seed. Keyed by the connection object
# (weakly — a closed connection's id can be reused by a fresh one) with a
# lock so concurrent first calls do not both seed.

_READY: weakref.WeakSet[Any] = weakref.WeakSet()
_READY_LOCK = asyncio.Lock()


async def ensure_ready(db: aiosqlite.Connection) -> dict[str, int] | None:
    """Create the schema and seed once per connection. Returns seed counts
    on the call that did the work, ``None`` afterwards."""
    if db in _READY:
        return None
    async with _READY_LOCK:
        if db in _READY:
            return None
        await init_craft_schema(db)
        counts = await seed_if_empty(db)
        _READY.add(db)
    return counts


# ─── MCP tools ───
# Registered at the bottom so the corpus API above stays importable on its
# own; importing this module (``from . import craft`` in __main__) is the
# whole wiring. Read-only, free, every account — auth is resolved for
# accounting parity with the rest of the surface, never gated.

from mcp.server.fastmcp import Context  # noqa: E402, TC002

from ..server import _error_response, _get_lifespan_context, mcp, resolve_cached  # noqa: E402


async def _open(ctx: Context) -> Any:  # type: ignore[type-arg]
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    await resolve_cached(ctx)
    await ensure_ready(db)
    return db


@mcp.tool()
async def search_craft(
    query: str,
    topic: str | None = None,
    limit: int = 10,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Search the craft corpus: source documents on AI video/image
    prompting, sound design, agentic workflows and film grammar.

    Ranked full-text search with a snippet around the hit; follow up with
    ``read_craft_transcript`` for the passage in context. ``topic`` narrows
    to one slug — see ``craft_stats`` for the ones present (e.g.
    ``film-grammar-directors``). The transcript table is empty unless the
    operator supplied a seed; reference films are searched either way.
    Advisory craft, not executable recipes.
    """
    try:
        db = await _open(ctx)
        hits = await search_transcripts(db, query, topic=topic, limit=limit)
        from . import craft_refs

        await craft_refs.ensure_refs_ready(db)
        refs = await craft_refs.search_refs(db, query, limit=5)
        return {
            "query": query,
            "topic": topic,
            "count": len(hits),
            "search_mode": "fts5" if await has_fts(db) else "like",
            "hits": hits,
            "refs": refs,
        }
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def read_craft_transcript(
    transcript_id: int,
    offset: int = 0,
    max_chars: int = 6000,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Read one transcript from the craft corpus, paged by character window.

    ``kind='transcript'`` rows are captions as supplied by the operator
    (often unpunctuated); ``kind='summary'`` rows are written summaries. Page with the
    returned ``next_offset`` until ``has_more`` is false.
    """
    try:
        db = await _open(ctx)
        record = await get_transcript(db, transcript_id, offset=offset, max_chars=max_chars)
        if record is None:
            return _error_response(SetwallError(f"No craft transcript with id {transcript_id}"))
        return record
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def craft_notes(
    provider: str | None = None,
    category: str | None = None,
    query: str | None = None,
    limit: int = 20,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Distilled prompting-craft notes, highest confidence first.

    Each note is a transferable principle (``guidance``) with specifics only
    in ``example_prompt``. Filter by ``provider`` (runway, kling, luma, wan,
    seedance, veo, sora, pika, hailuo, midjourney, flux, elevenlabs, suno,
    claude, agent, general — or ``director`` for film-grammar principles
    that apply to every model) and ``category`` (camera, lighting,
    structure, style, motion, negative, audio, workflow, agent). ``query``
    is a substring match over technique and guidance.
    """
    try:
        db = await _open(ctx)
        notes = await list_notes(
            db, provider=provider, category=category, query=query, limit=limit
        )
        return {
            "provider": provider,
            "category": category,
            "query": query,
            "count": len(notes),
            "notes": notes,
        }
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def ai_directors(
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """The roster of 27 AI-native directors the film-grammar corpus draws on:
    name, what they are known for, channels/links, and the corpus video ids
    featuring them (search those ids with ``search_craft``)."""
    try:
        await resolve_cached(ctx)
        roster = directors()
        return {"count": len(roster), "directors": roster}
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool(name="craft_stats")
async def craft_stats_tool(
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Shape of the craft corpus: transcript counts by topic and kind, note
    counts by provider and category, roster size, and whether search runs
    on FTS5 or the LIKE fallback."""
    try:
        db = await _open(ctx)
        return await craft_stats(db)
    except SetwallError as exc:
        return _error_response(exc)
