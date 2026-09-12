"""Craft references: films, techniques and campaigns as *metadata*, not pixels.

The craft corpus (``craft.py``) holds what practitioners say — transcripts and
principle-level notes. What it lacked was the thing a director actually
points at: *that* shot, *that* technique, *that* short. The sites that
catalogue those (Directors' Library, Eyecandy, Shortverse, Short of the Week)
are indexes of other people's films, so their pixels are never fetched —
only the record: title, creators, techniques, format, a thumbnail URL and an
embed URL a UI can show. Every row links back to where it came from.

Two invariants:

* **Metadata only.** Nothing from these sources is downloaded into the image
  cache or embedded; ``select_references`` never sees them. A reference film
  is advice a brief can cite, not a reference image a model can be fed.
* **Polite, bounded egress.** Fetching runs on the server (owner-only tool),
  honours robots.txt and crawl-delay, and stops at a page budget per run
  (``_polite.py``). Search over what was fetched is free for every account.

Eyecandy's technique taxonomy lands here as ``kind="technique"`` rows rather
than as craft notes: notes are principle-level by invariant, a technique
row is a catalogue entry.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sqlite3
import weakref
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from ..database import ensure_table_shape
from ..exceptions import SetwallError
from .craft import _row_dict, build_fts_query, fts_available

if TYPE_CHECKING:
    from collections.abc import Sequence

    import aiosqlite

logger = logging.getLogger(__name__)

KINDS = ("film", "technique", "campaign", "cover", "director")
_MAX_BRIEF_REFS = 3
_BRIEF_LINE_CHARS = 200

_REQUIRED: set[str] = {
    "source", "source_ref", "url", "title", "kind", "creators_json", "techniques_json",
    "format", "aspect_ratio", "year", "country", "runtime_s", "synopsis", "thumbnail_url",
    "embed_url", "tags_json", "fetched_at", "owner_id",
}

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS craft_refs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    source_ref TEXT NOT NULL UNIQUE,
    url TEXT,
    title TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'film',
    creators_json TEXT NOT NULL DEFAULT '{}',
    techniques_json TEXT NOT NULL DEFAULT '[]',
    format TEXT,
    aspect_ratio TEXT,
    year INTEGER,
    country TEXT,
    runtime_s INTEGER,
    synopsis TEXT,
    thumbnail_url TEXT,
    embed_url TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    fetched_at TEXT NOT NULL DEFAULT (datetime('now')),
    owner_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_craft_refs_source ON craft_refs(source, kind);
"""

_CREATE_FTS_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS craft_refs_fts USING fts5(
    title, synopsis, creators_json, techniques_json, tags_json,
    content='craft_refs', content_rowid='id',
    tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS craft_refs_ai AFTER INSERT ON craft_refs BEGIN
    INSERT INTO craft_refs_fts(rowid, title, synopsis, creators_json, techniques_json, tags_json)
    VALUES (new.id, new.title, new.synopsis, new.creators_json, new.techniques_json,
            new.tags_json);
END;
CREATE TRIGGER IF NOT EXISTS craft_refs_ad AFTER DELETE ON craft_refs BEGIN
    INSERT INTO craft_refs_fts(craft_refs_fts, rowid, title, synopsis, creators_json,
                               techniques_json, tags_json)
    VALUES ('delete', old.id, old.title, old.synopsis, old.creators_json, old.techniques_json,
            old.tags_json);
END;
CREATE TRIGGER IF NOT EXISTS craft_refs_au AFTER UPDATE ON craft_refs BEGIN
    INSERT INTO craft_refs_fts(craft_refs_fts, rowid, title, synopsis, creators_json,
                               techniques_json, tags_json)
    VALUES ('delete', old.id, old.title, old.synopsis, old.creators_json, old.techniques_json,
            old.tags_json);
    INSERT INTO craft_refs_fts(rowid, title, synopsis, creators_json, techniques_json, tags_json)
    VALUES (new.id, new.title, new.synopsis, new.creators_json, new.techniques_json,
            new.tags_json);
END;
"""

_DROP_FTS_SQL = """
DROP TRIGGER IF EXISTS craft_refs_ai;
DROP TRIGGER IF EXISTS craft_refs_ad;
DROP TRIGGER IF EXISTS craft_refs_au;
DROP TABLE IF EXISTS craft_refs_fts;
"""

# The ledger for the 2026-09-02 site sweep (docs/SOURCES_2026-09.md).
# ``shape`` says what Setwall takes from the site; ``status`` whether it is
# wired; ``note`` what is and is not fetched. Pixels are never taken from any
# of these: the only pixels Setwall indexes from this sweep are a user's own
# export (the archive source).
CRAFT_SOURCE_LEDGER: dict[str, dict[str, str]] = {
    "directors_library": {
        "status": "built", "shape": "metadata", "site": "https://directorslibrary.com",
        "mechanism": "open WordPress REST (/wp-json/wp/v2/search, /video/{id}); "
                     "credits parsed from the post body; taxonomies for ratio/country",
        "note": "thumbnails and embeds are stored as links, never fetched",
    },
    "eyecandy": {
        "status": "built", "shape": "metadata", "site": "https://eyecannndy.com",
        "mechanism": "/technique/<slug> and /director/<slug> pages: the technique taxonomy "
                     "plus exemplar films",
        "note": "technique rows and film titles only; the asset host is never requested",
    },
    "shortverse": {
        "status": "built", "shape": "metadata", "site": "https://www.shortverse.com",
        "mechanism": "/films/<slug> pages: genres, techniques, duration, country, credits",
        "note": "film metadata only; thumbnails linked, never fetched",
    },
    "short_of_the_week": {
        "status": "built", "shape": "metadata", "site": "https://www.shortoftheweek.com",
        "mechanism": "RSS /feed/ then film pages",
        "note": "film metadata only; thumbnails linked, never fetched",
    },
    "muse_by_clios": {
        "status": "deferred", "shape": "metadata", "site": "https://musebycl.io",
        "mechanism": "open WordPress REST; Crawl-delay 10",
        "note": "metadata only; low priority, not built",
    },
    "coverjunkie": {
        "status": "deferred", "shape": "metadata", "site": "https://coverjunkie.com",
        "mechanism": "cover pages public; archive behind Substack login",
        "note": "metadata only; no API, not built",
    },
    "archivepdf": {
        "status": "deferred", "shape": "metadata", "site": "https://archivepdf.net",
        "mechanism": "Strapi API; page scans on S3 (anonymous 200)",
        "note": "metadata only; not built",
    },
    "tooooools": {
        "status": "link_only", "shape": "tool", "site": "https://tooooools.app",
        "mechanism": "client-side WebGL effects; no API, no source",
        "note": "a tool, not a catalogue; nothing to ingest",
    },
    "same_energy": {
        "status": "do_not_build", "shape": "none", "site": "https://same.energy",
        "mechanism": "no official API; site unmaintained",
        "note": "re-hosted images from other platforms; not built",
    },
    "cosmos": {
        "status": "archive_source", "shape": "pixels-via-export", "site": "https://cosmos.so",
        "mechanism": "the user's own 'images only' export zip through index_source",
        "note": "no public API; the user's own export is the supported path",
    },
}


# ─── schema ───


async def has_refs_fts(db: aiosqlite.Connection) -> bool:
    cursor = await db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'craft_refs_fts'"
    )
    return await cursor.fetchone() is not None


async def init_refs_schema(db: aiosqlite.Connection) -> None:
    archived = await ensure_table_shape(db, "craft_refs", _REQUIRED)
    if archived is not None:
        await db.executescript(_DROP_FTS_SQL)
    await db.executescript(_CREATE_SQL)
    if fts_available():
        existed = await has_refs_fts(db)
        try:
            await db.executescript(_CREATE_FTS_SQL)
        except sqlite3.OperationalError as exc:  # pragma: no cover - probe said yes
            logger.warning("craft_refs FTS creation failed (%s); search will use LIKE", exc)
        else:
            if not existed:
                await db.execute("INSERT INTO craft_refs_fts(craft_refs_fts) VALUES ('rebuild')")
    await db.commit()


_READY: weakref.WeakSet[Any] = weakref.WeakSet()
_READY_LOCK = asyncio.Lock()


async def ensure_refs_ready(db: aiosqlite.Connection) -> None:
    if db in _READY:
        return
    async with _READY_LOCK:
        if db in _READY:
            return
        await init_refs_schema(db)
        _READY.add(db)


# ─── rows ───


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            parsed = [value]
        value = parsed if isinstance(parsed, list) else [parsed]
    out: list[str] = []
    for item in value:
        s = str(item).strip()
        if s and s not in out:
            out.append(s)
    return out


def _as_dict(value: Any) -> dict[str, str]:
    if value is None:
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    if not isinstance(value, dict):
        return {}
    return {str(k).strip(): str(v).strip() for k, v in value.items() if str(v).strip()}


def _as_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(str(value).strip()))
    except ValueError:
        return None


def normalize_ref(raw: dict[str, Any]) -> dict[str, Any]:
    """A source adapter's dict as a row: defaults, JSON columns, kind checked.

    Raises:
        SetwallError: Without ``source``, ``source_ref`` or ``title``, or with
            a kind outside ``KINDS``.
    """
    source = str(raw.get("source") or "").strip()
    source_ref = str(raw.get("source_ref") or "").strip()
    title = " ".join(str(raw.get("title") or "").split())
    if not source or not source_ref or not title:
        raise SetwallError("A craft reference needs source, source_ref and title.")
    kind = str(raw.get("kind") or "film").strip().lower()
    if kind not in KINDS:
        raise SetwallError(f"Unknown reference kind {kind!r}; one of {', '.join(KINDS)}.")
    techniques = [slugify(t) for t in _as_list(raw.get("techniques"))]
    techniques = [t for t in techniques if t]
    return {
        "source": source,
        "source_ref": source_ref,
        "url": (str(raw.get("url")).strip() if raw.get("url") else None),
        "title": title,
        "kind": kind,
        "creators_json": json.dumps(_as_dict(raw.get("creators")), sort_keys=True),
        "techniques_json": json.dumps(techniques),
        "format": (str(raw.get("format")).strip() or None) if raw.get("format") else None,
        "aspect_ratio": (str(raw.get("aspect_ratio")).strip() or None)
        if raw.get("aspect_ratio") else None,
        "year": _as_int(raw.get("year")),
        "country": (str(raw.get("country")).strip() or None) if raw.get("country") else None,
        "runtime_s": _as_int(raw.get("runtime_s")),
        "synopsis": " ".join(str(raw.get("synopsis")).split())[:2000]
        if raw.get("synopsis") else None,
        "thumbnail_url": str(raw.get("thumbnail_url")).strip()
        if raw.get("thumbnail_url") else None,
        "embed_url": str(raw.get("embed_url")).strip() if raw.get("embed_url") else None,
        "tags_json": json.dumps(_as_list(raw.get("tags"))),
        "fetched_at": str(raw.get("fetched_at") or datetime.now(UTC).isoformat()),
        "owner_id": raw.get("owner_id"),
    }


_COLUMNS = (
    "source", "source_ref", "url", "title", "kind", "creators_json", "techniques_json",
    "format", "aspect_ratio", "year", "country", "runtime_s", "synopsis", "thumbnail_url",
    "embed_url", "tags_json", "fetched_at", "owner_id",
)


async def upsert_ref(db: aiosqlite.Connection, raw: dict[str, Any]) -> tuple[int, bool]:
    """Insert or refresh one reference. Returns ``(id, inserted)``."""
    row = normalize_ref(raw)
    cursor = await db.execute("SELECT id FROM craft_refs WHERE source_ref = ?",
                              (row["source_ref"],))
    existing = await cursor.fetchone()
    updatable = [c for c in _COLUMNS if c not in ("source", "source_ref")]
    await db.execute(
        f"INSERT INTO craft_refs ({', '.join(_COLUMNS)}) "
        f"VALUES ({', '.join('?' for _ in _COLUMNS)}) "
        f"ON CONFLICT(source_ref) DO UPDATE SET "
        + ", ".join(f"{c} = excluded.{c}" for c in updatable),
        tuple(row[c] for c in _COLUMNS),
    )
    if existing is not None:
        return int(existing[0]), False
    cursor = await db.execute("SELECT id FROM craft_refs WHERE source_ref = ?",
                              (row["source_ref"],))
    got = await cursor.fetchone()
    return int(got[0]) if got else 0, True


async def upsert_refs(db: aiosqlite.Connection, rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts = {"inserted": 0, "updated": 0, "rejected": 0}
    for raw in rows:
        try:
            _id, inserted = await upsert_ref(db, raw)
        except SetwallError as exc:
            counts["rejected"] += 1
            logger.warning("craft ref rejected: %s", exc)
            continue
        counts["inserted" if inserted else "updated"] += 1
    await db.commit()
    return counts


def _ref_from_row(row: Any) -> dict[str, Any]:
    d = _row_dict(row)
    d["creators"] = _as_dict(d.pop("creators_json", "{}"))
    d["techniques"] = _as_list(d.pop("techniques_json", "[]"))
    d["tags"] = _as_list(d.pop("tags_json", "[]"))
    d.pop("rank", None)
    return d


async def search_refs(
    db: aiosqlite.Connection,
    query: str | None,
    *,
    source: str | None = None,
    kind: str | None = None,
    technique: str | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Ranked references: FTS5 bm25 when the build has it, LIKE otherwise;
    filters on source / kind / technique slug narrow either path."""
    import aiosqlite as _aiosqlite

    db.row_factory = _aiosqlite.Row
    limit = max(1, min(int(limit), 100))
    clauses: list[str] = []
    params: list[Any] = []
    if source:
        clauses.append("r.source = ?")
        params.append(source.strip().lower())
    if kind:
        clauses.append("r.kind = ?")
        params.append(kind.strip().lower())
    if technique:
        clauses.append("r.techniques_json LIKE ?")
        params.append(f'%"{slugify(technique)}"%')
    match = build_fts_query(query or "") if query else ""
    if match and await has_refs_fts(db):
        where = " AND ".join(["craft_refs_fts MATCH ?", *clauses])
        cursor = await db.execute(
            f"SELECT r.*, bm25(craft_refs_fts) AS rank FROM craft_refs_fts "
            f"JOIN craft_refs r ON r.id = craft_refs_fts.rowid WHERE {where} "
            f"ORDER BY rank LIMIT ?",
            [match, *params, limit],
        )
        return [_ref_from_row(r) for r in await cursor.fetchall()]
    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9']+", query or "") if len(t) > 1][:6]
    for tok in tokens:
        clauses.append(
            "(lower(r.title) LIKE ? OR lower(COALESCE(r.synopsis, '')) LIKE ? "
            "OR lower(r.creators_json) LIKE ? OR lower(r.techniques_json) LIKE ? "
            "OR lower(r.tags_json) LIKE ?)"
        )
        params.extend([f"%{tok}%"] * 5)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    cursor = await db.execute(
        f"SELECT r.* FROM craft_refs r {where} ORDER BY r.fetched_at DESC, r.id DESC LIMIT ?",
        [*params, limit],
    )
    return [_ref_from_row(r) for r in await cursor.fetchall()]


async def refs_stats(db: aiosqlite.Connection) -> dict[str, Any]:
    import aiosqlite as _aiosqlite

    db.row_factory = _aiosqlite.Row
    cursor = await db.execute(
        "SELECT source, kind, COUNT(*) AS n FROM craft_refs GROUP BY source, kind "
        "ORDER BY source, kind"
    )
    by_source: dict[str, dict[str, int]] = {}
    total = 0
    for r in await cursor.fetchall():
        by_source.setdefault(r["source"], {})[r["kind"]] = int(r["n"])
        total += int(r["n"])
    cursor = await db.execute("SELECT techniques_json FROM craft_refs")
    techniques: dict[str, int] = {}
    for r in await cursor.fetchall():
        for t in _as_list(r["techniques_json"]):
            techniques[t] = techniques.get(t, 0) + 1
    return {
        "refs": total,
        "by_source": by_source,
        "techniques": dict(sorted(techniques.items(), key=lambda kv: (-kv[1], kv[0]))[:50]),
        "fts_enabled": await has_refs_fts(db),
        "ledger": {name: row["status"] for name, row in CRAFT_SOURCE_LEDGER.items()},
    }


def brief_line(ref: dict[str, Any]) -> str:
    """``- Title (Year, dir. Name) — techniques; url``: one line a prompt can cite."""
    bits: list[str] = []
    if ref.get("year"):
        bits.append(str(ref["year"]))
    creators = ref.get("creators") or {}
    director = creators.get("Director") or creators.get("director")
    if director:
        bits.append(f"dir. {director}")
    head = ref["title"] + (f" ({', '.join(bits)})" if bits else "")
    tail: list[str] = []
    if ref.get("techniques"):
        tail.append(", ".join(ref["techniques"][:4]))
    if ref.get("url"):
        tail.append(str(ref["url"]))
    line = f"- {head}" + (f" — {'; '.join(tail)}" if tail else "")
    if len(line) > _BRIEF_LINE_CHARS:
        line = line[:_BRIEF_LINE_CHARS - 1].rstrip() + "…"
    return line


def brief_lines(refs: Sequence[dict[str, Any]], *, budget: int) -> list[str]:
    """Up to three reference lines under a header, within ``budget`` chars.
    Empty when nothing fits."""
    if not refs or budget <= 0:
        return []
    header = "Reference films:"
    lines = [header]
    total = len(header)
    for ref in refs[:_MAX_BRIEF_REFS]:
        line = brief_line(ref)
        if total + 1 + len(line) > budget:
            break
        lines.append(line)
        total += 1 + len(line)
    return lines if len(lines) > 1 else []


# ─── MCP tools ───

from mcp.server.fastmcp import Context  # noqa: E402, TC002

from ..server import _error_response, _get_lifespan_context, mcp, resolve_cached  # noqa: E402


@mcp.tool()
async def craft_refs(
    query: str | None = None,
    source: str | None = None,
    kind: str | None = None,
    technique: str | None = None,
    limit: int = 10,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Search the craft references: films, techniques and campaigns
    catalogued from Directors' Library, Eyecandy, Shortverse and Short of the
    Week — metadata with links, never their pixels. ``technique`` is a slug
    (``dolly-zoom``, ``whip-pan``); ``kind`` one of film / technique /
    campaign / cover / director. Free for every account; the owner fills it
    with ``index_craft_source``."""
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        await resolve_cached(ctx)
        await ensure_refs_ready(db)
        hits = await search_refs(db, query, source=source, kind=kind, technique=technique,
                                 limit=limit)
        return {
            "query": query, "count": len(hits),
            "search_mode": "fts5" if await has_refs_fts(db) else "like",
            "refs": hits, "sources": {k: v["status"] for k, v in CRAFT_SOURCE_LEDGER.items()},
        }
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def index_craft_source(
    source: str,
    query: str | None = None,
    url: str | None = None,
    limit: int = 10,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Pull reference *metadata* from one craft site into ``craft_refs``.
    Owner-only: it is server egress, paced by robots.txt / crawl-delay and a
    per-run page budget. ``source`` is one of directors_library (query or a
    film URL), eyecandy (query = technique name, or a technique/director
    URL), shortverse (a film URL), short_of_the_week (the feed, or a film
    URL). Nothing is downloaded but text; thumbnails stay links."""
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        account = await resolve_cached(ctx)
        if not account.is_owner:
            raise SetwallError(
                "index_craft_source is owner-only (it fetches from third-party "
                "sites on the server). craft_refs is open to every account."
            )
        await ensure_refs_ready(db)
        from .craft_sources import fetch_refs

        rows, meta = await fetch_refs(source, query=query, url=url, limit=limit)
        counts = await upsert_refs(db, rows)
        return {
            "source": source, "query": query, "url": url, **counts, **meta,
            "titles": [r.get("title") for r in rows[:10]],
        }
    except SetwallError as exc:
        return _error_response(exc)
