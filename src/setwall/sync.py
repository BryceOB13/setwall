"""Board sync: keep an indexed board equal to the board as it exists.

Until 2026-09-02 a board was ingested exactly once — ``index_board`` skipped
a known board, nothing detected a removed pin, nothing re-checked a source.
The design record (docs/history/DESIGN_2026-08.md, deep dive 5) set the
policy (TTL → cheap probe → serve stale and revalidate →
``force_refresh``); this module implements it on the existing
HTTP path, behind a seam so another board source (an official-API adapter,
designed in docs/SOURCES_2026-09.md) can drop in later.

The shape:

* ``BoardSource`` — ``probe`` (cheap change signal) and ``list_pins`` (the
  full membership). ``HttpBoardSource`` implements both over ``http_fetch``:
  one page load plus one feed page for the probe, the paged feed for the
  listing. Are.na channels reuse the source adapter.
* ``reconcile_board`` — probe, list on change, diff on the source pin id,
  download and upsert what is new, mark what is gone. **Removal drops the
  board↔pin edge and keeps the vector and the cached file**; a pin that
  returns is alive again with nothing re-embedded.
* ``freshness_for`` — what ``select_references`` reports from columns alone,
  no network: when the board was last reconciled and whether that is older
  than ``SETWALL_FRESHNESS_TTL_MIN``.
* A scheduler for HTTP transports only, default off
  (``SETWALL_SYNC_INTERVAL_MIN``), owner boards, probe first — the cost
  the design record warned about is one feed page per board per interval.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import random
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import httpx

from . import storage
from .database import (
    finish_sync_run,
    get_board_by_url,
    get_pin_by_url,
    get_pins_by_board,
    list_boards_for_sync,
    list_sync_runs,
    mark_pins_removed,
    mark_pins_seen,
    record_sync_run,
    update_board_sync,
    upsert_pin,
)
from .exceptions import SetwallError
from .sources.base import SourceImage

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

logger = logging.getLogger(__name__)

SYNC_KIND = "refs:sync"
FRESHNESS_TTL_MIN_DEFAULT = 60
SYNC_INTERVAL_FLOOR_MIN = 30
SYNC_BOARD_GAP_S = 2.0
SYNCABLE_SOURCES = ("pinterest_http", "arena")
NOT_SYNCABLE_NOTE = {
    "archive": "an export archive is a snapshot: re-drop the file to refresh it",
    "met": "museum result sets are queried, not synced: run index_source again",
    "smithsonian": "museum result sets are queried, not synced: run index_source again",
    "generated": "a generated board grows through keep_generation, not a source",
}


class SyncError(SetwallError):
    """A board that cannot be reconciled: unknown, foreign, or not syncable."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _parse(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(str(ts))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


# ---------------------------------------------------------------------------
# Board sources
# ---------------------------------------------------------------------------


@runtime_checkable
class BoardSource(Protocol):
    """Where a board's membership comes from. ``probe`` is the cheap change
    signal; ``list_pins`` the full membership. Returns carry the request
    count so a run can report what it cost."""

    kind: str

    async def probe(self, board: dict[str, Any]) -> dict[str, Any]:
        """``{"pin_count": int | None, "signature": str | None, "requests": int}``."""
        ...

    async def list_pins(
        self, board: dict[str, Any], *, limit: int
    ) -> tuple[list[SourceImage], bool, int]:
        """``(images, truncated, requests)``."""
        ...


def signature_of(pin_ids: list[str], pin_count: int | None) -> str:
    """The change signal: the first page's pin ids plus the board's own count."""
    basis = ",".join(sorted(pin_ids)) + f"|{pin_count if pin_count is not None else '?'}"
    return hashlib.sha256(basis.encode()).hexdigest()[:16]


def pin_image(pin: dict[str, Any]) -> SourceImage:
    """A ``parse_pin`` dict as the source-neutral image record."""
    from .http_fetch import pin_id_of

    return SourceImage(
        source_id=pin_id_of(pin["pin_url"]) or pin["pin_url"],
        image_url=pin["image_url"],
        title=pin.get("title"),
        description=pin.get("description"),
        page_url=pin["pin_url"],
        width=pin.get("image_width"),
        height=pin.get("image_height"),
        variants=dict(pin.get("variants") or {}),
    )


class HttpBoardSource:
    """The public board feed over HTTP: one page load for the id, paged JSON after."""

    kind = "pinterest_http"

    def __init__(self, *, client_factory: Callable[[], httpx.AsyncClient] | None = None) -> None:
        self._factory = client_factory

    def _client(self) -> httpx.AsyncClient:
        from .http_fetch import DEFAULT_TIMEOUT_S

        if self._factory is not None:
            return self._factory()
        return httpx.AsyncClient(timeout=DEFAULT_TIMEOUT_S, follow_redirects=True)

    async def probe(self, board: dict[str, Any]) -> dict[str, Any]:
        from .http_fetch import fetch_page, open_board

        async with self._client() as client:
            handle = await open_board(client, board["url"])
            page, _bookmark = await fetch_page(client, handle, None)
        ids = [pin_image(p).source_id for p in page]
        return {
            "pin_count": handle.pin_count,
            "signature": signature_of(ids, handle.pin_count),
            "requests": 2,
            "board_id": handle.board_id,
        }

    async def list_pins(
        self, board: dict[str, Any], *, limit: int
    ) -> tuple[list[SourceImage], bool, int]:
        from .http_fetch import fetch_board

        async with self._client() as client:
            fetched = await fetch_board(board["url"], max_pins=limit, client=client)
        return [pin_image(p) for p in fetched.pins], fetched.truncated, fetched.pages + 1


class ArenaBoardSource:
    """Are.na channels through the source adapter; no cheap probe exists, so
    every sync lists (channels are small and the API is documented)."""

    kind = "arena"

    async def probe(self, board: dict[str, Any]) -> dict[str, Any]:
        return {"pin_count": None, "signature": None, "requests": 0}

    async def list_pins(
        self, board: dict[str, Any], *, limit: int
    ) -> tuple[list[SourceImage], bool, int]:
        from .sources.arena import ArenaSource

        result = await ArenaSource().fetch(board["url"], limit=limit)
        return list(result.images), result.truncated, max(1, result.pages)


def source_type_of(board: dict[str, Any]) -> str | None:
    """The stored source type, or the one a board URL implies."""
    stored = board.get("source_type")
    if stored:
        return str(stored)
    url = str(board.get("url") or "")
    if "pinterest." in url:
        return "pinterest_http"
    if url.startswith("arena:") or "are.na/" in url:
        return "arena"
    if url.startswith("generated:"):
        return "generated"
    for prefix in ("met:", "si:", "smithsonian:", "archive:", "upload:", "file:"):
        if url.startswith(prefix):
            return prefix.rstrip(":").replace("si", "smithsonian") if prefix == "si:" else (
                "archive" if prefix in ("archive:", "upload:", "file:") else prefix.rstrip(":")
            )
    return None


def board_source_for(board: dict[str, Any]) -> BoardSource | None:
    kind = source_type_of(board)
    if kind == "pinterest_http":
        return HttpBoardSource()
    if kind == "arena":
        return ArenaBoardSource()
    return None


# ---------------------------------------------------------------------------
# Freshness (columns only, no network)
# ---------------------------------------------------------------------------


def freshness_ttl_min() -> int:
    try:
        return max(1, int(os.environ.get("SETWALL_FRESHNESS_TTL_MIN", FRESHNESS_TTL_MIN_DEFAULT)))
    except ValueError:
        return FRESHNESS_TTL_MIN_DEFAULT


def freshness_for(board: dict[str, Any] | None, *, now: datetime | None = None) -> dict[str, Any]:
    """What a selection reports about its board's currency — from the row alone."""
    if board is None:
        return {"stale": None, "note": "board not indexed"}
    now = now or datetime.now(UTC)
    kind = source_type_of(board)
    synced = _parse(board.get("last_synced_at")) or _parse(board.get("scraped_at"))
    age_min = round((now - synced).total_seconds() / 60, 1) if synced else None
    ttl = freshness_ttl_min()
    syncable = kind in SYNCABLE_SOURCES
    stale = bool(age_min is None or age_min > ttl) if syncable else False
    out: dict[str, Any] = {
        "source": kind, "indexed_at": board.get("scraped_at"),
        "synced_at": board.get("last_synced_at"), "age_min": age_min, "ttl_min": ttl,
        "stale": stale, "syncable": syncable, "pin_count": board.get("pin_count"),
    }
    if stale:
        out["note"] = (
            f"not reconciled with its source for {age_min or 'N'} min; call "
            f"sync_board({board.get('url')!r}) or index_board(force_refresh=True)"
        )
    elif not syncable and kind:
        out["note"] = NOT_SYNCABLE_NOTE.get(kind, "this source is not synced")
    return out


# ---------------------------------------------------------------------------
# Reconciliation
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SyncOutcome:
    source: str
    board_url: str
    board_id: int
    run_id: int
    status: str
    pins_added: int = 0
    pins_removed: int = 0
    pins_refetched: int = 0
    pins_skipped_foreign: int = 0
    pins_failed: int = 0
    embedded: int = 0
    unembedded: int = 0
    requests: int = 0
    truncated: bool = False
    pin_count: int | None = None
    synced_at: str = ""
    note: str = ""

    def describe(self) -> dict[str, Any]:
        return asdict(self)


def _ingest_cap() -> int:
    return int(os.environ.get("SETWALL_MAX_PINS_PER_INGEST", "500"))


def listing_limit(pin_count: int | None, requested: int | None) -> int:
    """How many pins to list: the request, else the board's count with headroom."""
    if requested:
        return max(1, min(int(requested), _ingest_cap()))
    base = int((pin_count or 0) * 1.2) if pin_count else 0
    return max(1, min(max(base, 50), _ingest_cap()))


def _pin_key(row: dict[str, Any]) -> str:
    from .http_fetch import pin_id_of

    derived = pin_id_of(str(row.get("pin_url") or ""))
    return str(row.get("source_pin_id") or derived or row["pin_url"])


def _owner_of(board: dict[str, Any]) -> str:
    return str(board.get("owner_id") or "local-owner")


def imports_per_day_cap() -> int:
    """Token accounts may start this many imports (first index or re-sync)
    in any 24-hour window; 0 disables the cap. The owner is never capped."""
    try:
        return max(0, int(os.environ.get("SETWALL_MAX_IMPORTS_PER_DAY", "24")))
    except ValueError:
        return 24


async def count_imports_since(db: Any, owner_id: str, since: datetime) -> int:
    """Boards first read plus sync runs started by ``owner_id`` since ``since``.

    Timestamps are compared in Python because the two columns were written
    by different code paths; both are ISO-8601 and ``_parse`` tolerates a
    missing zone.
    """
    n = 0
    async with db.execute(
        "SELECT scraped_at FROM boards WHERE owner_id = ?", (owner_id,)
    ) as cur:
        async for row in cur:
            ts = _parse(row[0])
            if ts is not None and ts >= since:
                n += 1
    async with db.execute(
        "SELECT started_at FROM sync_runs WHERE owner_id = ? AND trigger != 'scheduler'",
        (owner_id,),
    ) as cur:
        async for row in cur:
            ts = _parse(row[0])
            if ts is not None and ts >= since:
                n += 1
    return n


async def assert_import_budget(db: Any, account: Any) -> None:
    """Refuse a token account's import past ``SETWALL_MAX_IMPORTS_PER_DAY``.

    ``SETWALL_HOSTED_IMPORT=0`` is the one-flag switch that turns off every
    hosted import (the stdio owner is unaffected).
    ``SETWALL_MAX_PINS_PER_INGEST`` bounds one board; this bounds how many
    boards one account can pull through the server's IP in a day, so a
    single account cannot use a shared server for bulk imports.
    Runs before any network request.
    """
    if account is None or getattr(account, "is_owner", True):
        return
    if os.environ.get("SETWALL_HOSTED_IMPORT", "1").lower() in ("0", "false", "no"):
        raise SyncError(
            "Board import is switched off for token accounts on this server. "
            "Upload an export archive instead."
        )
    cap = imports_per_day_cap()
    if cap <= 0:
        return
    since = datetime.now(UTC) - timedelta(hours=24)
    used = await count_imports_since(db, str(account.id), since)
    if used >= cap:
        raise SyncError(
            f"Import limit reached: {used} of {cap} board imports in the last 24 hours. "
            "The operator sets this limit; try again tomorrow."
        )


async def _board_owner(db: Any, board_id: int) -> str:
    cur = await db.execute("SELECT owner_id FROM boards WHERE id = ?", (board_id,))
    row = await cur.fetchone()
    return str((row[0] if row else None) or "local-owner")


async def reconcile_board(
    db: Any,
    ref: str,
    *,
    lc: dict[str, Any],
    account: Any = None,
    force: bool = False,
    limit: int | None = None,
    trigger: str = "tool",
    embed: bool = True,
    source: BoardSource | None = None,
) -> SyncOutcome:
    """Make the stored board equal to the board at its source.

    ``account=None`` is an internal caller (the scheduler): no ownership
    check, and ``embed`` decides whether new pins are embedded (metered) now
    or left for the account's next ``index_board``.
    """
    board = await get_board_by_url(db, ref)
    if board is None:
        raise SyncError(f"{ref} is not indexed. Run index_board first.")
    if account is not None and not account.is_owner and _owner_of(board) != account.id:
        raise SyncError(f"{ref} is indexed by a different account.")
    if trigger != "scheduler":
        await assert_import_budget(db, account)
    kind = source_type_of(board) or "unknown"
    src = source or board_source_for(board)
    started = _now()
    run_id = await record_sync_run(
        db, board_id=int(board["id"]), board_url=str(board["url"]), owner_id=board.get("owner_id"),
        trigger=trigger, source=kind, started_at=started,
    )
    if src is None:
        note = NOT_SYNCABLE_NOTE.get(kind, "this source is not synced")
        await finish_sync_run(db, run_id, status="skipped", error=note, finished_at=_now())
        return SyncOutcome(kind, str(board["url"]), int(board["id"]), run_id, "skipped",
                           pin_count=board.get("pin_count"), synced_at=started, note=note)

    outcome = SyncOutcome(src.kind, str(board["url"]), int(board["id"]), run_id, "running",
                          synced_at=started)
    try:
        # 1. Probe: one cheap request; unchanged signature means done.
        probe = await src.probe(board)
        outcome.requests += int(probe.get("requests") or 0)
        signature = probe.get("signature")
        if (
            not force and signature and board.get("last_synced_at")
            and signature == board.get("source_signature")
        ):
            await update_board_sync(db, int(board["id"]), last_synced_at=started,
                                    source_type=src.kind)
            await db.commit()
            outcome.status = "skipped"
            outcome.pin_count = board.get("pin_count")
            outcome.note = "no change at the source (probe signature matched)"
            await finish_sync_run(db, run_id, status="skipped", requests=outcome.requests,
                                  finished_at=_now())
            return outcome

        # 2. List the membership.
        wanted = listing_limit(probe.get("pin_count") or board.get("pin_count"), limit)
        images, truncated, requests = await src.list_pins(board, limit=wanted)
        outcome.requests += requests
        outcome.truncated = truncated

        # 3. Diff on the source pin id.
        incoming = {img.source_id: img for img in images}
        existing = await get_pins_by_board(db, int(board["id"]), include_removed=True)
        live = {_pin_key(r): r for r in existing if not r.get("removed_at")}
        gone = {_pin_key(r): r for r in existing if r.get("removed_at")}
        added = [k for k in incoming if k not in live and k not in gone]
        resurrected = [k for k in incoming if k in gone]
        kept = [k for k in incoming if k in live]
        refetch = [
            k for k in kept
            if not live[k].get("local_image_path")
            or not Path(str(live[k]["local_image_path"])).is_file()
        ]
        missing = [] if truncated else [k for k in live if k not in incoming]

        # 4. Write.
        from .scraper import download_image

        semaphore = asyncio.Semaphore(8)
        board_owner = _owner_of(board)

        async def grab(key: str) -> str:
            img = incoming[key]
            url = img.variants.get("474x") or img.variants.get("small") or img.embed_url()
            async with semaphore:
                try:
                    local, chash, w, h, _size, mime = await download_image(
                        url, str(storage.data_dir())
                    )
                except Exception as exc:
                    logger.warning("sync: could not fetch %s: %s", img.source_id, str(exc)[:120])
                    return "failed"
            pin_url = img.page_url or img.source_id
            conflict = await get_pin_by_url(db, pin_url)
            if (
                conflict is not None and int(conflict["board_id"]) != int(board["id"])
                and await _board_owner(db, int(conflict["board_id"])) != board_owner
            ):
                return "foreign"  # never move a pin off another account's board
            await upsert_pin(
                db, int(board["id"]), pin_url, img.title, img.description, img.image_url,
                local, chash, w, h, mime, source_pin_id=key, last_seen_at=started,
            )
            return "resurrected" if key in gone else ("refetched" if key in live else "added")

        results = await asyncio.gather(*(grab(k) for k in [*added, *resurrected, *refetch]))
        outcome.pins_added = sum(1 for r in results if r in ("added", "resurrected"))
        outcome.pins_refetched = sum(1 for r in results if r == "refetched")
        outcome.pins_skipped_foreign = sum(1 for r in results if r == "foreign")
        outcome.pins_failed = sum(1 for r in results if r == "failed")

        seen_ids = [int(live[k]["id"]) for k in kept if k not in refetch]
        # Backfill the source pin id on rows that predate sync.
        for k in kept:
            if not live[k].get("source_pin_id"):
                await db.execute("UPDATE pins SET source_pin_id = ? WHERE id = ?",
                                 (k, int(live[k]["id"])))
        await mark_pins_seen(db, seen_ids, started)
        removed_ids = [int(live[k]["id"]) for k in missing]
        await mark_pins_removed(db, removed_ids, started)
        outcome.pins_removed = len(removed_ids)

        live_after = len(await get_pins_by_board(db, int(board["id"])))
        outcome.pin_count = live_after
        await update_board_sync(
            db, int(board["id"]), pin_count=live_after, source_type=src.kind,
            source_signature=signature, last_synced_at=started,
            **({"source_board_id": str(probe["board_id"])} if probe.get("board_id") else {}),
        )
        await db.commit()
        storage.enforce_image_cache_cap()

        # 5. Embed what the board now holds and has no vector for.
        if embed:
            from .embedding import VectorStore
            from .pipeline import SYSTEM_READ, _board_hashes, _embed_metered, _embedder

            # The scheduler has no account; it embeds owner boards only, and
            # those are never metered.
            reader = account if account is not None else SYSTEM_READ
            hashes, refs = await _board_hashes(db, str(board["url"]), reader)
            if hashes:
                embedder = _embedder()
                store = VectorStore(db, embedder.model_key, embedder.dimensions)
                await store.init_schema()
                missing_h = list((await store.coverage(hashes)).missing_hashes)
                if missing_h:
                    outcome.embedded = await _embed_metered(
                        lc, reader, store, missing_h, refs, kind=SYNC_KIND,
                    )
        else:
            from .embedding import VectorStore
            from .pipeline import SYSTEM_READ, _board_hashes, _embedder

            hashes, _refs = await _board_hashes(
                db, str(board["url"]), account if account is not None else SYSTEM_READ
            )
            if hashes:
                embedder = _embedder()
                store = VectorStore(db, embedder.model_key, embedder.dimensions)
                await store.init_schema()
                outcome.unembedded = len((await store.coverage(hashes)).missing_hashes)

        outcome.status = "partial" if (truncated or outcome.pins_failed) else "success"
        if truncated:
            outcome.note = "listing hit the cap; nothing was marked removed"
        await finish_sync_run(
            db, run_id, status=outcome.status, pins_added=outcome.pins_added,
            pins_removed=outcome.pins_removed, pins_refetched=outcome.pins_refetched,
            pins_skipped_foreign=outcome.pins_skipped_foreign, embedded=outcome.embedded,
            requests=outcome.requests, finished_at=_now(),
            **({"error": f"{outcome.pins_failed} download(s) failed"}
               if outcome.pins_failed else {}),
        )
        return outcome
    except Exception as exc:
        await finish_sync_run(db, run_id, status="failed", error=str(exc)[:500],
                              requests=outcome.requests, finished_at=_now())
        raise


# ---------------------------------------------------------------------------
# Scheduler (HTTP transports only; started from build_http_app's lifespan)
# ---------------------------------------------------------------------------

_SCHEDULER: dict[str, Any] = {"task": None, "stop": None, "last_pass_at": None,
                              "next_pass_at": None, "passes": 0, "interval_min": 0}


def sync_interval_min() -> int:
    """``SETWALL_SYNC_INTERVAL_MIN``: 0 is off; anything else has a floor."""
    try:
        raw = int(os.environ.get("SETWALL_SYNC_INTERVAL_MIN", "0"))
    except ValueError:
        return 0
    return 0 if raw <= 0 else max(raw, SYNC_INTERVAL_FLOOR_MIN)


def hosted_boards_scheduled() -> bool:
    return os.environ.get("SETWALL_SYNC_HOSTED_BOARDS", "0").lower() in ("1", "true", "yes")


async def sync_pass(
    db: Any, lc: dict[str, Any], *, include_hosted: bool = False,
    reconcile: Callable[..., Awaitable[SyncOutcome]] = reconcile_board,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> dict[str, int]:
    """One pass over the syncable boards; a failing board never stops the pass."""
    stats = {"boards": 0, "synced": 0, "skipped": 0, "failed": 0, "pins_added": 0,
             "pins_removed": 0}
    boards = await list_boards_for_sync(db, include_hosted=include_hosted,
                                        source_types=SYNCABLE_SOURCES)
    for i, board in enumerate(boards):
        stats["boards"] += 1
        is_owner_board = _owner_of(board) == "local-owner"
        try:
            outcome = await reconcile(
                db, str(board["url"]), lc=lc, account=None, force=False,
                trigger="scheduler", embed=is_owner_board,
            )
            stats["synced" if outcome.status != "skipped" else "skipped"] += 1
            stats["pins_added"] += outcome.pins_added
            stats["pins_removed"] += outcome.pins_removed
        except Exception as exc:
            stats["failed"] += 1
            logger.warning("sync pass: %s failed: %s", board.get("url"), str(exc)[:160])
        if i < len(boards) - 1:
            await sleep(SYNC_BOARD_GAP_S)
    return stats


async def sync_loop(
    get_state: Callable[[], dict[str, Any]], *, interval_min: int, stop: asyncio.Event,
    sleep: Callable[[float], Awaitable[None]] | None = None,
    rng: random.Random | None = None,
    reconcile: Callable[..., Awaitable[SyncOutcome]] = reconcile_board,
) -> None:
    """Sleep, pass, repeat until ``stop`` is set. Jittered so replicas drift apart."""
    rng = rng or random.Random()
    _SCHEDULER["interval_min"] = interval_min

    async def wait(seconds: float) -> bool:
        if sleep is not None:
            await sleep(seconds)
            return stop.is_set()
        try:
            await asyncio.wait_for(stop.wait(), timeout=seconds)
            return True
        except TimeoutError:
            return False

    _SCHEDULER["next_pass_at"] = _now()
    if await wait(rng.uniform(0, min(interval_min, 5) * 60)):
        return
    while not stop.is_set():
        state = get_state()
        db = state.get("db")
        if db is not None:
            try:
                stats = await sync_pass(db, state, include_hosted=hosted_boards_scheduled(),
                                        reconcile=reconcile)
                logger.info("board sync pass: %s", stats)
            except Exception:
                logger.exception("board sync pass crashed")
        _SCHEDULER["last_pass_at"] = _now()
        _SCHEDULER["passes"] += 1
        delay = interval_min * 60 * rng.uniform(0.9, 1.1)
        _SCHEDULER["next_pass_at"] = datetime.now(UTC).isoformat()
        if await wait(delay):
            return


def start_scheduler(get_state: Callable[[], dict[str, Any]]) -> asyncio.Task[None] | None:
    interval = sync_interval_min()
    if interval == 0:
        logger.info("board sync scheduler: off (SETWALL_SYNC_INTERVAL_MIN=0)")
        return None
    stop = asyncio.Event()
    task = asyncio.create_task(sync_loop(get_state, interval_min=interval, stop=stop))
    _SCHEDULER.update({"task": task, "stop": stop, "interval_min": interval})
    logger.info(
        "board sync scheduler: every %d min (owner boards%s)", interval,
        "; hosted boards opted in" if hosted_boards_scheduled() else "",
    )
    return task


async def stop_scheduler(*, timeout_s: float = 10.0) -> None:
    task = _SCHEDULER.get("task")
    stop = _SCHEDULER.get("stop")
    if task is None:
        return
    if stop is not None:
        stop.set()
    try:
        await asyncio.wait_for(task, timeout=timeout_s)
    except (TimeoutError, asyncio.CancelledError):
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
    _SCHEDULER.update({"task": None, "stop": None})


def scheduler_state() -> dict[str, Any]:
    task = _SCHEDULER.get("task")
    return {
        "interval_min": sync_interval_min(), "running": bool(task is not None and not task.done()),
        "passes": _SCHEDULER.get("passes", 0), "last_pass_at": _SCHEDULER.get("last_pass_at"),
        "next_pass_at": _SCHEDULER.get("next_pass_at") if task is not None else None,
        "hosted_boards": hosted_boards_scheduled(),
    }


# ---------------------------------------------------------------------------
# MCP tools
# ---------------------------------------------------------------------------

from mcp.server.fastmcp import Context  # noqa: E402, TC002

from .server import _error_response, _get_lifespan_context, mcp, resolve_cached  # noqa: E402


@mcp.tool()
async def sync_board(
    board_url: str,
    force: bool = False,
    max_pins: int | None = None,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Reconcile an indexed board with the board as it exists now: new pins
    are downloaded and embedded (metered like index_board), pins that left
    the board are marked removed (their vectors and cached files stay, so a
    pin that returns costs nothing), and pins whose cached file was evicted
    are re-fetched. A cheap probe runs first; ``force`` lists regardless."""
    lc = _get_lifespan_context(ctx)
    try:
        account = await resolve_cached(ctx)
        outcome = await reconcile_board(
            lc["db"], board_url, lc=lc, account=account, force=force, limit=max_pins,
            trigger="tool",
        )
        board = await get_board_by_url(lc["db"], board_url)
        return {**outcome.describe(), "board_freshness": freshness_for(board)}
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def sync_status(
    board_url: str | None = None,
    limit: int = 20,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Recent sync runs (yours; the owner sees all) and the scheduler's state."""
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        account = await resolve_cached(ctx)
        board_id = None
        freshness = None
        if board_url:
            board = await get_board_by_url(db, board_url)
            if board is None:
                raise SyncError(f"{board_url} is not indexed.")
            if not account.is_owner and _owner_of(board) != account.id:
                raise SyncError(f"{board_url} is indexed by a different account.")
            board_id = int(board["id"])
            freshness = freshness_for(board)
        runs = await list_sync_runs(
            db, board_id=board_id, owner_id=None if account.is_owner else account.id,
            limit=max(1, min(limit, 200)),
        )
        return {"runs": runs, "scheduler": scheduler_state(),
                **({"board_freshness": freshness} if freshness else {})}
    except SetwallError as exc:
        return _error_response(exc)
