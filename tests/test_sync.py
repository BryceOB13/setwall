"""Board sync: reconcile an indexed board with the board as it exists.

The seam is ``BoardSource`` (probe + list); a fake one drives every diff
case here so no test touches Pinterest. What these guard: a removed pin
drops the board edge and keeps its vector and file, a returning pin is
alive again with nothing re-embedded, a truncated listing removes nothing,
an evicted cache file is re-fetched, a pin already on another account's
board is never moved, the probe short-circuits an unchanged board, and the
scheduler isolates a failing board and stops when told.
"""

from __future__ import annotations

import asyncio
import io
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from setwall import pipeline, sync
from setwall.database import (
    get_board_by_url,
    get_pins_by_board,
    init_db,
    list_sync_runs,
    upsert_board,
    upsert_pin,
)
from setwall.embedding import VectorStore
from setwall.identity import _LOCAL_OWNER, Account
from setwall.sources.base import SourceImage

BOARD = "https://www.pinterest.com/tester/neon/"


def _png(seed: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8 + seed, 6), (seed * 20 % 255, 90, 160)).save(buf, "PNG")
    return buf.getvalue()


def _image(pin_id: str) -> SourceImage:
    return SourceImage(
        source_id=pin_id,
        image_url=f"https://i.pinimg.com/originals/{pin_id}.png",
        title=f"pin {pin_id}",
        page_url=f"https://www.pinterest.com/pin/{pin_id}/",
        variants={"474x": f"https://i.pinimg.com/474x/{pin_id}.png"},
    )


class FakeSource:
    """A board whose membership the test sets; counts what a sync cost."""

    kind = "pinterest_http"

    def __init__(self, pin_ids: list[str], *, pin_count: int | None = None,
                 truncated: bool = False) -> None:
        self.pin_ids = list(pin_ids)
        self.pin_count = pin_count
        self.truncated = truncated
        self.probes = 0
        self.listings = 0

    @property
    def signature(self) -> str:
        return sync.signature_of(self.pin_ids[:25], self.pin_count)

    async def probe(self, board: dict[str, Any]) -> dict[str, Any]:
        self.probes += 1
        return {"pin_count": self.pin_count, "signature": self.signature, "requests": 2,
                "board_id": "987654321"}

    async def list_pins(self, board: dict[str, Any], *, limit: int):
        self.listings += 1
        return [_image(p) for p in self.pin_ids[:limit]], self.truncated, 1


class FakeEmbedder:
    model_key = "fake/embed"
    dimensions = 4


@pytest.fixture
async def env(tmp_path, monkeypatch):
    """A fresh store, a fake downloader, a recording embed step."""
    monkeypatch.setenv("SETWALL_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "t.sqlite"))
    monkeypatch.delenv("SETWALL_FRESHNESS_TTL_MIN", raising=False)
    db = await init_db(str(tmp_path / "t.sqlite"))
    downloads: list[str] = []

    async def fake_download(url: str, database_dir: str):
        downloads.append(url)
        pin_id = url.rsplit("/", 1)[-1].split(".")[0]
        data = _png(int(pin_id) % 50)
        import hashlib

        h = hashlib.sha256(data).hexdigest()
        images = Path(database_dir) / "images"
        images.mkdir(parents=True, exist_ok=True)
        p = images / f"{h}.png"
        if not p.exists():
            p.write_bytes(data)
        return str(p), h, 8, 6, len(data), "image/png"

    embeds: list[dict[str, Any]] = []

    async def fake_embed(lc, account, store, missing, refs, *, kind, extra_reserve=0):
        embeds.append({"kind": kind, "missing": list(missing), "account": account})
        if missing:
            await store.put_many(missing, np.ones((len(missing), 4), dtype=np.float32))
        return len(missing)

    monkeypatch.setattr("setwall.scraper.download_image", fake_download)
    monkeypatch.setattr(pipeline, "_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(pipeline, "_embed_metered", fake_embed)
    bid = await upsert_board(db, BOARD, "neon", 0, datetime.now(UTC).isoformat(),
                             owner_id="local-owner", source_type="pinterest_http")
    yield SimpleNamespace(db=db, board_id=bid, downloads=downloads, embeds=embeds,
                          lc={"db": db}, tmp=tmp_path)
    await db.close()


async def _live_ids(db, board_id) -> list[str]:
    return sorted(p["source_pin_id"] for p in await get_pins_by_board(db, board_id))


# ─── pure helpers ───


def test_signature_is_order_free_and_count_sensitive():
    assert sync.signature_of(["2", "1"], 3) == sync.signature_of(["1", "2"], 3)
    assert sync.signature_of(["1", "2"], 3) != sync.signature_of(["1", "2"], 4)
    assert sync.signature_of(["1"], None) != sync.signature_of(["1"], 1)


def test_pin_image_derives_the_source_id_from_the_pin_url():
    img = sync.pin_image({"pin_url": "https://www.pinterest.com/pin/4242/", "title": "t",
                          "image_url": "https://i/orig.png", "image_width": 10,
                          "variants": {"474x": "https://i/474.png"}})
    assert img.source_id == "4242" and img.page_url.endswith("/pin/4242/")
    assert img.embed_url() == "https://i/474.png" and img.width == 10


@pytest.mark.parametrize("board,kind", [
    ({"url": BOARD}, "pinterest_http"),
    ({"url": "arena:cinematography"}, "arena"),
    ({"url": "https://www.are.na/x/y"}, "arena"),
    ({"url": "met:search"}, "met"),
    ({"url": "si:chair"}, "smithsonian"),
    ({"url": "upload:12"}, "archive"),
    ({"url": "generated:renders"}, "generated"),
    ({"url": "something-else"}, None),
    ({"url": BOARD, "source_type": "pinterest_api"}, "pinterest_api"),
])
def test_source_type_of(board, kind):
    assert sync.source_type_of(board) == kind


def test_board_source_for_only_syncable_kinds():
    assert isinstance(sync.board_source_for({"url": BOARD}), sync.HttpBoardSource)
    assert isinstance(sync.board_source_for({"url": "arena:x"}), sync.ArenaBoardSource)
    assert sync.board_source_for({"url": "met:1"}) is None
    assert isinstance(sync.HttpBoardSource(), sync.BoardSource)


def test_listing_limit_prefers_the_request_then_headroom(monkeypatch):
    monkeypatch.setenv("SETWALL_MAX_PINS_PER_INGEST", "100")
    assert sync.listing_limit(None, 7) == 7
    assert sync.listing_limit(None, 500) == 100
    assert sync.listing_limit(None, None) == 50
    assert sync.listing_limit(60, None) == 72
    assert sync.listing_limit(400, None) == 100


def test_freshness_from_columns_only(monkeypatch):
    monkeypatch.setenv("SETWALL_FRESHNESS_TTL_MIN", "30")
    now = datetime(2026, 9, 2, 12, 0, tzinfo=UTC)
    assert sync.freshness_for(None)["stale"] is None
    fresh = sync.freshness_for(
        {"url": BOARD, "scraped_at": (now - timedelta(hours=3)).isoformat(),
         "last_synced_at": (now - timedelta(minutes=10)).isoformat(), "pin_count": 4},
        now=now,
    )
    assert fresh["stale"] is False and fresh["syncable"] is True and fresh["age_min"] == 10.0
    assert "note" not in fresh and fresh["ttl_min"] == 30
    stale = sync.freshness_for(
        {"url": BOARD, "scraped_at": (now - timedelta(hours=3)).isoformat()}, now=now,
    )
    assert stale["stale"] is True and stale["age_min"] == 180.0
    assert "sync_board" in stale["note"] and "force_refresh" in stale["note"]
    never = sync.freshness_for({"url": BOARD}, now=now)
    assert never["stale"] is True and never["age_min"] is None
    museum = sync.freshness_for({"url": "met:search", "scraped_at": "2020-01-01T00:00:00+00:00"},
                                now=now)
    assert museum["stale"] is False and museum["syncable"] is False
    assert "index_source" in museum["note"]
    monkeypatch.setenv("SETWALL_FRESHNESS_TTL_MIN", "junk")
    assert sync.freshness_ttl_min() == sync.FRESHNESS_TTL_MIN_DEFAULT


# ─── reconciliation ───


async def test_first_sync_adds_everything_and_records_the_run(env):
    src = FakeSource(["1", "2", "3"], pin_count=3)
    out = await sync.reconcile_board(env.db, BOARD, lc=env.lc, source=src)
    assert out.status == "success" and out.pins_added == 3 and out.pins_removed == 0
    assert out.requests == 3 and out.embedded == 3 and out.pin_count == 3
    assert await _live_ids(env.db, env.board_id) == ["1", "2", "3"]
    assert [e["kind"] for e in env.embeds] == ["refs:sync"]
    # the small variant was fetched, not the original
    assert all("/474x/" in u for u in env.downloads)
    board = await get_board_by_url(env.db, BOARD)
    assert board["pin_count"] == 3 and board["source_signature"] == src.signature
    assert board["last_synced_at"] == out.synced_at and board["source_board_id"] == "987654321"
    runs = await list_sync_runs(env.db, board_id=env.board_id)
    assert len(runs) == 1 and runs[0]["status"] == "success"
    assert runs[0]["pins_added"] == 3 and runs[0]["embedded"] == 3
    assert runs[0]["trigger"] == "tool" and runs[0]["finished_at"]
    pins = await get_pins_by_board(env.db, env.board_id)
    assert all(p["last_seen_at"] == out.synced_at for p in pins)


async def test_unchanged_board_is_skipped_by_the_probe_and_force_lists(env):
    src = FakeSource(["1", "2"], pin_count=2)
    await sync.reconcile_board(env.db, BOARD, lc=env.lc, source=src)
    assert (src.probes, src.listings) == (1, 1)
    again = await sync.reconcile_board(env.db, BOARD, lc=env.lc, source=src)
    assert again.status == "skipped" and (src.probes, src.listings) == (2, 1)
    assert again.requests == 2 and "probe" in again.note
    assert len(env.embeds) == 1  # nothing re-embedded on a skip
    forced = await sync.reconcile_board(env.db, BOARD, lc=env.lc, source=src, force=True)
    assert forced.status == "success" and src.listings == 2 and forced.pins_added == 0
    runs = await list_sync_runs(env.db, board_id=env.board_id)
    assert [r["status"] for r in runs] == ["success", "skipped", "success"]


async def test_removal_keeps_vector_and_file_and_resurrection_costs_nothing(env):
    src = FakeSource(["1", "2", "3"], pin_count=3)
    await sync.reconcile_board(env.db, BOARD, lc=env.lc, source=src)
    hashes_before, _ = await pipeline._board_hashes(env.db, BOARD, _LOCAL_OWNER)
    src.pin_ids = ["1", "3"]
    src.pin_count = 2
    out = await sync.reconcile_board(env.db, BOARD, lc=env.lc, source=src)
    assert out.pins_removed == 1 and out.pins_added == 0 and out.pin_count == 2
    assert await _live_ids(env.db, env.board_id) == ["1", "3"]
    every = await get_pins_by_board(env.db, env.board_id, include_removed=True)
    gone = next(p for p in every if p["source_pin_id"] == "2")
    assert gone["removed_at"] == out.synced_at
    assert Path(gone["local_image_path"]).is_file()  # the cached file stays
    store = VectorStore(env.db, "fake/embed", 4)
    await store.init_schema()
    assert not (await store.coverage([gone["content_hash"]])).missing_hashes  # vector stays
    hashes_after, _ = await pipeline._board_hashes(env.db, BOARD, _LOCAL_OWNER)
    assert set(hashes_before) - set(hashes_after) == {gone["content_hash"]}
    embeds_before = len(env.embeds)
    # the pin comes back: alive again, no embed call (its vector never left)
    src.pin_ids = ["1", "2", "3"]
    src.pin_count = 3
    back = await sync.reconcile_board(env.db, BOARD, lc=env.lc, source=src)
    assert back.pins_added == 1 and back.pins_removed == 0
    assert await _live_ids(env.db, env.board_id) == ["1", "2", "3"]
    alive = next(p for p in await get_pins_by_board(env.db, env.board_id)
                 if p["source_pin_id"] == "2")
    assert alive["removed_at"] is None and alive["id"] == gone["id"]
    assert len(env.embeds) == embeds_before


async def test_truncated_listing_removes_nothing(env):
    src = FakeSource(["1", "2", "3"], pin_count=3)
    await sync.reconcile_board(env.db, BOARD, lc=env.lc, source=src)
    src.pin_ids = ["1"]
    src.truncated = True
    out = await sync.reconcile_board(env.db, BOARD, lc=env.lc, source=src, force=True)
    assert out.status == "partial" and out.truncated and out.pins_removed == 0
    assert "nothing was marked removed" in out.note
    assert await _live_ids(env.db, env.board_id) == ["1", "2", "3"]


async def test_evicted_cache_file_is_refetched(env):
    src = FakeSource(["1", "2"], pin_count=2)
    await sync.reconcile_board(env.db, BOARD, lc=env.lc, source=src)
    pin = (await get_pins_by_board(env.db, env.board_id))[0]
    Path(pin["local_image_path"]).unlink()
    n = len(env.downloads)
    out = await sync.reconcile_board(env.db, BOARD, lc=env.lc, source=src, force=True)
    assert out.pins_refetched == 1 and out.pins_added == 0
    assert len(env.downloads) == n + 1 and Path(pin["local_image_path"]).is_file()
    hashes, _ = await pipeline._board_hashes(env.db, BOARD, _LOCAL_OWNER)
    assert len(hashes) == 2


async def test_a_pin_on_another_accounts_board_is_never_moved(env):
    other = await upsert_board(env.db, "https://www.pinterest.com/other/b/", "b", 1,
                               datetime.now(UTC).isoformat(), owner_id="acct-other",
                               source_type="pinterest_http")
    await upsert_pin(env.db, other, "https://www.pinterest.com/pin/2/", "theirs", None,
                     "https://i/2.png", source_pin_id="2")
    src = FakeSource(["1", "2"], pin_count=2)
    out = await sync.reconcile_board(env.db, BOARD, lc=env.lc, source=src)
    assert out.pins_added == 1 and out.pins_skipped_foreign == 1
    assert await _live_ids(env.db, env.board_id) == ["1"]
    assert await _live_ids(env.db, other) == ["2"]
    runs = await list_sync_runs(env.db, board_id=env.board_id)
    assert runs[0]["pins_skipped_foreign"] == 1


async def test_download_failure_is_partial_not_fatal(env, monkeypatch):
    async def boom(url, database_dir):
        raise RuntimeError("cdn down")

    monkeypatch.setattr("setwall.scraper.download_image", boom)
    src = FakeSource(["1"], pin_count=1)
    out = await sync.reconcile_board(env.db, BOARD, lc=env.lc, source=src)
    assert out.status == "partial" and out.pins_failed == 1 and out.pins_added == 0
    runs = await list_sync_runs(env.db, board_id=env.board_id)
    assert "1 download(s) failed" in runs[0]["error"]


async def test_embed_false_charges_nothing_and_reports_the_backlog(env):
    src = FakeSource(["1", "2"], pin_count=2)
    out = await sync.reconcile_board(env.db, BOARD, lc=env.lc, source=src, embed=False,
                                     trigger="scheduler")
    assert out.embedded == 0 and out.unembedded == 2 and env.embeds == []
    runs = await list_sync_runs(env.db, board_id=env.board_id)
    assert runs[0]["trigger"] == "scheduler" and runs[0]["embedded"] == 0


async def test_source_pin_id_is_backfilled_on_rows_that_predate_sync(env):
    await upsert_pin(env.db, env.board_id, "https://www.pinterest.com/pin/1/", "old", None,
                     "https://i/1.png")
    src = FakeSource(["1", "2"], pin_count=2)
    out = await sync.reconcile_board(env.db, BOARD, lc=env.lc, source=src)
    # "1" had no cached file, so it is refetched rather than added twice
    assert out.pins_added == 1 and out.pins_refetched == 1
    assert await _live_ids(env.db, env.board_id) == ["1", "2"]


async def test_not_syncable_unknown_and_foreign_boards(env):
    await upsert_board(env.db, "met:search", "met", 2, datetime.now(UTC).isoformat(),
                       owner_id="local-owner", source_type="met")
    out = await sync.reconcile_board(env.db, "met:search", lc=env.lc)
    assert out.status == "skipped" and "index_source" in out.note
    with pytest.raises(sync.SyncError, match="not indexed"):
        await sync.reconcile_board(env.db, "https://www.pinterest.com/nobody/x/", lc=env.lc)
    hosted = Account(id="acct-9", email="h@x.y", tier="studio")
    with pytest.raises(sync.SyncError, match="different account"):
        await sync.reconcile_board(env.db, BOARD, lc=env.lc, account=hosted,
                                   source=FakeSource(["1"]))


async def test_hosted_imports_are_capped_per_day(env, monkeypatch):
    """A token account gets SETWALL_MAX_IMPORTS_PER_DAY imports in 24 h; the
    owner is never capped; the scheduler's runs do not count."""
    hosted = Account(id="acct-9", email="h@x.y", tier="studio")
    await env.db.execute("UPDATE boards SET owner_id = ? WHERE url = ?", (hosted.id, BOARD))
    await env.db.commit()
    monkeypatch.setenv("SETWALL_MAX_IMPORTS_PER_DAY", "2")
    # the board's first read counts as one import; one sync is still allowed
    await sync.assert_import_budget(env.db, hosted)
    out = await sync.reconcile_board(env.db, BOARD, lc=env.lc, account=hosted,
                                     source=FakeSource(["1"]), force=True)
    assert out.status == "success"
    with pytest.raises(sync.SyncError, match="Import limit reached: 2 of 2"):
        await sync.reconcile_board(env.db, BOARD, lc=env.lc, account=hosted,
                                   source=FakeSource(["1"]), force=True)
    # the scheduler is not the account acting, and the owner is never capped
    out = await sync.reconcile_board(env.db, BOARD, lc=env.lc, account=hosted,
                                     source=FakeSource(["1"]), force=True, trigger="scheduler")
    assert out.status == "success"
    await sync.assert_import_budget(env.db, None)
    monkeypatch.setenv("SETWALL_MAX_IMPORTS_PER_DAY", "0")
    await sync.assert_import_budget(env.db, hosted)
    monkeypatch.setenv("SETWALL_MAX_IMPORTS_PER_DAY", "junk")
    assert sync.imports_per_day_cap() == 24
    # the kill switch refuses hosted imports outright and leaves the owner alone
    monkeypatch.setenv("SETWALL_HOSTED_IMPORT", "0")
    with pytest.raises(sync.SyncError, match="switched off"):
        await sync.assert_import_budget(env.db, hosted)
    await sync.assert_import_budget(env.db, None)


async def test_a_source_error_marks_the_run_failed(env):
    class Broken(FakeSource):
        async def list_pins(self, board, *, limit):
            raise RuntimeError("feed refused")

    with pytest.raises(RuntimeError, match="feed refused"):
        await sync.reconcile_board(env.db, BOARD, lc=env.lc, source=Broken(["1"]))
    runs = await list_sync_runs(env.db, board_id=env.board_id)
    assert runs[0]["status"] == "failed" and "feed refused" in runs[0]["error"]


# ─── the tools, and index_board(force_refresh) ───


def _ctx(db) -> SimpleNamespace:
    return SimpleNamespace(
        request_context=SimpleNamespace(lifespan_context={"db": db}, request=None)
    )


async def test_sync_board_and_sync_status_tools(env, monkeypatch):
    src = FakeSource(["1", "2"], pin_count=2)
    monkeypatch.setattr(sync, "board_source_for", lambda board: src)
    out = await sync.sync_board(BOARD, ctx=_ctx(env.db))
    assert out["status"] == "success" and out["pins_added"] == 2
    assert out["board_freshness"]["stale"] is False
    status = await sync.sync_status(BOARD, ctx=_ctx(env.db))
    assert len(status["runs"]) == 1 and status["scheduler"]["running"] is False
    assert status["board_freshness"]["pin_count"] == 2
    missing = await sync.sync_status("https://www.pinterest.com/nobody/x/", ctx=_ctx(env.db))
    assert missing["error"] and "not indexed" in missing["message"]
    err = await sync.sync_board("https://www.pinterest.com/nobody/x/", ctx=_ctx(env.db))
    assert err["error"]


async def test_index_board_force_refresh_reconciles_and_reports_freshness(env, monkeypatch):
    src = FakeSource(["1", "2"], pin_count=2)
    monkeypatch.setattr(sync, "board_source_for", lambda board: src)
    await sync.reconcile_board(env.db, BOARD, lc=env.lc, source=src)
    src.pin_ids = ["1", "2", "3"]
    src.pin_count = 3
    out = await pipeline.index_board(BOARD, force_refresh=True, ctx=_ctx(env.db))
    assert not out.get("error"), out
    assert out["scraped"] == 1 and out["images"] == 3 and out["newly_embedded"] == 1
    assert out["sync"]["pins_added"] == 1 and out["board_freshness"]["stale"] is False
    # the sync itself did not embed (embed=False); index_board's own step did
    assert [e["kind"] for e in env.embeds] == ["refs:sync", "refs:index_board"]
    plain = await pipeline.index_board(BOARD, ctx=_ctx(env.db))
    assert plain["scraped"] == 0 and "sync" not in plain and src.listings == 2


# ─── scheduler ───


async def test_sync_pass_isolates_failures_and_orders_owner_first(env):
    now = datetime.now(UTC).isoformat()
    await upsert_board(env.db, "https://www.pinterest.com/h/one/", "one", 1, now,
                       owner_id="acct-1", source_type="pinterest_http")
    await upsert_board(env.db, "https://www.pinterest.com/o/bad/", "bad", 1, now,
                       owner_id="local-owner", source_type="pinterest_http")
    await upsert_board(env.db, "met:search", "met", 1, now, owner_id="local-owner",
                       source_type="met")
    calls: list[tuple[str, bool]] = []

    async def fake_reconcile(db, url, *, lc, account, force, trigger, embed):
        calls.append((url, embed))
        if "bad" in url:
            raise RuntimeError("feed down")
        return sync.SyncOutcome("pinterest_http", url, 1, 1, "success", pins_added=2)

    slept: list[float] = []

    async def fake_sleep(s):
        slept.append(s)

    stats = await sync.sync_pass(env.db, env.lc, reconcile=fake_reconcile, sleep=fake_sleep)
    assert [u for u, _ in calls] == [BOARD, "https://www.pinterest.com/o/bad/"]
    assert stats == {"boards": 2, "synced": 1, "skipped": 0, "failed": 1, "pins_added": 2,
                     "pins_removed": 0}
    assert slept == [sync.SYNC_BOARD_GAP_S]
    calls.clear()
    stats = await sync.sync_pass(env.db, env.lc, include_hosted=True, reconcile=fake_reconcile,
                                 sleep=fake_sleep)
    assert stats["boards"] == 3 and calls[-1] == ("https://www.pinterest.com/h/one/", False)
    assert all(embed for url, embed in calls[:2])  # owner boards embed; hosted do not


async def test_sync_loop_runs_a_pass_and_stops(env, monkeypatch):
    stop = asyncio.Event()
    passes: list[str] = []

    async def fake_reconcile(db, url, **kw):
        passes.append(url)
        return sync.SyncOutcome("pinterest_http", url, 1, 1, "skipped")

    async def fake_sleep(s):
        if passes:
            stop.set()

    monkeypatch.setattr(sync, "_SCHEDULER", dict(sync._SCHEDULER))
    await sync.sync_loop(lambda: env.lc, interval_min=30, stop=stop, sleep=fake_sleep,
                         rng=random.Random(1), reconcile=fake_reconcile)
    assert passes == [BOARD] and sync._SCHEDULER["passes"] == 1
    assert sync._SCHEDULER["last_pass_at"]


async def test_start_scheduler_honours_interval_and_floor(monkeypatch):
    monkeypatch.setenv("SETWALL_SYNC_INTERVAL_MIN", "0")
    assert sync.start_scheduler(lambda: {}) is None
    monkeypatch.setenv("SETWALL_SYNC_INTERVAL_MIN", "5")
    assert sync.sync_interval_min() == sync.SYNC_INTERVAL_FLOOR_MIN
    monkeypatch.setenv("SETWALL_SYNC_INTERVAL_MIN", "junk")
    assert sync.sync_interval_min() == 0
    monkeypatch.setenv("SETWALL_SYNC_INTERVAL_MIN", "45")
    monkeypatch.setattr(sync, "_SCHEDULER", dict(sync._SCHEDULER))
    task = sync.start_scheduler(lambda: {})
    assert task is not None and sync.scheduler_state()["running"] is True
    assert sync.scheduler_state()["interval_min"] == 45
    await sync.stop_scheduler(timeout_s=1.0)
    assert sync.scheduler_state()["running"] is False and sync._SCHEDULER["task"] is None
    monkeypatch.setenv("SETWALL_SYNC_HOSTED_BOARDS", "1")
    assert sync.scheduler_state()["hosted_boards"] is True
