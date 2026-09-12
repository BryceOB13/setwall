"""Tests for the plain-HTTP surface: account creation and the REST facade."""

from __future__ import annotations

import json
from typing import Any

from setwall import provisioning, server


class _Req:
    """Minimal starlette-Request stand-in.

    ``body`` is what ``request.json()`` returns; ``raw``, when given, is a
    body that is not JSON, so ``request.json()`` raises as starlette's does;
    ``query`` stands in for ``request.query_params``.
    """

    def __init__(self, body: dict[str, Any] | None = None, headers: dict[str, str] | None = None,
                 ip: str = "203.0.113.5", *, raw: bytes | None = None,
                 query: dict[str, str] | None = None):
        self._body = body or {}
        self._raw = raw
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}
        self.client = type("C", (), {"host": ip})()
        self.query_params = query or {}

    async def json(self):
        if self._raw is not None:
            return json.loads(self._raw)
        return self._body

    async def body(self):
        return self._raw or b""


def _fresh() -> None:
    provisioning.reset_creation_limiter()


def _fake_store(monkeypatch):
    from tests.test_billing_identity import FakeStore

    store = FakeStore()
    monkeypatch.setattr("setwall.identity.AccountStore", lambda: store)
    return store


def test_account_creation_rate_limit_per_ip():
    _fresh()
    assert provisioning.creation_allowed("1.2.3.4")
    assert provisioning.creation_allowed("1.2.3.4")
    assert provisioning.creation_allowed("1.2.3.4")
    assert not provisioning.creation_allowed("1.2.3.4")  # 4th within the hour
    assert provisioning.creation_allowed("5.6.7.8")  # other IPs unaffected


def test_account_creation_daily_global_cap():
    _fresh()
    import time
    day = time.strftime("%Y-%m-%d")
    provisioning._DAY[day] = 200
    assert not provisioning.creation_allowed("9.9.9.9")


def test_account_creation_limits_default_and_read_the_environment(monkeypatch):
    monkeypatch.delenv(provisioning.PER_IP_HOUR_ENV, raising=False)
    monkeypatch.delenv(provisioning.PER_DAY_ENV, raising=False)
    assert provisioning.creation_limits() == (3, 200)
    monkeypatch.setenv(provisioning.PER_IP_HOUR_ENV, "5")
    monkeypatch.setenv(provisioning.PER_DAY_ENV, "1000")
    assert provisioning.creation_limits() == (5, 1000)
    _fresh()
    for _ in range(5):
        assert provisioning.creation_allowed("1.2.3.4")
    assert not provisioning.creation_allowed("1.2.3.4")


def test_account_creation_limits_cannot_be_switched_off_by_a_bad_value(monkeypatch):
    """Zero, a negative number or a typo falls back to the default limit."""
    for bad in ("0", "-1", "many", " "):
        monkeypatch.setenv(provisioning.PER_IP_HOUR_ENV, bad)
        monkeypatch.setenv(provisioning.PER_DAY_ENV, bad)
        assert provisioning.creation_limits() == (3, 200)


async def test_account_creation_rejects_garbage_email(monkeypatch):
    _fresh()
    resp = await server._create_account_http(_Req({"email": "not-an-email"}))
    assert resp.status_code == 400


async def test_account_creation_mints_token_once(monkeypatch):
    _fresh()
    from tests.test_billing_identity import FakeStore

    store = FakeStore()
    monkeypatch.setattr("setwall.identity.AccountStore", lambda: store)
    resp = await server._create_account_http(_Req({"email": "artist@example.com"}))
    assert resp.status_code == 200
    body = json.loads(resp.body)
    assert body["api_token"].startswith("sw_")
    assert body["tier"] == "free"
    assert body["account_id"] in store.accounts
    # stored hashed, never in the clear
    assert body["api_token"] not in json.dumps(store.accounts)


def test_http_ctx_shape_reaches_account_resolution():
    """The stub ctx must look enough like an MCP Context that the SAME auth
    path runs: a request with no Bearer on the HTTP surface is refused."""
    import pytest

    from setwall.exceptions import SetwallError

    ctx = server._http_ctx(_Req(headers={}))
    with pytest.raises(SetwallError, match="API token"):
        server.account_from_ctx(ctx)


def test_http_ctx_extracts_bearer():
    ctx = server._http_ctx(_Req(headers={"Authorization": "Bearer sw_abc123"}))
    assert server.account_from_ctx(ctx) == "sw_abc123"


async def test_rest_facade_initializes_state_before_first_mcp_session(tmp_path, monkeypatch):
    """FastMCP enters the lifespan at the first MCP session, not at app boot,
    so a REST request can arrive first. The facade must initialize its own
    state."""
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "t.sqlite"))
    from setwall import server

    server.HTTP_STATE.clear()
    server._HTTP_STATE_LOCK = None
    try:
        await server._ensure_http_state()
        assert "accounts" in server.HTTP_STATE
        assert "db" in server.HTTP_STATE
        assert "anthropic_client" in server.HTTP_STATE
        # Idempotent: second call must not rebuild.
        db_first = server.HTTP_STATE["db"]
        await server._ensure_http_state()
        assert server.HTTP_STATE["db"] is db_first
    finally:
        db = server.HTTP_STATE.get("db")
        if db is not None:
            await db.close()
        server.HTTP_STATE.clear()


# ── CORS, byte-serving and the edit routes (the editor door, 2026-09-02) ──


def _client():
    from starlette.testclient import TestClient

    # No `with`: the MCP session manager's lifespan must not start here.
    return TestClient(server.build_http_app("streamable-http"))


def test_cors_origins_parse(monkeypatch):
    monkeypatch.delenv("SETWALL_CORS_ORIGINS", raising=False)
    assert server.cors_origins() == ["*"]
    monkeypatch.setenv("SETWALL_CORS_ORIGINS", " https://a.example ,http://localhost:8188,, ")
    assert server.cors_origins() == ["https://a.example", "http://localhost:8188"]
    monkeypatch.setenv("SETWALL_CORS_ORIGINS", " , ")
    assert server.cors_origins() == ["*"]


def test_cors_preflight_and_simple_request(monkeypatch):
    monkeypatch.delenv("SETWALL_CORS_ORIGINS", raising=False)
    client = _client()
    pre = client.options(
        "/api/v1/select",
        headers={"Origin": "http://localhost:8188", "Access-Control-Request-Method": "POST",
                 "Access-Control-Request-Headers": "authorization, x-llm-provider"},
    )
    assert pre.status_code == 200
    assert pre.headers["access-control-allow-origin"] == "*"
    assert "POST" in pre.headers["access-control-allow-methods"]
    allowed = pre.headers["access-control-allow-headers"].lower()
    assert "authorization" in allowed and "x-llm-provider" in allowed
    assert "access-control-allow-credentials" not in pre.headers  # never with '*'
    simple = client.get("/health", headers={"Origin": "http://localhost:8188"})
    assert simple.status_code == 200
    assert simple.headers["access-control-allow-origin"] == "*"
    assert "mcp-session-id" in simple.headers["access-control-expose-headers"].lower()
    # a request without Origin is untouched (provider fetchers, curl, the node)
    assert "access-control-allow-origin" not in client.get("/health").headers


def test_cors_explicit_origins_allow_credentials(monkeypatch):
    monkeypatch.setenv("SETWALL_CORS_ORIGINS", "https://panel.example")
    client = _client()
    ok = client.get("/health", headers={"Origin": "https://panel.example"})
    assert ok.headers["access-control-allow-origin"] == "https://panel.example"
    assert ok.headers["access-control-allow-credentials"] == "true"
    other = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in other.headers


async def _seed_http_state(tmp_path, monkeypatch):
    """A fresh SQLite behind HTTP_STATE, data roots under tmp_path."""
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "t.sqlite"))
    monkeypatch.setenv("SETWALL_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("GENERATED_ASSETS_DIR", str(tmp_path / "data" / "generated"))
    monkeypatch.setenv("SETWALL_TRANSPORT", "streamable-http")
    monkeypatch.delenv("SETWALL_PUBLIC_URL", raising=False)
    server.HTTP_STATE.clear()
    server._HTTP_STATE_LOCK = None
    await server._ensure_http_state()
    return server.HTTP_STATE["db"]


async def _close_http_state():
    db = server.HTTP_STATE.get("db")
    if db is not None:
        await db.close()
    server.HTTP_STATE.clear()


def _accounts(monkeypatch, *, token_to_account):
    """Token → account without Supabase, behind the real resolve_cached (so
    every module's imported copy of it sees the same accounts)."""
    from setwall.exceptions import SetwallError

    async def fake(bearer, store):
        try:
            return token_to_account[bearer]
        except KeyError:
            raise SetwallError("Unknown token") from None

    monkeypatch.setattr("setwall.identity.resolve_account", fake)
    server._ACCOUNT_CACHE.clear()


async def test_byte_routes_scope_and_headers(tmp_path, monkeypatch):
    from PIL import Image

    from setwall.database import insert_asset, upsert_board, upsert_pin
    from setwall.identity import _LOCAL_OWNER, Account

    db = await _seed_http_state(tmp_path, monkeypatch)
    try:
        hosted = Account(id="acct-1", email="a@example.com", tier="studio")
        other = Account(id="acct-2", email="b@example.com", tier="free")
        _accounts(monkeypatch, token_to_account={"sw_a": hosted, "sw_b": other,
                                                 "sw_owner": _LOCAL_OWNER})
        images = tmp_path / "data" / "images"
        images.mkdir(parents=True)
        png = images / "pin.png"
        Image.new("RGB", (8, 8), (1, 2, 3)).save(png, "PNG")
        h = "ab" * 32
        bid = await upsert_board(db, "https://p/board", "b", 1, "2026-09-02", owner_id="acct-1")
        await upsert_pin(db, bid, "https://p/pin/1", None, None, "https://cdn/1.png",
                         local_image_path=str(png), content_hash=h, mime_type="image/png")
        gen = tmp_path / "data" / "generated" / "sound"
        gen.mkdir(parents=True)
        mp3 = gen / "s.mp3"
        mp3.write_bytes(b"ID3" + b"\x00" * 20)
        owned = await insert_asset(db, "sound", str(mp3), mime_type="audio/mpeg",
                                   owner_id="acct-1")
        legacy = await insert_asset(db, "sound", str(mp3), mime_type="audio/mpeg",
                                    metadata_json=json.dumps({"owner_id": "acct-1"}))
        ledger = await insert_asset(db, "video_ledger", "", owner_id="acct-1")
        outside = tmp_path / "secret.txt"
        outside.write_text("nope")
        escaped = await insert_asset(db, "sound", str(outside), owner_id="acct-1")

        client = _client()
        a = {"Authorization": "Bearer sw_a"}
        r = client.get(f"/api/v1/images/{h}", headers=a)
        assert r.status_code == 200 and r.headers["content-type"] == "image/png"
        assert int(r.headers["content-length"]) == png.stat().st_size
        assert "location" not in r.headers and "etag" in r.headers
        head = client.head(f"/api/v1/images/{h}", headers=a)
        assert head.status_code == 200 and head.content == b""
        assert head.headers["content-length"] == r.headers["content-length"]
        assert head.headers["content-type"] == "image/png"
        # scoping: another account, no token, bad hash, unknown hash → 404 / 401
        b = {"Authorization": "Bearer sw_b"}
        assert client.get(f"/api/v1/images/{h}", headers=b).status_code == 404
        assert client.get(f"/api/v1/images/{h}").status_code == 401
        zzz = {"Authorization": "Bearer sw_zzz"}
        assert client.get(f"/api/v1/images/{h}", headers=zzz).status_code == 401
        assert client.get("/api/v1/images/not-a-hash", headers=a).status_code == 404
        assert client.get(f"/api/v1/images/{'cd' * 32}", headers=a).status_code == 404
        # the owner sees everything
        owner = {"Authorization": "Bearer sw_owner"}
        assert client.get(f"/api/v1/images/{h}", headers=owner).status_code == 200

        # assets: the column and the legacy metadata owner both count
        for aid in (owned, legacy):
            ok = client.get(f"/api/v1/assets/{aid}", headers=a)
            assert ok.status_code == 200 and ok.headers["content-type"] == "audio/mpeg"
            assert client.head(f"/api/v1/assets/{aid}", headers=a).status_code == 200
        assert client.get(f"/api/v1/assets/{owned}", headers=b).status_code == 404
        assert client.get(f"/api/v1/assets/{ledger}", headers=a).status_code == 410
        # a row pointing outside the served roots is a 404 for a token account
        assert client.get(f"/api/v1/assets/{escaped}", headers=a).status_code == 404
        assert client.get(f"/api/v1/assets/{escaped}", headers=owner).status_code == 200
        assert client.get("/api/v1/assets/999", headers=a).status_code == 404
        assert client.get("/api/v1/assets/abc", headers=a).status_code == 404  # int converter
    finally:
        await _close_http_state()


def test_serving_helpers(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from setwall import serving
    from setwall.identity import _LOCAL_OWNER, Account

    monkeypatch.delenv("SETWALL_PUBLIC_URL", raising=False)
    req = SimpleNamespace(base_url="http://127.0.0.1:8000/")
    assert serving.public_base(req) == "http://127.0.0.1:8000"
    assert serving.public_base(None) == ""
    monkeypatch.setenv("SETWALL_PUBLIC_URL", "https://setwall.example.test/")
    assert serving.public_base(req) == "https://setwall.example.test"
    assert serving.asset_url("https://x", 5) == "https://x/api/v1/assets/5"
    assert serving.image_url("https://x", "ff" * 32).endswith("/api/v1/images/" + "ff" * 32)
    hosted = Account(id="acct-1", email="a@example.com", tier="free")
    assert serving.asset_visible({"owner_id": "acct-1"}, hosted)
    legacy_row = {"owner_id": None, "metadata_json": '{"owner_id":"acct-1"}'}
    assert serving.asset_visible(legacy_row, hosted)
    assert not serving.asset_visible({"owner_id": "acct-2", "metadata_json": "{bad"}, hosted)
    assert serving.asset_visible({"owner_id": "acct-2"}, _LOCAL_OWNER)
    assert serving.visible_image([{"board_owner": None}], _LOCAL_OWNER) is not None
    assert serving.visible_image([{"board_owner": None}], hosted) is None
    assert serving.visible_image([{"board_owner": "acct-1"}], hosted) == {"board_owner": "acct-1"}
    assert not serving.path_is_served(None)
    assert not serving.path_is_served(tmp_path / "missing.png")
    monkeypatch.setenv("SETWALL_DATA_DIR", str(tmp_path / "d"))
    inside = tmp_path / "d" / "images" / "a.png"
    inside.parent.mkdir(parents=True)
    inside.write_bytes(b"x")
    assert serving.path_is_served(inside)
    assert not serving.path_is_served(tmp_path / "d")  # a directory is never served
    outside = tmp_path / "o.png"
    outside.write_bytes(b"x")
    assert not serving.path_is_served(outside) and serving.path_is_served(outside, is_owner=True)


async def test_edit_routes_and_export_sidecars(tmp_path, monkeypatch):
    from setwall import edit
    from setwall.identity import Account

    db = await _seed_http_state(tmp_path, monkeypatch)
    try:
        hosted = Account(id="acct-1", email="a@example.com", tier="studio")
        _accounts(monkeypatch, token_to_account={"sw_a": hosted})
        a = {"Authorization": "Bearer sw_a"}

        async def probe(path):
            return {"duration_ms": 10_000, "fps": 25.0, "width": 1280, "height": 720}

        async def shots(path, *, threshold=0.3):
            return [4.0]

        async def run(args):
            if args[0] == "ffmpeg":
                from pathlib import Path

                Path(args[-1]).parent.mkdir(parents=True, exist_ok=True)
                Path(args[-1]).write_bytes(b"mp4")
            elif args[0] == "ffprobe":
                return 0, json.dumps({"streams": [{"codec_type": "audio"}]}), ""
            return 0, "", ""

        monkeypatch.setattr(edit, "probe_media", probe)
        monkeypatch.setattr(edit, "detect_shots", shots)
        monkeypatch.setattr(edit, "_run", run)
        monkeypatch.setattr(edit, "_tool", lambda name: name)
        # test_edit's TestTools rebinds edit._data_root for the whole process;
        # pin it here so the served-roots check sees this test's directory.
        monkeypatch.setattr(edit, "_data_root", lambda: tmp_path / "data" / "edits")
        src = tmp_path / "data" / "edits" / "in.mp4"
        src.parent.mkdir(parents=True)
        src.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32)

        client = _client()
        created = client.post("/api/v1/edits", json={"source": str(src), "name": "R"}, headers=a)
        assert created.status_code == 200, created.text
        eid = created.json()["edit_id"]
        assert created.json()["cuts"][0]["timestamp_ms"] == 4000
        assert client.get("/api/v1/edits", headers=a).json()["edits"][0]["id"] == eid
        assert client.get("/api/v1/edits").status_code == 401  # no token
        status = client.get(f"/api/v1/edits/{eid}", headers=a).json()
        assert status["fps"] == 25.0 and status["markers"] == []
        # a rendered marker so the export has an inserted clip
        marker = await edit.add_marker(db, eid, timestamp_ms=4000, kind="transition",
                                       owner_id="acct-1", is_owner=False)
        clip = src.parent / "rendered.mp4"
        clip.write_bytes(b"mp4")
        await db.execute("UPDATE edit_markers SET clip_path = ?, status = 'rendered' WHERE id = ?",
                         (str(clip), marker["id"]))
        await db.commit()
        exported = client.post(f"/api/v1/edits/{eid}/export",
                               json={"out_path": str(tmp_path / "escape.mp4"),
                                     "include_cuts": True}, headers=a)
        body = exported.json()
        assert exported.status_code == 200, body
        assert body["path"] != str(tmp_path / "escape.mp4")  # hosted: out_path ignored
        tlm = body["timeline"]
        assert tlm["otio"].endswith("_setwall.otio") and tlm["edl"].endswith("_setwall.edl")
        assert tlm["fps"] == 25.0 and tlm["non_drop_frame"] and tlm["cuts_as_markers"]
        from pathlib import Path

        doc = json.loads(Path(tlm["otio"]).read_text())
        assert doc["OTIO_SCHEMA"] == "Timeline.1"
        names = [m["name"] for m in doc["tracks"]["children"][0]["markers"]]
        assert names == ["transition", "cut 000"]
        assert "FCM: NON-DROP FRAME" in Path(tlm["edl"]).read_text()
        formats = {x["format"]: x for x in body["assets"]}
        assert set(formats) == {"mp4", "otio", "edl"}
        assert formats["otio"]["url"].endswith(f"/api/v1/assets/{formats['otio']['id']}")
        got = client.get(formats["edl"]["url"].replace("http://testserver", ""), headers=a)
        assert got.status_code == 200 and got.headers["content-type"].startswith("text/plain")
        otio_url = formats["otio"]["url"].replace("http://testserver", "")
        assert client.get(otio_url, headers=a).json()["OTIO_SCHEMA"] == "Timeline.1"
        detail = client.get(f"/api/v1/edits/{eid}", headers=a).json()["exports"][0]["detail"]
        assert json.loads(detail)["timeline"]["markers"] == 1
        # timeline can be switched off
        plain = client.post(f"/api/v1/edits/{eid}/export", json={"timeline": False},
                            headers=a).json()
        assert plain["timeline"] is None and [x["format"] for x in plain["assets"]] == ["mp4"]
    finally:
        await _close_http_state()


async def test_sync_routes(tmp_path, monkeypatch):
    """POST /api/v1/boards/sync reconciles; GET lists runs + scheduler state."""
    from datetime import UTC, datetime

    from setwall import sync
    from setwall.database import upsert_board
    from setwall.identity import Account
    from setwall.sources.base import SourceImage

    db = await _seed_http_state(tmp_path, monkeypatch)
    try:
        hosted = Account(id="acct-1", email="a@example.com", tier="studio")
        _accounts(monkeypatch, token_to_account={"sw_a": hosted})
        a = {"Authorization": "Bearer sw_a"}
        board = "https://www.pinterest.com/tester/synced/"
        await upsert_board(db, board, "synced", 0, datetime.now(UTC).isoformat(),
                           owner_id="acct-1", source_type="pinterest_http")

        class Src:
            kind = "pinterest_http"

            async def probe(self, b):
                return {"pin_count": 1, "signature": "sig", "requests": 2}

            async def list_pins(self, b, *, limit):
                return [SourceImage(source_id="1", image_url="https://i/1.png",
                                    page_url="https://www.pinterest.com/pin/1/")], False, 1

        async def fake_download(url, database_dir):
            from pathlib import Path

            from PIL import Image

            p = Path(database_dir) / "images" / "abc.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (4, 4)).save(p, "PNG")
            return str(p), "abc", 4, 4, 10, "image/png"

        async def fake_embed(lc, account, store, missing, refs, *, kind, extra_reserve=0):
            return 0

        monkeypatch.setattr(sync, "board_source_for", lambda b: Src())
        monkeypatch.setattr("setwall.scraper.download_image", fake_download)
        monkeypatch.setattr("setwall.pipeline._embed_metered", fake_embed)
        client = _client()
        assert client.post("/api/v1/boards/sync", json={"board_url": board}).status_code == 401
        r = client.post("/api/v1/boards/sync", json={"board_url": board, "force": True},
                        headers=a)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == "success" and body["pins_added"] == 1
        assert body["board_freshness"]["stale"] is False
        r = client.post("/api/v1/boards/sync", json={"board_url": "https://www.pinterest.com/x/y/"},
                        headers=a)
        assert r.status_code == 400 and "not indexed" in r.json()["message"]
        r = client.get("/api/v1/boards/sync", params={"board_url": board}, headers=a)
        assert r.status_code == 200
        assert len(r.json()["runs"]) == 1 and r.json()["scheduler"]["running"] is False
        r = client.get("/api/v1/boards/sync", headers=a)
        assert r.status_code == 200 and r.json()["runs"][0]["owner_id"] == "acct-1"
    finally:
        await _close_http_state()


# ── account creation: POST /api/v1/accounts ─────────────────────────────────


async def test_account_creation_rejects_an_unknown_tier():
    _fresh()
    resp = await server._create_account_http(
        _Req({"email": "artist@example.com", "tier": "gold"})
    )
    assert resp.status_code == 400
    assert json.loads(resp.body)["error"] == "Tier must be free, studio or auteur."


async def test_account_creation_with_a_paid_tier_returns_a_checkout_link(monkeypatch):
    _fresh()
    store = _fake_store(monkeypatch)
    monkeypatch.setenv("STRIPE_SECRET_KEY", "sk_test_placeholder")
    seen: dict[str, str] = {}

    async def fake_checkout(account_id: str, email: str, lookup_key: str) -> str:
        seen.update(account_id=account_id, email=email, lookup_key=lookup_key)
        return "https://checkout.stripe.com/c/pay/cs_test_1"

    monkeypatch.setattr("setwall.billing.checkout_url", fake_checkout)
    resp = await server._create_account_http(
        _Req({"email": "director@example.com", "tier": "studio"})
    )
    assert resp.status_code == 200
    body = json.loads(resp.body)
    assert body["checkout_url"] == "https://checkout.stripe.com/c/pay/cs_test_1"
    # The account always opens free; the tier lands when the receipt does.
    assert body["tier"] == "free"
    assert body["requested_tier"] == "studio"
    assert seen["lookup_key"] == "setwall_studio_monthly"
    assert seen["email"] == "director@example.com"
    assert seen["account_id"] in store.accounts
    assert store.accounts[seen["account_id"]]["tier"] == "free"


async def test_account_creation_with_a_paid_tier_and_no_stripe_has_no_checkout_link(
    monkeypatch,
):
    _fresh()
    _fake_store(monkeypatch)
    monkeypatch.delenv("STRIPE_SECRET_KEY", raising=False)
    resp = await server._create_account_http(
        _Req({"email": "director@example.com", "tier": "auteur"})
    )
    assert resp.status_code == 200
    body = json.loads(resp.body)
    assert body["checkout_url"] is None
    assert body["tier"] == "free"
    assert body["api_token"].startswith("sw_")


async def test_account_creation_reply_says_where_the_token_goes(monkeypatch):
    _fresh()
    _fake_store(monkeypatch)
    monkeypatch.setenv("SETWALL_PUBLIC_URL", "https://setwall.example.test/")
    resp = await server._create_account_http(_Req({"email": "artist@example.com"}))
    body = json.loads(resp.body)
    assert body["mcp_url"] == "https://setwall.example.test/mcp"
    entry = body["config"]["mcpServers"]["setwall"]
    assert entry["url"] == body["mcp_url"]
    assert entry["headers"]["Authorization"] == f"Bearer {body['api_token']}"
    assert resp.headers["cache-control"] == "no-store"


async def test_account_creation_refuses_a_body_that_is_not_json(monkeypatch):
    """A form-encoded body is not accepted: the endpoint is JSON only, and the
    refusal is JSON too. No account is made and no attempt is counted."""
    _fresh()
    store = _fake_store(monkeypatch)
    resp = await server._create_account_http(_Req(
        raw=b"email=artist%40example.com&tier=free",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    ))
    assert resp.status_code == 400
    assert resp.headers["content-type"].startswith("application/json")
    assert json.loads(resp.body)["error"] == provisioning.ERRORS["not_json"]
    assert store.accounts == {}
    assert provisioning._HITS == {}


async def test_account_creation_over_the_limit_returns_429(monkeypatch):
    _fresh()
    store = _fake_store(monkeypatch)
    for _ in range(3):
        assert provisioning.creation_allowed("203.0.113.5")
    resp = await server._create_account_http(_Req({"email": "artist@example.com"}))
    assert resp.status_code == 429
    assert json.loads(resp.body)["error"] == provisioning.ERRORS["rate"]
    assert store.accounts == {}


async def test_a_bad_request_does_not_consume_a_rate_limit_attempt():
    _fresh()
    for _ in range(5):
        resp = await server._create_account_http(_Req({"email": "nope"}))
        assert resp.status_code == 400
    assert provisioning._HITS == {}


async def test_account_creation_without_an_account_store_returns_503(monkeypatch):
    _fresh()
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SETWALL_SUPABASE_SERVICE_KEY", raising=False)
    resp = await server._create_account_http(_Req({"email": "artist@example.com"}))
    assert resp.status_code == 503
    assert json.loads(resp.body)["error"] == provisioning.ERRORS["closed"]


async def test_account_creation_reports_a_duplicate_email(monkeypatch):
    _fresh()
    from setwall.identity import AccountExistsError

    store = _fake_store(monkeypatch)

    async def conflict(email: str, tier: str = "free"):
        raise AccountExistsError("Account store write refused (accounts)")

    monkeypatch.setattr(store, "create_account", conflict)
    resp = await server._create_account_http(_Req({"email": "artist@example.com"}))
    assert resp.status_code == 409
    assert json.loads(resp.body)["error"] == provisioning.ERRORS["duplicate"]


def test_mcp_url_prefers_the_public_url_then_the_forwarded_host(monkeypatch):
    from setwall.provisioning import mcp_url_for

    monkeypatch.setenv("SETWALL_PUBLIC_URL", "https://setwall.example.test/")
    assert mcp_url_for(_Req()) == "https://setwall.example.test/mcp"
    monkeypatch.delenv("SETWALL_PUBLIC_URL")
    req = _Req(headers={"X-Forwarded-Proto": "https", "Host": "setwall.example.test"})
    assert mcp_url_for(req) == "https://setwall.example.test/mcp"


def test_the_refusals_are_a_fixed_set():
    assert set(provisioning.ERRORS) == {
        "not_json", "bad_email", "bad_tier", "rate", "closed", "duplicate",
        "unavailable", "admin_off", "admin_auth", "admin_body",
    }
    assert provisioning.ERRORS["duplicate"].startswith("That email already has an account.")
    assert "cannot be looked up again" in provisioning.ERRORS["duplicate"]


# ── what the HTTP app serves ────────────────────────────────────────────────


def test_the_http_app_serves_exactly_the_documented_routes():
    """The server is an API: MCP, the REST facade, account creation, the
    billing webhook and a health probe. A route added without a line in the
    README's REST table fails here."""
    from starlette.testclient import TestClient

    paths = {getattr(route, "path", "") for route in server.build_http_app().routes}
    assert paths == {
        "/health",
        "/mcp",
        "/stripe/webhook",
        "/api/v1/accounts",
        "/api/v1/admin/accounts",
        "/api/v1/account",
        "/api/v1/provider_keys",
        "/api/v1/index",
        "/api/v1/select",
        "/api/v1/generate",
        "/api/v1/keep",
        "/api/v1/export",
        "/api/v1/upload",
        "/api/v1/boards/sync",
        "/api/v1/edits",
        "/api/v1/edits/{edit_id:int}",
        "/api/v1/edits/{edit_id:int}/export",
        "/api/v1/assets/{asset_id:int}",
        "/api/v1/images/{content_hash}",
    }
    client = TestClient(server.build_http_app())
    root = client.get("/")
    assert root.status_code == 404
    assert "text/html" not in root.headers.get("content-type", "")
    assert client.get("/health").headers["content-type"].startswith("application/json")


def test_health_reports_where_the_source_is_published(monkeypatch):
    from starlette.testclient import TestClient

    client = TestClient(server.build_http_app())
    monkeypatch.delenv("SETWALL_SOURCE_URL", raising=False)
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["source"] == server.DEFAULT_SOURCE_URL
    assert body["license"] == "AGPL-3.0-only"
    monkeypatch.setenv("SETWALL_SOURCE_URL", "https://git.example.test/fork")
    assert client.get("/health").json()["source"] == "https://git.example.test/fork"
    # Only an http(s) URL is accepted; anything else falls back to the default.
    monkeypatch.setenv("SETWALL_SOURCE_URL", "javascript:alert(1)")
    assert client.get("/health").json()["source"] == server.DEFAULT_SOURCE_URL


# ── the client address and the creation limiter ─────────────────────────────


def test_forwarded_for_is_ignored_without_a_trusted_proxy(monkeypatch):
    monkeypatch.delenv(provisioning.TRUSTED_PROXIES_ENV, raising=False)
    req = _Req(headers={"X-Forwarded-For": "198.51.100.7"}, ip="203.0.113.5")
    assert provisioning.client_address(req) == "203.0.113.5"


def test_forwarded_for_is_ignored_when_the_peer_is_not_the_trusted_proxy(monkeypatch):
    monkeypatch.setenv(provisioning.TRUSTED_PROXIES_ENV, "10.0.0.0/8")
    req = _Req(headers={"X-Forwarded-For": "198.51.100.7"}, ip="203.0.113.5")
    assert provisioning.client_address(req) == "203.0.113.5"


def test_a_trusted_proxy_supplies_the_rightmost_untrusted_hop(monkeypatch):
    """The left of the header is client-controlled; only the hop the proxy
    itself appended is believed."""
    monkeypatch.setenv(provisioning.TRUSTED_PROXIES_ENV, "10.0.0.0/8, 192.0.2.1, not-a-network")
    spoofed = _Req(headers={"X-Forwarded-For": "1.1.1.1, 198.51.100.7"}, ip="10.1.2.3")
    assert provisioning.client_address(spoofed) == "198.51.100.7"
    chained = _Req(headers={"X-Forwarded-For": "198.51.100.7, 192.0.2.1"}, ip="10.1.2.3")
    assert provisioning.client_address(chained) == "198.51.100.7"
    bare = _Req(headers={}, ip="10.1.2.3")
    assert provisioning.client_address(bare) == "10.1.2.3"


async def test_a_spoofed_forwarded_header_does_not_evade_the_limit(monkeypatch):
    _fresh()
    monkeypatch.delenv(provisioning.TRUSTED_PROXIES_ENV, raising=False)
    store = _fake_store(monkeypatch)
    codes = []
    for n in range(5):
        resp = await server._create_account_http(_Req(
            {"email": f"artist{n}@example.com"},
            headers={"X-Forwarded-For": f"198.51.100.{n}"},
        ))
        codes.append(resp.status_code)
    assert codes == [200, 200, 200, 429, 429]
    assert len(store.accounts) == 3


def test_a_full_address_table_refuses_new_addresses_and_keeps_live_counts(monkeypatch):
    _fresh()
    monkeypatch.setattr(provisioning, "_MAX_TRACKED_IPS", 2)
    assert provisioning.creation_allowed("192.0.2.1", per_ip_hour=1)
    assert provisioning.creation_allowed("192.0.2.2", per_ip_hour=1)
    assert not provisioning.creation_allowed("192.0.2.3", per_ip_hour=1)
    assert not provisioning.creation_allowed("192.0.2.1", per_ip_hour=1)  # still counted
    provisioning._HITS["192.0.2.2"] = [0.0]  # aged out
    assert provisioning.creation_allowed("192.0.2.3", per_ip_hour=1)
    assert "192.0.2.2" not in provisioning._HITS


async def test_an_unconfigured_store_does_not_consume_an_attempt(monkeypatch):
    _fresh()
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SETWALL_SUPABASE_SERVICE_KEY", raising=False)
    for _ in range(5):
        resp = await server._create_account_http(_Req({"email": "artist@example.com"}))
        assert resp.status_code == 503
    assert provisioning._HITS == {}


async def test_a_store_failure_is_a_503_not_a_client_error(monkeypatch):
    _fresh()
    from setwall.identity import AccountStoreUnavailableError

    store = _fake_store(monkeypatch)

    async def down(email: str, tier: str = "free"):
        raise AccountStoreUnavailableError("Account store write failed (accounts): HTTP 502")

    monkeypatch.setattr(store, "create_account", down)
    resp = await server._create_account_http(_Req({"email": "artist@example.com"}))
    assert resp.status_code == 503
    assert json.loads(resp.body)["error"] == provisioning.ERRORS["unavailable"]


async def test_the_store_client_types_a_conflict_and_an_outage(monkeypatch):
    import httpx
    import pytest

    from setwall import identity

    monkeypatch.setenv("SUPABASE_URL", "https://store.example.test")
    monkeypatch.setenv("SETWALL_SUPABASE_SERVICE_KEY", "service-key-placeholder")
    replies = iter([
        httpx.Response(409, json={"code": "23505", "message": "duplicate key value"}),
        httpx.Response(502, text="bad gateway"),
    ])
    real_client = httpx.AsyncClient

    def client(**kwargs):
        kwargs["transport"] = httpx.MockTransport(lambda request: next(replies))
        return real_client(**kwargs)

    monkeypatch.setattr(identity.httpx, "AsyncClient", client)
    store = identity.AccountStore()
    with pytest.raises(identity.AccountExistsError):
        await store.create_account("artist@example.com")
    with pytest.raises(identity.AccountStoreUnavailableError):
        await store.create_account("artist@example.com")


# ── operator provisioning: POST /api/v1/admin/accounts ──────────────────────

ADMIN = "operator-token-for-tests-0123456789abcdef"


def _admin_req(body, token=ADMIN):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return _Req(body, headers=headers)


async def test_operator_route_is_absent_without_a_token(monkeypatch):
    monkeypatch.delenv(provisioning.ADMIN_TOKEN_ENV, raising=False)
    store = _fake_store(monkeypatch)
    resp = await server._admin_create_accounts(
        _admin_req({"accounts": [{"email": "a@example.com"}]})
    )
    assert resp.status_code == 404
    assert store.accounts == {}


async def test_a_short_operator_token_leaves_the_route_absent(monkeypatch):
    monkeypatch.setenv(provisioning.ADMIN_TOKEN_ENV, "changeme")
    store = _fake_store(monkeypatch)
    resp = await server._admin_create_accounts(
        _admin_req({"accounts": [{"email": "a@example.com"}]}, token="changeme")
    )
    assert resp.status_code == 404
    assert store.accounts == {}


async def test_operator_route_refuses_a_missing_or_wrong_token(monkeypatch):
    monkeypatch.setenv(provisioning.ADMIN_TOKEN_ENV, ADMIN)
    store = _fake_store(monkeypatch)
    body = {"accounts": [{"email": "a@example.com"}]}
    for token in ("", "sw_an_account_token", ADMIN[:-1], ADMIN + "x"):
        resp = await server._admin_create_accounts(_admin_req(body, token=token))
        assert resp.status_code == 401, token
    assert store.accounts == {}


async def test_operator_route_creates_a_batch_on_any_tier_outside_the_limiter(monkeypatch):
    _fresh()
    monkeypatch.setenv(provisioning.ADMIN_TOKEN_ENV, ADMIN)
    store = _fake_store(monkeypatch)
    entries = [{"email": f"member{n}@example.com", "tier": "studio"} for n in range(10)]
    resp = await server._admin_create_accounts(_admin_req({"accounts": entries}))
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "no-store"
    body = json.loads(resp.body)
    assert body["created"] == 10
    assert [r["status"] for r in body["results"]] == ["created"] * 10
    assert all(r["api_token"].startswith("sw_") and r["tier"] == "studio"
               for r in body["results"])
    assert len({r["api_token"] for r in body["results"]}) == 10
    assert len(store.accounts) == 10
    assert provisioning._HITS == {}  # the public limiter was not touched


async def test_operator_route_reports_each_entry(monkeypatch):
    monkeypatch.setenv(provisioning.ADMIN_TOKEN_ENV, ADMIN)
    from setwall.identity import AccountExistsError, AccountStoreUnavailableError

    store = _fake_store(monkeypatch)
    real_create = store.create_account

    async def create(email: str, tier: str = "free"):
        if email == "taken@example.com":
            raise AccountExistsError("exists")
        if email == "down@example.com":
            raise AccountStoreUnavailableError("HTTP 502")
        return await real_create(email, tier)

    monkeypatch.setattr(store, "create_account", create)
    resp = await server._admin_create_accounts(_admin_req({"accounts": [
        {"email": "New@Example.com"},
        {"email": "new@example.com"},
        {"email": "taken@example.com"},
        {"email": "not-an-email"},
        {"email": "b@example.com", "tier": "gold"},
        {"email": "down@example.com"},
        "not-an-object",
    ]}))
    body = json.loads(resp.body)
    assert [r["status"] for r in body["results"]] == [
        "created", "exists", "exists", "invalid", "invalid", "failed", "invalid",
    ]
    assert body["created"] == 1
    assert body["results"][0]["email"] == "new@example.com"
    assert "api_token" not in body["results"][1]
    assert len(store.accounts) == 1


async def test_operator_route_bounds_the_batch(monkeypatch):
    monkeypatch.setenv(provisioning.ADMIN_TOKEN_ENV, ADMIN)
    store = _fake_store(monkeypatch)
    too_many = [{"email": f"m{n}@example.com"} for n in range(provisioning.MAX_BATCH + 1)]
    for bad in ({"accounts": too_many}, {"accounts": []}, {"email": "a@example.com"}, []):
        resp = await server._admin_create_accounts(_admin_req(bad))
        assert resp.status_code == 400
    assert store.accounts == {}


def test_the_operator_token_is_not_an_account_token(monkeypatch):
    """It opens the provisioning route and nothing else."""
    monkeypatch.setenv(provisioning.ADMIN_TOKEN_ENV, ADMIN)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    server._ACCOUNT_CACHE.clear()
    client = _client()
    resp = client.get("/api/v1/account", headers={"Authorization": f"Bearer {ADMIN}"})
    assert resp.status_code in (400, 401)
    assert resp.json()["error"] is True


# ── tokens on the HTTP transport ────────────────────────────────────────────


def test_a_missing_or_unknown_token_is_a_401_with_a_usable_remediation(monkeypatch):
    _accounts(monkeypatch, token_to_account={})
    client = _client()
    missing = client.get("/api/v1/account")
    assert missing.status_code == 401
    assert missing.json()["error_type"] == "AuthRequiredError"
    assert "Authorization: Bearer" in missing.json()["remediation"]


async def test_static_tools_also_require_a_token_over_http(monkeypatch):
    """The price list, the workflow list and the sound-prompt preview hold no
    account data, but over HTTP they answer accounts only."""
    from setwall import agents, costs, sound

    monkeypatch.setenv("SETWALL_TRANSPORT", "streamable-http")
    ctx = server._http_ctx(_Req(headers={}))
    for call in (
        costs.price_list_tool(ctx=ctx),
        agents.list_agent_workflows(ctx=ctx),
        sound.sfx_prompt_preview(ctx=ctx),
    ):
        result = await call
        assert result.get("error") is True
        assert result["error_type"] == "AuthRequiredError"


async def test_static_tools_answer_the_local_owner_on_stdio(monkeypatch):
    from setwall import costs

    monkeypatch.setenv("SETWALL_TRANSPORT", "stdio")
    assert "credits" in await costs.price_list_tool(ctx=None)


def test_the_billing_webhook_is_absent_without_a_webhook_secret(monkeypatch):
    monkeypatch.delenv("STRIPE_WEBHOOK_SECRET", raising=False)
    resp = _client().post("/stripe/webhook", content=b"{}")
    assert resp.status_code == 404


async def test_no_registered_tool_answers_over_http_without_a_token(tmp_path, monkeypatch):
    """Every MCP tool, called on the HTTP transport with no bearer token,
    returns an error and no data. Most refuse at account resolution; a few
    reject their arguments first, which reveals nothing."""
    import inspect

    from setwall import (  # noqa: F401  importing registers the tools
        agents,
        costs,
        edit,
        export_bundle,
        pipeline,
        sound,
        sync,
        ui_operator,
    )
    from setwall.knowledge import craft, craft_refs  # noqa: F401

    monkeypatch.setenv("SETWALL_TRANSPORT", "streamable-http")
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "t.sqlite"))
    server.HTTP_STATE.clear()
    server._HTTP_STATE_LOCK = None
    await server._ensure_http_state()
    ctx = server._http_ctx(_Req(headers={}))
    fillers = {"int": 1, "float": 1.0, "list": [], "dict": {}, "bool": False}
    tools = server.mcp._tool_manager._tools
    assert len(tools) >= 60
    try:
        for name, tool in tools.items():
            kwargs: dict[str, Any] = {}
            for param in inspect.signature(tool.fn).parameters.values():
                if param.name == "ctx":
                    kwargs["ctx"] = ctx
                elif param.default is inspect.Parameter.empty:
                    kind = next((k for k in fillers if k in str(param.annotation)), None)
                    kwargs[param.name] = fillers[kind] if kind else "x"
            try:
                result = await tool.fn(**kwargs)
            except Exception as exc:  # a raised refusal is still a refusal
                result = {"error": True, "message": str(exc)}
            assert isinstance(result, dict) and result.get("error") is True, name
    finally:
        await server.HTTP_STATE["db"].close()
        server.HTTP_STATE.clear()
        server._HTTP_STATE_LOCK = None
