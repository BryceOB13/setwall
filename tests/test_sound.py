"""Tests for the ElevenLabs sound-effect port (``setwall.sound``).

Covers the pure prompt/duration helpers, the httpx client's request shape
and error mapping (MockTransport, no network), ``ping_elevenlabs``,
``persist_sound`` on disk + in the assets table, key resolution for the
owner versus a token account, and the two MCP tools with a fake Context.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import httpx
import pytest

from setwall import sound
from setwall.database import get_asset, init_db
from setwall.identity import LOCAL_OWNER_EMAIL, Account
from setwall.sound import (
    SFX_KINDS,
    SFX_MAX_PROMPT_CHARS,
    ElevenLabsClient,
    SoundError,
    build_sfx_prompt,
    clamp_duration,
    default_sfx_duration,
    elevenlabs_key_for,
    persist_sound,
    ping_elevenlabs,
)

_FAKE_MP3 = b"ID3" + b"\x00" * 64
_TAIL = "no music, no melody, no vocals"


# ─── Fixtures ───


@pytest.fixture
async def db(tmp_path):
    conn = await init_db(str(tmp_path / "sound.sqlite"))
    yield conn
    await conn.close()


@pytest.fixture
def assets_dir(tmp_path, monkeypatch):
    root = tmp_path / "generated"
    monkeypatch.setenv("GENERATED_ASSETS_DIR", str(root))
    return root


@pytest.fixture
def owner_ctx(db, monkeypatch):
    """stdio Context: no request object, transport stdio, so the caller is the owner."""
    monkeypatch.delenv("SETWALL_TRANSPORT", raising=False)
    ctx = MagicMock()
    ctx.request_context.request = None
    ctx.request_context.lifespan_context = {"db": db, "browser": None, "anthropic_client": None}
    return ctx


def _hosted(keys: dict[str, str] | None = None) -> Account:
    return Account(id="acct_1", email="artist@example.com", tier="pro", provider_keys=keys or {})


def _owner(keys: dict[str, str] | None = None) -> Account:
    return Account(id="local-owner", email=LOCAL_OWNER_EMAIL, tier="auteur",
                   provider_keys=keys or {})


# ─── Prompt builder ───


class TestBuildSfxPrompt:
    def test_transition_uses_mood_vocabulary_and_is_tight(self):
        prompt = build_sfx_prompt("transition", mood="dramatic", duration_s=1.5)
        assert prompt.startswith("short one-shot transition")
        assert "braam" in prompt
        assert "tight and fast" in prompt
        assert prompt.endswith(_TAIL)

    def test_treatment_uses_bed_shape_and_slow_evolving(self):
        prompt = build_sfx_prompt("vfx_treatment", mood="serene", duration_s=8.0)
        assert "textural sound bed" in prompt
        assert "airy whoosh" in prompt
        assert "slow evolving" in prompt
        assert "one-shot" not in prompt

    def test_short_treatment_and_long_transition_get_no_pacing_words(self):
        assert "slow evolving" not in build_sfx_prompt("vfx_treatment", duration_s=3.0)
        assert "tight and fast" not in build_sfx_prompt("transition", duration_s=2.5)

    def test_era_maps_to_processing_texture_with_fuzzy_match(self):
        assert "VHS hiss" in build_sfx_prompt("transition", era="1980s retro")
        assert "VHS hiss" in build_sfx_prompt("transition", era="80s Retro Synthwave")
        assert "tape saturation" in build_sfx_prompt("hit", era="1970s analog")

    def test_unknown_mood_and_era_fall_back(self):
        prompt = build_sfx_prompt("transition", mood="zorp", era="martian")
        assert "cinematic whoosh" in prompt
        assert "clean modern cinematic processing" in prompt

    def test_empty_descriptors_use_defaults(self):
        prompt = build_sfx_prompt("transition")
        assert "cinematic whoosh" in prompt
        assert "clean modern cinematic processing" in prompt
        assert prompt.endswith(_TAIL)

    def test_textures_and_palette_words_are_added_deduped_and_capped(self):
        prompt = build_sfx_prompt(
            "ambience",
            textures=["Grainy", "metallic", "grainy", "wet", "dusty", "velvet"],
            palette_words=["warm", "amber"],
        )
        assert "grainy, metallic, wet, dusty texture" in prompt
        assert "velvet" not in prompt
        assert "warm, amber tonal colour" in prompt

    def test_every_kind_has_a_shape_and_ends_with_tail(self):
        for kind in SFX_KINDS:
            prompt = build_sfx_prompt(kind, mood="energetic", era="y2k")
            assert prompt.endswith(_TAIL), kind
            assert len(prompt) < SFX_MAX_PROMPT_CHARS, kind

    def test_overlong_input_is_truncated_but_tail_survives(self):
        prompt = build_sfx_prompt(
            "transition",
            textures=["x" * 300, "y" * 300],
            palette_words=["z" * 300],
        )
        assert len(prompt) < SFX_MAX_PROMPT_CHARS
        assert prompt.endswith(_TAIL)

    def test_unknown_kind_raises(self):
        with pytest.raises(SoundError, match="Unknown sound kind"):
            build_sfx_prompt("explosion")

    def test_is_deterministic(self):
        a = build_sfx_prompt("riser", mood="nostalgic", era="1970s analog", textures=["tape"])
        b = build_sfx_prompt("riser", mood="nostalgic", era="1970s analog", textures=["tape"])
        assert a == b


# ─── Durations ───


class TestDurations:
    def test_one_shot_defaults(self):
        assert default_sfx_duration("transition") == 1.5
        assert default_sfx_duration("hit") == 1.0
        assert default_sfx_duration("riser") == 2.5

    def test_one_shot_is_sized_to_the_cut_within_bounds(self):
        assert default_sfx_duration("transition", region_ms=2000) == 2.0
        assert default_sfx_duration("transition", region_ms=200) == 1.0
        assert default_sfx_duration("transition", region_ms=9000) == 2.5

    def test_bed_follows_region_and_is_capped(self):
        assert default_sfx_duration("vfx_treatment", region_ms=4000) == 4.0
        assert default_sfx_duration("vfx_treatment", region_ms=60_000) == 12.0
        assert default_sfx_duration("ambience", region_ms=250) == 0.5

    def test_bed_defaults_without_region(self):
        assert default_sfx_duration("vfx_treatment") == 3.0
        assert default_sfx_duration("ambience") == 6.0
        assert default_sfx_duration("vfx_treatment", region_ms=0) == 3.0

    def test_clamp_duration_bounds(self):
        assert clamp_duration(0.1) == 0.5
        assert clamp_duration(100) == 30.0
        assert clamp_duration(2.25) == 2.25

    def test_unknown_kind_raises(self):
        with pytest.raises(SoundError, match="Unknown sound kind"):
            default_sfx_duration("boom")


# ─── Client ───


class TestElevenLabsClient:
    async def test_sends_expected_request(self):
        captured: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["headers"] = dict(request.headers)
            captured["body"] = json.loads(request.content)
            return httpx.Response(200, content=_FAKE_MP3, headers={"content-type": "audio/mpeg"})

        client = ElevenLabsClient("xi-test-key", transport=httpx.MockTransport(handler))
        audio = await client.generate_sound_effect(
            "  punchy whoosh  ", duration_seconds=1.5, prompt_influence=0.6,
        )
        assert audio == _FAKE_MP3
        assert captured["url"] == (
            "https://api.elevenlabs.io/v1/sound-generation?output_format=mp3_44100_128"
        )
        headers = captured["headers"]
        assert isinstance(headers, dict)
        assert headers["xi-api-key"] == "xi-test-key"
        assert headers["accept"] == "audio/mpeg"
        assert captured["body"] == {
            "text": "punchy whoosh",
            "prompt_influence": 0.6,
            "model_id": "eleven_text_to_sound_v2",
            "duration_seconds": 1.5,
        }

    async def test_none_duration_is_omitted(self):
        bodies: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            return httpx.Response(200, content=_FAKE_MP3)

        client = ElevenLabsClient("k", transport=httpx.MockTransport(handler))
        await client.generate_sound_effect("bed", duration_seconds=None)
        assert "duration_seconds" not in bodies[0]

    async def test_missing_key_empty_prompt_bad_args_raise_before_any_request(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise AssertionError("no request expected")

        t = httpx.MockTransport(handler)
        with pytest.raises(SoundError, match="ELEVENLABS_API_KEY"):
            await ElevenLabsClient("", transport=t).generate_sound_effect(
                "whoosh", duration_seconds=None
            )
        with pytest.raises(SoundError, match="empty"):
            await ElevenLabsClient("k", transport=t).generate_sound_effect(
                "   ", duration_seconds=None
            )
        with pytest.raises(SoundError, match="duration_seconds"):
            await ElevenLabsClient("k", transport=t).generate_sound_effect(
                "whoosh", duration_seconds=45
            )
        with pytest.raises(SoundError, match="prompt_influence"):
            await ElevenLabsClient("k", transport=t).generate_sound_effect(
                "whoosh", duration_seconds=None, prompt_influence=1.5
            )

    async def test_401_maps_to_hint_without_leaking_key(self):
        secret = "xi-super-secret-key-123"

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                401,
                json={"detail": {"status": "invalid_api_key", "message": "Invalid API key"}},
            )

        client = ElevenLabsClient(secret, transport=httpx.MockTransport(handler))
        with pytest.raises(SoundError) as exc_info:
            await client.generate_sound_effect("whoosh", duration_seconds=None)
        msg = str(exc_info.value)
        assert "store_provider_key" in msg
        assert "ELEVENLABS_API_KEY" in msg
        assert "Invalid API key" in msg
        assert "401" in msg
        assert secret not in msg

    async def test_other_statuses_map_to_hints(self):
        cases = {
            402: ("quota", {"detail": "out of credits"}),
            422: ("rejected the request", {"detail": [{"msg": "bad"}]}),
            429: ("rate limit", {"detail": "slow down"}),
            503: ("retry shortly", {"detail": "down"}),
        }
        for status, (needle, body) in cases.items():
            def handler(request: httpx.Request, s=status, b=body) -> httpx.Response:
                return httpx.Response(s, json=b)

            client = ElevenLabsClient("k", transport=httpx.MockTransport(handler))
            with pytest.raises(SoundError, match=needle):
                await client.generate_sound_effect("whoosh", duration_seconds=None)

    async def test_error_body_is_redacted(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                500, json={"detail": "see https://x.io/log?api_key=LEAKME for details"}
            )

        client = ElevenLabsClient("k", transport=httpx.MockTransport(handler))
        with pytest.raises(SoundError) as exc_info:
            await client.generate_sound_effect("whoosh", duration_seconds=None)
        assert "LEAKME" not in str(exc_info.value)
        assert "<redacted>" in str(exc_info.value)

    async def test_timeout_and_transport_errors_map(self):
        def timeout(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("slow", request=request)

        def broken(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        with pytest.raises(SoundError, match="timed out"):
            await ElevenLabsClient(
                "k", timeout=5, transport=httpx.MockTransport(timeout)
            ).generate_sound_effect("whoosh", duration_seconds=None)
        with pytest.raises(SoundError, match="request failed"):
            await ElevenLabsClient(
                "k", transport=httpx.MockTransport(broken)
            ).generate_sound_effect("whoosh", duration_seconds=None)

    async def test_empty_body_raises(self):
        client = ElevenLabsClient(
            "k", transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b""))
        )
        with pytest.raises(SoundError, match="empty audio"):
            await client.generate_sound_effect("whoosh", duration_seconds=None)


# ─── Ping ───


class TestPing:
    async def test_ok_reports_tier_and_remaining(self):
        seen: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["key"] = request.headers.get("xi-api-key")
            return httpx.Response(200, json={
                "subscription": {"tier": "creator", "character_count": 100,
                                 "character_limit": 1000},
            })

        out = await ping_elevenlabs("k1", transport=httpx.MockTransport(handler))
        assert seen["url"] == "https://api.elevenlabs.io/v1/user"
        assert seen["key"] == "k1"
        assert out["ok"] is True
        assert "creator" in out["detail"]
        assert "900" in out["detail"]

    async def test_failed_never_raises(self):
        bad = httpx.MockTransport(
            lambda r: httpx.Response(401, json={"detail": {"message": "Invalid API key"}})
        )
        out = await ping_elevenlabs("bad", transport=bad)
        assert out["ok"] is False
        assert "401" in out["detail"] and "Invalid API key" in out["detail"]

        def boom(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        out = await ping_elevenlabs("k", transport=httpx.MockTransport(boom))
        assert out["ok"] is False and "unreachable" in out["detail"]

        out = await ping_elevenlabs("")
        assert out["ok"] is False


# ─── Persistence ───


class TestPersistSound:
    async def test_writes_file_and_assets_row(self, db, assets_dir):
        saved = await persist_sound(
            db, _FAKE_MP3, prompt="whoosh", duration_s=1.5, owner_id="acct_1",
            workflow_run_id=7, metadata={"kind": "transition"},
        )
        path = assets_dir / "sound" / f"{saved['sha256']}.mp3"
        assert path.exists() and path.read_bytes() == _FAKE_MP3
        assert saved["path"] == str(path)
        assert saved["bytes"] == len(_FAKE_MP3)
        assert saved["deduplicated"] is False

        row = await get_asset(db, saved["asset_id"])
        assert row is not None
        assert row["kind"] == "sound"
        assert row["mime_type"] == "audio/mpeg"
        assert row["source_model"] == "elevenlabs/sound-generation"
        assert row["prompt"] == "whoosh"
        assert row["duration_seconds"] == 1.5
        assert row["workflow_run_id"] == 7
        meta = json.loads(row["metadata_json"])
        assert meta["owner_id"] == "acct_1"
        assert meta["kind"] == "transition"
        assert meta["sha256"] == saved["sha256"]

    async def test_identical_bytes_reuse_the_file(self, db, assets_dir):
        a = await persist_sound(db, _FAKE_MP3, prompt="a", duration_s=1.0, owner_id="o")
        b = await persist_sound(db, _FAKE_MP3, prompt="b", duration_s=1.0, owner_id="o")
        assert a["path"] == b["path"]
        assert b["deduplicated"] is True
        assert a["asset_id"] != b["asset_id"]
        assert len(list((assets_dir / "sound").iterdir())) == 1

    async def test_empty_and_oversized_are_refused(self, db, assets_dir, monkeypatch):
        with pytest.raises(SoundError, match="empty"):
            await persist_sound(db, b"", prompt="x", duration_s=1.0, owner_id="o")
        monkeypatch.setenv("SETWALL_MAX_SOUND_MB", "1")
        with pytest.raises(SoundError, match="cap"):
            await persist_sound(
                db, b"\x00" * (1024 * 1024 + 1), prompt="x", duration_s=1.0, owner_id="o",
            )
        assert not (assets_dir / "sound").exists()


# ─── Key resolution ───


class TestKeyResolution:
    def test_owner_falls_back_to_env(self, monkeypatch):
        monkeypatch.setenv("ELEVENLABS_API_KEY", "env-key")
        assert elevenlabs_key_for(_owner()) == "env-key"

    def test_owner_stored_key_wins_over_env(self, monkeypatch):
        monkeypatch.setenv("ELEVENLABS_API_KEY", "env-key")
        assert elevenlabs_key_for(_owner({"elevenlabs": "stored"})) == "stored"

    def test_owner_without_any_key_gets_env_hint(self, monkeypatch):
        monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
        with pytest.raises(SoundError, match="ELEVENLABS_API_KEY"):
            elevenlabs_key_for(_owner())

    def test_hosted_uses_stored_key_and_never_env(self, monkeypatch):
        monkeypatch.setenv("ELEVENLABS_API_KEY", "server-key-never-resold")
        assert elevenlabs_key_for(_hosted({"elevenlabs": "theirs"})) == "theirs"
        with pytest.raises(SoundError, match="store_provider_key\\(provider='elevenlabs'"):
            elevenlabs_key_for(_hosted())
        with pytest.raises(SoundError):
            elevenlabs_key_for(_hosted({"fal": "other-provider"}))


# ─── Tools ───


class TestTools:
    async def test_generate_builds_prompt_calls_on_owner_key_and_persists(
        self, owner_ctx, db, assets_dir, monkeypatch,
    ):
        monkeypatch.setenv("ELEVENLABS_API_KEY", "owner-env-key")
        calls: list[dict[str, object]] = []

        async def fake_generate(self, prompt, *, duration_seconds, prompt_influence=0.3):
            calls.append({
                "key": self._api_key, "prompt": prompt,
                "duration": duration_seconds, "influence": prompt_influence,
            })
            return _FAKE_MP3

        monkeypatch.setattr(ElevenLabsClient, "generate_sound_effect", fake_generate)

        out = await sound.generate_sound_effect(
            kind="transition", mood="dramatic", era="1980s retro", textures=["metallic"],
            ctx=owner_ctx,
        )
        assert "error" not in out, out
        assert len(calls) == 1
        assert calls[0]["key"] == "owner-env-key"
        assert calls[0]["duration"] == 1.5
        assert calls[0]["influence"] == 0.3
        assert "braam" in out["prompt"] and "VHS hiss" in out["prompt"]
        assert out["prompt"].endswith(_TAIL)
        assert out["prompt"] == calls[0]["prompt"]
        assert out["duration_s"] == 1.5
        assert out["bytes"] == len(_FAKE_MP3)
        assert out["kind"] == "transition"
        assert "Billed to your ElevenLabs key" in out["note"]
        assert (assets_dir / "sound").is_dir()

        row = await get_asset(db, out["asset_id"])
        assert row is not None
        assert row["local_path"] == out["path"]
        assert row["kind"] == "sound"
        assert json.loads(row["metadata_json"])["owner_id"] == "local-owner"

    async def test_generate_uses_explicit_prompt_and_clamps_duration(
        self, owner_ctx, assets_dir, monkeypatch,
    ):
        monkeypatch.setenv("ELEVENLABS_API_KEY", "k")
        calls: list[tuple[str, float | None, float]] = []

        async def fake_generate(self, prompt, *, duration_seconds, prompt_influence=0.3):
            calls.append((prompt, duration_seconds, prompt_influence))
            return _FAKE_MP3

        monkeypatch.setattr(ElevenLabsClient, "generate_sound_effect", fake_generate)
        out = await sound.generate_sound_effect(
            prompt="  glass shatter  ", kind="hit", duration_seconds=99, prompt_influence=0.9,
            ctx=owner_ctx,
        )
        assert "error" not in out, out
        assert calls == [("glass shatter", 30.0, 0.9)]
        assert out["prompt"] == "glass shatter"
        assert "built" not in out["note"]

    async def test_generate_without_key_is_a_clean_error_and_no_call(
        self, owner_ctx, assets_dir, monkeypatch,
    ):
        monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)

        async def fake_generate(self, prompt, *, duration_seconds, prompt_influence=0.3):
            raise AssertionError("must not be called")

        monkeypatch.setattr(ElevenLabsClient, "generate_sound_effect", fake_generate)
        out = await sound.generate_sound_effect(ctx=owner_ctx)
        assert out["error"] is True
        assert out["error_type"] == "SoundError"
        assert "ELEVENLABS_API_KEY" in out["message"]
        assert not (assets_dir / "sound").exists()

    async def test_generate_rejects_bad_kind_and_influence(self, owner_ctx, monkeypatch):
        monkeypatch.setenv("ELEVENLABS_API_KEY", "k")
        out = await sound.generate_sound_effect(kind="kaboom", ctx=owner_ctx)
        assert out["error"] is True and "Unknown sound kind" in out["message"]
        out = await sound.generate_sound_effect(prompt_influence=2.0, ctx=owner_ctx)
        assert out["error"] is True and "prompt_influence" in out["message"]

    async def test_generate_provider_failure_surfaces_hint(
        self, owner_ctx, assets_dir, monkeypatch,
    ):
        monkeypatch.setenv("ELEVENLABS_API_KEY", "k")

        async def fake_generate(self, prompt, *, duration_seconds, prompt_influence=0.3):
            raise SoundError("ElevenLabs quota exhausted (HTTP 402)")

        monkeypatch.setattr(ElevenLabsClient, "generate_sound_effect", fake_generate)
        out = await sound.generate_sound_effect(ctx=owner_ctx)
        assert out["error"] is True and "402" in out["message"]

    async def test_preview_is_free_and_matches_builder(self, owner_ctx, monkeypatch):
        async def fake_generate(self, prompt, *, duration_seconds, prompt_influence=0.3):
            raise AssertionError("preview must not call the provider")

        monkeypatch.setattr(ElevenLabsClient, "generate_sound_effect", fake_generate)
        out = await sound.sfx_prompt_preview(
            kind="vfx_treatment", mood="serene", era="noir", textures=["fog"], ctx=owner_ctx,
        )
        assert "error" not in out, out
        assert out["prompt"] == build_sfx_prompt(
            "vfx_treatment", mood="serene", era="noir", textures=["fog"], duration_s=3.0,
        )
        assert out["duration_s"] == 3.0
        assert out["chars"] == len(out["prompt"])
        assert out["kinds"] == list(SFX_KINDS)

        bad = await sound.sfx_prompt_preview(kind="nope", ctx=owner_ctx)
        assert bad["error"] is True

    def test_tools_are_registered_with_the_server(self):
        from setwall.server import mcp

        names = {t.name for t in mcp._tool_manager.list_tools()}
        assert {"generate_sound_effect", "sfx_prompt_preview"} <= names
