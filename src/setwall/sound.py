"""ElevenLabs sound effects for otherwise-silent generated clips.

A generated transition or treatment has no audio. This module turns the same
descriptors that steer the picture (mood, era, textures) into a short
sound-design prompt, sends it to the ElevenLabs Sound Effects endpoint
(``POST /v1/sound-generation``) and files the returned MP3 as an asset next to
the clips it belongs to.

Three layers, mirroring ``generation/``:

* ``build_sfx_prompt`` / ``default_sfx_duration`` — pure, deterministic,
  no I/O. The prompt vocabulary is physical sound language ("sub boom with
  long reverb tail"), never metaphor ("epic").
* ``ElevenLabsClient`` — thin async httpx wrapper. Every failure is a
  ``SoundError`` with a hint the caller can act on; provider bodies pass
  through ``redact`` before they reach a tool response.
* ``persist_sound`` + the two MCP tools at the bottom.

Sound generation is never resold: it always bills the caller's own
ElevenLabs key (a token account's stored key, the owner's ``.env``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from typing import TYPE_CHECKING, Any

import httpx

# FastMCP evaluates tool annotations at runtime, so Context must be a real import
# rather than a type-checking one — ruff's TC002 is wrong for this file.
from mcp.server.fastmcp import Context  # noqa: TC002

from .database import insert_asset
from .exceptions import SetwallError
from .generation.asset_store import _generated_root
from .redact import redact
from .server import _error_response, _get_lifespan_context, mcp, resolve_cached

if TYPE_CHECKING:
    from .identity import Account

logger = logging.getLogger(__name__)


class SoundError(SetwallError):
    """ElevenLabs failures: missing key, rejected request, network, bad audio."""


ELEVENLABS_BASE_URL = "https://api.elevenlabs.io"
SOUND_GENERATION_PATH = "/v1/sound-generation"
USER_PATH = "/v1/user"
SOUND_MODEL_ID = "eleven_text_to_sound_v2"
SOUND_OUTPUT_FORMAT = "mp3_44100_128"
SOUND_SOURCE_MODEL = "elevenlabs/sound-generation"
SOUND_MIME = "audio/mpeg"

# ElevenLabs hard limits for /v1/sound-generation.
SFX_MIN_DURATION_S = 0.5
SFX_MAX_DURATION_S = 30.0
# Strictly under this: the vendor cap is 450, and a prompt that long is
# already past the point where the model follows it.
SFX_MAX_PROMPT_CHARS = 400

SFX_KINDS: tuple[str, ...] = ("transition", "vfx_treatment", "ambience", "hit", "riser")

# One-shot kinds are sized to the cut; bed kinds are sized to the region.
_ONE_SHOT_KINDS = frozenset({"transition", "hit", "riser"})
_ONE_SHOT_MIN_S = 1.0
_ONE_SHOT_MAX_S = 2.5
_ONE_SHOT_DEFAULT_S = {"transition": 1.5, "hit": 1.0, "riser": 2.5}
_BED_DEFAULT_S = {"vfx_treatment": 3.0, "ambience": 6.0}
_BED_MAX_S = 12.0

# ---------------------------------------------------------------------------
# Sonic vocabulary — mood → literal sound-design language.
# ---------------------------------------------------------------------------

_MOOD_SFX: dict[str, str] = {
    "serene": "soft airy whoosh, breathy pad swell, gentle high shimmer",
    "energetic": "punchy whoosh into a hard impact hit, snappy transient, bright sizzle",
    "melancholic": "slow reversed swell, muted low thud, hollow reverb tail",
    "dramatic": "cinematic riser building into a deep braam impact, sub boom, long reverb tail",
    "playful": "bouncy zip whoosh, bubbly pop, light sparkle",
    "mysterious": "eerie reversed whoosh, dark drone swell, distant metallic ring",
    "romantic": "silky whoosh, warm shimmer swell, soft airy sparkle",
    "industrial": "mechanical clank, metal scrape whoosh, hydraulic hiss, heavy thud",
    "nostalgic": "tape flutter whoosh, vinyl crackle swell, warm analog thump",
    "futuristic": "digital glitch stutter, laser sweep whoosh, synthetic data burst",
    "cinematic": "cinematic whoosh into a clean impact hit, sub thump, medium reverb tail",
}

# Era → processing / texture the sound should carry.
_ERA_SFX_TEXTURE: dict[str, str] = {
    "1970s analog": "tape saturation, slightly dull top end",
    "1980s retro": "gated reverb, VHS hiss, bright synthetic edge",
    "1990s grunge": "lo-fi crunch, gritty distortion",
    "y2k": "glossy digital sheen, crisp transients",
    "contemporary minimal": "clean, dry, tight",
    "contemporary": "clean modern cinematic processing",
    "vaporwave": "chorused, detuned, slowed and washed in reverb",
    "noir": "smoky, distant, muffled room tone",
    "psychedelic": "phased, swirling stereo movement, flanged",
}

# Kind → the shape of the sound.
_SHAPE_BY_KIND: dict[str, str] = {
    "transition": "short one-shot transition sound effect",
    "vfx_treatment": "evolving textural sound bed that swells and settles",
    "ambience": "steady ambient background bed, continuous and seamless",
    "hit": "single hard impact hit with a short tail",
    "riser": "rising tension sweep that builds and cuts off clean",
}

# Always appended — keeps the model from producing a music cue.
_NEGATIVE_TAIL = "no music, no melody, no vocals"


def _check_kind(kind: str) -> str:
    k = (kind or "").strip().lower()
    if k not in SFX_KINDS:
        raise SoundError(f"Unknown sound kind {kind!r}; choose one of {', '.join(SFX_KINDS)}.")
    return k


_DECADE = re.compile(r"\b(?:19|20)(\d0s)\b")


def _era_texture(era: str) -> str:
    """Map an era label to processing texture.

    Exact key wins; then a substring match either way; then any distinctive
    key word ("retro", "noir", "grunge") appearing whole in the label. Decades
    are normalised so "80s" and "1980s" meet. Unknown → contemporary.
    """
    era_lower = _DECADE.sub(r"\1", era.lower().strip())
    if not era_lower:
        return _ERA_SFX_TEXTURE["contemporary"]
    keys = {_DECADE.sub(r"\1", k): v for k, v in _ERA_SFX_TEXTURE.items()}
    if era_lower in keys:
        return keys[era_lower]
    for key, val in keys.items():
        if key in era_lower or era_lower in key:
            return val
    words = set(re.findall(r"[a-z0-9]+", era_lower))
    for key, val in keys.items():
        if any(w in words for w in key.split() if len(w) >= 4 and w != "contemporary"):
            return val
    return _ERA_SFX_TEXTURE["contemporary"]


def _mood_sfx(mood: str) -> str:
    return _MOOD_SFX.get(mood.lower().strip(), _MOOD_SFX["cinematic"])


def _clean_words(words: list[str] | None, limit: int) -> list[str]:
    seen: list[str] = []
    for w in words or ():
        t = str(w).strip().lower()
        if t and t not in seen:
            seen.append(t)
        if len(seen) >= limit:
            break
    return seen


def clamp_duration(duration_seconds: float) -> float:
    """Clamp a duration into the range the ElevenLabs API accepts."""
    return max(SFX_MIN_DURATION_S, min(SFX_MAX_DURATION_S, float(duration_seconds)))


def default_sfx_duration(kind: str, *, region_ms: int | None = None) -> float:
    """Pick a sound-effect length for a kind.

    One-shot kinds (transition, hit, riser) are sized to the cut: the region
    if given, clamped to 1-2.5 s, else a per-kind default. Bed kinds
    (vfx_treatment, ambience) follow the region up to 12 s so the bed covers
    the effect, else a per-kind default.

    Args:
        kind: One of ``SFX_KINDS``.
        region_ms: Length of the timeline region the sound must cover, if any.

    Returns:
        Duration in seconds within ElevenLabs' accepted range.
    """
    k = _check_kind(kind)
    region_s = region_ms / 1000.0 if region_ms is not None and region_ms > 0 else None
    if k in _ONE_SHOT_KINDS:
        if region_s is None:
            return _ONE_SHOT_DEFAULT_S[k]
        return max(_ONE_SHOT_MIN_S, min(_ONE_SHOT_MAX_S, region_s))
    if region_s is None:
        return _BED_DEFAULT_S[k]
    return clamp_duration(min(region_s, _BED_MAX_S))


def build_sfx_prompt(
    kind: str,
    *,
    mood: str = "",
    era: str = "",
    textures: list[str] | None = None,
    palette_words: list[str] | None = None,
    duration_s: float | None = None,
) -> str:
    """Build an ElevenLabs sound-effect prompt from visual descriptors.

    Pure function. The mood drives the sonic gesture, the era drives the
    processing texture, textures and palette words add physical colour, and
    the kind drives the overall shape. Always ends with the no-music tail
    and is always strictly shorter than ``SFX_MAX_PROMPT_CHARS``.

    Args:
        kind: One of ``SFX_KINDS``.
        mood: Board mood word (``serene``, ``dramatic`` ...); unknown → cinematic.
        era: Era label (``1980s retro`` ...); unknown → contemporary.
        textures: Surface words from the board (``grainy``, ``metallic``).
        palette_words: Colour-temperature words (``warm``, ``icy``).
        duration_s: Target length, used only for phrasing.
    """
    k = _check_kind(kind)
    parts: list[str] = [_SHAPE_BY_KIND[k], _mood_sfx(mood), _era_texture(era)]

    tex = _clean_words(textures, 4)
    if tex:
        parts.append(f"{', '.join(tex)} texture")
    pal = _clean_words(palette_words, 3)
    if pal:
        parts.append(f"{', '.join(pal)} tonal colour")

    if duration_s is not None:
        if k in _ONE_SHOT_KINDS and duration_s <= 2.0:
            parts.append("tight and fast")
        elif k not in _ONE_SHOT_KINDS and duration_s >= 6.0:
            parts.append("slow evolving")

    tail = f", {_NEGATIVE_TAIL}"
    budget = SFX_MAX_PROMPT_CHARS - len(tail) - 1
    body = ", ".join(parts)
    if len(body) > budget:
        body = body[:budget].rstrip(" ,")
    return body + tail


# ---------------------------------------------------------------------------
# ElevenLabs HTTP client
# ---------------------------------------------------------------------------


def _http_hint(status: int) -> str:
    if status == 401:
        return (
            "ElevenLabs rejected the key. Owner: check ELEVENLABS_API_KEY in .env; "
            "hosted: re-store it with store_provider_key(provider='elevenlabs', ...)"
        )
    if status == 402:
        return "ElevenLabs quota exhausted on your account; top up or wait for the reset"
    if status == 422:
        return "ElevenLabs rejected the request; shorten the prompt or fix the duration"
    if status == 429:
        return "ElevenLabs rate limit; wait a moment and retry"
    if status >= 500:
        return "ElevenLabs is having trouble; retry shortly"
    return "ElevenLabs error"


def _response_detail(resp: httpx.Response) -> str:
    """Pull the human part out of an ElevenLabs error body, redacted and capped."""
    try:
        body = resp.json()
    except ValueError:
        return redact(resp.text, 200)
    if isinstance(body, dict):
        raw = body.get("detail", body)
        if isinstance(raw, dict):
            return redact(str(raw.get("message") or raw.get("status") or raw), 200)
        return redact(str(raw), 200)
    return redact(str(body), 200)


class ElevenLabsClient:
    """Minimal async client for the ElevenLabs Sound Effects endpoint.

    Args:
        api_key: ElevenLabs API key (``xi-api-key`` header). Never logged.
        timeout: Per-request timeout in seconds.
        transport: Optional httpx transport (tests mock the API with it).
    """

    def __init__(
        self,
        api_key: str,
        *,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self._timeout = timeout
        self._transport = transport

    async def generate_sound_effect(
        self,
        prompt: str,
        *,
        duration_seconds: float | None,
        prompt_influence: float = 0.3,
    ) -> bytes:
        """Generate a sound effect and return the MP3 bytes.

        Args:
            prompt: Sound description; see ``build_sfx_prompt``.
            duration_seconds: 0.5-30 s, or ``None`` to let ElevenLabs choose.
            prompt_influence: 0-1; higher follows the prompt more literally.

        Raises:
            SoundError: Missing key, invalid arguments, HTTP or network failure.
        """
        if not self._api_key:
            raise SoundError("No ElevenLabs key. Set ELEVENLABS_API_KEY in .env.")
        text = (prompt or "").strip()
        if not text:
            raise SoundError("Sound effect prompt must not be empty.")
        if not 0.0 <= prompt_influence <= 1.0:
            raise SoundError("prompt_influence must be between 0 and 1.")

        payload: dict[str, Any] = {
            "text": text,
            "prompt_influence": prompt_influence,
            "model_id": SOUND_MODEL_ID,
        }
        if duration_seconds is not None:
            if not SFX_MIN_DURATION_S <= duration_seconds <= SFX_MAX_DURATION_S:
                raise SoundError(
                    f"duration_seconds must be between {SFX_MIN_DURATION_S} and "
                    f"{SFX_MAX_DURATION_S}."
                )
            payload["duration_seconds"] = float(duration_seconds)

        headers = {
            "xi-api-key": self._api_key,
            "Content-Type": "application/json",
            "Accept": SOUND_MIME,
        }
        logger.info(
            "ElevenLabs SFX request: duration=%s influence=%.2f prompt=%r",
            duration_seconds, prompt_influence, text[:120],
        )
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout, transport=self._transport
            ) as client:
                resp = await client.post(
                    f"{ELEVENLABS_BASE_URL}{SOUND_GENERATION_PATH}",
                    headers=headers,
                    params={"output_format": SOUND_OUTPUT_FORMAT},
                    json=payload,
                )
        except httpx.TimeoutException as exc:
            raise SoundError(
                f"ElevenLabs request timed out after {self._timeout:.0f}s; retry or "
                f"ask for a shorter sound."
            ) from exc
        except httpx.HTTPError as exc:
            raise SoundError(f"ElevenLabs request failed: {redact(str(exc))}") from exc

        if resp.status_code != 200:
            raise SoundError(
                f"{_http_hint(resp.status_code)} (HTTP {resp.status_code}): "
                f"{_response_detail(resp)}".rstrip(": ")
            )
        audio = resp.content
        if not audio:
            raise SoundError("ElevenLabs returned an empty audio response; retry.")
        return audio


async def ping_elevenlabs(
    api_key: str,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """The cheapest live check ElevenLabs allows: ``GET /v1/user``.

    Never raises — ``test_provider_key`` reports the vendor's answer verbatim.

    Returns:
        ``{"ok": bool, "detail": str}``.
    """
    if not api_key:
        return {"ok": False, "detail": "No ElevenLabs key supplied."}
    try:
        async with httpx.AsyncClient(timeout=15.0, transport=transport) as client:
            resp = await client.get(
                f"{ELEVENLABS_BASE_URL}{USER_PATH}", headers={"xi-api-key": api_key}
            )
    except httpx.HTTPError as exc:
        return {"ok": False, "detail": f"ElevenLabs unreachable: {redact(str(exc))}"}
    if resp.status_code != 200:
        return {
            "ok": False,
            "detail": f"{_http_hint(resp.status_code)} (HTTP {resp.status_code}): "
                      f"{_response_detail(resp)}".rstrip(": "),
        }
    try:
        body = resp.json()
    except ValueError:
        body = {}
    sub = body.get("subscription", {}) if isinstance(body, dict) else {}
    tier = sub.get("tier") if isinstance(sub, dict) else None
    remaining = None
    if isinstance(sub, dict) and "character_limit" in sub and "character_count" in sub:
        try:
            remaining = int(sub["character_limit"]) - int(sub["character_count"])
        except (TypeError, ValueError):
            remaining = None
    detail = "ElevenLabs key accepted"
    if tier:
        detail += f"; tier {tier}"
    if remaining is not None:
        detail += f"; {remaining} characters left this cycle"
    return {"ok": True, "detail": detail + "."}


# ---------------------------------------------------------------------------
# Persistence and key resolution
# ---------------------------------------------------------------------------


def _max_sound_bytes() -> int:
    raw = os.environ.get("SETWALL_MAX_SOUND_MB", "32")
    try:
        return max(1, int(float(raw))) * 1024 * 1024
    except ValueError:
        return 32 * 1024 * 1024


async def persist_sound(
    db: Any,
    data: bytes,
    *,
    prompt: str,
    duration_s: float | None,
    owner_id: str,
    workflow_run_id: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """File MP3 bytes under ``GENERATED_ASSETS_DIR/sound/{sha256}.mp3`` + an assets row.

    Same content-hash layout as the image/video assets so a re-run with
    identical bytes costs no disk. ``owner_id`` is written to the tenancy
    column and kept in ``metadata_json`` too (older rows only have the latter).

    Returns:
        ``{"asset_id", "path", "sha256", "bytes", "duration_s", "deduplicated"}``.
    """
    if not data:
        raise SoundError("Refusing to persist an empty sound.")
    cap = _max_sound_bytes()
    if len(data) > cap:
        raise SoundError(f"Sound is {len(data)} bytes; the cap is {cap} (SETWALL_MAX_SOUND_MB).")

    sha = hashlib.sha256(data).hexdigest()
    target_dir = _generated_root() / "sound"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{sha}.mp3"
    deduplicated = target.exists()
    if not deduplicated:
        target.write_bytes(data)
        logger.info("Persisted sound asset to %s (%d bytes)", target, len(data))

    meta = {"owner_id": owner_id, "sha256": sha, **(metadata or {})}
    asset_id = await insert_asset(
        db,
        kind="sound",
        local_path=str(target),
        mime_type=SOUND_MIME,
        duration_seconds=duration_s,
        source_model=SOUND_SOURCE_MODEL,
        prompt=prompt,
        workflow_run_id=workflow_run_id,
        metadata_json=json.dumps(meta),
        owner_id=owner_id,
    )
    return {
        "asset_id": asset_id,
        "path": str(target),
        "sha256": sha,
        "bytes": len(data),
        "duration_s": duration_s,
        "deduplicated": deduplicated,
    }


def elevenlabs_key_for(account: Account) -> str:
    """The ElevenLabs key one call must bill.

    Token accounts bring their own (``store_provider_key``); the owner may
    also, but falls back to ``ELEVENLABS_API_KEY``. There is no server key to
    resell — sound is always the caller's spend.
    """
    stored = (account.provider_keys or {}).get("elevenlabs", "").strip()
    if stored:
        return stored
    if account.is_owner:
        env = os.environ.get("ELEVENLABS_API_KEY", "").strip()
        if env:
            return env
        raise SoundError("Set ELEVENLABS_API_KEY in .env to generate sound effects.")
    raise SoundError(
        "Store your ElevenLabs key with store_provider_key(provider='elevenlabs', ...)"
    )


# ---------------------------------------------------------------------------
# MCP tools
# ---------------------------------------------------------------------------


@mcp.tool()
async def generate_sound_effect(
    prompt: str | None = None,
    kind: str = "transition",
    duration_seconds: float | None = None,
    prompt_influence: float = 0.3,
    mood: str = "",
    era: str = "",
    textures: list[str] | None = None,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Generate a sound effect with ElevenLabs on YOUR key and file it as an asset.

    Give a ``prompt`` to say exactly what you want, or leave it empty and the
    prompt is built from ``kind`` + ``mood`` / ``era`` / ``textures`` the same
    way the visual prompt is (preview it free with sfx_prompt_preview).
    ``kind`` shapes the sound: transition, vfx_treatment, ambience, hit,
    riser. Duration defaults per kind (a transition is 1.5 s; a bed 3 s);
    0.5-30 s accepted. ``prompt_influence`` 0-1: higher follows the words
    more literally, lower lets the model interpret.

    Billed to your ElevenLabs key — the owner's ELEVENLABS_API_KEY, or the
    key you stored with store_provider_key(provider='elevenlabs'). Never resold.
    """
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        account = await resolve_cached(ctx)
        key = elevenlabs_key_for(account)
        k = _check_kind(kind)
        if not 0.0 <= prompt_influence <= 1.0:
            return _error_response(SoundError("prompt_influence must be between 0 and 1."))
        duration = (
            clamp_duration(duration_seconds)
            if duration_seconds is not None
            else default_sfx_duration(k)
        )
        text = (prompt or "").strip()
        built = not text
        if built:
            text = build_sfx_prompt(
                k, mood=mood, era=era, textures=textures, duration_s=duration,
            )
        audio = await ElevenLabsClient(key).generate_sound_effect(
            text, duration_seconds=duration, prompt_influence=prompt_influence,
        )
        saved = await persist_sound(
            db,
            audio,
            prompt=text,
            duration_s=duration,
            owner_id=account.id,
            metadata={
                "kind": k,
                "prompt_influence": prompt_influence,
                "prompt_built": built,
                "mood": mood,
                "era": era,
                "textures": list(textures or []),
            },
        )
        return {
            "asset_id": saved["asset_id"],
            "path": saved["path"],
            "duration_s": duration,
            "prompt": text,
            "bytes": saved["bytes"],
            "kind": k,
            "note": (
                "Billed to your ElevenLabs key. "
                + ("Prompt was built from kind/mood/era/textures. " if built else "")
                + ("Identical bytes already on disk; row added, file reused."
                   if saved["deduplicated"] else "")
            ).strip(),
        }
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def sfx_prompt_preview(
    kind: str = "transition",
    mood: str = "",
    era: str = "",
    textures: list[str] | None = None,
    duration_seconds: float | None = None,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Show the sound-effect prompt generate_sound_effect would send, free.

    No provider call, nothing billed, nothing stored. Use it to check what
    the board's mood / era / textures turn into before spending.
    """
    try:
        await resolve_cached(ctx)
        k = _check_kind(kind)
        duration = (
            clamp_duration(duration_seconds)
            if duration_seconds is not None
            else default_sfx_duration(k)
        )
        text = build_sfx_prompt(k, mood=mood, era=era, textures=textures, duration_s=duration)
        return {
            "kind": k,
            "prompt": text,
            "duration_s": duration,
            "chars": len(text),
            "kinds": list(SFX_KINDS),
            "note": "Preview only; nothing was generated or billed.",
        }
    except SetwallError as exc:
        return _error_response(exc)
