"""Model profiles: the facts about each provider, loaded as data.

Everything that differs between providers but is not control flow lives in
``providers.toml``: capacity, accepted wire forms, supported aspect ratios and
durations, argument names, and cost. Adding a model is a table row; correcting a
limit that a provider changed is a one-line edit with no code deploy.

Every profile carries ``verified``. A profile whose limits have not been checked
against the provider's live documentation is still usable, but says so — which
matters because a wrong capacity number degrades output silently rather than
raising.
"""

from __future__ import annotations

import logging
import re
import tomllib
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from ..exceptions import GenerationError
from .capabilities import AspectRatio, Capability

logger = logging.getLogger(__name__)

DEFAULT_PROFILE_PATH = Path(__file__).with_name("providers.toml")


class WireForm(StrEnum):
    """How an image can be handed to a provider on the wire."""

    DATA_URI = "data_uri"      # "data:image/png;base64,..." inside a JSON field
    BASE64 = "base64"          # bare base64 string inside a JSON field
    HTTPS_URL = "https_url"    # a URL the provider fetches for itself


_RATIO_KEY_RE = re.compile(r"\d+\s*[:x]\s*\d+")

IMAGE_WIRE_SHAPES = frozenset({"url", "url_list", "uri_objects", "unsupported"})

_PROVIDER_IMAGE_SHAPES: dict[str, frozenset[str]] = {
    # What each wired provider's schemas actually use — a fal profile declaring
    # 'uri_objects' would load fine globally and fail on its first payload.
    "fal": frozenset({"url", "url_list"}),
    "runway": frozenset({"url", "uri_objects", "unsupported"}),
}
"""Legal values for ``ModelProfile.image_wire``.

``url``          — one bare string in the image field (fal single-image
                   endpoints; Runway's gen4_turbo ``promptImage``).
``url_list``     — an array of bare strings (fal multi-reference endpoints).
``uri_objects``  — an array of ``{"uri": ...}`` objects (Runway's
                   ``references``/``referenceImages``, confirmed live).
``unsupported``  — the field exists but its items are not free-floating
                   references (aleph2's ``keyframes`` each require a timestamp),
                   so handing board images to it must raise, not serialize.
"""


@dataclass(frozen=True, slots=True)
class ModelProfile:
    """Everything the router, packer and adapters need to know about one model.

    Attributes:
        key: Stable identifier, ``provider/model`` (e.g. ``fal/wan_i2v``).
        provider: Adapter that executes this profile.
        endpoint: Provider-specific path or model id.
        capabilities: What shape transformations this model performs.
        max_images: Maximum reference images accepted in one call.
        accepts: Wire forms this model's image argument accepts, in preference
            order.
        upload_endpoint: If set, the provider can store bytes for us and return
            an HTTPS URL — the route for models that only take URLs.
        aspects: Supported aspect ratios; empty means arbitrary.
        durations: Supported durations in seconds; empty means arbitrary or
            not applicable.
        duration_range: Inclusive (min, max) when the model accepts a
            continuum rather than fixed options.
        max_bytes_per_image: Per-image payload ceiling, if the provider states
            one.
        max_edge_px: Longest-edge pixel ceiling, if stated.
        accepted_mime: Image types the model will take.
        image_arg: JSON key for the input image.
        prompt_arg: JSON key for the directive.
        cost_per_second_usd: Cost for video models.
        cost_per_call_usd: Cost for still-image models.
        verified: Whether these limits were checked against live provider docs.
        source: Where the numbers came from.
        notes: Human-facing description, surfaced by listing tools.
    """

    key: str
    provider: str
    endpoint: str
    capabilities: frozenset[Capability]
    max_images: int = 1
    max_images_with_video: int | None = None
    """Some models shrink their image budget when a source video is attached
    (Vidu Q2: 7 images alone, 4 alongside a video). None means K is constant."""
    accepts: tuple[WireForm, ...] = (WireForm.HTTPS_URL,)
    upload_endpoint: str | None = None
    aspects: tuple[AspectRatio, ...] = ()
    durations: tuple[float, ...] = ()
    duration_range: tuple[float, float] | None = None
    duration_format: str = "number"
    """How duration serializes on the wire.

    Providers disagree about the *type* of a duration, not just its legal
    values, and they answer a mismatch with a 422 that reads like a bug in our
    request. Three shapes seen live: ``number`` (5.0), ``int_string`` ('5', what
    fal's Seedance 2.5 endpoint demands) and ``suffix_string`` ('5s', what Veo3
    demands). Keeping it here means a fourth is a table row, not another
    ``if`` in an adapter.
    """

    slot_groups: tuple[dict[str, Any], ...] = ()
    slot_total: int | None = None
    pack_mode: str | None = None
    """Capacity beyond a scalar K. See generation/capacity.py: a list of named
    slot groups sharing an optional total covers every shape seen live -- scalar,
    conditional, shared-budget, independent sub-caps, single canvas -- and
    degenerates to today's integer when absent."""

    fallbacks: tuple[str, ...] = ()
    """Models to try, in order, when this one refuses on content policy.
    Retrying the same profile unchanged returns the same answer, so the
    fallback when a provider declines is the next profile in this list."""

    forbids_faces: bool = False
    """Provider-side moderation refuses INPUTS containing human faces —
    image references and source video alike. Confirmed provider-independent
    for Seedance (fal reference images 3/3 refusals AND Runway promptVideo,
    INPUT_PREPROCESSING.SAFETY.THIRD_PARTY on real footage): ByteDance
    policy, not partner policy. 'Seedance is for places, not people.'"""

    verdicts: dict[str, str] = field(default_factory=dict)
    """Owner-signed aesthetic capability rows, machine-readable: a claim key
    ('human_preserving_restyle', 'photoreal_plates', 'approved_look') mapped
    to 'verified (...)' or 'refuted (...)' with n and date inside the parens.
    These encode what refusal data cannot: a model can accept the job and
    still destroy the brand's voice (kling o3 preserved the merch but made
    people plastic). Facts with provenance, never bare adjectives."""

    min_input_seconds: float | None = None
    max_input_seconds: float | None = None
    max_input_cuts: int | None = None
    max_input_frames: int | None = None
    input_fps_range: tuple[float, float] | None = None
    """Limits on the SOURCE video a video-to-video model will accept.

    Every editor publishes these and every workflow in the field discovers them
    by submitting and failing. Runway's Edit Studio: 2-30s, 480p-1080p, 24-30fps,
    and **10 cuts maximum — an eleventh returns an error**. SwitchX takes 240
    frames, roughly 8s at 30fps. All of it is checkable locally in under a second
    by `video.validate_plate`, before a cent is spent. The cut ceiling is the
    interesting one: nothing else in the ecosystem counts a plate's shot changes
    ahead of submission.
    """
    max_bytes_per_image: int | None = None
    max_bytes_data_uri: int | None = None
    """Inline payloads are usually capped far below the URL limit, and base64
    inflates by about a third. Used to decide whether inline transport fits."""
    max_edge_px: int | None = None
    min_input_aspect: float | None = None
    max_input_aspect: float | None = None
    """Gates on the shape of *input* images, as width/height. Tall Pinterest
    pins can fall outside these and be rejected by the provider."""
    accepted_mime: tuple[str, ...] = ("image/png", "image/jpeg", "image/webp")
    image_arg: str = "image_url"
    prompt_arg: str = "prompt"
    video_arg: str | None = None

    image_wire: str | None = None
    """Shape of the image field on the wire — one of ``IMAGE_WIRE_SHAPES``.

    Providers disagree about the SHAPE of the image field, not just its name:
    the same board serializes as a bare string, a list of strings, or a list of
    ``{"uri": ...}`` objects depending on the route. This was the deepest
    unmodeled seam — the adapter could not serialize stills
    because gen4_turbo's ``promptImage`` is a scalar where the video routes take
    arrays. ``None`` keeps the adapter's per-provider fallback (for ad-hoc
    profiles in tests); every shipped fal/runway profile declares it.
    """

    ratio_arg: str | None = None
    """JSON key for the output-shape parameter, or None when the route has no
    such parameter at all (kling v2.5 inherits shape from the start image;
    Runway's gemini_omni_flash video route simply has no ``ratio`` — and Runway
    400s unrecognized keys, proven live). Absent means NEVER send one."""

    ratio_wire: dict[str, str] = field(default_factory=dict)
    """Reduced aspect ("16:9", keyed by ``str(AspectRatio)``) → this route's
    wire value. The conventions genuinely differ PER MODEL, not per provider:
    Runway's seedance2_5 wants pixel pairs from its own enum ("1112:834" for
    4:3 — NOT gen4's "1104:832"), hailuo3 wants the reduced string itself, and
    every text_to_image model carries a different pixel set. Loader-normalized
    so authors may write "21:9" and lookups hit its reduced form "7:3".
    A negotiated aspect with no entry here RAISES rather than being dropped —
    a silently omitted ratio renders at the provider's default shape, which is
    a wrong result that looks like a success."""

    ratio_required: bool = False
    ratio_default: str | None = None
    """Some schemas REQUIRE ratio (gen4_turbo and every Runway text_to_image
    model 400 without one), so when the caller expressed no aspect the profile
    must supply a wire value. ``ratio_default`` is that value — it may be a
    map value or a wire-only word like gpt_image_2's "auto"."""

    seed_arg: str | None = None
    """JSON key for a seed, or None when the schema has no seed field. Opt-in
    by design: fal's kling endpoints and most of Runway's catalogue take no
    seed, and both providers can reject unknown keys."""

    video_wire: str | None = None
    """Shape of the source-video field: ``url`` (one string — kling o3,
    bernini, every Runway route) or ``url_list`` (an array — fal's Seedance
    ``video_urls``). Required whenever a fal profile declares ``video_arg``,
    because the fal adapter serializes footage purely from these two facts."""

    duration_on_wire: bool = True
    """False when the schema has no duration field but the profile still
    declares duration facts for negotiation. minimax's output is a fixed ~5s
    and wan's is num_frames/fps: their ``durations`` rows exist so cost
    estimates and job records clamp to reality, while the wire must never
    carry a duration key they don't have."""

    static_args: dict[str, Any] = field(default_factory=dict)
    """Constant payload entries this profile always sends — provider dials that
    are facts about the model, not request state. Carries what used to be
    adapter special-cases: veo3's ``safety_tolerance``/``generate_audio``,
    MiniMax's ``prompt_optimizer`` (defaults ON upstream and injects erratic
    motion), and ``contentModeration`` on the ONLY five Runway models whose
    schemas accept it — sending it anywhere else 400s, which would have broken
    every seedance2_5 call."""

    cost_per_second_usd: float | None = None
    cost_per_call_usd: float | None = None
    verified: bool = False
    source: str = ""
    notes: str = ""

    def supports(self, capability: Capability) -> bool:
        """Whether this model performs the given transformation."""
        return capability in self.capabilities

    def image_capacity(self, *, with_video: bool = False) -> int:
        """K for this call, accounting for models that shrink it with a video."""
        if with_video and self.max_images_with_video is not None:
            return self.max_images_with_video
        return self.max_images

    def inline_limit(self) -> int | None:
        """Byte ceiling that applies when sending bytes inline."""
        return self.max_bytes_data_uri or self.max_bytes_per_image

    def wire_ratio(self, aspect: AspectRatio | None) -> str | None:
        """The ratio value to put on the wire, or None to send nothing.

        Args:
            aspect: The negotiated aspect, or None when the caller expressed no
                preference — in which case a route that requires a ratio gets
                the profile's declared default.

        Raises:
            GenerationError: If the aspect has no wire value on this route.
                Deliberately not a silent omit: a dropped ratio renders at the
                provider's default shape, a wrong result that looks like a
                success.
        """
        if self.ratio_arg is None:
            return None
        if aspect is None:
            return self.ratio_default if self.ratio_required else None
        value = self.ratio_wire.get(str(aspect))
        if value is None:
            raise GenerationError(
                f"{self.key} has no wire ratio for {aspect}. It maps: "
                + ", ".join(f"{k}→{v}" for k, v in sorted(self.ratio_wire.items()))
                + ". Request one of those, or omit the aspect"
                + (
                    f" to use this route's default {self.ratio_default!r}."
                    if self.ratio_default
                    else " to let the model decide."
                )
            )
        return value

    def accepts_input_aspect(self, ratio: AspectRatio) -> bool:
        """Whether an input image of this shape passes the provider's gate."""
        value = ratio.value
        if self.min_input_aspect is not None and value < self.min_input_aspect:
            return False
        return not (self.max_input_aspect is not None and value > self.max_input_aspect)

    def accepts_inline(self) -> bool:
        """Whether bytes can be sent directly, without needing a URL."""
        return any(f in self.accepts for f in (WireForm.DATA_URI, WireForm.BASE64))

    def estimate_cost_usd(self, duration_s: float | None) -> float | None:
        """Best-effort cost for one call, or None when unpriced."""
        if self.cost_per_call_usd is not None:
            return self.cost_per_call_usd
        if self.cost_per_second_usd is not None and duration_s:
            return round(self.cost_per_second_usd * duration_s, 4)
        return None

    def describe(self) -> dict[str, Any]:
        """Render for listing tools."""
        return {
            "key": self.key,
            "provider": self.provider,
            "capabilities": sorted(c.value for c in self.capabilities),
            "forbids_faces": self.forbids_faces,
            "verdicts": self.verdicts or None,
            "max_images": self.max_images,
            "aspects": [str(a) for a in self.aspects] or "any",
            "durations": list(self.durations)
            or (list(self.duration_range) if self.duration_range else "any"),
            "cost_per_second_usd": self.cost_per_second_usd,
            "cost_per_call_usd": self.cost_per_call_usd,
            "verified": self.verified,
            "notes": self.notes,
        }


class ModelRegistry:
    """Loaded model profiles, queryable by capability."""

    def __init__(self, profiles: dict[str, ModelProfile]):
        self._profiles = profiles

    @classmethod
    def load(cls, path: Path | None = None) -> ModelRegistry:
        """Load profiles from a TOML file.

        Args:
            path: Profile file; defaults to the bundled ``providers.toml``.

        Raises:
            GenerationError: If the file is missing or malformed.
        """
        target = path or DEFAULT_PROFILE_PATH
        try:
            raw = tomllib.loads(target.read_text())
        except FileNotFoundError as exc:
            raise GenerationError(f"Model profile file not found: {target}") from exc
        except tomllib.TOMLDecodeError as exc:
            raise GenerationError(f"Malformed model profiles in {target}: {exc}") from exc

        profiles: dict[str, ModelProfile] = {}
        for key, body in (raw.get("model") or {}).items():
            profiles[key] = _profile_from_toml(key, body)
        if not profiles:
            raise GenerationError(f"No models defined in {target}")

        unverified = [k for k, p in profiles.items() if not p.verified]
        if unverified:
            logger.warning(
                "%d model profile(s) carry unverified limits: %s. Check them against "
                "provider docs before trusting capacity or cost.",
                len(unverified),
                ", ".join(sorted(unverified)),
            )
        return cls(profiles)

    def get(self, key: str) -> ModelProfile:
        """Look up one profile by key.

        Raises:
            GenerationError: If no such model is registered.
        """
        try:
            return self._profiles[key]
        except KeyError:
            raise GenerationError(
                f"Unknown model {key!r}. Registered: {', '.join(sorted(self._profiles))}"
            ) from None

    def all(self) -> list[ModelProfile]:
        """Every registered profile."""
        return list(self._profiles.values())

    def with_capability(
        self,
        capability: Capability,
        *,
        min_images: int = 1,
        aspect: AspectRatio | None = None,
    ) -> list[ModelProfile]:
        """Profiles performing ``capability``, cheapest first.

        Args:
            capability: Required transformation.
            min_images: Only models accepting at least this many images.
            aspect: If given, only models that support this ratio exactly
                (models with no declared aspect list count as supporting all).
        """
        out = [
            p
            for p in self._profiles.values()
            if p.supports(capability) and p.max_images >= min_images
        ]
        if aspect is not None:
            out = [p for p in out if not p.aspects or aspect in p.aspects]
        return sorted(out, key=_cost_sort_key)


def _cost_sort_key(profile: ModelProfile) -> tuple[float, str]:
    cost = profile.cost_per_call_usd
    if cost is None and profile.cost_per_second_usd is not None:
        cost = profile.cost_per_second_usd
    return (cost if cost is not None else float("inf"), profile.key)


def _profile_from_toml(key: str, body: dict[str, Any]) -> ModelProfile:
    """Build a profile from one TOML table, validating enums."""
    try:
        capabilities = frozenset(Capability(c) for c in body["capabilities"])
    except KeyError:
        raise GenerationError(f"Model {key!r} declares no capabilities") from None
    except ValueError as exc:
        raise GenerationError(f"Model {key!r} has an unknown capability: {exc}") from None

    try:
        accepts = tuple(WireForm(f) for f in body.get("accepts", ["https_url"]))
    except ValueError as exc:
        raise GenerationError(f"Model {key!r} has an unknown wire form: {exc}") from None

    aspects_out: list[AspectRatio] = []
    for raw_aspect in body.get("aspects", []):
        try:
            parsed_aspect = AspectRatio.parse(raw_aspect)
        except ValueError as exc:
            raise GenerationError(
                f"Model {key!r}: unparseable aspect {raw_aspect!r}: {exc}"
            ) from None
        if parsed_aspect is None:
            # A blank entry silently collapsing to "any aspect" would turn a
            # restriction typo into no restriction.
            raise GenerationError(f"Model {key!r}: blank entry in aspects")
        aspects_out.append(parsed_aspect)
    aspects = tuple(aspects_out)
    duration_range = body.get("duration_range")

    profile = ModelProfile(
        key=key,
        provider=body.get("provider", key.split("/", 1)[0]),
        endpoint=body.get("endpoint", ""),
        capabilities=capabilities,
        max_images=int(body.get("max_images", 1)),
        max_images_with_video=(
            int(body["max_images_with_video"]) if "max_images_with_video" in body else None
        ),
        accepts=accepts,
        upload_endpoint=body.get("upload_endpoint"),
        aspects=aspects,
        durations=tuple(float(d) for d in body.get("durations", [])),
        duration_range=(
            (float(duration_range[0]), float(duration_range[1])) if duration_range else None
        ),
        duration_format=body.get("duration_format", "number"),
        slot_groups=tuple(body.get("slot_groups", ())),
        slot_total=body.get("slot_total"),
        pack_mode=body.get("pack_mode"),
        fallbacks=tuple(body.get("fallbacks", ())),
        forbids_faces=bool(body.get("forbids_faces", False)),
        verdicts=dict(body.get("verdicts", {})),
        min_input_seconds=body.get("min_input_seconds"),
        max_input_seconds=body.get("max_input_seconds"),
        max_input_cuts=body.get("max_input_cuts"),
        max_input_frames=body.get("max_input_frames"),
        input_fps_range=(
            (float(body["input_fps_range"][0]), float(body["input_fps_range"][1]))
            if body.get("input_fps_range") else None
        ),
        max_bytes_per_image=body.get("max_bytes_per_image"),
        max_bytes_data_uri=body.get("max_bytes_data_uri"),
        max_edge_px=body.get("max_edge_px"),
        min_input_aspect=body.get("min_input_aspect"),
        max_input_aspect=body.get("max_input_aspect"),
        accepted_mime=tuple(
            body.get("accepted_mime", ["image/png", "image/jpeg", "image/webp"])
        ),
        image_arg=body.get("image_arg", "image_url"),
        prompt_arg=body.get("prompt_arg", "prompt"),
        video_arg=body.get("video_arg"),
        image_wire=body.get("image_wire"),
        ratio_arg=body.get("ratio_arg"),
        ratio_wire=_normalized_ratio_wire(key, body.get("ratio_wire", {})),
        ratio_required=bool(body.get("ratio_required", False)),
        ratio_default=body.get("ratio_default"),
        seed_arg=body.get("seed_arg"),
        video_wire=body.get("video_wire"),
        duration_on_wire=bool(body.get("duration_on_wire", True)),
        static_args=dict(body.get("static_args", {})),
        cost_per_second_usd=body.get("cost_per_second_usd"),
        cost_per_call_usd=body.get("cost_per_call_usd"),
        verified=bool(body.get("verified", False)),
        source=body.get("source", ""),
        notes=body.get("notes", ""),
    )
    _check_serialization(profile)
    return profile


def _normalized_ratio_wire(key: str, raw: dict[str, Any]) -> dict[str, str]:
    """Re-key a ratio map by reduced aspect, so "21:9" and "7:3" both hit.

    ``AspectRatio`` stores ratios reduced — a caller's 21:9 arrives as 7:3 —
    so a map keyed by the author's spelling would silently miss. Normalizing at
    load means authors write the provider's vocabulary and lookups still work.
    """
    out: dict[str, str] = {}
    for k, v in raw.items():
        if not _RATIO_KEY_RE.fullmatch(str(k)):
            # A decimal like "1.78" would quietly normalize to 89:50 — a dead
            # map entry that never matches a caller's 16:9.
            raise GenerationError(
                f"Model {key!r}: ratio_wire key {k!r} must be an explicit pair "
                f"like '16:9' or '1280:720'."
            )
        try:
            parsed = AspectRatio.parse(k)
        except ValueError as exc:
            raise GenerationError(
                f"Model {key!r}: unparseable ratio_wire key {k!r}: {exc}"
            ) from None
        if parsed is None:
            raise GenerationError(f"Model {key!r}: blank ratio_wire key")
        reduced = str(parsed)
        if reduced in out:
            raise GenerationError(
                f"Model {key!r} declares ratio_wire twice for {reduced} (via {k!r})"
            )
        out[reduced] = str(v)
    return out


def _check_serialization(profile: ModelProfile) -> None:
    """Refuse to load a profile whose wire facts contradict each other.

    These are the mistakes that otherwise surface as a provider 400 after the
    board is already selected, fitted and transported — or worse, as a silently
    wrong render.
    """
    key = profile.key
    legal_shapes = _PROVIDER_IMAGE_SHAPES.get(profile.provider, IMAGE_WIRE_SHAPES)
    if profile.image_wire is not None and profile.image_wire not in legal_shapes:
        raise GenerationError(
            f"Model {key!r}: image_wire {profile.image_wire!r} is not a shape any "
            f"{profile.provider} schema uses. Legal there: {', '.join(sorted(legal_shapes))}"
        )
    if profile.image_wire == "url" and (
        profile.max_images != 1
        or profile.max_images_with_video not in (None, 1)
        or profile.slot_groups
    ):
        raise GenerationError(
            f"Model {key!r}: image_wire 'url' is a single scalar but the profile "
            f"declares a larger capacity (max_images={profile.max_images}, "
            f"with_video={profile.max_images_with_video}, "
            f"slot_groups={len(profile.slot_groups)}). A scalar field cannot carry "
            f"a board, and selection would log slots that never reach the wire."
        )
    if profile.video_wire is not None and profile.video_wire not in ("url", "url_list"):
        raise GenerationError(
            f"Model {key!r}: unknown video_wire {profile.video_wire!r}. "
            f"Legal: url, url_list"
        )
    if profile.provider == "fal" and profile.video_arg and profile.video_wire is None:
        raise GenerationError(
            f"Model {key!r} declares video_arg {profile.video_arg!r} but no video_wire "
            f"— the fal adapter cannot serialize footage without knowing its shape."
        )
    if profile.ratio_wire and profile.ratio_arg is None:
        raise GenerationError(
            f"Model {key!r} maps ratios but names no ratio_arg to send them in."
        )
    if profile.ratio_arg is not None and not profile.ratio_wire:
        raise GenerationError(
            f"Model {key!r} names ratio_arg {profile.ratio_arg!r} with no ratio_wire map. "
            f"Declare the route's legal values — guessed ratios 400 or mis-render."
        )
    if profile.ratio_arg is not None and not profile.aspects:
        raise GenerationError(
            f"Model {key!r} names ratio_arg {profile.ratio_arg!r} but declares no "
            f"aspects. Empty aspects means negotiation accepts ANY shape, which then "
            f"crashes at payload build when it misses the ratio_wire map — declare "
            f"the aspects the map can express."
        )
    if profile.ratio_required and (profile.ratio_arg is None or profile.ratio_default is None):
        raise GenerationError(
            f"Model {key!r} requires a ratio but declares no ratio_arg/ratio_default "
            f"to satisfy it when the caller expressed no aspect."
        )
    if profile.ratio_default is not None and not profile.ratio_required:
        raise GenerationError(
            f"Model {key!r} declares ratio_default without ratio_required — a default "
            f"on an optional field would override the provider's own."
        )
    if (
        profile.ratio_default is not None
        and _RATIO_KEY_RE.fullmatch(profile.ratio_default)
        and profile.ratio_default not in profile.ratio_wire.values()
    ):
        raise GenerationError(
            f"Model {key!r}: ratio_default {profile.ratio_default!r} looks like a "
            f"ratio but is not a ratio_wire value — a typo here 400s only on the "
            f"exact call that omits the aspect. Wire-only words like 'auto' are "
            f"exempt; pixel pairs must come from the map."
        )
    for aspect in profile.aspects:
        if profile.ratio_arg is not None and str(aspect) not in profile.ratio_wire:
            raise GenerationError(
                f"Model {key!r} declares aspect {aspect} but ratio_wire cannot express "
                f"it — negotiation would accept a shape the wire then refuses."
            )
    reserved = {
        profile.image_arg, profile.prompt_arg, profile.video_arg,
        profile.ratio_arg, profile.seed_arg, "duration", "model",
    }
    clash = set(profile.static_args) & {r for r in reserved if r}
    if clash:
        raise GenerationError(
            f"Model {key!r}: static_args {sorted(clash)} collide with dynamic "
            f"argument names — a static value there would silently override or "
            f"shadow the caller's negotiated request."
        )


_REGISTRY: ModelRegistry | None = None


def get_registry(path: Path | None = None, *, reload: bool = False) -> ModelRegistry:
    """Process-wide registry, loaded once."""
    global _REGISTRY
    if _REGISTRY is None or reload or path is not None:
        _REGISTRY = ModelRegistry.load(path)
    return _REGISTRY
