"""Tests for the provider integration layer.

Covers the three things the layer promises: aspect ratio and duration are fully
variable, images reach a provider in whatever form it demands, and adding a
model is data rather than code.
"""

from __future__ import annotations

import io

import pytest

from setwall.exceptions import GenerationError
from setwall.generation.adapters.fal import FalAdapter, _extract_output, _state_from
from setwall.generation.capabilities import AspectRatio, Capability, GenParams
from setwall.generation.fitting import fit_image
from setwall.generation.job import JobState
from setwall.generation.negotiate import (
    negotiate_aspect,
    negotiate_duration,
    resolve_params,
)
from setwall.generation.registry import (
    ModelProfile,
    ModelRegistry,
    WireForm,
    get_registry,
)
from setwall.generation.transport import ImageRef, TransportResolver

# ─── Aspect ratio parsing: "perfectly variable" means every form works ───


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("16:9", (16, 9)),
        ("1:1", (1, 1)),
        ("9:16", (9, 16)),
        ("square", (1, 1)),
        ("vertical", (9, 16)),
        ("1920:1080", (16, 9)),
        ("1080x1080", (1, 1)),
        ("1280:720", (16, 9)),
        (1.0, (1, 1)),
        ("2.35:1", (47, 20)),
    ],
)
def test_aspect_parse_accepts_every_reasonable_form(raw, expected):
    ratio = AspectRatio.parse(raw)
    assert (ratio.width, ratio.height) == expected


def test_aspect_parse_none_stays_none():
    """None means 'model default' — never an implied 16:9."""
    assert AspectRatio.parse(None) is None
    assert AspectRatio.parse("") is None


def test_aspect_equal_shapes_compare_equal():
    assert AspectRatio.parse("1920:1080") == AspectRatio.parse("16:9")


def test_aspect_rejects_garbage():
    with pytest.raises(ValueError, match="Unrecognized aspect ratio"):
        AspectRatio.parse("banana")


def test_aspect_rejects_zero():
    with pytest.raises(ValueError):
        AspectRatio.parse("0:5")


def test_aspect_distance_is_scale_invariant():
    square = AspectRatio.parse("1:1")
    twice_wide = AspectRatio.parse("2:1")
    twice_tall = AspectRatio.parse("1:2")
    assert square.distance(twice_wide) == pytest.approx(square.distance(twice_tall))


def test_gen_params_default_to_unspecified():
    """The whole point: no hardcoded aspect or duration anywhere."""
    params = GenParams()
    assert params.aspect is None
    assert params.duration_s is None
    assert params.describe() == {}


# ─── Negotiation ───


def _profile(**kw) -> ModelProfile:
    base = {
        "key": "test/model",
        "provider": "test",
        "endpoint": "test",
        "capabilities": frozenset({Capability.IMAGE_TO_VIDEO}),
    }
    base.update(kw)
    return ModelProfile(**base)


def test_unrestricted_profile_passes_any_aspect_through():
    profile = _profile(aspects=())
    result = negotiate_aspect(profile, GenParams.of(aspect="1:1"))
    assert str(result.value) == "1:1"
    assert not result.substituted


def test_supported_aspect_is_used_unchanged():
    profile = _profile(aspects=(AspectRatio.parse("16:9"), AspectRatio.parse("1:1")))
    result = negotiate_aspect(profile, GenParams.of(aspect="square"))
    assert str(result.value) == "1:1"
    assert not result.substituted


def test_unsupported_aspect_substitutes_nearest_and_says_so():
    profile = _profile(aspects=(AspectRatio.parse("16:9"), AspectRatio.parse("9:16")))
    result = negotiate_aspect(profile, GenParams.of(aspect="1:1"))
    assert result.substituted
    assert result.reason and "closest" in result.reason
    assert result.describe()["requested"] == "1:1"


def test_strict_refuses_to_substitute_aspect():
    profile = _profile(aspects=(AspectRatio.parse("16:9"),))
    with pytest.raises(GenerationError, match="does not support aspect"):
        negotiate_aspect(profile, GenParams.of(aspect="1:1", strict=True))


def test_duration_snaps_to_nearest_option():
    profile = _profile(durations=(5.0, 10.0))
    result = negotiate_duration(profile, GenParams.of(duration_s=7.0))
    assert result.value == 5.0
    assert result.substituted


def test_duration_clamps_into_range():
    profile = _profile(duration_range=(2.0, 10.0))
    result = negotiate_duration(profile, GenParams.of(duration_s=30.0))
    assert result.value == 10.0
    assert result.substituted


def test_duration_within_range_untouched():
    profile = _profile(duration_range=(2.0, 10.0))
    result = negotiate_duration(profile, GenParams.of(duration_s=6.5))
    assert result.value == 6.5
    assert not result.substituted


def test_strict_refuses_to_clamp_duration():
    profile = _profile(durations=(5.0,))
    with pytest.raises(GenerationError, match="supports only"):
        negotiate_duration(profile, GenParams.of(duration_s=9.0, strict=True))


def test_unspecified_duration_stays_unspecified():
    profile = _profile(durations=(5.0, 10.0))
    result = negotiate_duration(profile, GenParams())
    assert result.value is None


def test_resolve_params_collects_substitutions():
    profile = _profile(aspects=(AspectRatio.parse("16:9"),), durations=(5.0,))
    resolved = resolve_params(profile, GenParams.of(aspect="1:1", duration_s=9.0))
    assert set(resolved.substitutions) == {"aspect", "duration_s"}


# ─── Registry ───


def test_bundled_profiles_load():
    registry = get_registry(reload=True)
    assert registry.all(), "providers.toml should define models"


def test_registry_finds_models_by_capability_cheapest_first():
    registry = get_registry(reload=True)
    video = registry.with_capability(Capability.IMAGE_TO_VIDEO)
    assert video
    costs = [p.cost_per_second_usd or float("inf") for p in video]
    assert costs == sorted(costs)


def test_registry_finds_the_fusion_model():
    """The multi-image model is what feeds one-image video models."""
    registry = get_registry(reload=True)
    fusion = registry.with_capability(Capability.MULTI_IMAGE_FUSION, min_images=3)
    assert fusion, "a multi-image fusion model must exist for the fusion hop"


def test_unknown_model_error_lists_options():
    registry = get_registry(reload=True)
    with pytest.raises(GenerationError, match="Registered:"):
        registry.get("nope/nope")


def test_malformed_profile_is_rejected(tmp_path):
    bad = tmp_path / "p.toml"
    bad.write_text('[model."x/y"]\ncapabilities = ["teleportation"]\n')
    with pytest.raises(GenerationError, match="unknown capability"):
        ModelRegistry.load(bad)


def test_profile_cost_estimate():
    profile = _profile(cost_per_second_usd=0.02)
    assert profile.estimate_cost_usd(5.0) == pytest.approx(0.10)
    assert profile.estimate_cost_usd(None) is None


# ─── Transport ladder ───


def _png(size=(8, 8), color=(255, 0, 0)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


async def test_inline_preferred_when_model_takes_bytes():
    profile = _profile(accepts=(WireForm.DATA_URI,))
    ref = ImageRef(data=_png(), mime="image/png")
    wire = await TransportResolver().resolve(ref, profile)
    assert wire.form is WireForm.DATA_URI
    assert wire.value.startswith("data:image/png;base64,")
    assert wire.via == "inline"


async def test_public_url_preferred_over_inline_when_both_work():
    """Board pins are already public, so re-sending the bytes is pure waste."""
    profile = _profile(accepts=(WireForm.DATA_URI, WireForm.HTTPS_URL))
    ref = ImageRef.from_pin("/tmp/x.jpg", "https://i.pinimg.com/originals/a/b.jpg")
    wire = await TransportResolver().resolve(ref, profile)
    assert wire.via == "existing_public_url"


async def test_existing_public_url_used_when_model_needs_a_url():
    """Board pins are already on the internet — no hosting required."""
    profile = _profile(accepts=(WireForm.HTTPS_URL,))
    ref = ImageRef.from_pin("/tmp/x.jpg", "https://i.pinimg.com/originals/a/b.jpg")
    wire = await TransportResolver().resolve(ref, profile)
    assert wire.form is WireForm.HTTPS_URL
    assert wire.value.startswith("https://i.pinimg.com/")
    assert wire.via == "existing_public_url"


async def test_url_only_model_without_public_url_fails_with_guidance():
    """A generated image has no public address and no upload route configured."""
    profile = _profile(accepts=(WireForm.HTTPS_URL,), upload_endpoint=None)
    ref = ImageRef(data=_png(), mime="image/png", origin="generated")
    with pytest.raises(GenerationError, match="requires a fetchable URL"):
        await TransportResolver().resolve(ref, profile)


async def test_object_store_is_the_last_rung():
    class Store:
        async def upload(self, data: bytes, mime: str) -> str:
            return "https://cdn.example.test/uploaded.png"

    profile = _profile(accepts=(WireForm.HTTPS_URL,))
    ref = ImageRef(data=_png(), mime="image/png", origin="generated")
    wire = await TransportResolver(object_store=Store()).resolve(ref, profile)
    assert wire.via == "object_store"


async def test_public_url_can_be_distrusted():
    profile = _profile(accepts=(WireForm.HTTPS_URL,))
    ref = ImageRef.from_pin("/tmp/x.jpg", "https://i.pinimg.com/a.jpg")
    with pytest.raises(GenerationError, match="requires a fetchable URL"):
        await TransportResolver(trust_public_urls=False).resolve(ref, profile)


async def test_resolve_many_enforces_capacity():
    profile = _profile(accepts=(WireForm.DATA_URI,), max_images=2)
    refs = [ImageRef(data=_png(), mime="image/png") for _ in range(3)]
    with pytest.raises(GenerationError, match="at most 2"):
        await TransportResolver().resolve_many(refs, profile)


# ─── Fitting: how a square video actually happens ───


def test_cover_crop_produces_requested_aspect():
    data = _png(size=(200, 100))
    out, _, report = fit_image(data, aspect=AspectRatio.parse("1:1"))
    assert report.final_size[0] == report.final_size[1]
    assert report.aspect_applied == "1:1"
    assert out


def test_contain_pads_instead_of_cropping():
    data = _png(size=(200, 100))
    _, _, report = fit_image(data, aspect=AspectRatio.parse("1:1"), crop_mode="contain")
    assert report.final_size == (200, 200)


def test_matching_aspect_is_left_alone():
    data = _png(size=(100, 100))
    _, _, report = fit_image(data, aspect=AspectRatio.parse("1:1"))
    assert report.final_size == (100, 100)


def test_downscale_respects_edge_ceiling():
    data = _png(size=(400, 200))
    _, _, report = fit_image(data, max_edge_px=100)
    assert max(report.final_size) == 100
    assert report.downscaled


def test_unknown_crop_mode_rejected():
    with pytest.raises(GenerationError, match="Unknown crop mode"):
        fit_image(_png(), aspect=AspectRatio.parse("1:1"), crop_mode="sideways")


def test_undecodable_bytes_rejected():
    with pytest.raises(GenerationError, match="Cannot decode"):
        fit_image(b"not an image")


def test_format_converted_when_source_type_unacceptable():
    _, mime, _ = fit_image(_png(), accepted_mime=("image/jpeg",), source_mime="image/png")
    assert mime == "image/jpeg"


# ─── fal adapter ───


def test_fal_payload_uses_profile_argument_names():
    profile = _profile(
        provider="fal", image_arg="image_url", prompt_arg="prompt", durations=(5.0,),
        seed_arg="seed",
    )
    resolved = resolve_params(profile, GenParams.of(duration_s=5.0, seed=7))
    from setwall.generation.transport import WireImage

    images = [WireImage(WireForm.HTTPS_URL, "https://cdn.test/a.jpg", "existing_public_url")]
    payload = FalAdapter().build_payload(profile, images, "slow dolly in", resolved)
    assert payload["image_url"] == "https://cdn.test/a.jpg"
    assert payload["prompt"] == "slow dolly in"
    assert payload["duration"] == 5.0
    assert payload["seed"] == 7


def test_fal_payload_omits_unspecified_dimensions():
    """No duration or aspect requested means none is sent."""
    profile = _profile(provider="fal")
    resolved = resolve_params(profile, GenParams())
    from setwall.generation.transport import WireImage

    images = [WireImage(WireForm.HTTPS_URL, "https://cdn.test/a.jpg", "x")]
    payload = FalAdapter().build_payload(profile, images, None, resolved)
    assert "duration" not in payload
    assert "aspect_ratio" not in payload
    assert "prompt" not in payload


def test_fal_accepts_a_data_uri():
    """fal takes either a URL it fetches or an inline data URI in the same field."""
    profile = _profile(provider="fal")
    resolved = resolve_params(profile, GenParams())
    from setwall.generation.transport import WireImage

    images = [WireImage(WireForm.DATA_URI, "data:image/png;base64,AAAA", "inline")]
    assert FalAdapter().build_payload(profile, images, None, resolved)["image_url"].startswith(
        "data:image/png"
    )


@pytest.mark.parametrize(
    "endpoint,expected",
    [
        ("fal-ai/kling-video/v1.5/standard/image-to-video", "fal-ai/kling-video"),
        ("bytedance/seedance-2.5/reference-to-video", "bytedance/seedance-2.5"),
        ("fal-ai/wan-i2v", "fal-ai/wan-i2v"),
    ],
)
def test_fal_status_route_drops_the_model_subpath(endpoint, expected):
    """Polling the full submit path returns 405; the queue keys on the app id."""
    from setwall.generation.adapters.fal import _status_base

    assert _status_base(endpoint) == expected


def test_fal_rejects_too_many_images():
    profile = _profile(provider="fal", max_images=1)
    resolved = resolve_params(profile, GenParams())
    from setwall.generation.transport import WireImage

    images = [WireImage(WireForm.HTTPS_URL, f"https://cdn.test/{i}.jpg", "x") for i in range(2)]
    with pytest.raises(GenerationError, match="at most 1"):
        FalAdapter().build_payload(profile, images, None, resolved)


@pytest.mark.parametrize(
    "status,expected",
    [
        ("COMPLETED", JobState.SUCCEEDED),
        ("IN_QUEUE", JobState.QUEUED),
        ("IN_PROGRESS", JobState.RUNNING),
        ("FAILED", JobState.FAILED),
        (None, JobState.QUEUED),
    ],
)
def test_fal_status_mapping(status, expected):
    assert _state_from(status) is expected


@pytest.mark.parametrize(
    "body,expected",
    [
        ({"video": {"url": "https://x/v.mp4"}}, "https://x/v.mp4"),
        ({"images": [{"url": "https://x/i.png"}]}, "https://x/i.png"),
        ({"url": "https://x/o.mp4"}, "https://x/o.mp4"),
        ({"nothing": 1}, None),
    ],
)
def test_fal_output_extraction_tolerates_model_shapes(body, expected):
    url, _ = _extract_output(body)
    assert url == expected


def test_fal_requires_credentials(monkeypatch):
    monkeypatch.delenv("FAL_KEY", raising=False)
    monkeypatch.delenv("FAL_API_KEY", raising=False)
    from setwall.generation.adapters import fal

    with pytest.raises(GenerationError, match="FAL_KEY"):
        fal._api_key()


# ─── Packing: capacity overflow defaults to sending the best K ───


def _refs(n: int) -> list[ImageRef]:
    return [ImageRef(data=_png(), mime="image/png", origin=f"pin{i}") for i in range(n)]


def test_selection_under_capacity_passes_through():
    from setwall.generation.packing import pack_for_model

    result = pack_for_model(_refs(3), _profile(max_images=6))
    assert len(result.images) == 3
    assert not result.truncated


def test_overflow_sends_the_best_k_by_default():
    """Default is truncate, not fuse — the top-ranked images win."""
    from setwall.generation.packing import OverflowPolicy, pack_for_model

    result = pack_for_model(_refs(6), _profile(max_images=1), scores=[9, 8, 7, 6, 5, 4])
    assert len(result.images) == 1
    assert result.images[0].origin == "pin0"
    assert result.policy is OverflowPolicy.TRUNCATE
    assert len(result.dropped) == 5
    assert result.dropped[0].score == 8


def test_truncation_mentions_fusion_when_it_is_possible():
    from setwall.generation.packing import pack_for_model

    result = pack_for_model(_refs(6), _profile(max_images=1), fusion_available=True)
    assert result.describe()["fusion_available"] is True
    assert "policy=fuse" in (result.advice or "")


def test_truncation_stays_quiet_when_fusion_is_not_registered():
    from setwall.generation.packing import pack_for_model

    result = pack_for_model(_refs(6), _profile(max_images=1), fusion_available=False)
    assert result.advice is None
    assert "fusion_available" not in result.describe()


def test_fuse_policy_is_opt_in_and_needs_a_fusion_model():
    from setwall.generation.packing import OverflowPolicy, pack_for_model

    with pytest.raises(GenerationError, match="no multi-image fusion model"):
        pack_for_model(_refs(4), _profile(max_images=1), policy=OverflowPolicy.FUSE)


def test_fuse_policy_defers_generation_to_the_caller():
    from setwall.generation.packing import OverflowPolicy, pack_for_model

    result = pack_for_model(
        _refs(4), _profile(max_images=1), policy=OverflowPolicy.FUSE, fusion_available=True
    )
    assert result.policy is OverflowPolicy.FUSE
    assert len(result.images) == 4, "packer hands all images on; the caller fuses them"


def test_fail_policy_refuses_to_narrow_silently():
    from setwall.generation.packing import OverflowPolicy, pack_for_model

    with pytest.raises(GenerationError, match="accepts 1"):
        pack_for_model(_refs(3), _profile(max_images=1), policy=OverflowPolicy.FAIL)


def test_model_taking_no_images_rejects_a_selection():
    from setwall.generation.packing import pack_for_model

    with pytest.raises(GenerationError, match="takes no reference images"):
        pack_for_model(_refs(2), _profile(max_images=0))


# ─── Video-to-video with image references: the priority capability ───


def test_video_to_video_with_refs_is_a_distinct_capability():
    assert Capability.VIDEO_TO_VIDEO_WITH_IMAGE_REFS is not Capability.VIDEO_TO_VIDEO


def test_video_capabilities_classified_correctly():
    v2v_refs = Capability.VIDEO_TO_VIDEO_WITH_IMAGE_REFS
    assert v2v_refs.produces_video
    assert v2v_refs.consumes_video
    assert v2v_refs.accepts_image_refs
    assert not Capability.IMAGE_TO_VIDEO.consumes_video
    assert not Capability.TEXT_TO_IMAGE.accepts_image_refs


# ─── Constraints discovered during provider research ───


def test_conditional_capacity_shrinks_when_a_video_is_attached():
    """Vidu Q2 takes 7 images alone but only 4 alongside a video."""
    profile = _profile(max_images=7, max_images_with_video=4)
    assert profile.image_capacity() == 7
    assert profile.image_capacity(with_video=True) == 4


def test_constant_capacity_ignores_the_video_flag():
    profile = _profile(max_images=9)
    assert profile.image_capacity(with_video=True) == 9


def test_inline_limit_prefers_the_data_uri_ceiling():
    """Runway allows 16MB by URL but only 5MB inline."""
    profile = _profile(max_bytes_per_image=16777216, max_bytes_data_uri=5242880)
    assert profile.inline_limit() == 5242880


def test_inline_limit_falls_back_to_the_general_ceiling():
    profile = _profile(max_bytes_per_image=1000)
    assert profile.inline_limit() == 1000


def test_input_aspect_gate_rejects_a_very_tall_pin():
    """Runway gen4_turbo gates input images at 0.5-2.0; tall pins fall outside."""
    profile = _profile(min_input_aspect=0.5, max_input_aspect=2.0)
    assert profile.accepts_input_aspect(AspectRatio.parse("16:9"))
    assert profile.accepts_input_aspect(AspectRatio.parse("2:3"))
    assert not profile.accepts_input_aspect(AspectRatio.parse("1:4"))


def test_ungated_profile_accepts_any_input_shape():
    profile = _profile()
    assert profile.accepts_input_aspect(AspectRatio.parse("1:8"))


def test_inline_transport_respects_the_data_uri_ceiling():
    """A payload under the URL limit but over the inline one must not go inline."""
    profile = _profile(
        accepts=(WireForm.DATA_URI, WireForm.HTTPS_URL),
        max_bytes_per_image=10_000_000,
        max_bytes_data_uri=10,
    )
    ref = ImageRef.from_pin("/tmp/x.jpg", "https://i.pinimg.com/a.jpg")
    import asyncio

    wire = asyncio.run(TransportResolver().resolve(ref, profile))
    assert wire.via == "existing_public_url", "should fall through to the URL rung"


# ─── The registry reflects what research found ───


def test_highest_capacity_video_ref_model_is_registered():
    """seedance2_5 accepts 30 reference images — the whole point for a board."""
    registry = get_registry(reload=True)
    best = registry.with_capability(Capability.VIDEO_TO_VIDEO_WITH_IMAGE_REFS)
    assert best, "the priority capability must have registered models"
    assert max(p.max_images for p in best) >= 30


def test_aleph2_is_not_registered_as_an_image_reference_target():
    """Its keyframes are timestamped guidance, not free-floating style refs."""
    registry = get_registry(reload=True)
    aleph = registry.get("runway/aleph2")
    assert not aleph.supports(Capability.VIDEO_TO_VIDEO_WITH_IMAGE_REFS)
    assert aleph.supports(Capability.VIDEO_TO_VIDEO)


def test_retired_runway_models_are_gone_from_the_registry():
    registry = get_registry(reload=True)
    assert all("gen4_aleph" not in p.endpoint for p in registry.all())


def test_nano_banana_capacity_is_the_documented_three():
    registry = get_registry(reload=True)
    assert registry.get("gemini/nano_banana").max_images == 3


def test_every_registered_profile_is_verified():
    """Guesses were replaced with documented numbers; keep it that way."""
    registry = get_registry(reload=True)
    unverified = [p.key for p in registry.all() if not p.verified]
    assert not unverified, f"unverified profiles reintroduced: {unverified}"


async def test_retired_model_is_refused_with_a_pointer():
    from setwall.generation.runway_client import RunwayClient

    with pytest.raises(GenerationError, match="retired"):
        await RunwayClient().video_to_video("https://x/v.mp4", "restyle", model="gen4_aleph")


# ─── Runway adapter ───
#
# Runway is the primary target for the product's headline use case, so these
# guard the two things that would silently ruin a paid run: sending references
# to the wrong route, and sending a restyle with nothing to restyle.

from setwall.generation.adapters.runway import (  # noqa: E402
    RunwayAdapter,
    route_for,
)
from setwall.generation.adapters.runway import (  # noqa: E402
    _extract_output as _runway_output,
)
from setwall.generation.adapters.runway import (  # noqa: E402
    _state_from as _runway_state,
)
from setwall.generation.transport import WireImage  # noqa: E402


def _wire(*urls: str) -> list[WireImage]:
    return [WireImage(WireForm.HTTPS_URL, u, "existing_public_url") for u in urls]


def _runway_profile(**kw) -> ModelProfile:
    base = {
        "provider": "runway",
        "endpoint": "seedance2_5",
        "capabilities": frozenset({Capability.VIDEO_TO_VIDEO_WITH_IMAGE_REFS}),
        "image_arg": "references",
        "video_arg": "promptVideo",
        "prompt_arg": "promptText",
        "max_images": 30,
    }
    base.update(kw)
    return _profile(**base)


@pytest.mark.parametrize(
    "capability,expected",
    [
        (Capability.VIDEO_TO_VIDEO_WITH_IMAGE_REFS, "video_to_video"),
        (Capability.VIDEO_TO_VIDEO, "video_to_video"),
        (Capability.IMAGE_TO_VIDEO, "image_to_video"),
        (Capability.TEXT_TO_IMAGE, "text_to_image"),
        (Capability.MULTI_IMAGE_FUSION, "text_to_image"),
    ],
)
def test_runway_route_comes_from_capability_not_endpoint(capability, expected):
    """Runway's `endpoint` is a model id in the body; the path is the capability."""
    assert route_for(_runway_profile(capabilities=frozenset({capability}))) == expected


def test_runway_restyler_routes_to_video_when_there_is_footage_to_restyle():
    """seedance2_5 does both. Board images steering footage is still the headline.

    But the headline is a *default*, not an absolute: it applies when the caller
    actually brought a video. Asserting it unconditionally is what sent three
    real board-to-video generations to /v1/video_to_video with no footage in
    hand, where each failed at the provider. See GENERATION_PREFLIGHT.md 4.4.
    """
    profile = _runway_profile(
        capabilities=frozenset(
            {Capability.VIDEO_TO_VIDEO_WITH_IMAGE_REFS, Capability.IMAGE_TO_VIDEO}
        )
    )
    assert route_for(profile, has_source_video=True) == "video_to_video"


def test_runway_restyler_animates_when_no_footage_was_supplied():
    """Without a source video there is nothing to restyle, so animate instead.

    This is what makes runway/hailuo3 reachable for image-to-video work -- the
    only long-duration path on a non-fal moderation policy.
    """
    profile = _runway_profile(
        capabilities=frozenset(
            {Capability.VIDEO_TO_VIDEO_WITH_IMAGE_REFS, Capability.IMAGE_TO_VIDEO}
        )
    )
    assert route_for(profile) == "image_to_video"


def test_runway_pure_restyler_still_demands_footage():
    """A profile that only restyles must not be silently rerouted."""
    profile = _runway_profile(
        capabilities=frozenset({Capability.VIDEO_TO_VIDEO_WITH_IMAGE_REFS})
    )
    assert route_for(profile) == "video_to_video"


def test_runway_wraps_references_as_objects_under_the_profile_name():
    profile = _runway_profile()
    resolved = resolve_params(profile, GenParams())
    payload = RunwayAdapter().build_payload(
        profile,
        _wire("https://cdn.test/a.jpg", "https://cdn.test/b.jpg"),
        "she turns toward the window",
        resolved,
        source_video="https://cdn.test/plate.mp4",
    )
    assert payload["references"] == [
        {"uri": "https://cdn.test/a.jpg"},
        {"uri": "https://cdn.test/b.jpg"},
    ]
    assert payload["model"] == "seedance2_5"
    assert payload["promptVideo"] == "https://cdn.test/plate.mp4"
    assert payload["promptText"] == "she turns toward the window"


def test_runway_restyle_without_footage_fails_before_spending():
    """A video-to-video call with no video is a different operation, not a worse one."""
    profile = _runway_profile()
    resolved = resolve_params(profile, GenParams())
    with pytest.raises(GenerationError, match="source video"):
        RunwayAdapter().build_payload(profile, _wire("https://cdn.test/a.jpg"), None, resolved)


def test_runway_animation_route_needs_no_footage():
    profile = _runway_profile(capabilities=frozenset({Capability.IMAGE_TO_VIDEO}))
    resolved = resolve_params(profile, GenParams())
    payload = (
        RunwayAdapter().build_payload(profile, _wire("https://cdn.test/a.jpg"), None, resolved)
    )
    assert "promptVideo" not in payload


def test_runway_capacity_is_enforced():
    profile = _runway_profile(max_images=2, capabilities=frozenset({Capability.IMAGE_TO_VIDEO}))
    resolved = resolve_params(profile, GenParams())
    with pytest.raises(GenerationError, match="at most 2"):
        RunwayAdapter().build_payload(profile, _wire("a", "b", "c"), None, resolved)


def test_runway_translates_ratio_through_the_profile_table():
    """The wire value comes from THIS model's declared map, not a shared table.

    The shared table was refuted live 2026-08-19: seedance's 4:3 is 1112:834
    (gen4's 1104:832 is illegal there) and hailuo3 wants the reduced string.
    """
    profile = _runway_profile(
        capabilities=frozenset({Capability.IMAGE_TO_VIDEO}),
        ratio_arg="ratio",
        ratio_wire={"16:9": "1280:720"},
    )
    resolved = resolve_params(profile, GenParams.of(aspect="16:9"))
    payload = (
        RunwayAdapter().build_payload(profile, _wire("https://cdn.test/a.jpg"), None, resolved)
    )
    assert payload["ratio"] == "1280:720"


def test_runway_raises_on_a_ratio_the_route_cannot_express():
    """Unmappable values raise, never drop: a silently omitted ratio renders at
    the provider's default shape — a wrong result that looks like a success."""
    profile = _runway_profile(
        capabilities=frozenset({Capability.IMAGE_TO_VIDEO}),
        ratio_arg="ratio",
        ratio_wire={"16:9": "1280:720"},
    )
    resolved = resolve_params(profile, GenParams.of(aspect="7:3"))
    with pytest.raises(GenerationError, match="no wire ratio"):
        RunwayAdapter().build_payload(profile, _wire("https://cdn.test/a.jpg"), None, resolved)


def test_runway_sends_no_ratio_where_the_schema_has_none():
    """gemini_omni_flash's video route has NO ratio field, and Runway rejects
    unrecognized keys — the absent ratio_arg is a declared fact, not a gap."""
    profile = _runway_profile(capabilities=frozenset({Capability.IMAGE_TO_VIDEO}))
    resolved = resolve_params(profile, GenParams.of(aspect="16:9"))
    payload = (
        RunwayAdapter().build_payload(profile, _wire("https://cdn.test/a.jpg"), None, resolved)
    )
    assert "ratio" not in payload


def test_runway_omits_duration_when_the_model_has_none():
    """aleph2's length follows its input video, encoded as an absent duration_range."""
    profile = _runway_profile(
        capabilities=frozenset({Capability.VIDEO_TO_VIDEO}), duration_range=None
    )
    resolved = resolve_params(profile, GenParams.of(duration_s=5.0))
    payload = RunwayAdapter().build_payload(
        profile, [], None, resolved, source_video="https://cdn.test/plate.mp4"
    )
    assert "duration" not in payload


@pytest.mark.parametrize(
    "status,expected",
    [
        ("SUCCEEDED", JobState.SUCCEEDED),
        ("FAILED", JobState.FAILED),
        ("CANCELED", JobState.FAILED),
        ("RUNNING", JobState.RUNNING),
        ("THROTTLED", JobState.RUNNING),
        ("PENDING", JobState.QUEUED),
        (None, JobState.QUEUED),
    ],
)
def test_runway_state_vocabulary(status, expected):
    assert _runway_state(status) is expected


def test_runway_output_extraction():
    assert _runway_output({"output": ["https://cdn.test/out.mp4"]}) == "https://cdn.test/out.mp4"
    assert _runway_output({"output": [{"uri": "https://cdn.test/o.mp4"}]}) == "https://cdn.test/o.mp4"
    assert _runway_output({"output": []}) is None
    assert _runway_output({"status": "RUNNING"}) is None


def test_shipped_runway_restyler_still_carries_thirty_free_slots():
    """The number the product's headline use case depends on."""
    profile = get_registry().get("runway/seedance2_5")
    assert profile.max_images == 30
    assert profile.supports(Capability.VIDEO_TO_VIDEO_WITH_IMAGE_REFS)
    # The route follows the REQUEST, not only the profile: seedance2_5 both
    # restyles and animates, and taking the restyle path with no footage fails
    # at the provider while a good set of images sits in hand.
    assert route_for(profile, has_source_video=True) == "video_to_video"
    assert route_for(profile, has_source_video=False) == "image_to_video"


def test_runway_reference_field_matches_the_live_api():
    """Regression guard on a field name confirmed against the live API.

    A validation probe on 2026-08-19 proved Runway takes `references` with items
    shaped {"uri": ...}: it walked into the array and tried to fetch the asset.
    `referenceImages` came back 'Unrecognized key'. This matters more than it
    looks — a wrong name here would still submit, still bill, and silently drop
    every board image, which is the failure already recorded for Luma.
    """
    profile = get_registry().get("runway/seedance2_5")
    assert profile.image_arg == "references"
    resolved = resolve_params(profile, GenParams())
    payload = RunwayAdapter().build_payload(
        profile, _wire("https://cdn.test/a.jpg"), None, resolved,
        source_video="https://cdn.test/plate.mp4",
    )
    assert payload["references"] == [{"uri": "https://cdn.test/a.jpg"}]
    assert "referenceImages" not in payload
    # Its schema has neither key, and Runway 400s unrecognized keys — the old
    # unconditional contentModeration would have failed every flagship call.
    assert "contentModeration" not in payload
    assert "seed" not in payload


# ─── duration typing: found live, cost five simultaneous 422s ───


def test_duration_serializes_the_way_each_provider_types_it():
    """Providers disagree about the TYPE of a duration, not just its range.

    Found live on 2026-08-19: fal's Seedance 2.5 endpoint answers a float with
    422 'Input should be 4, 5, ... or auto'. Veo3 wants '4s'. The profile
    decides, so a fourth shape is a table row rather than another adapter
    branch.
    """
    from setwall.generation.adapters.fal import _format_duration

    assert _format_duration(5.0, "number") == 5.0
    assert _format_duration(5.0, "int_string") == "5"
    assert _format_duration(5.0, "suffix_string") == "5s"
    with pytest.raises(GenerationError, match="Unknown duration_format"):
        _format_duration(5.0, "iso8601")


def test_shipped_profiles_declare_the_duration_types_confirmed_live():
    seedance = get_registry().get("fal/seedance_2_5_ref2v")
    veo3 = get_registry().get("fal/veo3_i2v")
    assert seedance.duration_format == "int_string"
    assert veo3.duration_format == "suffix_string"


def test_seedance_payload_sends_a_string_duration():
    """The exact request shape that 422'd before the fix."""
    profile = get_registry().get("fal/seedance_2_5_ref2v")
    resolved = resolve_params(profile, GenParams.of(duration_s=5.0))
    payload = FalAdapter().build_payload(
        profile, _wire("https://cdn.test/a.jpg"), "slow push in", resolved
    )
    assert payload["duration"] == "5"


def test_veo3_clamps_before_it_formats():
    """5s is illegal on Veo3; it must become '4s', not '5s'."""
    profile = get_registry().get("fal/veo3_i2v")
    resolved = resolve_params(profile, GenParams.of(duration_s=5.0))
    payload = FalAdapter().build_payload(
        profile, _wire("https://cdn.test/a.jpg"), "slow push in", resolved
    )
    assert payload["duration"] == "4s"


# ─── per-route serialization tables: every fact re-fetched live 2026-08-19 ───
#
# Providers disagree about the SHAPE of a value, not just its range, and the
# conventions differ PER MODEL: the assertions below each encode a defect that
# was live in the adapter until the OpenAPI re-fetch (schemas in the session
# scratchpad; sources on each profile).


def test_every_wired_profile_declares_its_image_shape():
    """No wired profile may leave its image field's shape to inference."""
    from setwall.generation.registry import IMAGE_WIRE_SHAPES

    for p in get_registry().all():
        if p.provider in ("fal", "runway"):
            assert p.image_wire in IMAGE_WIRE_SHAPES, f"{p.key} lacks image_wire"


def test_gen4_turbo_still_serializes_the_way_its_schema_demands():
    """promptImage is a SCALAR uri and ratio is REQUIRED.

    The two shape mismatches that broke still serialization: the video routes
    wrap references in objects, and omitting the required ratio 400s.
    """
    profile = get_registry().get("runway/gen4_turbo")
    resolved = resolve_params(profile, GenParams())
    payload = RunwayAdapter().build_payload(
        profile, _wire("https://cdn.test/a.jpg"), "a slow push in", resolved
    )
    assert payload["promptImage"] == "https://cdn.test/a.jpg"
    assert payload["ratio"] == "1280:720"
    assert payload["contentModeration"] == {"publicFigureThreshold": "low"}


def test_seedance_ratio_comes_from_its_own_enum_not_gen4s():
    """seedance's 4:3 is 1112:834; gen4's 1104:832 is ILLEGAL on that route.

    The old shared ratio table was sourced from the gen4 set and 400'd on
    4:3, 3:4 and 21:9 for the flagship restyler.
    """
    profile = get_registry().get("runway/seedance2_5")
    resolved = resolve_params(profile, GenParams.of(aspect="4:3"))
    payload = RunwayAdapter().build_payload(
        profile, _wire("https://cdn.test/a.jpg"), None, resolved,
        source_video="https://cdn.test/plate.mp4",
    )
    assert payload["ratio"] == "1112:834"


def test_author_ratio_spelling_normalizes_to_the_reduced_form():
    """providers.toml writes '21:9'; AspectRatio stores 7:3. Same key."""
    profile = get_registry().get("runway/seedance2_5")
    resolved = resolve_params(profile, GenParams.of(aspect="21:9"))
    payload = RunwayAdapter().build_payload(
        profile, _wire("https://cdn.test/a.jpg"), None, resolved,
        source_video="https://cdn.test/plate.mp4",
    )
    assert payload["ratio"] == "1470:630"


def test_hailuo3_speaks_reduced_ratios_not_resolutions():
    """hailuo3's ratio enum is '16:9'-style words plus 'adaptive' — sending it
    seedance-style '1280:720' fails. Per-model tables exist for this."""
    profile = get_registry().get("runway/hailuo3")
    resolved = resolve_params(profile, GenParams.of(aspect="16:9"))
    payload = RunwayAdapter().build_payload(
        profile, _wire("https://cdn.test/a.jpg"), "she turns to camera", resolved
    )
    assert payload["ratio"] == "16:9"


def test_aleph2_refuses_free_floating_references_preflight():
    """Its keyframes each need a timestamp; a board image there is a semantic
    mismatch that must fail before money, not at the provider."""
    profile = get_registry().get("runway/aleph2")
    resolved = resolve_params(profile, GenParams())
    with pytest.raises(GenerationError, match="timestamp"):
        RunwayAdapter().build_payload(
            profile, _wire("https://cdn.test/a.jpg"), None, resolved,
            source_video="https://cdn.test/plate.mp4",
        )


def test_a_seed_on_a_seedless_model_is_dropped_with_a_recorded_substitution():
    """Only the gen4 family and aleph2 take a seed; Runway 400s unknown keys.

    "Deterministic seed where supported" is the documented contract, so the
    seed is negotiated away — recorded, never crashed on. This is also what
    lets a seeded request survive a fallback reroute onto a seedless model.
    """
    profile = get_registry().get("runway/seedance2_5")
    resolved = resolve_params(profile, GenParams.of(seed=7))
    assert resolved.seed.value is None
    assert "seed" in resolved.substitutions
    payload = RunwayAdapter().build_payload(
        profile, _wire("https://cdn.test/a.jpg"), None, resolved,
        source_video="https://cdn.test/plate.mp4",
    )
    assert "seed" not in payload


def test_strict_refuses_to_drop_a_seed():
    profile = get_registry().get("runway/seedance2_5")
    with pytest.raises(GenerationError, match="no seed"):
        resolve_params(profile, GenParams.of(seed=7, strict=True))


def test_runway_adapter_refuses_an_unnegotiated_seed():
    """The adapter's last line of defense when driven directly."""
    from setwall.generation.negotiate import Negotiated, ResolvedParams

    profile = get_registry().get("runway/seedance2_5")
    forced = ResolvedParams(
        aspect=Negotiated(value=None),
        duration=Negotiated(value=None),
        seed=Negotiated(value=7, requested=7),
    )
    with pytest.raises(GenerationError, match="no seed"):
        RunwayAdapter().build_payload(
            profile, _wire("https://cdn.test/a.jpg"), None, forced,
            source_video="https://cdn.test/plate.mp4",
        )


def test_vidu_sends_an_integer_duration_and_a_list_even_for_one_image():
    """Vidu types duration as a bare integer (enum 1-8) — the fourth duration
    type seen live — and its reference field is an array even at n=1."""
    profile = get_registry().get("fal/vidu_q2_ref2v")
    resolved = resolve_params(profile, GenParams.of(duration_s=5.0))
    payload = FalAdapter().build_payload(
        profile, _wire("https://cdn.test/a.jpg"), "slow pan", resolved
    )
    assert payload["duration"] == 5 and isinstance(payload["duration"], int)
    assert payload["reference_image_urls"] == ["https://cdn.test/a.jpg"]


def test_kling_elements_types_duration_as_a_string():
    """Undeclared before the 2026-08-19 re-fetch — a latent 422 on a live path."""
    profile = get_registry().get("fal/kling_v16_elements")
    resolved = resolve_params(profile, GenParams.of(duration_s=5.0))
    payload = FalAdapter().build_payload(
        profile, _wire("https://cdn.test/a.jpg"), "slow pan", resolved
    )
    assert payload["duration"] == "5"


def test_minimax_payload_carries_only_what_its_schema_has():
    """video-01-live has NO duration, NO aspect_ratio, NO seed — and its
    prompt_optimizer defaults ON upstream, rewriting the directive and
    injecting erratic motion, so the profile forces it off."""
    profile = get_registry().get("fal/hailuo_minimax")
    resolved = resolve_params(profile, GenParams.of(duration_s=5.0, aspect="16:9"))
    payload = FalAdapter().build_payload(
        profile, _wire("https://cdn.test/a.jpg"), "slow pan", resolved
    )
    assert "duration" not in payload
    assert "aspect_ratio" not in payload
    assert payload["prompt_optimizer"] is False


def test_wan_takes_aspect_and_seed_but_has_no_duration_field():
    """wan-i2v's length is num_frames/frames_per_second; a duration key is
    unknown to its schema."""
    profile = get_registry().get("fal/wan_i2v")
    resolved = resolve_params(profile, GenParams.of(duration_s=5.0, aspect="16:9", seed=3))
    payload = FalAdapter().build_payload(
        profile, _wire("https://cdn.test/a.jpg"), "slow pan", resolved
    )
    assert "duration" not in payload
    assert payload["aspect_ratio"] == "16:9"
    assert payload["seed"] == 3


def test_veo3_dials_travel_as_profile_data_not_adapter_branches():
    """safety_tolerance/generate_audio used to be a substring hack in the
    adapter; they are static_args on the profile now, same wire result."""
    profile = get_registry().get("fal/veo3_i2v")
    resolved = resolve_params(profile, GenParams())
    payload = FalAdapter().build_payload(
        profile, _wire("https://cdn.test/a.jpg"), "slow pan", resolved
    )
    assert payload["safety_tolerance"] == "6"
    assert payload["generate_audio"] is False


def test_fal_seed_is_negotiated_away_where_the_schema_has_no_seed_field():
    profile = get_registry().get("fal/kling_v25_turbo")
    resolved = resolve_params(profile, GenParams.of(seed=1))
    assert resolved.seed.value is None and "seed" in resolved.substitutions
    payload = FalAdapter().build_payload(
        profile, _wire("https://cdn.test/a.jpg"), "slow pan", resolved
    )
    assert "seed" not in payload


# ─── source video on fal: serialized from video_arg/video_wire, or refused ───


def test_fal_seedance_carries_footage_as_a_video_urls_array():
    """The primary fal restyle path. Before this, the fal adapter silently
    dropped the plate and billed a fresh reference-to-video render."""
    profile = get_registry().get("fal/seedance_2_5_ref2v")
    resolved = resolve_params(profile, GenParams())
    payload = FalAdapter().build_payload(
        profile, _wire("https://cdn.test/a.jpg"), "restyle to match", resolved,
        source_video="https://cdn.test/plate.mp4",
    )
    assert payload["video_urls"] == ["https://cdn.test/plate.mp4"]


def test_fal_kling_o3_carries_footage_as_a_scalar_video_url():
    profile = get_registry().get("fal/kling_o3_edit")
    resolved = resolve_params(profile, GenParams())
    payload = FalAdapter().build_payload(
        profile, _wire("https://cdn.test/a.jpg"), "swap the backdrop", resolved,
        source_video="https://cdn.test/plate.mp4",
    )
    assert payload["video_url"] == "https://cdn.test/plate.mp4"


def test_fal_refuses_footage_a_schema_cannot_carry():
    """Vidu's reference-to-video has NO video field (re-fetched 2026-08-19).
    Footage sent there would be silently discarded while still billing."""
    profile = get_registry().get("fal/vidu_q2_ref2v")
    resolved = resolve_params(profile, GenParams())
    with pytest.raises(GenerationError, match="no video field"):
        FalAdapter().build_payload(
            profile, _wire("https://cdn.test/a.jpg"), "restyle", resolved,
            source_video="https://cdn.test/plate.mp4",
        )


def test_runway_i2v_route_uses_prompt_image_not_the_v2v_field_name():
    """Every /v1/image_to_video variant takes promptImage; `references` is an
    unrecognized key there and Runway 400s those. The board-to-video path (no
    footage) on seedance/hailuo3 rides this route."""
    profile = get_registry().get("runway/seedance2_5")
    resolved = resolve_params(profile, GenParams())
    payload = RunwayAdapter().build_payload(
        profile, _wire("https://cdn.test/a.jpg", "https://cdn.test/b.jpg"),
        "the room comes alive", resolved,
    )
    assert payload["promptImage"] == [
        {"uri": "https://cdn.test/a.jpg"},
        {"uri": "https://cdn.test/b.jpg"},
    ]
    assert "references" not in payload


# ─── load-time validation: rows that must not load ───


def _load_row(tmp_path, body: str):
    f = tmp_path / "p.toml"
    f.write_text(f'[model."x/y"]\ncapabilities = ["image_to_video"]\n{body}\n')
    return ModelRegistry.load(f)


def test_static_args_may_not_shadow_dynamic_arguments(tmp_path):
    """A static ratio would silently override the caller's negotiated aspect."""
    with pytest.raises(GenerationError, match="collide with dynamic"):
        _load_row(
            tmp_path,
            'provider = "fal"\nimage_wire = "url"\n'
            '[model."x/y".static_args]\nduration = "10"',
        )


def test_a_ratio_arg_demands_a_declared_aspect_list(tmp_path):
    """Empty aspects means negotiation accepts ANY shape, which then crashes at
    payload build when it misses the map — caught at load instead."""
    with pytest.raises(GenerationError, match=r"declares no.*aspects|no\naspects|declares no"):
        _load_row(
            tmp_path,
            'provider = "fal"\nimage_wire = "url"\nratio_arg = "aspect_ratio"\n'
            '[model."x/y".ratio_wire]\n"16:9" = "16:9"',
        )


def test_image_wire_is_validated_per_provider(tmp_path):
    """fal has no uri_objects shape; loading it would fail on first payload."""
    with pytest.raises(GenerationError, match="not a shape any fal schema"):
        _load_row(tmp_path, 'provider = "fal"\nimage_wire = "uri_objects"')


def test_a_ratio_default_that_looks_like_a_ratio_must_be_a_map_value(tmp_path):
    """A typo'd required default 400s only on the exact call that omits the
    aspect — invisible at load and in every aspect-carrying test."""
    with pytest.raises(GenerationError, match="not a ratio_wire value"):
        _load_row(
            tmp_path,
            'provider = "runway"\nimage_wire = "url"\nratio_arg = "ratio"\n'
            'ratio_required = true\nratio_default = "1280x720"\n'
            'aspects = ["16:9"]\n'
            '[model."x/y".ratio_wire]\n"16:9" = "1280:720"',
        )


def test_a_scalar_image_field_cannot_declare_a_larger_video_capacity(tmp_path):
    """Selection would log slots that never reach the wire — corrupting the
    propensity record, which is worse than the truncation itself."""
    with pytest.raises(GenerationError, match="scalar"):
        _load_row(
            tmp_path,
            'provider = "fal"\nimage_wire = "url"\nmax_images_with_video = 4',
        )


def test_garbage_aspects_fail_loudly_as_config_errors(tmp_path):
    with pytest.raises(GenerationError, match="unparseable aspect"):
        _load_row(tmp_path, 'provider = "fal"\nimage_wire = "url"\naspects = ["banana"]')
    with pytest.raises(GenerationError, match="blank entry"):
        _load_row(tmp_path, 'provider = "fal"\nimage_wire = "url"\naspects = [""]')


def test_decimal_ratio_wire_keys_are_rejected(tmp_path):
    """'1.78' would quietly normalize to 89:50 — a dead entry that never
    matches a caller's 16:9."""
    with pytest.raises(GenerationError, match="explicit pair"):
        _load_row(
            tmp_path,
            'provider = "fal"\nimage_wire = "url"\nratio_arg = "aspect_ratio"\n'
            'aspects = ["16:9"]\n'
            '[model."x/y".ratio_wire]\n"1.78" = "16:9"',
        )


# ─── Runway uploads flow: live-confirmed 2026-08-19 ───


import httpx  # noqa: E402  (uploads-flow tests; the module head predates this need)


def _upload_transport(recorded: list):
    """A MockTransport playing Runway's two-step upload flow."""

    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append(request)
        if request.url.path.endswith("/uploads"):
            return httpx.Response(200, json={
                "uploadUrl": "https://s3.test/bucket",
                "fields": {"key": "abc", "policy": "xyz"},
                "runwayUri": "runway://ephemeral/abc",
            })
        if request.url.host == "s3.test":
            # The live finding: storage accepts a multipart FORM POST; PUT 403s.
            assert request.method == "POST"
            assert b"multipart/form-data" in request.headers.get(
                "content-type", ""
            ).encode()
            return httpx.Response(204)
        return httpx.Response(404)

    return httpx.MockTransport(handler)


async def test_runway_upload_is_a_ticketed_form_post(monkeypatch):
    """POST /v1/uploads for a ticket, then FORM POST the presigned fields+file
    (a PUT returns 403 live), then the runway:// URI is the usable handle."""
    from setwall.generation.adapters import runway as rw

    monkeypatch.setenv("RUNWAY_API_KEY", "test-key")
    recorded: list = []
    real_client = httpx.AsyncClient

    def patched(**kw):
        kw["transport"] = _upload_transport(recorded)
        return real_client(**kw)

    monkeypatch.setattr(rw.httpx, "AsyncClient", patched)
    uri = await rw.upload_ephemeral(b"\x00" * 64, "clip.mp4", "video/mp4")
    assert uri == "runway://ephemeral/abc"
    assert len(recorded) == 2
    body = recorded[1].read()
    assert b'name="key"' in body and b'name="file"' in body


async def test_small_local_video_inlines_but_large_uploads(tmp_path, monkeypatch):
    """Inline video past ~2MB resets the connection on the video routes
    (live-confirmed), so the ladder must switch to the uploads flow there."""
    from setwall.generation.adapters import runway as rw

    small = tmp_path / "small.mp4"
    small.write_bytes(b"\x00" * 1024)
    resolved = await rw.resolve_source_video(str(small))
    assert resolved.startswith("data:video/mp4;base64,")

    big = tmp_path / "big.mp4"
    big.write_bytes(b"\x00" * (rw.VIDEO_INLINE_SAFE_BYTES + 1))
    called = {}

    async def fake_upload(data, filename, mime, *, api_key=None):
        called["n"] = len(data)
        return "runway://ephemeral/big"

    monkeypatch.setattr(rw, "upload_ephemeral", fake_upload)
    resolved = await rw.resolve_source_video(str(big))
    assert resolved == "runway://ephemeral/big"
    assert called["n"] == rw.VIDEO_INLINE_SAFE_BYTES + 1


async def test_runway_urls_and_runway_uris_pass_through_untouched():
    from setwall.generation.adapters.runway import resolve_source_video

    for src in ("https://cdn.test/plate.mp4", "runway://ephemeral/xyz", "data:video/mp4;base64,AA"):
        assert await resolve_source_video(src) == src


def test_build_payload_accepts_a_runway_uri_as_footage():
    profile = get_registry().get("runway/seedance2_5")
    resolved = resolve_params(profile, GenParams())
    payload = RunwayAdapter().build_payload(
        profile, _wire("https://cdn.test/a.jpg"), None, resolved,
        source_video="runway://ephemeral/abc",
    )
    assert payload["promptVideo"] == "runway://ephemeral/abc"


def test_build_payload_refuses_an_unresolved_local_video_path():
    """Local files must go through resolve_source_video (submit does this) —
    a raw path reaching the payload means the >2MB reset trap is reachable."""
    profile = get_registry().get("runway/seedance2_5")
    resolved = resolve_params(profile, GenParams())
    with pytest.raises(GenerationError, match="resolve"):
        RunwayAdapter().build_payload(
            profile, _wire("https://cdn.test/a.jpg"), None, resolved,
            source_video="/tmp/local-clip.mp4",
        )
