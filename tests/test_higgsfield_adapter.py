"""The Higgsfield developer-API adapter on a mock transport: payload shape from
the profile, the status vocabulary, an ``nsfw`` status routed as a content
refusal, the concurrency 400 named as a wait, key validation, and the free
key ping. Nothing here reaches api.higgsfield.ai."""

from __future__ import annotations

import json

import httpx
import pytest

from setwall.exceptions import ContentRejectedError, GenerationError
from setwall.generation.adapters import HiggsfieldAdapter
from setwall.generation.adapters import higgsfield as hf
from setwall.generation.capabilities import Capability, GenParams
from setwall.generation.job import JobState
from setwall.generation.negotiate import resolve_params
from setwall.generation.registry import ModelProfile, WireForm, get_registry
from setwall.generation.transport import WireImage

KEY = "kid_123:secret_456"


def _profile(**kw) -> ModelProfile:
    base = {
        "key": "higgsfield/test",
        "provider": "higgsfield",
        "endpoint": "vendor/model",
        "capabilities": frozenset({Capability.IMAGE_TO_VIDEO}),
        "image_arg": "image_urls",
        "image_wire": "url_list",
        "prompt_arg": "prompt",
        "max_images": 3,
    }
    base.update(kw)
    return ModelProfile(**base)


def _images(n: int) -> list[WireImage]:
    return [WireImage(WireForm.HTTPS_URL, f"https://cdn.test/{i}.jpg", "public") for i in range(n)]


def _transport(handler):
    return httpx.MockTransport(handler)


@pytest.fixture
def mock_client(monkeypatch):
    """Route every AsyncClient the adapter opens through a scripted handler."""
    state = {"handler": None, "calls": []}
    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        def handler(request: httpx.Request) -> httpx.Response:
            state["calls"].append(request)
            return state["handler"](request)

        kwargs["transport"] = _transport(handler)
        return real(*args, **kwargs)

    monkeypatch.setattr(hf.httpx, "AsyncClient", factory)
    return state


# ─── keys ───


def test_key_must_be_the_two_part_developer_credential(monkeypatch):
    monkeypatch.delenv("HIGGSFIELD_API_KEY", raising=False)
    with pytest.raises(GenerationError, match="HIGGSFIELD_API_KEY"):
        hf._api_key()
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "just-a-token")
    with pytest.raises(GenerationError, match="KEY_ID:KEY_SECRET"):
        hf._api_key()
    monkeypatch.setenv("HIGGSFIELD_API_KEY", " a:b ")
    assert hf._api_key() == "a:b"
    with pytest.raises(GenerationError, match="KEY_ID:KEY_SECRET"):
        HiggsfieldAdapter(api_key="nocolon")
    assert HiggsfieldAdapter(api_key=KEY)._key() == KEY
    assert hf._headers(KEY)["Authorization"] == f"Key {KEY}"


# ─── payload ───


def test_payload_follows_the_profile():
    profile = _profile(
        durations=(4.0, 6.0, 8.0), duration_format="int_string", ratio_arg="aspect_ratio",
        aspects=(), seed_arg="seed", static_args={"generate_audio": False},
    )
    resolved = resolve_params(profile, GenParams.of(duration_s=6.0, seed=3))
    payload = HiggsfieldAdapter(api_key=KEY).build_payload(
        profile, _images(2), "slow push in", resolved
    )
    assert payload["image_urls"] == ["https://cdn.test/0.jpg", "https://cdn.test/1.jpg"]
    assert payload["prompt"] == "slow push in" and payload["duration"] == "6"
    assert payload["seed"] == 3 and payload["generate_audio"] is False
    assert "aspect_ratio" not in payload  # none requested
    with pytest.raises(GenerationError, match="at most 3"):
        HiggsfieldAdapter(api_key=KEY).build_payload(profile, _images(4), None, resolved)
    inline = [WireImage(WireForm.DATA_URI, "data:image/png;base64,AAAA", "inline")]
    with pytest.raises(GenerationError, match="public https URLs"):
        HiggsfieldAdapter(api_key=KEY).build_payload(profile, inline, None, resolved)
    # negotiate_seed drops seeds for seedless profiles upstream; driving the
    # adapter with params resolved against a seeded profile is the direct case.
    seedless = _profile()
    with pytest.raises(GenerationError, match="no seed"):
        HiggsfieldAdapter(api_key=KEY).build_payload(seedless, _images(1), None, resolved)


def test_footage_is_refused_without_a_video_field():
    profile = _profile()
    resolved = resolve_params(profile, GenParams())
    with pytest.raises(GenerationError, match="no video-to-video"):
        HiggsfieldAdapter(api_key=KEY).build_payload(
            profile, _images(1), None, resolved, source_video="https://v/x.mp4"
        )
    with_video = _profile(video_arg="video_url", capabilities=frozenset({
        Capability.VIDEO_TO_VIDEO_WITH_IMAGE_REFS}))
    payload = HiggsfieldAdapter(api_key=KEY).build_payload(
        with_video, _images(1), None, resolve_params(with_video, GenParams()),
        source_video="https://v/x.mp4",
    )
    assert payload["video_url"] == "https://v/x.mp4"
    with pytest.raises(GenerationError, match="host the file"):
        HiggsfieldAdapter(api_key=KEY).build_payload(
            with_video, _images(1), None, resolve_params(with_video, GenParams()),
            source_video="/tmp/x.mp4",
        )


# ─── status vocabulary and outputs ───


@pytest.mark.parametrize("status,state", [
    ("completed", JobState.SUCCEEDED), ("failed", JobState.FAILED),
    ("canceled", JobState.FAILED), ("nsfw", JobState.FAILED),
    ("in_progress", JobState.RUNNING), ("queued", JobState.QUEUED), (None, JobState.QUEUED),
])
def test_state_mapping(status, state):
    assert hf._state_from(status) is state


def test_extract_output_tolerates_shapes():
    assert hf._extract_output({"video": {"url": "https://o/v.mp4", "content_type": "video/mp4"}}) \
        == ("https://o/v.mp4", "video/mp4")
    assert hf._extract_output({"images": [{"url": "https://o/i.png"}]}) == ("https://o/i.png", None)
    assert hf._extract_output({"status": "completed"}) == (None, None)


# ─── the wire, scripted ───


async def test_submit_poll_result_round_trip(mock_client):
    profile = _profile()
    resolved = resolve_params(profile, GenParams())
    polls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == f"Key {KEY}"
        if request.method == "POST":
            assert request.url.path == "/vendor/model"
            body = json.loads(request.content)
            assert body["image_urls"] == ["https://cdn.test/0.jpg"]
            return httpx.Response(200, json={"status": "queued", "request_id": "req-1",
                                             "status_url": "https://api.higgsfield.ai/x"})
        assert request.url.path == "/requests/req-1/status"
        polls["n"] += 1
        if polls["n"] == 1:
            return httpx.Response(200, json={"status": "in_progress"})
        return httpx.Response(200, json={"status": "completed",
                                         "video": {"url": "https://o/v.mp4"}})

    mock_client["handler"] = handler
    adapter = HiggsfieldAdapter(api_key=KEY, poll_interval_s=0.0)
    job = await adapter.execute(profile, _images(1), "pan", resolved, timeout_s=5.0)
    assert job.state is JobState.SUCCEEDED and job.output_url == "https://o/v.mp4"
    # status() and result() each read the status document: one in_progress
    # poll, one completed poll, one result read.
    assert job.request_id == "req-1" and polls["n"] == 3


async def test_nsfw_status_is_a_content_refusal(mock_client):
    profile = _profile()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "nsfw", "request_id": "r"})

    mock_client["handler"] = handler
    with pytest.raises(ContentRejectedError, match="content policy") as exc:
        await HiggsfieldAdapter(api_key=KEY).status(profile, "r")
    assert exc.value.rejected_field == "image_urls"


async def test_http_errors_are_named(mock_client):
    profile = _profile()
    resolved = resolve_params(profile, GenParams())
    answers = iter([
        httpx.Response(400, text='{"detail":"Maximum number of concurrent requests (4) '
                                 'has been reached"}'),
        httpx.Response(401, json={"detail": "Invalid credentials"}),
        httpx.Response(423, text="model locked"),
        httpx.Response(200, json={"status": "queued"}),
        httpx.Response(200, text="not json"),
    ])
    mock_client["handler"] = lambda request: next(answers)
    adapter = HiggsfieldAdapter(api_key=KEY)
    with pytest.raises(GenerationError, match="concurrency limit"):
        await adapter.submit(profile, _images(1), None, resolved)
    with pytest.raises(GenerationError, match="401"):
        await adapter.submit(profile, _images(1), None, resolved)
    with pytest.raises(GenerationError, match="not enabled for"):
        await adapter.submit(profile, _images(1), None, resolved)
    with pytest.raises(GenerationError, match="no request_id"):
        await adapter.submit(profile, _images(1), None, resolved)
    with pytest.raises(GenerationError, match="non-JSON"):
        await adapter.submit(profile, _images(1), None, resolved)


async def test_failed_and_timeout_paths(mock_client):
    profile = _profile()
    resolved = resolve_params(profile, GenParams())
    answers = iter([
        httpx.Response(200, json={"status": "queued", "request_id": "r2"}),
        httpx.Response(200, json={"status": "failed"}),
        httpx.Response(200, json={"status": "queued", "request_id": "r3"}),
        httpx.Response(200, json={"status": "queued"}),
        httpx.Response(200, json={"status": "queued"}),
    ])
    mock_client["handler"] = lambda request: next(answers)
    adapter = HiggsfieldAdapter(api_key=KEY, poll_interval_s=0.0)
    job = await adapter.execute(profile, _images(1), None, resolved, timeout_s=5.0)
    assert job.state is JobState.FAILED and "reported failure" in (job.error or "")
    adapter = HiggsfieldAdapter(api_key=KEY, poll_interval_s=1.0)
    with pytest.raises(GenerationError, match="did not finish"):
        await adapter.execute(profile, _images(1), None, resolved, timeout_s=1.5)


async def test_estimate_returns_the_price_document(mock_client):
    profile = _profile()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/estimate/vendor/model"
        return httpx.Response(200, json={"credits": "1.500", "usd": "0.094"})

    mock_client["handler"] = handler
    assert await HiggsfieldAdapter(api_key=KEY).estimate(profile, {"prompt": "x"}) == {
        "credits": "1.500", "usd": "0.094"}


# ─── ping ───


async def test_ping_reads_the_answer_verbatim():
    def ok(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith(f"/requests/{hf.PING_REQUEST_ID}/status")
        return httpx.Response(404, json={"detail": "Not found"})

    out = await hf.ping_higgsfield(KEY, transport=_transport(ok))
    assert out["ok"] and "accepted" in out["detail"]
    bad = await hf.ping_higgsfield(
        KEY, transport=_transport(lambda r: httpx.Response(401, text="Invalid credentials")))
    assert not bad["ok"] and "401" in bad["detail"]
    odd = await hf.ping_higgsfield(
        KEY, transport=_transport(lambda r: httpx.Response(500, text="boom")))
    assert not odd["ok"] and "500" in odd["detail"]
    assert not (await hf.ping_higgsfield("nocolon"))["ok"]

    def down(request):
        raise httpx.ConnectError("no route")

    assert "unreachable" in (await hf.ping_higgsfield(KEY, transport=_transport(down)))["detail"]


# ─── the bundled profiles ───


def test_bundled_higgsfield_profiles():
    reg = get_registry()
    popcorn = reg.get("higgsfield/popcorn")
    assert Capability.MULTI_IMAGE_FUSION in popcorn.capabilities
    assert Capability.IMAGE_TO_VIDEO not in popcorn.capabilities  # it is a storyboarder
    assert popcorn.max_images == 8 and popcorn.seed_arg == "seed"
    remix = reg.get("higgsfield/reve_remix")
    assert remix.max_images == 4 and remix.wire_ratio(popcorn.aspects[0]) is not None
    veo = reg.get("higgsfield/veo3_1_ref2v")
    assert veo.max_images == 3 and veo.durations == (4.0, 6.0, 8.0)
    assert veo.duration_format == "int_string"
    from setwall.pipeline import GENERATION_KEY_PROVIDERS

    assert "higgsfield" in GENERATION_KEY_PROVIDERS
