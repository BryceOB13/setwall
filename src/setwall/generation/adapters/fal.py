"""fal.ai adapter — one integration, many models.

fal fronts a large catalogue of image and video models behind a single auth
header and a single queue protocol:

    POST https://queue.fal.run/{endpoint}                      -> {request_id}
    GET  https://queue.fal.run/{endpoint}/requests/{id}/status  -> {status}
    GET  https://queue.fal.run/{endpoint}/requests/{id}         -> {result}

That uniformity is why this is the highest-leverage adapter in the codebase:
adding a model is a row in ``providers.toml``, not code.

Every fal video model takes ``image_url`` — a URL it fetches, not bytes — so
callers must resolve images through :mod:`..transport` first. For board pins
that costs nothing, because the Pinterest address is already public; for images
we generated, the resolver falls through to fal's own storage endpoint.

Submit, poll and fetch are separate methods so the caller can drive a background
job rather than blocking a tool call for the length of a render.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import TYPE_CHECKING, Any

import httpx

from ...exceptions import ContentRejectedError, GenerationError
from ..job import GenerationJob, JobState

if TYPE_CHECKING:
    from ..negotiate import ResolvedParams
    from ..registry import ModelProfile
    from ..transport import WireImage

logger = logging.getLogger(__name__)

QUEUE_BASE = "https://queue.fal.run"
SUBMIT_TIMEOUT_S = 60.0
POLL_INTERVAL_S = 3.0
DEFAULT_POLL_TIMEOUT_S = 600.0

_TERMINAL_OK = {"completed", "ok", "succeeded"}
_TERMINAL_BAD = {"failed", "error", "cancelled", "canceled"}


def _api_key() -> str:
    """Read the fal credential.

    Raises:
        GenerationError: If it is absent.
    """
    key = os.environ.get("FAL_KEY") or os.environ.get("FAL_API_KEY")
    if not key:
        raise GenerationError(
            "fal requires FAL_KEY in the environment. Get one at "
            "https://fal.ai/dashboard/keys"
        )
    return key


def _status_base(endpoint: str) -> str:
    """The path fal's status and result routes live under.

    Submission posts to the full model path, but the queue's status and result
    routes are keyed on the first two segments only — the "app" — so
    ``fal-ai/kling-video/v1.5/standard/image-to-video`` polls at
    ``fal-ai/kling-video/requests/{id}/status``. Using the full path there
    returns 405.
    """
    parts = [p for p in endpoint.split("/") if p]
    return "/".join(parts[:2]) if len(parts) >= 2 else endpoint


def _headers(key: str | None = None) -> dict[str, str]:
    return {"Authorization": f"Key {key or _api_key()}", "Content-Type": "application/json"}


class FalAdapter:
    """Executes any model whose profile declares ``provider = "fal"``."""

    provider = "fal"

    def __init__(
        self, *, poll_interval_s: float = POLL_INTERVAL_S, api_key: str | None = None
    ):
        self._poll_interval_s = poll_interval_s
        # Per-account key for hosted callers; None falls through to the env —
        # the choke point that keeps "generation on the user's own keys" true.
        self._api_key_override = api_key

    def _key(self) -> str:
        return self._api_key_override or _api_key()

    def build_payload(
        self,
        profile: ModelProfile,
        images: list[WireImage],
        directive: str | None,
        params: ResolvedParams,
        *,
        source_video: str | None = None,
    ) -> dict[str, Any]:
        """Assemble the request body from the profile's declared argument names.

        Args:
            profile: The model being called.
            images: Already transported — fal needs URLs, so these must be
                ``https_url`` form.
            directive: Motion or action instruction. Never a description of the
                board images.
            params: Aspect and duration already reconciled with the profile.
            source_video: Footage for models that take it. Serialized through
                the profile's ``video_arg``/``video_wire`` — a model without a
                video field REFUSES footage rather than silently generating
                without it while still billing.

        Raises:
            GenerationError: If an image did not arrive as a URL, too many
                images were supplied, or a source video was given to a model
                whose schema cannot carry one.
        """
        capacity = profile.image_capacity(with_video=source_video is not None)
        if len(images) > capacity:
            raise GenerationError(
                f"{profile.key} accepts at most {capacity} image(s)"
                + (" alongside a video" if source_video else "")
                + f", got {len(images)}."
            )

        payload: dict[str, Any] = {}
        if source_video is not None:
            if profile.video_arg is None:
                raise GenerationError(
                    f"{profile.key} has no video field in its schema — footage sent "
                    f"here would be silently discarded while the render still bills "
                    f"(the luma-dream-machine failure). Route the restyle to a model "
                    f"with video_to_video_with_image_refs."
                )
            if not source_video.startswith(("http", "data:")):
                raise GenerationError(
                    f"{profile.key} needs an https URL or data URI for "
                    f"{profile.video_arg}; got a local reference. Host the file first."
                )
            payload[profile.video_arg] = (
                [source_video] if profile.video_wire == "url_list" else source_video
            )
        if images:
            # fal accepts either a URL it fetches or a base64 data URI in the
            # same field, so both wire forms are valid here.
            urls = []
            for img in images:
                if not img.value.startswith(("http", "data:")):
                    raise GenerationError(
                        f"{profile.key} needs a URL or data URI for {profile.image_arg}, but "
                        f"the image resolved to {img.form.value}. Resolve it through the "
                        f"transport ladder first."
                    )
                urls.append(img.value)
            payload[profile.image_arg] = _shape_images(profile, urls)

        if directive:
            payload[profile.prompt_arg] = directive
        if (
            params.duration.value is not None
            and profile.duration_on_wire
            and (profile.durations or profile.duration_range)
        ):
            # Sent only when the profile declares wire-able duration facts:
            # wan-i2v and minimax have NO duration field (wan takes num_frames;
            # their durations rows exist for cost clamping, flagged off the
            # wire), and an unknown key is at best ignored, at worst a 422.
            # Then the TYPE: Veo3 wants '4s', Seedance '5', Vidu an integer.
            payload["duration"] = _format_duration(
                params.duration.value, profile.duration_format
            )
        ratio = profile.wire_ratio(params.aspect.value)
        if ratio is not None and profile.ratio_arg is not None:
            payload[profile.ratio_arg] = ratio
        if params.seed.value is not None:
            if profile.seed_arg is None:
                # negotiate_seed drops seeds for seedless profiles upstream;
                # reaching here means the adapter was driven directly with
                # un-negotiated params — refuse rather than send an unknown key.
                raise GenerationError(
                    f"{profile.key} takes no seed — its live schema has no seed field "
                    f"(checked 2026-08-19). Resolve params against this profile, or "
                    f"retry without a seed."
                )
            payload[profile.seed_arg] = params.seed.value

        # Provider dials that are facts about the model, not request state —
        # veo3's moderation parameter, minimax's prompt_optimizer=off. Declared
        # on the profile so a new dial is a table row, not an adapter branch.
        for arg, value in profile.static_args.items():
            payload.setdefault(arg, value)
        return payload

    async def submit(
        self,
        profile: ModelProfile,
        images: list[WireImage],
        directive: str | None,
        params: ResolvedParams,
        *,
        source_video: str | None = None,
    ) -> str:
        """Enqueue a request and return fal's request id."""
        payload = self.build_payload(
            profile, images, directive, params, source_video=source_video
        )
        url = f"{QUEUE_BASE}/{profile.endpoint}"
        try:
            async with httpx.AsyncClient(timeout=SUBMIT_TIMEOUT_S) as http:
                resp = await http.post(url, headers=_headers(self._key()), json=payload)
        except httpx.HTTPError as exc:
            raise GenerationError(f"fal submit failed for {profile.key}: {exc}") from exc

        if resp.status_code >= 400:
            raise GenerationError(
                f"fal submit returned HTTP {resp.status_code} for {profile.key}: "
                f"{resp.text[:400]}"
            )

        body = _json(resp)
        request_id = body.get("request_id") or body.get("requestId")
        if not request_id:
            raise GenerationError(
                f"fal accepted the request for {profile.key} but returned no request_id: "
                f"{resp.text[:300]}"
            )
        logger.info("fal queued %s as %s", profile.key, request_id)
        return str(request_id)

    async def status(self, profile: ModelProfile, request_id: str) -> JobState:
        """Poll one request's state without fetching the result."""
        url = f"{QUEUE_BASE}/{_status_base(profile.endpoint)}/requests/{request_id}/status"
        try:
            async with httpx.AsyncClient(timeout=SUBMIT_TIMEOUT_S) as http:
                resp = await http.get(url, headers=_headers(self._key()))
        except httpx.HTTPError as exc:
            raise GenerationError(f"fal status check failed: {exc}") from exc
        _raise_for_content_policy(resp, profile)
        if resp.status_code >= 400:
            raise GenerationError(
                f"fal status returned HTTP {resp.status_code}: {resp.text[:300]}"
            )
        return _state_from(_json(resp).get("status"))

    async def result(
        self, profile: ModelProfile, request_id: str, params: ResolvedParams | None = None
    ) -> GenerationJob:
        """Fetch a finished request's output."""
        url = f"{QUEUE_BASE}/{_status_base(profile.endpoint)}/requests/{request_id}"
        try:
            async with httpx.AsyncClient(timeout=SUBMIT_TIMEOUT_S) as http:
                resp = await http.get(url, headers=_headers(self._key()))
        except httpx.HTTPError as exc:
            raise GenerationError(f"fal result fetch failed: {exc}") from exc
        _raise_for_content_policy(resp, profile)
        if resp.status_code >= 400:
            raise GenerationError(
                f"fal result returned HTTP {resp.status_code}: {resp.text[:300]}"
            )

        body = _json(resp)
        output_url, mime = _extract_output(body)
        duration = params.duration.value if params else None
        return GenerationJob(
            request_id=request_id,
            state=JobState.SUCCEEDED if output_url else JobState.FAILED,
            model_key=profile.key,
            output_url=output_url,
            mime=mime,
            duration_s=duration,
            cost_usd=profile.estimate_cost_usd(duration),
            substitutions=params.substitutions if params else {},
            error=None if output_url else f"fal returned no output: {str(body)[:300]}",
            raw=body,
        )

    async def execute(
        self,
        profile: ModelProfile,
        images: list[WireImage],
        directive: str | None,
        params: ResolvedParams,
        *,
        source_video: str | None = None,
        timeout_s: float = DEFAULT_POLL_TIMEOUT_S,
    ) -> GenerationJob:
        """Submit and wait. Prefer driving submit/status/result from a job runner.

        Raises:
            GenerationError: On submit failure, provider-reported failure, or if
                ``timeout_s`` elapses before the request reaches a terminal state.
        """
        request_id = await self.submit(
            profile, images, directive, params, source_video=source_video
        )
        waited = 0.0
        while waited < timeout_s:
            state = await self.status(profile, request_id)
            if state is JobState.SUCCEEDED:
                return await self.result(profile, request_id, params)
            if state is JobState.FAILED:
                return GenerationJob(
                    request_id=request_id,
                    state=JobState.FAILED,
                    model_key=profile.key,
                    substitutions=params.substitutions,
                    error=f"fal reported failure for {profile.key}",
                )
            await asyncio.sleep(self._poll_interval_s)
            waited += self._poll_interval_s
        raise GenerationError(
            f"fal request {request_id} for {profile.key} did not finish within "
            f"{timeout_s:g}s. It may still complete — poll it with its request id."
        )


def _shape_images(profile: ModelProfile, urls: list[str]) -> str | list[str]:
    """Serialize the image field the way this endpoint's schema shapes it.

    fal fields are either one bare URL string or an array of them — which one
    is a fact of the endpoint, not of how many images the caller brought:
    Vidu's ``reference_image_urls`` is an array even with a single reference.
    """
    shape = profile.image_wire
    if shape is None:
        # Ad-hoc profiles (tests) fall back to the old inference; every shipped
        # fal profile declares its shape explicitly.
        shape = "url" if profile.max_images == 1 else "url_list"
    if shape == "url":
        return urls[0]
    if shape == "url_list":
        return urls
    raise GenerationError(
        f"{profile.key} declares image_wire {shape!r}, which no fal schema uses — "
        f"fal image fields are a bare URL ('url') or an array of URLs ('url_list')."
    )


def _format_duration(seconds: float, style: str) -> float | int | str:
    """Serialize a duration the way this provider's schema types it.

    Args:
        seconds: Already negotiated into the model's legal range.
        style: ``number``, ``int``, ``int_string`` or ``suffix_string``.

    Raises:
        GenerationError: On an unknown style, rather than silently sending a
            number to an endpoint that rejects numbers.
    """
    if style == "number":
        return seconds
    if style == "int":
        return int(seconds)
    if style == "int_string":
        return str(int(seconds))
    if style == "suffix_string":
        return f"{int(seconds)}s"
    raise GenerationError(
        f"Unknown duration_format {style!r}. Expected number, int, int_string "
        f"or suffix_string."
    )


# Matched against the raw body, so both the human message and the machine
# `type` have to be covered. fal writes the type as `content_policy_violation`
# with underscores, which "content policy" does not match -- that gap let a
# copyright refusal through as a plain HTTP error on 2026-08-19, where nothing
# could act on it. `copyright` is here for the same reason: it is fal's word for
# a refusal on the *generated output*, which no input-side hint describes.
_MODERATION_HINTS = (
    "may contain",
    "content policy",
    "content_policy",
    "copyright",
    "safety",
    "nsfw",
    "flagged",
    "moderation",
)

# Fields naming the model's own output rather than something we sent. A refusal
# here is not fixable by sending fewer references, so it must not be described
# as if it were.
_OUTPUT_FIELDS = ("generated_video", "generated_image", "video", "image", "output")


def _raise_for_content_policy(resp: httpx.Response, profile: ModelProfile) -> None:
    """Turn a moderation refusal into something a caller can act on.

    fal answers a policy refusal with 422 and a validation-shaped body naming
    the offending field. Left as a generic HTTP error it looks like a bug in our
    request; named properly, the caller can narrow the reference set and retry.
    """
    if resp.status_code != 422:
        return
    body = resp.text[:600]
    if not any(hint in body.lower() for hint in _MODERATION_HINTS):
        return

    field = None
    try:
        detail = resp.json().get("detail")
        if isinstance(detail, list) and detail and isinstance(detail[0], dict):
            loc = detail[0].get("loc") or []
            field = str(loc[-1]) if loc else None
    except ValueError:
        pass

    # An output refusal has already cost GPU time and may already have billed,
    # and narrowing the reference set is not the remedy for it. Say so, rather
    # than sending the caller down the input-side ladder.
    if field and field.lower() in _OUTPUT_FIELDS:
        raise ContentRejectedError(
            f"{profile.key} generated the result and then refused it on content "
            f"policy (field {field!r}). This is an OUTPUT refusal: the render "
            "happened, so it may be billed, and sending fewer references will not "
            "reliably fix it. Condition on your own first frame instead of "
            "third-party reference images, or try another model.",
            rejected_field=field,
            detail=body,
        )

    raise ContentRejectedError(
        f"{profile.key} declined these reference images on content policy"
        + (f" (field {field!r})" if field else "")
        + ". Boards of people trip this most often. Retry with fewer references, "
        "or try another model.",
        rejected_field=field,
        detail=body,
    )


def _json(resp: httpx.Response) -> dict[str, Any]:
    try:
        body = resp.json()
    except ValueError as exc:
        raise GenerationError(f"fal returned non-JSON: {resp.text[:300]}") from exc
    return body if isinstance(body, dict) else {"result": body}


def _state_from(status: Any) -> JobState:
    """Map fal's status vocabulary onto our lifecycle."""
    text = str(status or "").strip().lower()
    if text in _TERMINAL_OK:
        return JobState.SUCCEEDED
    if text in _TERMINAL_BAD:
        return JobState.FAILED
    if text == "in_progress":
        return JobState.RUNNING
    return JobState.QUEUED


def _extract_output(body: dict[str, Any]) -> tuple[str | None, str | None]:
    """Find the output URL in a fal result, tolerating per-model shapes."""
    for key in ("video", "image", "output"):
        node = body.get(key)
        if isinstance(node, dict) and isinstance(node.get("url"), str):
            return node["url"], node.get("content_type")
        if isinstance(node, str) and node.startswith("http"):
            return node, None
    for key in ("videos", "images", "outputs"):
        node = body.get(key)
        if isinstance(node, list) and node:
            first = node[0]
            if isinstance(first, dict) and isinstance(first.get("url"), str):
                return first["url"], first.get("content_type")
            if isinstance(first, str) and first.startswith("http"):
                return first, None
    if isinstance(body.get("url"), str):
        return body["url"], body.get("content_type")
    return None, None
