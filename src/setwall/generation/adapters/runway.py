"""Runway adapter — the primary target for board-steered restyling.

Runway matters here more than any other provider, and the reason is a number:
``runway/seedance2_5`` accepts **thirty** reference images on
``/v1/video_to_video``, and Runway bills reference images at zero — you pay for
output seconds and input video seconds only. Thirty free slots means an entire
universe cluster can condition one restyle without the packing step ever having
to truncate. Nothing else in the registry comes close for the use case this
product exists to serve.

Three shape differences from fal drive everything below.

**The route is chosen by capability, not by the profile's endpoint.** For fal,
``endpoint`` is a URL path. For Runway it is a *model id* that travels in the
request body, and the path comes from what the model does — a video restyle goes
to ``/v1/video_to_video``, an animation to ``/v1/image_to_video``. Sending a
model to the wrong route fails, so the mapping is explicit rather than inferred.

**Never call the model router.** ``/v1/generate/video`` accepts any model but
caps ``referenceImages`` at four, silently discarding the rest of a board while
still billing. This adapter always calls the specific route.

**Video-to-video needs a video.** That is the one thing selection cannot supply,
so ``source_video`` is threaded from the tool call. Without it the request is
not merely worse, it is a different operation.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import mimetypes
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import httpx

from ...exceptions import ContentRejectedError, GenerationError
from ..capabilities import Capability
from ..job import GenerationJob, JobState

if TYPE_CHECKING:
    from ..negotiate import ResolvedParams
    from ..registry import ModelProfile
    from ..transport import WireImage

logger = logging.getLogger(__name__)

API_BASE = "https://api.dev.runwayml.com/v1"
API_VERSION = "2024-11-06"
SUBMIT_TIMEOUT_S = 120.0
POLL_INTERVAL_S = 3.0
DEFAULT_POLL_TIMEOUT_S = 900.0

# Runway states, verified against docs.dev.runwayml.com 2026-08-19.
_TERMINAL_OK = {"SUCCEEDED"}
_TERMINAL_BAD = {"FAILED", "CANCELED", "CANCELLED"}
_RUNNING = {"RUNNING", "THROTTLED"}

# A data URI is capped at 5MB by the API, so anything larger must already be a
# URL. Board pins are always URLs; this bites on locally rendered source video.
DATA_URI_CEILING_BYTES = 5 * 1024 * 1024

_ROUTES: list[tuple[Capability, str]] = [
    # Order matters: a profile carrying both video-to-video and image-to-video
    # is a restyler first. Board images steer footage; that is the headline.
    (Capability.VIDEO_TO_VIDEO_WITH_IMAGE_REFS, "video_to_video"),
    (Capability.VIDEO_TO_VIDEO, "video_to_video"),
    (Capability.IMAGE_TO_VIDEO, "image_to_video"),
    (Capability.MULTI_IMAGE_TO_VIDEO, "image_to_video"),
    (Capability.TEXT_TO_IMAGE, "text_to_image"),
    (Capability.IMAGE_TO_IMAGE, "text_to_image"),
    (Capability.MULTI_IMAGE_FUSION, "text_to_image"),
]


def _api_key() -> str:
    """Read the Runway credential.

    Runway's own docs name ``RUNWAYML_API_SECRET``; this project's ``.env`` uses
    ``RUNWAY_API_KEY``. Both are accepted so neither convention is a trap.

    Raises:
        GenerationError: If neither variable is set.
    """
    key = os.environ.get("RUNWAYML_API_SECRET") or os.environ.get("RUNWAY_API_KEY")
    if not key:
        raise GenerationError(
            "Runway requires RUNWAYML_API_SECRET (or RUNWAY_API_KEY) in the "
            "environment. Note that Runway's *API* credits are billed separately "
            "from an app subscription — a paid Runway plan alone will not "
            "authorise this. Keys: https://app.runwayml.com/settings/api-keys"
        )
    return key


def _headers(key: str | None = None) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {key or _api_key()}",
        "Content-Type": "application/json",
        "X-Runway-Version": API_VERSION,
    }


def route_for(profile: ModelProfile, *, has_source_video: bool = False) -> str:
    """The API path this profile's work belongs on.

    The route follows the *request*, not only the profile. A model that can both
    restyle and animate is a restyler when there is footage to restyle; without
    it, taking the video-to-video path fails at the provider while a perfectly
    good set of images sits in hand. Restyling stays the default — but only when
    the caller actually brought a video.

    Args:
        profile: The model being called.
        has_source_video: Whether the caller supplied footage to restyle.

    Raises:
        GenerationError: If the profile declares no capability Runway routes.
    """
    if not has_source_video:
        for capability in (Capability.IMAGE_TO_VIDEO, Capability.MULTI_IMAGE_TO_VIDEO):
            if profile.supports(capability):
                return "image_to_video"

    for capability, path in _ROUTES:
        if profile.supports(capability):
            return path
    raise GenerationError(
        f"{profile.key} declares no capability this adapter can route "
        f"({', '.join(c.value for c in profile.capabilities)})."
    )


def as_data_uri(path: str) -> str:
    """Read a local file as a data URI.

    Raises:
        GenerationError: If the file is missing, or past the API's 5MB inline
            ceiling — in which case a URL is the only route.
    """
    p = Path(path)
    if not p.is_file():
        raise GenerationError(f"No file at {path}")
    size = p.stat().st_size
    if size > DATA_URI_CEILING_BYTES:
        raise GenerationError(
            f"{p.name} is {size / 1_048_576:.1f}MB; Runway accepts at most "
            f"{DATA_URI_CEILING_BYTES / 1_048_576:.0f}MB inline. Host it and pass "
            f"the https URL instead."
        )
    mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"


# Live-confirmed 2026-08-19 (real camcorder clips): an inline
# data-URI video past roughly 2MB RESETS the connection on /v1/video_to_video
# — below the documented 5MB data-URI cap, so the uploads flow is mandatory
# for real footage, not an optimization.
VIDEO_INLINE_SAFE_BYTES = 2 * 1024 * 1024


async def upload_ephemeral(
    data: bytes, filename: str, mime: str, *, api_key: str | None = None
) -> str:
    """Push bytes through Runway's uploads flow and return the runway:// URI.

    The shape, live-confirmed 2026-08-19: POST /v1/uploads with
    ``{filename, type: "ephemeral"}`` returns ``{uploadUrl, fields,
    runwayUri}``; the bytes then go to ``uploadUrl`` as a multipart FORM POST
    carrying the presigned ``fields`` plus the file — a PUT returns 403. The
    ``runwayUri`` is then valid directly as promptVideo/promptImage.

    Raises:
        GenerationError: On either hop failing, with the body redacted.
    """
    from ...redact import redact

    async with httpx.AsyncClient(timeout=SUBMIT_TIMEOUT_S) as http:
        resp = await http.post(
            f"{API_BASE}/uploads",
            headers=_headers(api_key),
            json={"filename": filename, "type": "ephemeral"},
        )
        if resp.status_code >= 400:
            raise GenerationError(
                f"Runway upload ticket failed: HTTP {resp.status_code}: "
                f"{redact(resp.text)}"
            )
        ticket = _json(resp)
        upload_url = ticket.get("uploadUrl")
        fields = ticket.get("fields") or {}
        runway_uri = ticket.get("runwayUri")
        if not upload_url or not runway_uri:
            raise GenerationError(
                f"Runway upload ticket had no uploadUrl/runwayUri: {redact(resp.text)}"
            )
        s3 = await http.post(
            upload_url,
            data=fields,
            files={"file": (filename, data, mime)},
        )
        if s3.status_code >= 400:
            raise GenerationError(
                f"Runway upload storage POST failed: HTTP {s3.status_code}: "
                f"{redact(s3.text)}"
            )
    logger.info("Uploaded %d bytes to Runway ephemeral storage", len(data))
    return str(runway_uri)


async def resolve_source_video(source: str, *, api_key: str | None = None) -> str:
    """Turn a source video reference into something Runway will accept.

    The ladder: URLs and runway:// URIs pass through; a small local file
    inlines as a data URI; anything past ``VIDEO_INLINE_SAFE_BYTES`` goes
    through the uploads flow — inline video above ~2MB resets the connection
    on the video routes (live-confirmed), so this is correctness, not tuning.
    """
    if source.startswith(("http://", "https://", "data:", "runway://")):
        return source
    p = Path(source)
    if not p.is_file():
        raise GenerationError(f"No file at {source}")
    if p.stat().st_size <= VIDEO_INLINE_SAFE_BYTES:
        return as_data_uri(source)
    mime = mimetypes.guess_type(p.name)[0] or "video/mp4"
    return await upload_ephemeral(p.read_bytes(), p.name, mime, api_key=api_key)


class RunwayAdapter:
    """Executes any model whose profile declares ``provider = "runway"``."""

    provider = "runway"

    def __init__(
        self, *, poll_interval_s: float = POLL_INTERVAL_S, api_key: str | None = None
    ):
        self._poll_interval_s = poll_interval_s
        # Per-account key for hosted callers; None falls through to the env.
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
        """Assemble the request body.

        Args:
            profile: The model being called. Supplies the model id and the
                argument names, so a renamed field is a config edit.
            images: Already transported. Runway takes an https URL or a data
                URI in each reference slot.
            directive: Motion or action instruction. Never a description of the
                board images — those travel as pixels.
            params: Aspect and duration already reconciled with the profile.
            source_video: Footage to restyle. Required on the video-to-video
                route and meaningless elsewhere.

        Raises:
            GenerationError: If too many images were supplied, if an image did
                not arrive as a URL or data URI, or if the route needs a source
                video and none was given.
        """
        route = route_for(profile, has_source_video=bool(source_video))

        capacity = profile.image_capacity(with_video=bool(source_video))
        if len(images) > capacity:
            raise GenerationError(
                f"{profile.key} accepts at most {capacity} image(s), got {len(images)}."
            )

        payload: dict[str, Any] = {"model": profile.endpoint}

        if route == "video_to_video":
            if not source_video:
                raise GenerationError(
                    f"{profile.key} restyles existing footage, so it needs a source video. "
                    f"Pass source_video= an https URL or a local file. To make new footage "
                    f"from board images instead, use a model with image_to_video."
                )
            if not source_video.startswith(("http://", "https://", "data:", "runway://")):
                raise GenerationError(
                    "source_video must already be resolved to a URL, data URI, or "
                    "runway:// URI here — submit() runs resolve_source_video first. "
                    "Local files past ~2MB need the uploads flow (inline video "
                    "resets the connection, confirmed live)."
                )
            payload[profile.video_arg or "promptVideo"] = source_video

        if images:
            for img in images:
                if not img.value.startswith(("http", "data:")):
                    raise GenerationError(
                        f"{profile.key} needs a URL or data URI for {profile.image_arg}, but "
                        f"the image resolved to {img.form.value}. Resolve it through the "
                        f"transport ladder first."
                    )
            # The image field's NAME follows the route on Runway: every
            # /v1/image_to_video variant takes `promptImage` (positionless
            # entries are reference images, per the schema), while the profile's
            # image_arg names its video_to_video / text_to_image field
            # (`references` / `referenceImages`). Confirmed against the live
            # spec 2026-08-19: sending `references` to the i2v route is an
            # unrecognized key, which Runway 400s.
            field = "promptImage" if route == "image_to_video" else profile.image_arg
            payload[field] = _shape_images(profile, images)

        if directive:
            payload[profile.prompt_arg] = directive
        if params.duration.value is not None and profile.duration_range is not None:
            # aleph2 has no duration at all — its length follows the input video —
            # which the absent duration_range on its profile already encodes.
            # Every Runway duration is schema-typed integer, so round rather
            # than trusting the validator to accept 7.5; the sub-second nudge
            # is preferable to a 400 on a value negotiation already accepted.
            payload["duration"] = round(float(params.duration.value))
        if params.seed.value is not None:
            if profile.seed_arg is None:
                # negotiate_seed drops seeds for seedless profiles upstream;
                # reaching here means un-negotiated params — refuse rather than
                # put an unrecognized key on the wire (Runway 400s those).
                raise GenerationError(
                    f"{profile.key} takes no seed: its schema has no seed field. Only "
                    f"the gen4 family and aleph2 accept one. Resolve params against "
                    f"this profile, or retry without a seed."
                )
            payload[profile.seed_arg] = params.seed.value

        # Per-model, not per-route: seedance wants pixel pairs from its own enum,
        # hailuo3 wants the reduced string itself, gemini_omni_flash's video
        # route has no ratio field at all. The profile's table decides, raising
        # on a shape it cannot express rather than silently mis-rendering.
        ratio = profile.wire_ratio(params.aspect.value)
        if ratio is not None and profile.ratio_arg is not None:
            payload[profile.ratio_arg] = ratio

        # contentModeration and friends live here as profile data: only five
        # Runway models accept that key, and sending it to the others 400s.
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
        """Create a task and return Runway's task id."""
        if source_video is not None:
            source_video = await resolve_source_video(source_video, api_key=self._key())
        payload = self.build_payload(
            profile, images, directive, params, source_video=source_video
        )
        route = route_for(profile, has_source_video=bool(source_video))
        url = f"{API_BASE}/{route}"
        try:
            async with httpx.AsyncClient(timeout=SUBMIT_TIMEOUT_S) as http:
                resp = await http.post(url, headers=_headers(self._key()), json=payload)
        except httpx.HTTPError as exc:
            raise GenerationError(f"Runway submit failed for {profile.key}: {exc}") from exc

        _raise_for_content_policy(resp, profile)
        if resp.status_code >= 400:
            raise GenerationError(
                f"Runway submit returned HTTP {resp.status_code} for {profile.key} "
                f"at /{route}: {resp.text[:400]}"
            )

        task_id = _json(resp).get("id")
        if not task_id:
            raise GenerationError(
                f"Runway accepted the request for {profile.key} but returned no task id: "
                f"{resp.text[:300]}"
            )
        logger.info(
            "Runway queued %s as %s with %d reference(s)", profile.key, task_id, len(images)
        )
        return str(task_id)

    async def _task(self, task_id: str, profile: ModelProfile) -> dict[str, Any]:
        """Fetch one task, raising on transport and policy failures."""
        try:
            async with httpx.AsyncClient(timeout=SUBMIT_TIMEOUT_S) as http:
                resp = await http.get(f"{API_BASE}/tasks/{task_id}", headers=_headers(self._key()))
        except httpx.HTTPError as exc:
            raise GenerationError(f"Runway task fetch failed: {exc}") from exc
        _raise_for_content_policy(resp, profile)
        if resp.status_code >= 400:
            raise GenerationError(
                f"Runway task {task_id} returned HTTP {resp.status_code}: {resp.text[:300]}"
            )
        return _json(resp)

    async def status(self, profile: ModelProfile, request_id: str) -> JobState:
        """Poll one task's state."""
        return _state_from((await self._task(request_id, profile)).get("status"))

    async def result(
        self, profile: ModelProfile, request_id: str, params: ResolvedParams | None = None
    ) -> GenerationJob:
        """Fetch a finished task's output.

        Runway's output URLs expire within a day or two, so a caller that wants
        to keep the artifact must download it rather than store the link.
        """
        body = await self._task(request_id, profile)
        output_url = _extract_output(body)
        duration = params.duration.value if params else None
        failure = body.get("failure") or body.get("failureCode")
        return GenerationJob(
            request_id=request_id,
            state=JobState.SUCCEEDED if output_url else JobState.FAILED,
            model_key=profile.key,
            output_url=output_url,
            mime="video/mp4" if output_url and ".mp4" in output_url else None,
            duration_s=duration,
            cost_usd=profile.estimate_cost_usd(duration),
            substitutions=params.substitutions if params else {},
            error=None
            if output_url
            else f"Runway returned no output ({failure or str(body)[:200]})",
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
            GenerationError: On submit failure, or if ``timeout_s`` elapses
                before the task reaches a terminal state. The task id is named
                in that message, because the render usually finishes anyway.
        """
        task_id = await self.submit(
            profile, images, directive, params, source_video=source_video
        )
        waited = 0.0
        while waited < timeout_s:
            state = await self.status(profile, task_id)
            if state is JobState.SUCCEEDED:
                return await self.result(profile, task_id, params)
            if state is JobState.FAILED:
                return await self.result(profile, task_id, params)
            await asyncio.sleep(self._poll_interval_s)
            waited += self._poll_interval_s
        raise GenerationError(
            f"Runway task {task_id} for {profile.key} did not finish within {timeout_s:g}s. "
            f"It is probably still rendering — poll it with that task id."
        )


def _shape_images(profile: ModelProfile, images: list[WireImage]) -> Any:
    """Serialize the image field the way this model's schema shapes it.

    Runway's shapes differ per model, not per provider: the video routes take
    arrays of ``{"uri": ...}`` objects (confirmed live — Runway walks into the
    array and fetches the uri), gen4_turbo's ``promptImage`` is legal as one
    bare string, and aleph2's ``keyframes`` are not references at all.
    """
    shape = profile.image_wire or "uri_objects"
    if shape == "uri_objects":
        # The object wrapper is where a future `tag` (gen4_image) would go.
        return [{"uri": img.value} for img in images]
    if shape == "url":
        return images[0].value
    if shape == "unsupported":
        raise GenerationError(
            f"{profile.key} cannot take free-floating reference images: each of its "
            f"{profile.image_arg!r} slots requires a timestamp — timed guidance for "
            f"a frame of the source video, not a style reference. Route board images "
            f"to a model with video_to_video_with_image_refs (e.g. runway/seedance2_5)."
        )
    raise GenerationError(
        f"{profile.key} declares image_wire {shape!r}, which no Runway schema uses — "
        f"Runway image fields are 'uri_objects', a scalar 'url', or 'unsupported'."
    )


_MODERATION_HINTS = (
    "content policy",
    "moderation",
    "safety",
    "nsfw",
    "flagged",
    "public figure",
    "celebrity",
)


def _raise_for_content_policy(resp: httpx.Response, profile: ModelProfile) -> None:
    """Turn a moderation refusal into something the narrowing ladder can act on.

    Runway answers a refusal with 400 or 429 and a coded body rather than fal's
    422, so the status check is deliberately broader and the body text is what
    actually decides. Left generic, a refusal looks like a malformed request and
    gets retried identically forever.
    """
    if resp.status_code not in (400, 403, 422, 429):
        return
    body = resp.text[:600]
    if not any(hint in body.lower() for hint in _MODERATION_HINTS):
        return
    raise ContentRejectedError(
        f"{profile.key} declined these reference images on content policy. Runway "
        f"refuses recognisable public figures most often. Retry with fewer "
        f"references, or try another model.",
        rejected_field=None,
        detail=body,
    )


def _json(resp: httpx.Response) -> dict[str, Any]:
    try:
        body = resp.json()
    except ValueError as exc:
        raise GenerationError(f"Runway returned non-JSON: {resp.text[:300]}") from exc
    return body if isinstance(body, dict) else {"result": body}


def _state_from(status: Any) -> JobState:
    """Map Runway's task vocabulary onto our lifecycle."""
    text = str(status or "").strip().upper()
    if text in _TERMINAL_OK:
        return JobState.SUCCEEDED
    if text in _TERMINAL_BAD:
        return JobState.FAILED
    if text in _RUNNING:
        return JobState.RUNNING
    return JobState.QUEUED


def _extract_output(body: dict[str, Any]) -> str | None:
    """Find the artifact URL in a completed task."""
    output = body.get("output")
    if isinstance(output, list) and output:
        first = output[0]
        if isinstance(first, str):
            return first
        if isinstance(first, dict) and isinstance(first.get("uri"), str):
            return cast("str", first["uri"])
    if isinstance(output, str):
        return output
    return None
