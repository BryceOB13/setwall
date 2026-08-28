"""Higgsfield adapter — the developer API at api.higgsfield.ai.

Protocol (docs.higgsfield.ai, OpenAPI v2.0.0, read 2026-09-08):

    POST https://api.higgsfield.ai/{model-path}          -> {status, request_id, status_url}
    GET  https://api.higgsfield.ai/requests/{id}/status  -> {status, ...output}
    POST https://api.higgsfield.ai/estimate/{model-path} -> {credits, usd}
    Authorization: Key KEY_ID:KEY_SECRET

Terminal states are ``completed | failed | nsfw | canceled``; ``nsfw`` is a
content refusal and is raised as :class:`ContentRejectedError` so the
fallback chain can move the board to the next provider, exactly as
a fal 422 does. Concurrency limits come back as HTTP 400 with "Maximum
number of concurrent requests" in the body; that is a retry-later, not a
bad request, and is named as such.

What Higgsfield is for on this bench: the developer API carries the same
Seedance / Kling / Veo image-to-video routes fal already fronts, so the
additive pieces are the reference-to-image storyboarder (Popcorn, 8 refs),
Veo 3.1 reference-to-video (3 refs) and Reve remix (2 to 4 refs). The
50-reference Cinema Studio, Genjutsu and Seedance 2.5 omni-reference live
on the consumer surfaces (web, CLI, hosted MCP) on plan credits, not on the
API, so no profile is declared for them.

Keys: the developer key is ``KEY_ID:KEY_SECRET`` from cloud.higgsfield.ai,
stored as one string. A stored key is encrypted per account (identity.py)
and used server-side only.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import TYPE_CHECKING, Any

import httpx

from ...exceptions import ContentRejectedError, GenerationError
from ..job import GenerationJob, JobState
from .fal import _format_duration, _shape_images

if TYPE_CHECKING:
    from ..negotiate import ResolvedParams
    from ..registry import ModelProfile
    from ..transport import WireImage

logger = logging.getLogger(__name__)

API_BASE = "https://api.higgsfield.ai"
SUBMIT_TIMEOUT_S = 60.0
POLL_INTERVAL_S = 3.0
DEFAULT_POLL_TIMEOUT_S = 900.0

_TERMINAL_OK = {"completed"}
_TERMINAL_BAD = {"failed", "canceled", "cancelled"}
_REFUSED = {"nsfw"}
_CONCURRENCY_HINT = "maximum number of concurrent requests"


def _api_key() -> str:
    """Read the Higgsfield developer credential (``KEY_ID:KEY_SECRET``).

    Raises:
        GenerationError: If it is absent or not in the two-part form.
    """
    key = os.environ.get("HIGGSFIELD_API_KEY") or ""
    if not key:
        raise GenerationError(
            "Higgsfield requires HIGGSFIELD_API_KEY in the environment as "
            "KEY_ID:KEY_SECRET. Create one at https://cloud.higgsfield.ai"
        )
    return _validate_key(key)


def _validate_key(key: str) -> str:
    key = key.strip()
    if ":" not in key or not all(part.strip() for part in key.split(":", 1)):
        raise GenerationError(
            "A Higgsfield developer key is KEY_ID:KEY_SECRET (two parts joined by a "
            "colon); the consumer app login does not work on the API."
        )
    return key


def _headers(key: str | None = None) -> dict[str, str]:
    return {"Authorization": f"Key {key or _api_key()}", "Content-Type": "application/json"}


def _json(resp: httpx.Response) -> dict[str, Any]:
    try:
        body = resp.json()
    except ValueError as exc:
        raise GenerationError(f"Higgsfield returned non-JSON: {resp.text[:300]}") from exc
    return body if isinstance(body, dict) else {"result": body}


def _state_from(status: Any) -> JobState:
    """Map Higgsfield's status vocabulary onto our lifecycle."""
    text = str(status or "").strip().lower()
    if text in _TERMINAL_OK:
        return JobState.SUCCEEDED
    if text in _TERMINAL_BAD or text in _REFUSED:
        return JobState.FAILED
    if text == "in_progress":
        return JobState.RUNNING
    return JobState.QUEUED


def _raise_for_refusal(body: dict[str, Any], profile: ModelProfile) -> None:
    """``status: nsfw`` is a moderation refusal, so name it as one."""
    if str(body.get("status") or "").strip().lower() in _REFUSED:
        raise ContentRejectedError(
            f"{profile.key} refused this request on content policy (Higgsfield status "
            f"'nsfw'). Failed and refused requests are not charged. Retry with fewer "
            f"references, or try another model.",
            rejected_field=profile.image_arg,
            detail=str(body)[:600],
        )


def _raise_for_http(resp: httpx.Response, profile: ModelProfile, what: str) -> None:
    if resp.status_code < 400:
        return
    text = resp.text[:400]
    if resp.status_code == 400 and _CONCURRENCY_HINT in text.lower():
        raise GenerationError(
            f"Higgsfield is at its concurrency limit for {profile.key}: {text}. This "
            f"is a wait-and-retry, not a bad request; the limit is per account and "
            f"model and is raised through support@higgsfield.ai."
        )
    if resp.status_code == 401:
        raise GenerationError(
            f"Higgsfield rejected the key for {profile.key} (401). The developer key "
            f"is KEY_ID:KEY_SECRET from cloud.higgsfield.ai, not the app login."
        )
    if resp.status_code in (404, 423, 503) and what == "submit":
        raise GenerationError(
            f"Higgsfield {resp.status_code} for {profile.key}: {text}. The API answers "
            f"404/423/503 for models the account is not enabled for, so check the "
            f"model's availability on the developer dashboard before assuming an outage."
        )
    raise GenerationError(f"Higgsfield {what} returned HTTP {resp.status_code}: {text}")


def _extract_output(body: dict[str, Any]) -> tuple[str | None, str | None]:
    """Find the output URL, tolerating ``video{url}``, ``images[{url}]`` and kin."""
    for key in ("video", "image", "audio", "output"):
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


PING_REQUEST_ID = "00000000-0000-0000-0000-000000000000"


async def ping_higgsfield(
    api_key: str, *, transport: httpx.AsyncBaseTransport | None = None
) -> dict[str, Any]:
    """The cheapest live check the developer API allows: a status read on a
    request id that cannot exist. 401 means the key is wrong; anything the
    API answers about the request means the key was accepted. Never raises —
    ``test_provider_key`` reports the vendor's answer verbatim.

    Returns:
        ``{"ok": bool, "detail": str}``.
    """
    try:
        key = _validate_key(api_key)
    except GenerationError as exc:
        return {"ok": False, "detail": str(exc)}
    try:
        async with httpx.AsyncClient(timeout=15.0, transport=transport) as client:
            resp = await client.get(
                f"{API_BASE}/requests/{PING_REQUEST_ID}/status", headers=_headers(key)
            )
    except httpx.HTTPError as exc:
        return {"ok": False, "detail": f"Higgsfield unreachable: {str(exc)[:200]}"}
    if resp.status_code == 401:
        return {"ok": False, "detail": f"Higgsfield rejected the key (HTTP 401): "
                                       f"{resp.text[:200]}"}
    if resp.status_code in (200, 403, 404, 422):
        return {"ok": True, "detail": f"Key accepted (HTTP {resp.status_code} on a probe "
                                      f"request id); the first render validates billing."}
    return {"ok": False, "detail": f"Unexpected HTTP {resp.status_code}: {resp.text[:200]}"}


class HiggsfieldAdapter:
    """Executes any model whose profile declares ``provider = "higgsfield"``."""

    provider = "higgsfield"

    def __init__(
        self, *, poll_interval_s: float = POLL_INTERVAL_S, api_key: str | None = None
    ):
        self._poll_interval_s = poll_interval_s
        # Per-account key for hosted callers; None falls through to the env.
        self._api_key_override = _validate_key(api_key) if api_key else None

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

        Raises:
            GenerationError: On too many images, a non-URL image, or footage
                sent to a model whose schema has no video field.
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
                    f"{profile.key} has no video field — Higgsfield's developer API has "
                    f"no video-to-video route at all (checked 2026-09-08); footage sent "
                    f"here would be discarded. Route the restyle to a model with "
                    f"video_to_video_with_image_refs."
                )
            if not source_video.startswith("http"):
                raise GenerationError(
                    f"{profile.key} needs an https URL for {profile.video_arg}; host the "
                    f"file first."
                )
            payload[profile.video_arg] = (
                [source_video] if profile.video_wire == "url_list" else source_video
            )
        if images:
            urls = []
            for img in images:
                if not img.value.startswith("http"):
                    raise GenerationError(
                        f"{profile.key} takes public https URLs for {profile.image_arg}; "
                        f"the image resolved to {img.form.value}. Resolve it through the "
                        f"transport ladder (Higgsfield's presigned upload) first."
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
            payload["duration"] = _format_duration(
                params.duration.value, profile.duration_format
            )
        ratio = profile.wire_ratio(params.aspect.value)
        if ratio is not None and profile.ratio_arg is not None:
            payload[profile.ratio_arg] = ratio
        if params.seed.value is not None:
            if profile.seed_arg is None:
                raise GenerationError(
                    f"{profile.key} takes no seed in its schema; resolve params against "
                    f"this profile, or retry without a seed."
                )
            payload[profile.seed_arg] = params.seed.value
        for arg, value in profile.static_args.items():
            payload.setdefault(arg, value)
        return payload

    async def estimate(self, profile: ModelProfile, payload: dict[str, Any]) -> dict[str, Any]:
        """Higgsfield's free price check: ``{"credits": "1.500", "usd": "0.094"}``."""
        url = f"{API_BASE}/estimate/{profile.endpoint}"
        try:
            async with httpx.AsyncClient(timeout=SUBMIT_TIMEOUT_S) as http:
                resp = await http.post(url, headers=_headers(self._key()), json=payload)
        except httpx.HTTPError as exc:
            raise GenerationError(f"Higgsfield estimate failed for {profile.key}: {exc}") from exc
        _raise_for_http(resp, profile, "estimate")
        return _json(resp)

    async def submit(
        self,
        profile: ModelProfile,
        images: list[WireImage],
        directive: str | None,
        params: ResolvedParams,
        *,
        source_video: str | None = None,
    ) -> str:
        """Enqueue a request and return Higgsfield's request id."""
        payload = self.build_payload(
            profile, images, directive, params, source_video=source_video
        )
        url = f"{API_BASE}/{profile.endpoint}"
        try:
            async with httpx.AsyncClient(timeout=SUBMIT_TIMEOUT_S) as http:
                resp = await http.post(url, headers=_headers(self._key()), json=payload)
        except httpx.HTTPError as exc:
            raise GenerationError(f"Higgsfield submit failed for {profile.key}: {exc}") from exc
        _raise_for_http(resp, profile, "submit")
        body = _json(resp)
        request_id = body.get("request_id") or body.get("requestId")
        if not request_id:
            raise GenerationError(
                f"Higgsfield accepted the request for {profile.key} but returned no "
                f"request_id: {resp.text[:300]}"
            )
        logger.info("higgsfield queued %s as %s", profile.key, request_id)
        return str(request_id)

    async def _fetch_status(self, profile: ModelProfile, request_id: str) -> dict[str, Any]:
        url = f"{API_BASE}/requests/{request_id}/status"
        try:
            async with httpx.AsyncClient(timeout=SUBMIT_TIMEOUT_S) as http:
                resp = await http.get(url, headers=_headers(self._key()))
        except httpx.HTTPError as exc:
            raise GenerationError(f"Higgsfield status check failed: {exc}") from exc
        _raise_for_http(resp, profile, "status")
        body = _json(resp)
        _raise_for_refusal(body, profile)
        return body

    async def status(self, profile: ModelProfile, request_id: str) -> JobState:
        """Poll one request's state (the status document carries the output too)."""
        return _state_from((await self._fetch_status(profile, request_id)).get("status"))

    async def result(
        self, profile: ModelProfile, request_id: str, params: ResolvedParams | None = None
    ) -> GenerationJob:
        """Fetch a finished request's output (same document as the status)."""
        body = await self._fetch_status(profile, request_id)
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
            error=None if output_url else f"Higgsfield returned no output: {str(body)[:300]}",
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
        """Submit and wait; prefer driving submit/status/result from a job runner."""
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
                    error=f"Higgsfield reported failure for {profile.key}",
                )
            await asyncio.sleep(self._poll_interval_s)
            waited += self._poll_interval_s
        raise GenerationError(
            f"Higgsfield request {request_id} for {profile.key} did not finish within "
            f"{timeout_s:g}s. It may still complete — poll it with its request id."
        )
