"""Runway API client for Gen-4 / Gen-4.5 image-to-video.

Implements the create-task + poll-task pattern used by the Runway dev API.
Auth: ``RUNWAYML_API_SECRET`` (falls back to ``RUNWAY_API_KEY``). Default API
version header: ``2024-11-06``.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import httpx

from ..exceptions import GenerationError

logger = logging.getLogger(__name__)

API_BASE = "https://api.dev.runwayml.com/v1"
API_VERSION = "2024-11-06"
DEFAULT_MODEL = "gen4_turbo"
POLL_INTERVAL = 3.0
POLL_TIMEOUT = 600.0


@dataclass(slots=True)
class RunwayJob:
    """Outcome of a Runway image-to-video request."""

    task_id: str
    status: str
    video_url: str | None
    duration_seconds: float | None
    model: str
    raw_response: dict[str, Any]


def _data_uri_from_path(path: str) -> str:
    p = Path(path)
    data = p.read_bytes()
    suffix = p.suffix.lower()
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(suffix, "image/png")
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


class RunwayClient:
    """Async client for the Runway image-to-video and video-to-video APIs."""

    RETIRED_MODELS: ClassVar[dict[str, str | None]] = {
        "gen4_aleph": "aleph2",
        "gen3a_turbo": None,
    }
    """Models Runway removed on 2026-07-30. Requests naming them hard-fail, so
    they are caught here with a pointer rather than a 400 from the API."""

    def __init__(
        self,
        api_key: str | None = None,
        api_version: str = API_VERSION,
        timeout: float = 60.0,
    ):
        self._api_key = api_key
        self._api_version = api_version
        self._timeout = timeout

    def _key(self) -> str:
        # RUNWAYML_API_SECRET is the variable the official runwayml SDK reads;
        # RUNWAY_API_KEY is accepted as a fallback for older .env files.
        key = (
            self._api_key
            or os.environ.get("RUNWAYML_API_SECRET")
            or os.environ.get("RUNWAY_API_KEY")
        )
        if not key:
            raise GenerationError(
                "Runway requires RUNWAYML_API_SECRET (preferred, matches the "
                "official runwayml SDK) or RUNWAY_API_KEY to be set in the "
                "environment."
            )
        return key

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._key()}",
            "X-Runway-Version": self._api_version,
            "Content-Type": "application/json",
        }

    async def image_to_video(
        self,
        prompt_image: str,
        prompt_text: str,
        *,
        model: str = DEFAULT_MODEL,
        ratio: str = "1280:720",
        duration: int = 5,
        seed: int | None = None,
        poll: bool = True,
    ) -> RunwayJob:
        """Submit an image-to-video task and (optionally) poll until done.

        Args:
            prompt_image: HTTPS URL or local file path. Local files are
                base64-encoded into a data URI before submission.
            prompt_text: Scene / motion description.
            model: Runway model id (default gen4_turbo).
            ratio: Aspect ratio like ``"1280:720"``.
            duration: 2-10 seconds.
            seed: Optional deterministic seed.
            poll: If True, block until SUCCEEDED/FAILED.

        Returns:
            A ``RunwayJob`` describing the final task state.
        """
        if not prompt_image.startswith(("http://", "https://", "data:")):
            prompt_image = _data_uri_from_path(prompt_image)

        body: dict[str, Any] = {
            "model": model,
            "promptImage": prompt_image,
            "promptText": prompt_text[:1000],
            "ratio": ratio,
            "duration": max(2, min(10, int(duration))),
        }
        if seed is not None:
            body["seed"] = max(0, min(4294967295, int(seed)))

        logger.info("Runway submit: model=%s ratio=%s duration=%d", model, ratio, duration)

        async with httpx.AsyncClient(timeout=self._timeout) as http:
            resp = await http.post(
                f"{API_BASE}/image_to_video", headers=self._headers(), json=body
            )
            if resp.status_code >= 400:
                raise GenerationError(
                    f"Runway submit HTTP {resp.status_code}: {resp.text[:500]}"
                )
            task = resp.json()
            task_id = task.get("id")
            if not task_id:
                raise GenerationError(f"Runway response missing task id: {task}")

            if not poll:
                return RunwayJob(
                    task_id=task_id,
                    status=task.get("status", "PENDING"),
                    video_url=None,
                    duration_seconds=None,
                    model=model,
                    raw_response=task,
                )

            return await self._poll_task(http, task_id, model)

    async def video_to_video(
        self,
        video_uri: str,
        prompt_text: str,
        *,
        model: str = "seedance2_5",
        ratio: str | None = None,
        duration: int | None = None,
        seed: int | None = None,
        poll: bool = True,
    ) -> RunwayJob:
        """Submit a video-to-video task on an existing video.

        ``video_uri`` must be an HTTPS URL or local file path. Local files are
        embedded as a base64 data URI.

        The default is ``seedance2_5`` rather than the retired ``gen4_aleph``.
        Beyond being current, it accepts up to 30 reference images, which is
        what makes board-image-steered restyling possible at all — its
        replacement ``aleph2`` takes only timestamped keyframes.

        Args:
            video_uri: Source video, as an HTTPS URL or a local path.
            prompt_text: Edit instruction. Required by several models.
            model: Runway model id.
            ratio: Output ratio; None leaves it to the model.
            duration: Output seconds; None follows the model's default, which
                for editing models generally means the input's length.
            seed: Deterministic seed.
            poll: Wait for completion rather than returning the queued task.

        Raises:
            GenerationError: If ``model`` names a retired model.
        """
        if model in self.RETIRED_MODELS:
            replacement = self.RETIRED_MODELS[model]
            hint = (
                f" Use {replacement!r} for editing an actual frame of your footage, or "
                f"'seedance2_5' to steer with reference images."
                if replacement
                else ""
            )
            raise GenerationError(
                f"Runway retired {model!r} on 2026-07-30; requests naming it fail.{hint}"
            )
        if not video_uri.startswith(("http://", "https://", "data:")):
            p = Path(video_uri)
            suffix = p.suffix.lower()
            mime = {
                ".mp4": "video/mp4",
                ".webm": "video/webm",
                ".mov": "video/quicktime",
            }.get(suffix, "video/mp4")
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            video_uri = f"data:{mime};base64,{b64}"

        # The source-video field is named per model family: the Seedance and
        # Hailuo variants take promptVideo, aleph2 and gemini_omni_flash take
        # videoUri. Sending the wrong one is a 400.
        video_field = (
            "promptVideo"
            if model.startswith(("seedance", "hailuo"))
            else "videoUri"
        )
        body: dict[str, Any] = {
            "model": model,
            video_field: video_uri,
            "promptText": prompt_text[:1000],
        }
        # Shape and length stay unset unless asked for, so each model applies
        # its own default — for editing models that means matching the input.
        if ratio is not None:
            body["ratio"] = ratio
        if duration is not None:
            body["duration"] = int(duration)
        if seed is not None:
            body["seed"] = max(0, min(4294967295, int(seed)))

        logger.info("Runway v2v submit: model=%s ratio=%s", model, ratio)
        async with httpx.AsyncClient(timeout=self._timeout) as http:
            resp = await http.post(
                f"{API_BASE}/video_to_video", headers=self._headers(), json=body
            )
            if resp.status_code >= 400:
                raise GenerationError(
                    f"Runway v2v submit HTTP {resp.status_code}: {resp.text[:500]}"
                )
            task = resp.json()
            task_id = task.get("id")
            if not task_id:
                raise GenerationError(f"Runway v2v response missing task id: {task}")
            if not poll:
                return RunwayJob(
                    task_id=task_id,
                    status=task.get("status", "PENDING"),
                    video_url=None,
                    duration_seconds=None,
                    model=model,
                    raw_response=task,
                )
            return await self._poll_task(http, task_id, model)

    async def _poll_task(
        self, http: httpx.AsyncClient, task_id: str, model: str
    ) -> RunwayJob:
        deadline = asyncio.get_event_loop().time() + POLL_TIMEOUT
        last: dict[str, Any] = {}
        while True:
            if asyncio.get_event_loop().time() > deadline:
                raise GenerationError(f"Runway task {task_id} timed out after {POLL_TIMEOUT}s")
            resp = await http.get(
                f"{API_BASE}/tasks/{task_id}", headers=self._headers()
            )
            if resp.status_code >= 400:
                raise GenerationError(
                    f"Runway poll HTTP {resp.status_code}: {resp.text[:500]}"
                )
            last = resp.json()
            status = last.get("status", "PENDING")
            if status in ("SUCCEEDED", "FAILED", "CANCELLED"):
                break
            await asyncio.sleep(POLL_INTERVAL)

        if last.get("status") != "SUCCEEDED":
            raise GenerationError(
                f"Runway task {task_id} ended {last.get('status')}: "
                f"{last.get('failure') or last.get('failureCode') or last}"
            )

        outputs = last.get("output") or []
        video_url = outputs[0] if outputs else None
        return RunwayJob(
            task_id=task_id,
            status=last["status"],
            video_url=video_url,
            duration_seconds=last.get("duration"),
            model=model,
            raw_response=last,
        )
