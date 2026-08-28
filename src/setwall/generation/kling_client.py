"""Kling AI video generation client (text-to-video / image-to-video).

Uses JWT-bearer auth (per Kling open-platform docs). Required env vars:
``KLING_ACCESS_KEY`` and ``KLING_SECRET_KEY``. ``KLING_API_BASE`` overrides
the default endpoint.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from ..exceptions import GenerationError
from ..redact import redact

logger = logging.getLogger(__name__)

DEFAULT_API_BASE = "https://api.klingai.com"
POLL_INTERVAL = 5.0
POLL_TIMEOUT = 900.0


@dataclass(slots=True)
class KlingJob:
    """Outcome of a Kling video generation request."""

    task_id: str
    status: str
    video_url: str | None
    duration_seconds: float | None
    model: str
    raw_response: dict[str, Any]


def _jwt_token(access_key: str, secret_key: str, ttl_seconds: int = 1800) -> str:
    """Mint a Kling JWT bearer token (HS256, header+payload+signature)."""
    try:
        import jwt  # PyJWT
    except ImportError as exc:
        raise GenerationError(
            "Kling client requires PyJWT. Install with: pip install pyjwt"
        ) from exc
    now = int(time.time())
    payload = {
        "iss": access_key,
        "exp": now + ttl_seconds,
        "nbf": now - 5,
    }
    return jwt.encode(
        payload, secret_key, algorithm="HS256", headers={"alg": "HS256", "typ": "JWT"}
    )


def _b64_image_from_path(path: str) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


class KlingClient:
    """Async client for Kling text-to-video and image-to-video."""

    def __init__(
        self,
        access_key: str | None = None,
        secret_key: str | None = None,
        api_base: str | None = None,
        timeout: float = 60.0,
    ):
        self._access_key = access_key
        self._secret_key = secret_key
        self._api_base = (
            (api_base or os.environ.get("KLING_API_BASE", DEFAULT_API_BASE)).rstrip("/")
        )
        self._timeout = timeout

    def _keys(self) -> tuple[str, str]:
        ak = self._access_key or os.environ.get("KLING_ACCESS_KEY")
        sk = self._secret_key or os.environ.get("KLING_SECRET_KEY")
        if not ak or not sk:
            raise GenerationError(
                "Kling requires KLING_ACCESS_KEY and KLING_SECRET_KEY env vars."
            )
        return ak, sk

    def _headers(self) -> dict[str, str]:
        ak, sk = self._keys()
        return {
            "Authorization": f"Bearer {_jwt_token(ak, sk)}",
            "Content-Type": "application/json",
        }

    async def text_to_video(
        self,
        prompt: str,
        *,
        negative_prompt: str | None = None,
        model_name: str = "kling-v2-master",
        aspect_ratio: str = "16:9",
        duration: int = 5,
        cfg_scale: float = 0.5,
        mode: str = "pro",
        poll: bool = True,
    ) -> KlingJob:
        body: dict[str, Any] = {
            "model_name": model_name,
            "prompt": prompt[:2500],
            "negative_prompt": (negative_prompt or "")[:2500],
            "cfg_scale": cfg_scale,
            "mode": mode,
            "aspect_ratio": aspect_ratio,
            "duration": str(duration),
        }
        return await self._submit("/v1/videos/text2video", body, model_name, poll)

    async def image_to_video(
        self,
        prompt: str,
        image: str,
        *,
        negative_prompt: str | None = None,
        model_name: str = "kling-v2-master",
        duration: int = 5,
        cfg_scale: float = 0.5,
        mode: str = "pro",
        poll: bool = True,
    ) -> KlingJob:
        if image.startswith(("http://", "https://")):
            image_field = image
        else:
            image_field = _b64_image_from_path(image)
        body: dict[str, Any] = {
            "model_name": model_name,
            "prompt": prompt[:2500],
            "negative_prompt": (negative_prompt or "")[:2500],
            "image": image_field,
            "cfg_scale": cfg_scale,
            "mode": mode,
            "duration": str(duration),
        }
        return await self._submit("/v1/videos/image2video", body, model_name, poll)

    async def _submit(
        self, path: str, body: dict[str, Any], model_name: str, poll: bool
    ) -> KlingJob:
        logger.info("Kling submit: %s model=%s", path, model_name)
        async with httpx.AsyncClient(timeout=self._timeout) as http:
            resp = await http.post(
                f"{self._api_base}{path}", headers=self._headers(), json=body
            )
            if resp.status_code >= 400:
                raise GenerationError(
                    f"Kling submit HTTP {resp.status_code}: {redact(resp.text, 500)}"
                )
            payload = resp.json()
            data = payload.get("data") or {}
            task_id = data.get("task_id") or payload.get("task_id")
            if not task_id:
                raise GenerationError(
                    f"Kling response missing task_id: {redact(str(payload), 500)}"
                )
            if not poll:
                return KlingJob(
                    task_id=task_id,
                    status=data.get("task_status", "submitted"),
                    video_url=None,
                    duration_seconds=None,
                    model=model_name,
                    raw_response=payload,
                )
            return await self._poll(http, task_id, path, model_name)

    async def _poll(
        self, http: httpx.AsyncClient, task_id: str, submit_path: str, model_name: str
    ) -> KlingJob:
        query_path = submit_path + f"/{task_id}"
        deadline = asyncio.get_event_loop().time() + POLL_TIMEOUT
        last: dict[str, Any] = {}
        while True:
            if asyncio.get_event_loop().time() > deadline:
                raise GenerationError(f"Kling task {task_id} timed out after {POLL_TIMEOUT}s")
            resp = await http.get(f"{self._api_base}{query_path}", headers=self._headers())
            if resp.status_code >= 400:
                raise GenerationError(
                    f"Kling poll HTTP {resp.status_code}: {redact(resp.text, 500)}"
                )
            last = resp.json()
            data = last.get("data") or {}
            status = data.get("task_status", "submitted")
            if status in ("succeed", "failed"):
                break
            await asyncio.sleep(POLL_INTERVAL)

        data = last.get("data") or {}
        if data.get("task_status") != "succeed":
            raise GenerationError(
                f"Kling task {task_id} failed: {data.get('task_status_msg') or data}"
            )
        videos = (data.get("task_result") or {}).get("videos") or []
        video_url = videos[0].get("url") if videos else None
        duration = float(videos[0]["duration"]) if videos and "duration" in videos[0] else None
        return KlingJob(
            task_id=task_id,
            status="succeed",
            video_url=video_url,
            duration_seconds=duration,
            model=model_name,
            raw_response=last,
        )
