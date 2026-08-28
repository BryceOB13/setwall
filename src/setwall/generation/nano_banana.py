"""Nano Banana client (Gemini 2.5 Flash Image).

Talks directly to the Google Generative Language REST API so we don't take a
hard dependency on the ``google-genai`` SDK. Supports text-to-image, image+text
editing (multi-image fusion), and reference-consistent iteration.

API key: ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY`` as fallback).
Model:   ``gemini-2.5-flash-image`` (override via ``NANO_BANANA_MODEL``).
"""

from __future__ import annotations

import base64
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from ..exceptions import GenerationError

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-2.5-flash-image"
API_BASE = "https://generativelanguage.googleapis.com/v1beta"


@dataclass(slots=True)
class NanoBananaResult:
    """Result of one Nano Banana generation."""

    image_bytes: bytes
    mime_type: str
    text: str | None
    prompt: str
    model: str
    raw_response: dict[str, Any]


def _api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise GenerationError(
            "Nano Banana requires GEMINI_API_KEY (or GOOGLE_API_KEY) "
            "to be set in the environment."
        )
    return key


def _encode_image_part(path_or_bytes: str | bytes, mime_hint: str | None = None) -> dict[str, Any]:
    if isinstance(path_or_bytes, bytes):
        data = path_or_bytes
        mime = mime_hint or "image/png"
    else:
        p = Path(path_or_bytes)
        data = p.read_bytes()
        suffix = p.suffix.lower()
        mime = mime_hint or {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }.get(suffix, "image/png")
    return {
        "inlineData": {
            "mimeType": mime,
            "data": base64.b64encode(data).decode("ascii"),
        }
    }


class NanoBananaClient:
    """Async client for Gemini 2.5 Flash Image text-to-image and image edits."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
    ):
        self.model = model or os.environ.get("NANO_BANANA_MODEL", DEFAULT_MODEL)
        self._api_key = api_key
        self._timeout = timeout

    def _key(self) -> str:
        return self._api_key or _api_key()

    async def generate(
        self,
        prompt: str,
        *,
        reference_images: list[str | bytes] | None = None,
        aspect_ratio: str | None = None,
        seed: int | None = None,
        negative_prompt: str | None = None,
        safety_threshold: str = "BLOCK_ONLY_HIGH",
    ) -> NanoBananaResult:
        """Run one Nano Banana image generation or edit.

        Args:
            prompt: Free-form description / edit instructions.
            reference_images: Optional list of image paths or raw bytes blended
                into the generation (style refs, environment plates, etc.).
            aspect_ratio: e.g. ``"16:9"``. Encoded in the prompt because the
                Gemini image endpoint follows prompt-level directives.
            seed: Optional deterministic seed.
            negative_prompt: Concepts to avoid; appended to the prompt.
            safety_threshold: Gemini safety threshold for all harm categories.

        Returns:
            A ``NanoBananaResult`` with raw image bytes + metadata.

        Raises:
            GenerationError: For missing key, HTTP failure, or empty response.
        """
        parts: list[dict[str, Any]] = []

        full_prompt = prompt
        if aspect_ratio:
            full_prompt = f"{full_prompt}\n\nAspect ratio: {aspect_ratio}."
        if negative_prompt:
            full_prompt = f"{full_prompt}\n\nAvoid: {negative_prompt}."
        parts.append({"text": full_prompt})

        for ref in reference_images or []:
            parts.append(_encode_image_part(ref))

        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "responseModalities": ["IMAGE", "TEXT"],
            },
            "safetySettings": [
                {"category": cat, "threshold": safety_threshold}
                for cat in (
                    "HARM_CATEGORY_HARASSMENT",
                    "HARM_CATEGORY_HATE_SPEECH",
                    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                    "HARM_CATEGORY_DANGEROUS_CONTENT",
                )
            ],
        }
        if seed is not None:
            body["generationConfig"]["seed"] = int(seed)

        url = f"{API_BASE}/models/{self.model}:generateContent"
        headers = {
            "x-goog-api-key": self._key(),
            "Content-Type": "application/json",
        }

        logger.info(
            "Nano Banana call: model=%s prompt_chars=%d refs=%d",
            self.model, len(prompt), len(reference_images or []),
        )

        async with httpx.AsyncClient(timeout=self._timeout) as http:
            resp = await http.post(url, headers=headers, json=body)

        if resp.status_code >= 400:
            raise GenerationError(
                f"Nano Banana HTTP {resp.status_code}: {resp.text[:500]}"
            )

        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            block = data.get("promptFeedback", {}).get("blockReason")
            raise GenerationError(
                "Nano Banana returned no candidates"
                + (f" (blocked: {block})" if block else "")
            )

        image_bytes: bytes | None = None
        mime_type = "image/png"
        text_out: str | None = None
        for part in candidates[0].get("content", {}).get("parts", []):
            if "inlineData" in part:
                inline = part["inlineData"]
                image_bytes = base64.b64decode(inline["data"])
                mime_type = inline.get("mimeType", "image/png")
            elif "text" in part:
                text_out = (text_out or "") + part["text"]

        if image_bytes is None:
            raise GenerationError(
                f"Nano Banana response had no image part. text={text_out!r}"
            )

        return NanoBananaResult(
            image_bytes=image_bytes,
            mime_type=mime_type,
            text=text_out,
            prompt=full_prompt,
            model=self.model,
            raw_response=data,
        )
