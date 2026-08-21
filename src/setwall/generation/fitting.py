"""Fitting images to a model's capacity — and to the aspect ratio you asked for.

This is where "perfectly variable aspect ratio" is actually delivered. For
image-to-video the output shape follows the **conditioning image**, not a
parameter, so the dependable way to get a square clip out of any of these models
is to hand it a square image. Hunting for a model whose parameter enum happens to
include 1:1 is the fragile version of the same goal.

The default crop mode is ``cover`` — fill the target ratio and trim the
overflow. ``contain`` is offered but pads with bars, and a video model will
happily animate those bars as though they were part of the scene, so it is not
the default.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..exceptions import GenerationError
from .transport import ImageRef

if TYPE_CHECKING:
    from .capabilities import AspectRatio
    from .registry import ModelProfile

logger = logging.getLogger(__name__)

_MIME_TO_PIL = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}
_MIN_QUALITY = 40
_QUALITY_STEPS = (90, 80, 70, 55, _MIN_QUALITY)


@dataclass(frozen=True, slots=True)
class FitReport:
    """What was done to an image on its way to a provider."""

    original_size: tuple[int, int]
    final_size: tuple[int, int]
    original_bytes: int
    final_bytes: int
    aspect_applied: str | None = None
    crop_mode: str | None = None
    downscaled: bool = False
    recompressed: bool = False
    final_mime: str = "image/png"

    def describe(self) -> dict[str, object]:
        """Render for tool responses."""
        out: dict[str, object] = {
            "size": f"{self.final_size[0]}x{self.final_size[1]}",
            "bytes": self.final_bytes,
            "mime": self.final_mime,
        }
        if self.aspect_applied:
            out["aspect_applied"] = self.aspect_applied
            out["crop_mode"] = self.crop_mode
        if self.downscaled:
            out["downscaled_from"] = f"{self.original_size[0]}x{self.original_size[1]}"
        if self.recompressed:
            out["recompressed"] = True
        return out


def _require_pillow() -> Any:  # pragma: no cover - import guard
    try:
        from PIL import Image

        return Image
    except ImportError as exc:
        raise GenerationError(
            "Pillow is required to fit images to model capacity. Install it with "
            "`uv sync` (it is already a declared dependency)."
        ) from exc


def fit_image(
    data: bytes,
    *,
    aspect: AspectRatio | None = None,
    crop_mode: str = "cover",
    max_edge_px: int | None = None,
    max_bytes: int | None = None,
    accepted_mime: tuple[str, ...] = ("image/png", "image/jpeg", "image/webp"),
    source_mime: str = "image/png",
) -> tuple[bytes, str, FitReport]:
    """Reshape and recompress one image so a provider will accept it.

    Applied in order: aspect fit, downscale to the edge ceiling, format
    conversion if the source type is unacceptable, then quality reduction until
    any byte ceiling is met.

    Args:
        data: Source image bytes.
        aspect: Target ratio, or None to leave the shape alone.
        crop_mode: ``cover`` trims overflow (default); ``contain`` pads.
        max_edge_px: Longest-edge ceiling.
        max_bytes: Payload ceiling for the encoded result.
        accepted_mime: Content types the provider will take.
        source_mime: Content type of ``data``.

    Returns:
        ``(bytes, mime, report)``.

    Raises:
        GenerationError: If the image cannot be decoded, or cannot be squeezed
            under ``max_bytes`` without going below usable quality.
    """
    pil = _require_pillow()

    try:
        img = pil.open(io.BytesIO(data))
        img.load()
    except Exception as exc:
        raise GenerationError(f"Cannot decode image: {exc}") from exc

    original_size = (img.width, img.height)
    aspect_applied: str | None = None

    if aspect is not None:
        img = _apply_aspect(pil, img, aspect, crop_mode)
        aspect_applied = str(aspect)

    downscaled = False
    if max_edge_px and max(img.width, img.height) > max_edge_px:
        scale = max_edge_px / max(img.width, img.height)
        new_size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
        img = img.resize(new_size, pil.LANCZOS)
        downscaled = True

    out_mime = source_mime if source_mime in accepted_mime else (
        "image/jpeg" if "image/jpeg" in accepted_mime else accepted_mime[0]
    )
    pil_format = _MIME_TO_PIL.get(out_mime, "PNG")
    if pil_format == "JPEG" and img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    encoded = _encode(img, pil_format)
    recompressed = False

    if max_bytes and len(encoded) > max_bytes:
        encoded, recompressed = _squeeze(pil, img, pil_format, max_bytes)
        if len(encoded) > max_bytes:
            raise GenerationError(
                f"Image could not be reduced below the {max_bytes}-byte limit "
                f"(best effort {len(encoded)} bytes). Use a smaller source image."
            )

    report = FitReport(
        original_size=original_size,
        final_size=(img.width, img.height),
        original_bytes=len(data),
        final_bytes=len(encoded),
        aspect_applied=aspect_applied,
        crop_mode=crop_mode if aspect_applied else None,
        downscaled=downscaled,
        recompressed=recompressed,
        final_mime=out_mime,
    )
    return encoded, out_mime, report


def _apply_aspect(pil: Any, img: Any, aspect: AspectRatio, mode: str) -> Any:
    """Crop or pad ``img`` to ``aspect``."""
    if mode not in ("cover", "contain"):
        raise GenerationError(f"Unknown crop mode {mode!r}; use 'cover' or 'contain'.")

    target = aspect.value
    current = img.width / img.height
    if abs(current - target) < 1e-6:
        return img

    if mode == "cover":
        if current > target:
            new_w = max(1, round(img.height * target))
            left = (img.width - new_w) // 2
            return img.crop((left, 0, left + new_w, img.height))
        new_h = max(1, round(img.width / target))
        top = (img.height - new_h) // 2
        return img.crop((0, top, img.width, top + new_h))

    # contain — pad the short dimension rather than trimming the long one.
    if current > target:
        new_h = max(1, round(img.width / target))
        canvas = pil.new(img.mode, (img.width, new_h), 0)
        canvas.paste(img, (0, (new_h - img.height) // 2))
        return canvas
    new_w = max(1, round(img.height * target))
    canvas = pil.new(img.mode, (new_w, img.height), 0)
    canvas.paste(img, ((new_w - img.width) // 2, 0))
    return canvas


def _encode(img: Any, pil_format: str, quality: int | None = None) -> bytes:
    buf = io.BytesIO()
    kwargs: dict[str, object] = {}
    if pil_format in ("JPEG", "WEBP"):
        kwargs["quality"] = quality if quality is not None else 92
    img.save(buf, format=pil_format, **kwargs)
    return buf.getvalue()


def _squeeze(pil: Any, img: Any, pil_format: str, max_bytes: int) -> tuple[bytes, bool]:
    """Reduce quality, then dimensions, until the encoding fits."""
    if pil_format == "PNG":
        # PNG has no quality dial; convert to JPEG to get one.
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        pil_format = "JPEG"

    best = _encode(img, pil_format, _QUALITY_STEPS[0])
    for quality in _QUALITY_STEPS:
        best = _encode(img, pil_format, quality)
        if len(best) <= max_bytes:
            return best, True

    working = img
    for _ in range(4):
        working = working.resize(
            (max(1, working.width // 2), max(1, working.height // 2)), pil.LANCZOS
        )
        best = _encode(working, pil_format, _MIN_QUALITY)
        if len(best) <= max_bytes:
            return best, True
    return best, True


def fit_for_profile(
    ref: ImageRef,
    profile: ModelProfile,
    *,
    aspect: AspectRatio | None = None,
    crop_mode: str = "cover",
) -> tuple[ImageRef, FitReport]:
    """Fit one image to a model's capacity, returning a ready-to-send reference.

    When the image is reshaped or recompressed, the returned reference carries
    the new bytes and **drops any public URL** — that URL points at the original
    picture, which is no longer what we intend to send.
    """
    source = ref.read_bytes()
    data, mime, report = fit_image(
        source,
        aspect=aspect,
        crop_mode=crop_mode,
        max_edge_px=profile.max_edge_px,
        max_bytes=profile.max_bytes_per_image,
        accepted_mime=profile.accepted_mime,
        source_mime=ref.mime,
    )

    changed = data != source
    if not changed:
        return ref, report

    return (
        ImageRef(
            local_path=None,
            data=data,
            public_url=None,
            mime=mime,
            durable_url=False,
            origin=ref.origin or "fitted",
        ),
        report,
    )
