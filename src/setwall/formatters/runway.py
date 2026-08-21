"""Runway Gen-4 / Gen-4.5 API formatter.

Transforms a ``BoardAnalysis`` into a dict matching the Runway video
generation API schema (``RunwayOutput``).
"""

from __future__ import annotations

import logging
from typing import Any

from ..models import BoardAnalysis, RunwayOutput
from . import register_formatter

logger = logging.getLogger(__name__)

# Valid Runway aspect ratios as (width, height) tuples for nearest-match.
VALID_RATIOS: list[tuple[int, int]] = [
    (1280, 720),
    (720, 1280),
    (1104, 832),
    (832, 1104),
    (960, 960),
    (1584, 672),
]

VALID_RATIO_STRINGS: list[str] = [f"{w}:{h}" for w, h in VALID_RATIOS]

DEFAULT_RATIO = "1280:720"
DEFAULT_MODEL = "gen4_turbo"
DEFAULT_DURATION = 5


def _nearest_runway_ratio(width: int, height: int) -> str:
    """Map an arbitrary width/height to the closest valid Runway ratio.

    Comparison uses the absolute difference of aspect-ratio floats so that
    e.g. 1920x1080 (1.78) maps to 1280:720 (1.78).

    Args:
        width: Source width in pixels.
        height: Source height in pixels.

    Returns:
        A ratio string like ``"1280:720"``.
    """
    if height == 0:
        return DEFAULT_RATIO

    target = width / height
    best: str = DEFAULT_RATIO
    best_diff = float("inf")

    for rw, rh in VALID_RATIOS:
        diff = abs((rw / rh) - target)
        if diff < best_diff:
            best_diff = diff
            best = f"{rw}:{rh}"

    return best


def _synthesize_prompt_text(analysis: BoardAnalysis) -> str:
    """Compose a natural-language scene description from board analysis.

    Format: "A [mood] scene with [atmosphere], featuring [subjects],
    rendered in [style] with [lighting]."

    Truncated to 1000 characters if needed.

    Args:
        analysis: Aggregate board analysis.

    Returns:
        A prompt string of at most 1000 characters.
    """
    subjects = ", ".join(analysis.common_subjects) if analysis.common_subjects else "abstract forms"

    # Pick the first style descriptor for conciseness, fall back to primary.
    style = analysis.style_descriptors[0] if analysis.style_descriptors else analysis.primary_style

    # Build the atmosphere fragment from texture + era when available.
    atmosphere_parts: list[str] = []
    if analysis.texture_palette:
        atmosphere_parts.append(", ".join(analysis.texture_palette[:3]))
    if analysis.era_aesthetics:
        atmosphere_parts.append(f"{analysis.era_aesthetics[0]} aesthetic")
    atmosphere_extra = f" evoking {' and '.join(atmosphere_parts)}" if atmosphere_parts else ""

    composition = (
        analysis.composition_patterns[0] if analysis.composition_patterns else "balanced"
    )
    prompt = (
        f"A {analysis.primary_mood} scene with {atmosphere_extra.strip() or 'a rich atmosphere'}, "
        f"featuring {subjects}, "
        f"rendered in {style} style with {composition} composition "
        f"and {analysis.overall_color_temperature.value} {analysis.overall_saturation.value} tones "
        f"under {analysis.texture_palette[0] if analysis.texture_palette else 'natural'} textures"
    )

    # Truncate to 1000 chars, breaking at the last space before the limit.
    if len(prompt) > 1000:
        prompt = prompt[:997].rsplit(" ", 1)[0] + "..."

    return prompt


@register_formatter("runway")
class RunwayFormatter:
    """Formats board analysis for the Runway Gen-4/4.5 video generation API."""

    def format(self, analysis: BoardAnalysis, options: dict[str, Any]) -> dict[str, Any]:
        """Produce a Runway API-ready parameter dict.

        Args:
            analysis: Aggregate board analysis.
            options: Optional overrides — supported keys:
                ``promptImage`` (str), ``model`` (str, default gen4_turbo),
                ``duration`` (int 2-10, default 5), ``seed`` (int 0-4294967295),
                ``aspect_ratio`` (str like "16:9" or "1920x1080").

        Returns:
            Dict matching ``RunwayOutput`` schema.
        """
        prompt_text = _synthesize_prompt_text(analysis)
        logger.debug("Synthesized promptText (%d chars)", len(prompt_text))

        # --- Aspect ratio mapping ---
        ratio = DEFAULT_RATIO
        if "aspect_ratio" in options:
            raw = options["aspect_ratio"]
            # Accept "W:H" or "WxH" formats.
            if isinstance(raw, str):
                parts = raw.replace("x", ":").split(":")
                if len(parts) == 2:
                    try:
                        w, h = int(parts[0]), int(parts[1])
                        ratio = _nearest_runway_ratio(w, h)
                    except ValueError:
                        logger.warning("Invalid aspect_ratio '%s', using default", raw)
            # If the raw value is already a valid Runway ratio string, use it.
            if raw in VALID_RATIO_STRINGS:
                ratio = raw

        # --- Build output via Pydantic for validation ---
        model = options.get("model", DEFAULT_MODEL)
        duration = options.get("duration", DEFAULT_DURATION)
        duration = max(2, min(10, int(duration)))

        seed = options.get("seed")
        if seed is not None:
            seed = max(0, min(4294967295, int(seed)))

        prompt_image = options.get("promptImage")

        output = RunwayOutput(
            model=model,
            promptText=prompt_text,
            promptImage=prompt_image,
            ratio=ratio,
            duration=duration,
            seed=seed,
        )

        logger.info(
        "Runway output: model=%s ratio=%s duration=%d",
        output.model, output.ratio, output.duration,
    )
        return output.model_dump(exclude_none=True)
