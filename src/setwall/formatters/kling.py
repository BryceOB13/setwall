"""Kling AI video generation API formatter.

Transforms a ``BoardAnalysis`` into a dict matching the Kling video
generation API schema (``KlingOutput``).  Infers camera control from
composition patterns and supports image-to-video mode.
"""

from __future__ import annotations

import logging
from typing import Any

from ..models import BoardAnalysis, KlingOutput
from . import register_formatter

logger = logging.getLogger(__name__)

VALID_ASPECT_RATIOS: list[str] = ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"]
VALID_MODES: list[str] = ["std", "pro", "master"]
VALID_DURATIONS: list[int] = [5, 10]

DEFAULT_ASPECT_RATIO = "16:9"
DEFAULT_CFG_SCALE = 0.5
DEFAULT_DURATION = 5
DEFAULT_MODE = "pro"
DEFAULT_VERSION = "3.0"

# Camera control presets keyed by composition category.
CAMERA_LANDSCAPE: dict[str, int] = {
    "horizontal": 3, "vertical": 0, "pan": 2, "tilt": 0, "roll": 0, "zoom": 0,
}
CAMERA_PORTRAIT: dict[str, int] = {
    "horizontal": 0, "vertical": 0, "pan": 0, "tilt": 0, "roll": 0, "zoom": 2,
}
CAMERA_DYNAMIC: dict[str, int] = {
    "horizontal": 2, "vertical": 1, "pan": 1, "tilt": 1, "roll": 0, "zoom": 1,
}
CAMERA_STATIC: dict[str, int] = {
    "horizontal": 0, "vertical": 0, "pan": 0, "tilt": 0, "roll": 0, "zoom": 0,
}

LANDSCAPE_KEYWORDS: set[str] = {
    "landscape", "horizontal", "panoramic", "wide", "cinematic",
}
PORTRAIT_KEYWORDS: set[str] = {
    "portrait", "vertical", "tall", "narrow",
}
DYNAMIC_KEYWORDS: set[str] = {
    "dynamic", "diagonal", "leading lines", "action", "motion",
    "asymmetric", "off-center",
}


def _infer_camera_control(analysis: BoardAnalysis) -> dict[str, int]:
    """Infer camera movement from the board's composition patterns.

    Landscape-oriented compositions map to a slow horizontal pan, portrait
    compositions to a subtle zoom, and dynamic compositions to multi-axis
    movement.  Falls back to a static camera when no clear pattern emerges.

    Args:
        analysis: Aggregate board analysis.

    Returns:
        A dict with keys ``horizontal``, ``vertical``, ``pan``, ``tilt``,
        ``roll``, ``zoom`` — all integers in [-10, 10].
    """
    patterns_lower = [p.lower() for p in analysis.composition_patterns]

    landscape_count = sum(
        1 for p in patterns_lower if any(kw in p for kw in LANDSCAPE_KEYWORDS)
    )
    portrait_count = sum(
        1 for p in patterns_lower if any(kw in p for kw in PORTRAIT_KEYWORDS)
    )
    dynamic_count = sum(
        1 for p in patterns_lower if any(kw in p for kw in DYNAMIC_KEYWORDS)
    )

    # Pick the category with the highest count; ties go to dynamic > landscape > portrait.
    best_count = max(landscape_count, portrait_count, dynamic_count)

    if best_count == 0:
        return dict(CAMERA_STATIC)

    if dynamic_count == best_count:
        return dict(CAMERA_DYNAMIC)
    if landscape_count == best_count:
        return dict(CAMERA_LANDSCAPE)
    return dict(CAMERA_PORTRAIT)


def _clamp_camera_values(camera: dict[str, int]) -> dict[str, int]:
    """Clamp all camera control values to the [-10, 10] range.

    Args:
        camera: Raw camera control dict.

    Returns:
        A new dict with all values clamped.
    """
    return {k: max(-10, min(10, int(v))) for k, v in camera.items()}


def _map_aspect_ratio(analysis: BoardAnalysis) -> str:
    """Infer a Kling aspect ratio from the board's composition patterns.

    Uses the same landscape/portrait heuristic as other formatters.

    Args:
        analysis: Aggregate board analysis.

    Returns:
        A valid Kling aspect ratio string.
    """
    patterns_lower = [p.lower() for p in analysis.composition_patterns]

    landscape_count = sum(
        1 for p in patterns_lower if any(kw in p for kw in LANDSCAPE_KEYWORDS)
    )
    portrait_count = sum(
        1 for p in patterns_lower if any(kw in p for kw in PORTRAIT_KEYWORDS)
    )

    if landscape_count > portrait_count:
        return "16:9"
    if portrait_count > landscape_count:
        return "9:16"
    return "16:9"


def _synthesize_prompt(analysis: BoardAnalysis) -> str:
    """Compose a rich scene description from board analysis.

    Incorporates subjects, style, mood, atmosphere, colors, textures,
    lighting, and era aesthetic.  Truncated to 2500 characters if needed.

    Args:
        analysis: Aggregate board analysis.

    Returns:
        A prompt string of at most 2500 characters.
    """
    subjects = ", ".join(analysis.common_subjects) if analysis.common_subjects else "abstract forms"
    style = analysis.style_descriptors[0] if analysis.style_descriptors else analysis.primary_style
    all_styles = (
        ", ".join(analysis.style_descriptors)
        if analysis.style_descriptors
        else analysis.primary_style
    )
    textures = (
        ", ".join(analysis.texture_palette)
        if analysis.texture_palette
        else "smooth surfaces"
    )
    era = ", ".join(analysis.era_aesthetics) if analysis.era_aesthetics else "contemporary"
    colors_hex = (
        ", ".join(analysis.dominant_colors)
        if analysis.dominant_colors
        else "a natural palette"
    )
    compositions = (
        ", ".join(analysis.composition_patterns)
        if analysis.composition_patterns
        else "balanced framing"
    )

    prompt = (
        f"A {analysis.primary_mood} scene featuring {subjects}. "
        f"The atmosphere is {analysis.overall_color_temperature.value} and "
        f"{analysis.overall_saturation.value}, "
        f"with dominant colors drawn from {colors_hex}. "
        f"Rendered in {style} style, blending {all_styles}. "
        f"Composition follows {compositions} principles. "
        f"Lighting creates a {analysis.primary_mood} mood with "
        f"{analysis.overall_color_temperature.value} tones. "
        f"Textures include {textures}, evoking a {era} aesthetic."
    )

    if len(prompt) > 2500:
        prompt = prompt[:2497].rsplit(" ", 1)[0] + "..."

    return prompt


@register_formatter("kling")
class KlingFormatter:
    """Formats board analysis for the Kling AI video generation API."""

    def format(self, analysis: BoardAnalysis, options: dict[str, Any]) -> dict[str, Any]:
        """Produce a Kling API-ready parameter dict.

        Args:
            analysis: Aggregate board analysis.
            options: Optional overrides — supported keys:
                ``cfg_scale`` (float 0.0-1.0, default 0.5),
                ``duration`` (int 5 or 10, default 5),
                ``mode`` (str ``"std"``, ``"pro"``, or ``"master"``, default ``"pro"``),
                ``image_url`` (str, for image-to-video mode),
                ``aspect_ratio`` (str, one of the valid Kling ratios).

        Returns:
            Dict matching ``KlingOutput`` schema.
        """
        prompt = _synthesize_prompt(analysis)
        logger.debug("Synthesized prompt (%d chars)", len(prompt))

        # Negative prompt from aggregate negative descriptors.
        negative_prompt = (
            ", ".join(analysis.aggregate_negative_descriptors)
            if analysis.aggregate_negative_descriptors
            else ""
        )

        # cfg_scale — clamp to [0.0, 1.0].
        cfg_scale = float(options.get("cfg_scale", DEFAULT_CFG_SCALE))
        cfg_scale = max(0.0, min(1.0, cfg_scale))

        # Duration — must be 5 or 10.
        duration = int(options.get("duration", DEFAULT_DURATION))
        if duration not in VALID_DURATIONS:
            logger.warning("Invalid duration %d, falling back to %d", duration, DEFAULT_DURATION)
            duration = DEFAULT_DURATION

        # Mode — must be std, pro, or master.
        mode = options.get("mode", DEFAULT_MODE)
        if mode not in VALID_MODES:
            logger.warning("Invalid mode '%s', falling back to '%s'", mode, DEFAULT_MODE)
            mode = DEFAULT_MODE

        # Aspect ratio — explicit override or inferred from composition.
        if "aspect_ratio" in options:
            aspect_ratio = options["aspect_ratio"]
            if aspect_ratio not in VALID_ASPECT_RATIOS:
                logger.warning("Invalid aspect_ratio '%s', falling back to default", aspect_ratio)
                aspect_ratio = DEFAULT_ASPECT_RATIO
        else:
            aspect_ratio = _map_aspect_ratio(analysis)

        # Camera control — inferred from composition patterns.
        camera_control = _clamp_camera_values(_infer_camera_control(analysis))

        # Image URL for image-to-video mode.
        image_url = options.get("image_url")

        output = KlingOutput(
            prompt=prompt,
            negative_prompt=negative_prompt,
            cfg_scale=cfg_scale,
            duration=duration,
            aspect_ratio=aspect_ratio,
            mode=mode,
            version=DEFAULT_VERSION,
            camera_control=dict(camera_control),
            image_url=image_url,
        )

        logger.info(
            "Kling output: mode=%s ratio=%s duration=%d cfg=%.2f",
            output.mode,
            output.aspect_ratio,
            output.duration,
            output.cfg_scale,
        )
        return output.model_dump(exclude_none=True)
