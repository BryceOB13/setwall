"""Midjourney prompt string builder.

Transforms a ``BoardAnalysis`` into a natural Midjourney prompt with
parameter flags and a structured JSON representation.
"""

from __future__ import annotations

import logging
from typing import Any

from ..models import BoardAnalysis, MidjourneyOutput
from . import register_formatter

logger = logging.getLogger(__name__)

DEFAULT_VERSION = "7"


def _synthesize_description(analysis: BoardAnalysis) -> str:
    """Compose a natural-language Midjourney prompt description.

    Weaves together subjects, style, atmosphere, lighting, textures, and
    era aesthetic into a readable sentence — not a keyword list.

    Args:
        analysis: Aggregate board analysis.

    Returns:
        A natural prompt description string.
    """
    subjects = (
        ", ".join(analysis.common_subjects[:5])
        if analysis.common_subjects
        else "abstract forms"
    )
    style = analysis.style_descriptors[0] if analysis.style_descriptors else analysis.primary_style
    textures = (
        " and ".join(analysis.texture_palette[:3])
        if analysis.texture_palette
        else "smooth surfaces"
    )
    era = analysis.era_aesthetics[0] if analysis.era_aesthetics else "contemporary"

    description = (
        f"{subjects} in a {analysis.primary_mood} {style} style, "
        f"bathed in {analysis.overall_color_temperature.value} "
        f"{analysis.overall_saturation.value} light, "
        f"with {textures} textures "
        f"evoking a {era} aesthetic"
    )

    return description


def _compute_aspect_ratio(analysis: BoardAnalysis) -> str:
    """Derive a whole-number aspect ratio from board composition patterns.

    Uses composition_patterns to infer orientation:
    - Landscape keywords → 16:9
    - Portrait keywords → 9:16
    - Otherwise → 1:1

    Args:
        analysis: Aggregate board analysis.

    Returns:
        Aspect ratio string like ``"16:9"``.
    """
    landscape_keywords = {"landscape", "horizontal", "panoramic", "wide", "cinematic"}
    portrait_keywords = {"portrait", "vertical", "tall", "narrow"}

    patterns_lower = [p.lower() for p in analysis.composition_patterns]

    landscape_count = sum(
        1 for p in patterns_lower if any(kw in p for kw in landscape_keywords)
    )
    portrait_count = sum(
        1 for p in patterns_lower if any(kw in p for kw in portrait_keywords)
    )

    if landscape_count > portrait_count:
        return "16:9"
    if portrait_count > landscape_count:
        return "9:16"
    return "1:1"


def _compute_stylize(analysis: BoardAnalysis) -> int:
    """Compute Midjourney ``--s`` value from style coherence.

    Fewer unique style descriptors means higher coherence → higher stylize.

    Args:
        analysis: Aggregate board analysis.

    Returns:
        Integer in range 0-1000.
    """
    unique_count = len(analysis.style_descriptors)

    if unique_count <= 2:
        return 800
    if unique_count <= 4:
        return 600
    if unique_count <= 7:
        return 400
    return 200


def _compute_chaos(analysis: BoardAnalysis) -> int:
    """Compute Midjourney ``--chaos`` value from style diversity.

    More unique styles → higher chaos.

    Args:
        analysis: Aggregate board analysis.

    Returns:
        Integer in range 0-100.
    """
    unique_count = len(analysis.style_descriptors)

    if unique_count <= 2:
        return 10
    if unique_count <= 4:
        return 30
    if unique_count <= 7:
        return 50
    return 80


def _compute_negative(analysis: BoardAnalysis) -> str:
    """Build the ``--no`` exclusion string from negative descriptors.

    Args:
        analysis: Aggregate board analysis.

    Returns:
        Comma-separated exclusion string, or empty string if none.
    """
    if not analysis.aggregate_negative_descriptors:
        return ""
    return ", ".join(analysis.aggregate_negative_descriptors)


@register_formatter("midjourney")
class MidjourneyFormatter:
    """Formats board analysis as a Midjourney prompt string with parameters."""

    def format(self, analysis: BoardAnalysis, options: dict[str, Any]) -> dict[str, Any]:
        """Produce a Midjourney prompt string and structured parameter dict.

        Args:
            analysis: Aggregate board analysis.
            options: Optional overrides — supported keys:
                ``style_reference_url`` (str) for ``--sref`` parameter.

        Returns:
            Dict matching ``MidjourneyOutput`` schema with keys:
            ``prompt_string``, ``description``, ``parameters``,
            ``style_reference_url``.
        """
        description = _synthesize_description(analysis)
        logger.debug("Synthesized description (%d chars)", len(description))

        ar = _compute_aspect_ratio(analysis)
        stylize = _compute_stylize(analysis)
        chaos = _compute_chaos(analysis)
        negative = _compute_negative(analysis)
        version = DEFAULT_VERSION

        # Build parameter flags
        params_parts: list[str] = [
            f"--ar {ar}",
            f"--s {stylize}",
            f"--chaos {chaos}",
        ]

        if negative:
            params_parts.append(f"--no {negative}")

        params_parts.append(f"--v {version}")

        style_ref_url: str | None = options.get("style_reference_url")
        if style_ref_url:
            params_parts.append(f"--sref {style_ref_url}")

        prompt_string = f"{description} {' '.join(params_parts)}"

        parameters: dict[str, object] = {
            "ar": ar,
            "s": stylize,
            "chaos": chaos,
            "no": negative,
            "v": version,
        }

        output = MidjourneyOutput(
            prompt_string=prompt_string,
            description=description,
            parameters=parameters,
            style_reference_url=style_ref_url,
        )

        logger.info(
            "Midjourney output: ar=%s s=%d chaos=%d",
            ar,
            stylize,
            chaos,
        )
        return output.model_dump(exclude_none=True)
