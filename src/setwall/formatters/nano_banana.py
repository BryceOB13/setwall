"""Nano Banana (Gemini 2.5 Flash Image) prompt formatter.

Transforms a ``BoardAnalysis`` into a ``NanoBananaOutput`` — the prompt is
shaped for Gemini's image endpoint (descriptive natural language, palette in
hex, negative cues at the end).
"""

from __future__ import annotations

import logging
from typing import Any

from ..models import BoardAnalysis, NanoBananaOutput
from . import register_formatter

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-2.5-flash-image"


def _palette_clause(colors: list[str], limit: int = 6) -> str:
    if not colors:
        return ""
    return f"Color palette: {', '.join(colors[:limit])}."


def _subjects_clause(subjects: list[str], limit: int = 6) -> str:
    if not subjects:
        return ""
    return f"Featuring {', '.join(subjects[:limit])}."


def _texture_clause(textures: list[str], limit: int = 4) -> str:
    if not textures:
        return ""
    return f"Textures and surfaces: {', '.join(textures[:limit])}."


def _synthesize_prompt(analysis: BoardAnalysis, subject: str | None) -> str:
    style = analysis.style_descriptors[0] if analysis.style_descriptors else analysis.primary_style
    composition = (
        analysis.composition_patterns[0]
        if analysis.composition_patterns
        else "balanced composition"
    )
    era = analysis.era_aesthetics[0] if analysis.era_aesthetics else None

    head = f"A {analysis.primary_mood}, {style} photograph"
    if subject:
        head += f" of {subject}"
    head += "."

    parts = [
        head,
        _subjects_clause(analysis.common_subjects) if not subject else "",
        _palette_clause(analysis.dominant_colors),
        _texture_clause(analysis.texture_palette),
        (
            f"Lighting: {analysis.overall_color_temperature.value}-toned, "
            f"{analysis.overall_saturation.value} saturation."
        ),
        f"Composition: {composition}.",
        f"Aesthetic era: {era}." if era else "",
        "Cinematic, high detail, photoreal.",
    ]
    return " ".join(p for p in parts if p)


def _negative_prompt(analysis: BoardAnalysis) -> str | None:
    if not analysis.aggregate_negative_descriptors:
        return None
    return ", ".join(analysis.aggregate_negative_descriptors[:8])


@register_formatter("nano_banana")
class NanoBananaFormatter:
    """Formats board analysis for Gemini 2.5 Flash Image (Nano Banana)."""

    def format(self, analysis: BoardAnalysis, options: dict[str, Any]) -> dict[str, Any]:
        """Produce a Nano Banana parameter bundle.

        Options:
            ``subject`` (str): What to put in the scene (e.g. ``"a young dancer"``).
            ``aspect_ratio`` (str): Default ``"16:9"``.
            ``reference_images`` (list[str]): Image paths/URLs for fusion.
            ``seed`` (int), ``candidate_count`` (int), ``model`` (str).
        """
        subject = options.get("subject")
        prompt = _synthesize_prompt(analysis, subject)

        output = NanoBananaOutput(
            model=options.get("model", DEFAULT_MODEL),
            prompt=prompt,
            negative_prompt=_negative_prompt(analysis),
            aspect_ratio=options.get("aspect_ratio", "16:9"),
            reference_images=list(options.get("reference_images", [])),
            seed=options.get("seed"),
            candidate_count=int(options.get("candidate_count", 1)),
            safety_block_threshold=options.get("safety_block_threshold", "BLOCK_ONLY_HIGH"),
        )
        logger.info("Nano Banana output: model=%s ar=%s prompt_chars=%d",
                    output.model, output.aspect_ratio, len(output.prompt))
        return output.model_dump(exclude_none=True)
