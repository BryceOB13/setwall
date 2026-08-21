"""ChatGPT Responses API image generation formatter.

Transforms a ``BoardAnalysis`` into a dict matching the ChatGPT Responses
API schema (``ChatGPTImageOutput``).  Produces a conversational prompt
suitable for ChatGPT's native image generation, a tools config dict for
the Responses API, and a standalone copy-pasteable prompt.
"""

from __future__ import annotations

import logging
from typing import Any

from ..models import BoardAnalysis, ChatGPTImageOutput
from . import register_formatter

logger = logging.getLogger(__name__)

VALID_SIZES: list[str] = ["1024x1024", "1536x1024", "1024x1536"]
VALID_QUALITIES: list[str] = ["low", "medium", "high", "auto"]

DEFAULT_MODEL = "gpt-4.1"
DEFAULT_QUALITY = "high"
DEFAULT_SIZE = "1024x1024"
DEFAULT_BACKGROUND = "opaque"
DEFAULT_OUTPUT_FORMAT = "png"

LANDSCAPE_KEYWORDS: set[str] = {
    "landscape", "horizontal", "panoramic", "wide", "cinematic",
}
PORTRAIT_KEYWORDS: set[str] = {
    "portrait", "vertical", "tall", "narrow",
}


def _map_size_from_composition(analysis: BoardAnalysis) -> str:
    """Infer an image size from the board's composition patterns.

    Landscape compositions map to wide, portrait to tall, otherwise square.

    Args:
        analysis: Aggregate board analysis.

    Returns:
        A valid size string for ChatGPT image generation.
    """
    patterns_lower = [p.lower() for p in analysis.composition_patterns]

    landscape_count = sum(
        1 for p in patterns_lower if any(kw in p for kw in LANDSCAPE_KEYWORDS)
    )
    portrait_count = sum(
        1 for p in patterns_lower if any(kw in p for kw in PORTRAIT_KEYWORDS)
    )

    if landscape_count > portrait_count:
        return "1536x1024"
    if portrait_count > landscape_count:
        return "1024x1536"
    return "1024x1024"


def _compose_conversational_prompt(analysis: BoardAnalysis) -> str:
    """Compose a conversational prompt incorporating all Visual DNA.

    Written in a natural, instructive tone as if speaking to ChatGPT,
    weaving in subjects, mood, style, colors, textures, lighting,
    composition, and era aesthetic.

    Args:
        analysis: Aggregate board analysis.

    Returns:
        A conversational prompt string.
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
    negatives = (
        ", ".join(analysis.aggregate_negative_descriptors)
        if analysis.aggregate_negative_descriptors
        else "nothing specific"
    )

    prompt = (
        f"I'd love you to create an image that captures a {analysis.primary_mood} mood "
        f"featuring {subjects}. "
        f"The overall feel should be {analysis.overall_color_temperature.value} and "
        f"{analysis.overall_saturation.value}, drawing from a color palette of {colors_hex}. "
        f"Please render it in a {style} style — think {all_styles} — "
        f"with {compositions} composition. "
        f"The lighting should reinforce the {analysis.primary_mood} atmosphere with "
        f"{analysis.overall_color_temperature.value} tones. "
        f"Include textures like {textures} to add depth, "
        f"and evoke a {era} aesthetic throughout. "
        f"Please avoid the following: {negatives}."
    )

    return prompt


def _build_tools_config(options: dict[str, Any], size: str) -> dict[str, Any]:
    """Build the Responses API image_generation tools config dict.

    Args:
        options: User-provided overrides for quality, size, background,
            and output_format.
        size: Resolved image size string.

    Returns:
        A dict matching the Responses API tools config schema.
    """
    quality = options.get("quality", DEFAULT_QUALITY)
    if quality not in VALID_QUALITIES:
        logger.warning("Invalid quality '%s', falling back to '%s'", quality, DEFAULT_QUALITY)
        quality = DEFAULT_QUALITY

    background = options.get("background", DEFAULT_BACKGROUND)
    output_format = options.get("output_format", DEFAULT_OUTPUT_FORMAT)

    return {
        "type": "image_generation",
        "quality": quality,
        "size": size,
        "background": background,
        "output_format": output_format,
    }


def _compose_standalone_prompt(analysis: BoardAnalysis) -> str:
    """Compose a self-contained prompt for pasting directly into ChatGPT.

    Same visual DNA content as the conversational prompt but framed as a
    complete, standalone request.

    Args:
        analysis: Aggregate board analysis.

    Returns:
        A copy-pasteable prompt string.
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
    negatives = (
        ", ".join(analysis.aggregate_negative_descriptors)
        if analysis.aggregate_negative_descriptors
        else "nothing specific"
    )

    prompt = (
        f"Please generate an image with a {analysis.primary_mood} mood "
        f"featuring {subjects}. "
        f"Use a {analysis.overall_color_temperature.value}, "
        f"{analysis.overall_saturation.value} color palette based on these hues: {colors_hex}. "
        f"The style should be {style}, blending {all_styles}. "
        f"Compose the image using {compositions} principles. "
        f"Lighting should feel {analysis.overall_color_temperature.value}, reinforcing "
        f"the {analysis.primary_mood} atmosphere. "
        f"Incorporate textures such as {textures}, and aim for a {era} aesthetic. "
        f"Avoid: {negatives}."
    )

    return prompt


@register_formatter("chatgpt")
class ChatGPTFormatter:
    """Formats board analysis for ChatGPT's native image generation.

    Produces a conversational prompt for the Responses API, a tools config
    dict with image_generation parameters, and a standalone copy-pasteable
    prompt.
    """

    def format(self, analysis: BoardAnalysis, options: dict[str, Any]) -> dict[str, Any]:
        """Produce a ChatGPT Responses API-ready parameter dict.

        Args:
            analysis: Aggregate board analysis.
            options: Optional overrides — supported keys:
                ``quality`` (str, default ``"high"``),
                ``size`` (str, auto-mapped from composition if absent),
                ``background`` (str, default ``"opaque"``),
                ``output_format`` (str, default ``"png"``).

        Returns:
            Dict matching ``ChatGPTImageOutput`` schema.
        """
        input_prompt = _compose_conversational_prompt(analysis)
        logger.debug("Composed conversational prompt (%d chars)", len(input_prompt))

        # Size — explicit override or inferred from composition.
        if "size" in options:
            size = options["size"]
            if size not in VALID_SIZES:
                logger.warning("Invalid size '%s', falling back to default", size)
                size = DEFAULT_SIZE
        else:
            size = _map_size_from_composition(analysis)

        tools_config = _build_tools_config(options, size)
        standalone_prompt = _compose_standalone_prompt(analysis)

        output = ChatGPTImageOutput(
            model=DEFAULT_MODEL,
            input_prompt=input_prompt,
            tools_config=tools_config,
            standalone_prompt=standalone_prompt,
        )

        logger.info(
            "ChatGPT output: model=%s size=%s quality=%s",
            output.model,
            tools_config["size"],
            tools_config["quality"],
        )
        return output.model_dump()
