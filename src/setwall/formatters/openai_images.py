"""OpenAI Images API formatter.

Transforms a ``BoardAnalysis`` into a dict matching the OpenAI Images API
schema (``OpenAIImagesOutput``).  Supports gpt-image-1, gpt-image-1.5, and
dall-e-3 with per-model size and quality validation.
"""

from __future__ import annotations

import logging
from typing import Any

from ..models import BoardAnalysis, OpenAIImagesOutput
from . import register_formatter

logger = logging.getLogger(__name__)

# ── Per-model constraints ────────────────────────────────────────────────

GPT_IMAGE_SIZES: list[str] = ["1024x1024", "1536x1024", "1024x1536", "auto"]
DALLE3_SIZES: list[str] = ["1024x1024", "1792x1024", "1024x1792"]

GPT_IMAGE_QUALITIES: list[str] = ["low", "medium", "high", "auto"]
DALLE3_QUALITIES: list[str] = ["standard", "hd"]

GPT_IMAGE_MODELS: set[str] = {"gpt-image-1", "gpt-image-1.5"}

VALID_SIZES: dict[str, list[str]] = {
    "gpt-image-1": GPT_IMAGE_SIZES,
    "gpt-image-1.5": GPT_IMAGE_SIZES,
    "dall-e-3": DALLE3_SIZES,
}

VALID_QUALITIES: dict[str, list[str]] = {
    "gpt-image-1": GPT_IMAGE_QUALITIES,
    "gpt-image-1.5": GPT_IMAGE_QUALITIES,
    "dall-e-3": DALLE3_QUALITIES,
}

DEFAULT_MODEL = "gpt-image-1.5"
DEFAULT_N = 1
DEFAULT_BACKGROUND = "opaque"
DEFAULT_OUTPUT_FORMAT = "png"


def _default_quality(model: str) -> str:
    """Return the default quality value for *model*.

    Args:
        model: OpenAI model identifier.

    Returns:
        ``"high"`` for gpt-image models, ``"hd"`` for dall-e-3.
    """
    if model in GPT_IMAGE_MODELS:
        return "high"
    return "hd"


def _default_size(model: str) -> str:
    """Return the default size value for *model*.

    Args:
        model: OpenAI model identifier.

    Returns:
        ``"auto"`` for gpt-image models, ``"1024x1024"`` for dall-e-3.
    """
    if model in GPT_IMAGE_MODELS:
        return "auto"
    return "1024x1024"


def _map_size_from_composition(analysis: BoardAnalysis, model: str) -> str:
    """Infer an image size from the board's composition patterns.

    Landscape-oriented compositions map to the wide size, portrait-oriented
    to the tall size, and everything else to square.

    Args:
        analysis: Aggregate board analysis.
        model: OpenAI model identifier (determines available sizes).

    Returns:
        A valid size string for the given model.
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

    if model in GPT_IMAGE_MODELS:
        if landscape_count > portrait_count:
            return "1536x1024"
        if portrait_count > landscape_count:
            return "1024x1536"
        return "1024x1024"

    # dall-e-3
    if landscape_count > portrait_count:
        return "1792x1024"
    if portrait_count > landscape_count:
        return "1024x1792"
    return "1024x1024"


def _validate_size(size: str, model: str) -> str:
    """Return *size* if valid for *model*, otherwise the model default.

    Args:
        size: Requested size string.
        model: OpenAI model identifier.

    Returns:
        A validated size string.
    """
    valid = VALID_SIZES.get(model, GPT_IMAGE_SIZES)
    if size in valid:
        return size
    logger.warning("Invalid size '%s' for model '%s', falling back to default", size, model)
    return _default_size(model)


def _validate_quality(quality: str, model: str) -> str:
    """Return *quality* if valid for *model*, otherwise the model default.

    Args:
        quality: Requested quality string.
        model: OpenAI model identifier.

    Returns:
        A validated quality string.
    """
    valid = VALID_QUALITIES.get(model, GPT_IMAGE_QUALITIES)
    if quality in valid:
        return quality
    logger.warning("Invalid quality '%s' for model '%s', falling back to default", quality, model)
    return _default_quality(model)


def _synthesize_prompt(analysis: BoardAnalysis) -> str:
    """Compose a rich, descriptive scene prompt from board analysis.

    Leverages the 32K character limit of gpt-image models by including all
    available visual DNA: subjects, environment, lighting, color palette
    hex codes, texture details, mood, composition guidance, era aesthetic,
    and style.

    Args:
        analysis: Aggregate board analysis.

    Returns:
        A detailed paragraph-style prompt string.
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
        else "smooth, refined surfaces"
    )
    era = ", ".join(analysis.era_aesthetics) if analysis.era_aesthetics else "contemporary"
    compositions = (
        ", ".join(analysis.composition_patterns)
        if analysis.composition_patterns
        else "balanced framing"
    )
    colors_hex = (
        ", ".join(analysis.dominant_colors)
        if analysis.dominant_colors
        else "a muted natural palette"
    )

    negatives_text = (
        ", ".join(analysis.aggregate_negative_descriptors)
        if analysis.aggregate_negative_descriptors
        else "nothing specific"
    )
    prompt = (
        f"Create a highly detailed image depicting {subjects}. "
        f"The scene embodies a {analysis.primary_mood} mood with an atmosphere that feels "
        f"{analysis.overall_color_temperature.value} and "
        f"{analysis.overall_saturation.value} in tone. "
        f"The dominant color palette draws from these specific hues: {colors_hex}. "
        f"Render the image in a {style} style, incorporating elements of {all_styles}. "
        f"The composition follows {compositions} principles. "
        f"Lighting is key — use {analysis.overall_color_temperature.value} light that reinforces "
        f"the {analysis.primary_mood} atmosphere. "
        f"Textures and materials include {textures}, adding tactile depth to the scene. "
        f"The overall aesthetic evokes {era}, blending period-specific design cues "
        f"with the visual language "
        f"of the reference board. "
        f"Avoid the following: {negatives_text}."
    )

    return prompt


@register_formatter("openai")
class OpenAIImagesFormatter:
    """Formats board analysis for the OpenAI Images API.

    Supports gpt-image-1, gpt-image-1.5, and dall-e-3 with per-model
    validation of size and quality parameters.
    """

    def format(self, analysis: BoardAnalysis, options: dict[str, Any]) -> dict[str, Any]:
        """Produce an OpenAI Images API-ready parameter dict.

        Args:
            analysis: Aggregate board analysis.
            options: Optional overrides — supported keys:
                ``model`` (str, default ``"gpt-image-1.5"``),
                ``quality`` (str, default ``"high"`` / ``"hd"``),
                ``size`` (str, auto-mapped from composition if absent),
                ``n`` (int, default 1),
                ``background`` (str, default ``"opaque"``),
                ``output_format`` (str, default ``"png"``).

        Returns:
            Dict matching ``OpenAIImagesOutput`` schema.
        """
        model = options.get("model", DEFAULT_MODEL)
        if model not in VALID_SIZES:
            logger.warning("Unknown model '%s', falling back to '%s'", model, DEFAULT_MODEL)
            model = DEFAULT_MODEL

        # Quality — validate or default
        quality = options.get("quality", _default_quality(model))
        quality = _validate_quality(quality, model)

        # Size — explicit override, or infer from composition
        if "size" in options:
            size = _validate_size(options["size"], model)
        else:
            size = _map_size_from_composition(analysis, model)

        prompt = _synthesize_prompt(analysis)
        logger.debug("Synthesized prompt (%d chars)", len(prompt))

        n = options.get("n", DEFAULT_N)
        background = options.get("background", DEFAULT_BACKGROUND)
        output_format = options.get("output_format", DEFAULT_OUTPUT_FORMAT)

        output = OpenAIImagesOutput(
            model=model,
            prompt=prompt,
            size=size,
            quality=quality,
            n=n,
            background=background,
            output_format=output_format,
        )

        logger.info(
            "OpenAI output: model=%s size=%s quality=%s n=%d",
            output.model,
            output.size,
            output.quality,
            output.n,
        )
        return output.model_dump()
