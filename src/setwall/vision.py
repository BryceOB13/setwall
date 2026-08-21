"""Claude Vision integration for analyzing Pinterest pin images."""

import asyncio
import base64
import json
import logging
import mimetypes
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from anthropic import AsyncAnthropic

from .exceptions import VisionAnalysisError
from .models import (
    AnalysisStatus,
    BoardAnalysis,
    ColorTemperature,
    ImageAnalysis,
    Pin,
    PinAnalysis,
    SaturationLevel,
)

logger = logging.getLogger(__name__)

VISION_MODEL = os.environ.get("VISION_MODEL", "claude-sonnet-4-20250514")
VISION_MAX_CONCURRENT = int(os.environ.get("VISION_MAX_CONCURRENT", "3"))

ANALYSIS_PROMPT = """\
Analyze this image and extract its visual DNA. Return a JSON object with these exact fields:

- color_palette: array of 5-8 dominant hex color codes (e.g., "#FF5733"),
  ordered by visual prominence
- mood: the primary emotional tone (one of: serene, energetic, melancholic, dramatic, playful, \
mysterious, romantic, industrial, nostalgic, futuristic)
- atmosphere: describe the lighting and environmental quality in a short phrase
- composition: the compositional technique (e.g., "rule of thirds", "centered symmetry", \
"diagonal leading lines", "negative space dominant")
- subjects: array of primary visual subjects and objects
- style: the artistic or photographic style (e.g., "editorial fashion", "minimalist product", \
"impressionist landscape", "brutalist architecture")
- textures: array of notable textures and materials visible
- lighting: describe the lighting setup (e.g., "soft diffused natural", "dramatic rim light", \
"flat even studio")
- color_temperature: one of "warm", "cool", "neutral", "mixed"
- saturation_level: one of "desaturated", "natural", "vibrant", "hyper-saturated"
- era_aesthetic: what time period or design era this image evokes (e.g., "1970s analog", "Y2K", \
"contemporary minimal")
- negative_descriptors: array of 3-5 things this image is explicitly NOT (useful for generation \
negative prompts, e.g., "not cluttered", "not high contrast", "not digital rendering")

Be precise with hex colors. Be specific with style and era — avoid generic terms like "modern" \
without qualification.

Return ONLY the JSON object, no markdown fencing or extra text."""


def _get_mime_type(image_path: str) -> str:
    """Determine MIME type from file extension.

    Args:
        image_path: Path to the image file.

    Returns:
        MIME type string (e.g., "image/jpeg").
    """
    mime_type, _ = mimetypes.guess_type(image_path)
    if mime_type and mime_type.startswith("image/"):
        return mime_type
    # Default to JPEG for unknown types
    return "image/jpeg"


async def analyze_image(image_path: str, client: AsyncAnthropic) -> ImageAnalysis:
    """Analyze a single image using Claude Vision API.

    Loads the image from disk, base64 encodes it, sends it to Claude Vision
    with a structured analysis prompt, and parses the JSON response into an
    ImageAnalysis model.

    Args:
        image_path: Path to the local image file.
        client: Async Anthropic client instance.

    Returns:
        Parsed ImageAnalysis model with extracted visual DNA.

    Raises:
        FileNotFoundError: If the image file does not exist.
        VisionAnalysisError: If the API call fails or the response cannot be parsed.
    """
    path = Path(image_path)
    if not path.exists():
        raise VisionAnalysisError(f"Image not found: {image_path}")

    image_data = path.read_bytes()
    encoded = base64.standard_b64encode(image_data).decode("utf-8")
    mime_type = _get_mime_type(image_path)

    model = os.environ.get("VISION_MODEL", VISION_MODEL)
    logger.info("Analyzing image %s with model %s", image_path, model)

    try:
        response = await client.messages.create(
            model=model,
            max_tokens=1024,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": cast("Any", mime_type),
                                "data": encoded,
                            },
                        },
                        {
                            "type": "text",
                            "text": ANALYSIS_PROMPT,
                        },
                    ],
                }
            ],
        )
    except Exception as exc:
        raise VisionAnalysisError(
            f"Claude Vision API call failed for {image_path}: {exc}"
        ) from exc

    try:
        raw_text = response.content[0].text  # type: ignore[union-attr]

        # Strip markdown fencing if present
        text = raw_text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            # Remove first and last lines (fencing)
            lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines)

        analysis_data = json.loads(text)
        return ImageAnalysis.model_validate(analysis_data)
    except (json.JSONDecodeError, KeyError, IndexError, Exception) as exc:
        raise VisionAnalysisError(
            f"Failed to parse Vision API response for {image_path}: {exc}"
        ) from exc


async def _analyze_pin_with_retry(
    pin: Pin,
    client: AsyncAnthropic,
    semaphore: asyncio.Semaphore,
) -> PinAnalysis:
    """Analyze a single pin with semaphore limiting and retry logic.

    Attempts analysis once, retries after 5 seconds on failure. On final
    failure, returns a PinAnalysis with FAILED status.

    Args:
        pin: Pin to analyze.
        client: Async Anthropic client instance.
        semaphore: Semaphore for concurrency limiting.

    Returns:
        PinAnalysis with SUCCESS or FAILED status.
    """
    if not pin.local_image_path:
        logger.warning("Pin %s has no local image path, skipping", pin.pin_url)
        return PinAnalysis(
            pin=pin,
            status=AnalysisStatus.FAILED,
            error_message="No local image path available",
        )

    async with semaphore:
        model = os.environ.get("VISION_MODEL", VISION_MODEL)
        last_error: str = ""

        for attempt in range(2):  # 1 initial + 1 retry
            try:
                analysis = await analyze_image(pin.local_image_path, client)
                logger.info("Successfully analyzed pin %s", pin.pin_url)
                return PinAnalysis(
                    pin=pin,
                    analysis=analysis,
                    status=AnalysisStatus.SUCCESS,
                    analyzed_at=datetime.now(UTC),
                    model_used=model,
                )
            except Exception as exc:
                last_error = str(exc)
                logger.warning(
                    "Analysis attempt %d failed for pin %s: %s",
                    attempt + 1,
                    pin.pin_url,
                    last_error,
                )
                if attempt == 0:
                    logger.info("Retrying pin %s in 5 seconds...", pin.pin_url)
                    await asyncio.sleep(5)

        logger.error("All attempts failed for pin %s: %s", pin.pin_url, last_error)
        return PinAnalysis(
            pin=pin,
            status=AnalysisStatus.FAILED,
            error_message=last_error,
        )


async def analyze_board_images(
    pins: list[Pin],
    client: AsyncAnthropic,
) -> list[PinAnalysis]:
    """Analyze all pin images in a board using Claude Vision.

    Uses a semaphore to limit concurrent API calls. Each pin gets one retry
    on failure (after 5 seconds). Pins without a local_image_path are marked
    as FAILED immediately.

    Args:
        pins: List of Pin objects to analyze.
        client: Async Anthropic client instance.

    Returns:
        List of PinAnalysis objects with analysis results or failure info.
    """
    max_concurrent = int(os.environ.get("VISION_MAX_CONCURRENT", str(VISION_MAX_CONCURRENT)))
    semaphore = asyncio.Semaphore(max_concurrent)

    logger.info(
        "Analyzing %d pins with max %d concurrent requests",
        len(pins),
        max_concurrent,
    )

    tasks = [
        _analyze_pin_with_retry(pin, client, semaphore)
        for pin in pins
    ]
    results = await asyncio.gather(*tasks)

    success_count = sum(1 for r in results if r.status == AnalysisStatus.SUCCESS)
    failed_count = sum(1 for r in results if r.status == AnalysisStatus.FAILED)
    logger.info(
        "Board analysis complete: %d succeeded, %d failed out of %d total",
        success_count,
        failed_count,
        len(pins),
    )

    return list(results)


def _mode(values: list[str]) -> str:
    """Return the most common value from a list, or empty string if empty.

    Args:
        values: List of string values.

    Returns:
        Most frequent value, or "" if the list is empty.
    """
    if not values:
        return ""
    counter = Counter(values)
    return counter.most_common(1)[0][0]


def _mode_enum[E: (ColorTemperature, SaturationLevel)](
    values: list[str], enum_cls: type[E]
) -> E:
    """Return the most common enum value from a list of raw strings.

    Args:
        values: List of enum value strings.
        enum_cls: The enum class to validate against.

    Returns:
        Most frequent enum member, or first member as fallback.
    """
    if not values:
        members = list(enum_cls)
        return members[0]
    most_common = Counter(values).most_common(1)[0][0]
    try:
        return enum_cls(most_common)
    except ValueError:
        members = list(enum_cls)
        return members[0]


def compute_board_analysis(
    board_url: str,
    board_title: str | None,
    pin_analyses: list[PinAnalysis],
) -> BoardAnalysis:
    """Compute aggregate board-level analysis from individual pin analyses.

    Merges per-pin results into a single BoardAnalysis by:
    - Counting color frequencies across all pins, taking top 10
    - Computing mode (most common) for mood, style, color temperature, saturation
    - Building frequency distributions for moods
    - Collecting unions of list fields (subjects, compositions, textures, etc.)
    - Identifying common subjects (appearing in >1 pin)

    Args:
        board_url: URL of the Pinterest board.
        board_title: Optional title of the board.
        pin_analyses: List of PinAnalysis results from analyze_board_images.

    Returns:
        Aggregated BoardAnalysis object.
    """
    successful = [pa for pa in pin_analyses if pa.status == AnalysisStatus.SUCCESS and pa.analysis]
    failed_count = sum(1 for pa in pin_analyses if pa.status == AnalysisStatus.FAILED)

    # Collect all values from successful analyses
    all_colors: list[str] = []
    all_moods: list[str] = []
    all_styles: list[str] = []
    all_subjects: list[str] = []
    all_compositions: list[str] = []
    all_textures: list[str] = []
    all_color_temps: list[str] = []
    all_saturations: list[str] = []
    all_era_aesthetics: list[str] = []
    all_negative_descriptors: list[str] = []

    for pa in successful:
        analysis = pa.analysis
        assert analysis is not None  # guarded by filter above
        all_colors.extend(analysis.color_palette)
        all_moods.append(analysis.mood)
        all_styles.append(analysis.style)
        all_subjects.extend(analysis.subjects)
        all_compositions.append(analysis.composition)
        all_textures.extend(analysis.textures)
        all_color_temps.append(analysis.color_temperature.value)
        all_saturations.append(analysis.saturation_level.value)
        all_era_aesthetics.append(analysis.era_aesthetic)
        all_negative_descriptors.extend(analysis.negative_descriptors)

    # Dominant colors: top 10 by frequency
    color_counter = Counter(all_colors)
    dominant_colors = [color for color, _ in color_counter.most_common(10)]

    # Mood distribution and most common mood
    mood_counter = Counter(all_moods)
    mood_distribution = dict(mood_counter)
    primary_mood = _mode(all_moods)

    # Primary style and all unique styles
    primary_style = _mode(all_styles)
    style_descriptors = list(dict.fromkeys(all_styles))  # unique, preserving order

    # Common subjects: appearing in >1 pin, sorted by frequency
    subject_counter = Counter(all_subjects)
    common_subjects = [
        subject for subject, count in subject_counter.most_common()
        if count > 1
    ]

    # Union of compositions (unique, preserving order)
    composition_patterns = list(dict.fromkeys(all_compositions))

    # Union of textures (unique, preserving order)
    texture_palette = list(dict.fromkeys(all_textures))

    # Mode of color temperatures and saturation levels
    overall_color_temperature = _mode_enum(all_color_temps, ColorTemperature)
    overall_saturation = _mode_enum(all_saturations, SaturationLevel)

    # Union of era aesthetics (unique, preserving order)
    era_aesthetics = list(dict.fromkeys(all_era_aesthetics))

    # Union of negative descriptors (unique, preserving order)
    aggregate_negative_descriptors = list(dict.fromkeys(all_negative_descriptors))

    return BoardAnalysis(
        board_url=board_url,
        board_title=board_title,
        total_pins=len(pin_analyses),
        analyzed_pins=len(successful),
        failed_pins=failed_count,
        dominant_colors=dominant_colors,
        primary_mood=primary_mood,
        mood_distribution=mood_distribution,
        primary_style=primary_style,
        style_descriptors=style_descriptors,
        common_subjects=common_subjects,
        composition_patterns=composition_patterns,
        texture_palette=texture_palette,
        overall_color_temperature=overall_color_temperature,
        overall_saturation=overall_saturation,
        era_aesthetics=era_aesthetics,
        aggregate_negative_descriptors=aggregate_negative_descriptors,
        computed_at=datetime.now(UTC),
    )
