"""Unit tests for the OpenAI Images formatter.

Validates: default model, per-model size constraints, per-model quality
constraints, and prompt generation.
"""

from datetime import UTC, datetime

import pytest

from setwall.formatters.openai_images import (
    DALLE3_QUALITIES,
    DALLE3_SIZES,
    GPT_IMAGE_QUALITIES,
    GPT_IMAGE_SIZES,
    OpenAIImagesFormatter,
    _validate_quality,
    _validate_size,
)
from setwall.models import BoardAnalysis, ColorTemperature, SaturationLevel

# ─── Fixture ───


def _make_board_analysis(**overrides: object) -> BoardAnalysis:
    defaults: dict[str, object] = {
        "board_url": "https://www.pinterest.com/user/board/",
        "total_pins": 10,
        "analyzed_pins": 8,
        "failed_pins": 2,
        "dominant_colors": ["#FF5733", "#C70039"],
        "primary_mood": "dramatic",
        "mood_distribution": {"dramatic": 5, "serene": 3},
        "primary_style": "editorial fashion",
        "style_descriptors": ["editorial fashion", "minimalist"],
        "common_subjects": ["portrait", "shadow"],
        "composition_patterns": ["rule of thirds"],
        "texture_palette": ["silk", "concrete"],
        "overall_color_temperature": ColorTemperature.WARM,
        "overall_saturation": SaturationLevel.VIBRANT,
        "era_aesthetics": ["contemporary minimal"],
        "aggregate_negative_descriptors": ["not cluttered"],
        "computed_at": datetime.now(tz=UTC),
    }
    return BoardAnalysis(**(defaults | overrides))  # type: ignore[arg-type]


# ─── Default Model Tests ───


class TestDefaultModel:
    """Verify the default model is gpt-image-1.5."""

    def test_default_model_is_gpt_image_1_5(self) -> None:
        formatter = OpenAIImagesFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert result["model"] == "gpt-image-1.5"

    def test_unknown_model_falls_back_to_default(self) -> None:
        formatter = OpenAIImagesFormatter()
        result = formatter.format(_make_board_analysis(), {"model": "nonexistent"})
        assert result["model"] == "gpt-image-1.5"


# ─── Per-Model Size Constraints ───


class TestSizeConstraints:
    """Verify valid sizes per model."""

    @pytest.mark.parametrize("size", GPT_IMAGE_SIZES)
    def test_gpt_image_1_accepts_valid_sizes(self, size: str) -> None:
        assert _validate_size(size, "gpt-image-1") == size

    @pytest.mark.parametrize("size", GPT_IMAGE_SIZES)
    def test_gpt_image_1_5_accepts_valid_sizes(self, size: str) -> None:
        assert _validate_size(size, "gpt-image-1.5") == size

    @pytest.mark.parametrize("size", DALLE3_SIZES)
    def test_dalle3_accepts_valid_sizes(self, size: str) -> None:
        assert _validate_size(size, "dall-e-3") == size

    def test_dalle3_rejects_auto_size(self) -> None:
        result = _validate_size("auto", "dall-e-3")
        assert result in DALLE3_SIZES

    def test_gpt_image_rejects_dalle3_wide_size(self) -> None:
        result = _validate_size("1792x1024", "gpt-image-1")
        assert result in GPT_IMAGE_SIZES

    def test_invalid_size_falls_back_to_default(self) -> None:
        result = _validate_size("999x999", "gpt-image-1.5")
        assert result in GPT_IMAGE_SIZES


# ─── Per-Model Quality Constraints ───


class TestQualityConstraints:
    """Verify valid quality values per model."""

    @pytest.mark.parametrize("quality", GPT_IMAGE_QUALITIES)
    def test_gpt_image_1_accepts_valid_qualities(self, quality: str) -> None:
        assert _validate_quality(quality, "gpt-image-1") == quality

    @pytest.mark.parametrize("quality", GPT_IMAGE_QUALITIES)
    def test_gpt_image_1_5_accepts_valid_qualities(self, quality: str) -> None:
        assert _validate_quality(quality, "gpt-image-1.5") == quality

    @pytest.mark.parametrize("quality", DALLE3_QUALITIES)
    def test_dalle3_accepts_valid_qualities(self, quality: str) -> None:
        assert _validate_quality(quality, "dall-e-3") == quality

    def test_dalle3_rejects_low_quality(self) -> None:
        result = _validate_quality("low", "dall-e-3")
        assert result in DALLE3_QUALITIES

    def test_gpt_image_rejects_hd_quality(self) -> None:
        result = _validate_quality("hd", "gpt-image-1.5")
        assert result in GPT_IMAGE_QUALITIES

    def test_invalid_quality_falls_back_to_default(self) -> None:
        result = _validate_quality("ultra", "gpt-image-1")
        assert result in GPT_IMAGE_QUALITIES


# ─── Prompt Tests ───


class TestPromptGeneration:
    """Verify prompt is a non-empty string."""

    def test_prompt_is_non_empty(self) -> None:
        formatter = OpenAIImagesFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert isinstance(result["prompt"], str)
        assert len(result["prompt"]) > 0

    def test_prompt_includes_board_subjects(self) -> None:
        formatter = OpenAIImagesFormatter()
        result = formatter.format(
            _make_board_analysis(common_subjects=["sunset", "ocean"]), {}
        )
        assert "sunset" in result["prompt"]
        assert "ocean" in result["prompt"]


# ─── End-to-End Per-Model Output ───


class TestEndToEndModelOutput:
    """Verify full format output respects per-model constraints."""

    def test_gpt_image_1_output(self) -> None:
        formatter = OpenAIImagesFormatter()
        result = formatter.format(_make_board_analysis(), {"model": "gpt-image-1"})
        assert result["model"] == "gpt-image-1"
        assert result["size"] in GPT_IMAGE_SIZES
        assert result["quality"] in GPT_IMAGE_QUALITIES

    def test_dalle3_output(self) -> None:
        formatter = OpenAIImagesFormatter()
        result = formatter.format(_make_board_analysis(), {"model": "dall-e-3"})
        assert result["model"] == "dall-e-3"
        assert result["size"] in DALLE3_SIZES
        assert result["quality"] in DALLE3_QUALITIES

    def test_dalle3_with_invalid_gpt_options_corrected(self) -> None:
        formatter = OpenAIImagesFormatter()
        result = formatter.format(
            _make_board_analysis(),
            {"model": "dall-e-3", "size": "auto", "quality": "low"},
        )
        assert result["size"] in DALLE3_SIZES
        assert result["quality"] in DALLE3_QUALITIES
