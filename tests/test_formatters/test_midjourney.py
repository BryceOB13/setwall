"""Unit tests for the Midjourney prompt string builder.

Validates: prompt format, parameter flags, parameter ranges,
structured JSON output, and edge cases.
"""

from datetime import UTC, datetime

from setwall.formatters.midjourney import (
    MidjourneyFormatter,
    _compute_aspect_ratio,
    _compute_chaos,
    _compute_stylize,
    _synthesize_description,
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
        "aggregate_negative_descriptors": ["not cluttered", "not blurry"],
        "computed_at": datetime.now(tz=UTC),
    }
    return BoardAnalysis(**(defaults | overrides))  # type: ignore[arg-type]


# ─── Prompt Format Tests ───


class TestPromptFormat:
    """Verify the prompt string structure: description + parameter flags."""

    def test_prompt_ends_with_version_flag(self) -> None:
        formatter = MidjourneyFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert result["prompt_string"].rstrip().endswith("--v 7")

    def test_prompt_contains_ar_flag(self) -> None:
        formatter = MidjourneyFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert "--ar " in result["prompt_string"]

    def test_prompt_contains_stylize_flag(self) -> None:
        formatter = MidjourneyFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert "--s " in result["prompt_string"]

    def test_prompt_contains_chaos_flag(self) -> None:
        formatter = MidjourneyFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert "--chaos " in result["prompt_string"]

    def test_prompt_contains_no_flag_when_negatives_present(self) -> None:
        formatter = MidjourneyFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert "--no " in result["prompt_string"]

    def test_prompt_has_description_before_flags(self) -> None:
        formatter = MidjourneyFormatter()
        result = formatter.format(_make_board_analysis(), {})
        prompt = result["prompt_string"]
        first_flag_idx = prompt.index("--ar")
        description_part = prompt[:first_flag_idx].strip()
        assert len(description_part) > 0


# ─── Parameter Range Tests ───


class TestParameterRanges:
    """Verify --s and --chaos values stay within valid ranges."""

    def test_stylize_high_coherence(self) -> None:
        analysis = _make_board_analysis(style_descriptors=["one"])
        assert 0 <= _compute_stylize(analysis) <= 1000

    def test_stylize_low_coherence(self) -> None:
        analysis = _make_board_analysis(
            style_descriptors=[f"style_{i}" for i in range(20)]
        )
        assert 0 <= _compute_stylize(analysis) <= 1000

    def test_chaos_low_diversity(self) -> None:
        analysis = _make_board_analysis(style_descriptors=["one"])
        assert 0 <= _compute_chaos(analysis) <= 100

    def test_chaos_high_diversity(self) -> None:
        analysis = _make_board_analysis(
            style_descriptors=[f"style_{i}" for i in range(20)]
        )
        assert 0 <= _compute_chaos(analysis) <= 100

    def test_structured_params_match_ranges(self) -> None:
        formatter = MidjourneyFormatter()
        result = formatter.format(_make_board_analysis(), {})
        params = result["parameters"]
        assert 0 <= params["s"] <= 1000
        assert 0 <= params["chaos"] <= 100


# ─── Aspect Ratio Tests ───


class TestAspectRatio:
    """Verify aspect ratio inference from composition patterns."""

    def test_landscape_patterns_yield_16_9(self) -> None:
        analysis = _make_board_analysis(
            composition_patterns=["landscape panoramic", "wide angle"]
        )
        assert _compute_aspect_ratio(analysis) == "16:9"

    def test_portrait_patterns_yield_9_16(self) -> None:
        analysis = _make_board_analysis(
            composition_patterns=["portrait vertical", "tall framing"]
        )
        assert _compute_aspect_ratio(analysis) == "9:16"

    def test_neutral_patterns_yield_1_1(self) -> None:
        analysis = _make_board_analysis(
            composition_patterns=["rule of thirds", "centered symmetry"]
        )
        assert _compute_aspect_ratio(analysis) == "1:1"

    def test_empty_patterns_yield_1_1(self) -> None:
        analysis = _make_board_analysis(composition_patterns=[])
        assert _compute_aspect_ratio(analysis) == "1:1"


# ─── Edge Cases ───


class TestEdgeCases:
    """Verify behavior with minimal / empty data."""

    def test_empty_negative_descriptors_omits_no_flag(self) -> None:
        analysis = _make_board_analysis(aggregate_negative_descriptors=[])
        formatter = MidjourneyFormatter()
        result = formatter.format(analysis, {})
        assert "--no " not in result["prompt_string"]

    def test_empty_subjects_uses_fallback(self) -> None:
        analysis = _make_board_analysis(common_subjects=[])
        desc = _synthesize_description(analysis)
        assert "abstract forms" in desc

    def test_empty_textures_uses_fallback(self) -> None:
        analysis = _make_board_analysis(texture_palette=[])
        desc = _synthesize_description(analysis)
        assert "smooth surfaces" in desc

    def test_empty_era_uses_fallback(self) -> None:
        analysis = _make_board_analysis(era_aesthetics=[])
        desc = _synthesize_description(analysis)
        assert "contemporary" in desc

    def test_style_reference_url_included(self) -> None:
        formatter = MidjourneyFormatter()
        result = formatter.format(
            _make_board_analysis(),
            {"style_reference_url": "https://example.com/ref.jpg"},
        )
        assert "--sref https://example.com/ref.jpg" in result["prompt_string"]
        assert result["style_reference_url"] == "https://example.com/ref.jpg"

    def test_no_style_reference_excluded_from_output(self) -> None:
        formatter = MidjourneyFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert "style_reference_url" not in result


# ─── Structured JSON Output Tests ───


class TestStructuredOutput:
    """Verify the structured JSON representation alongside the prompt string."""

    def test_output_contains_all_keys(self) -> None:
        formatter = MidjourneyFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert "prompt_string" in result
        assert "description" in result
        assert "parameters" in result

    def test_parameters_contain_all_flags(self) -> None:
        formatter = MidjourneyFormatter()
        result = formatter.format(_make_board_analysis(), {})
        params = result["parameters"]
        assert "ar" in params
        assert "s" in params
        assert "chaos" in params
        assert "no" in params
        assert "v" in params

    def test_version_is_7(self) -> None:
        formatter = MidjourneyFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert result["parameters"]["v"] == "7"
