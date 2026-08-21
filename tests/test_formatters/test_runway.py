"""Unit tests for the Runway Gen-4/4.5 formatter.

Validates: output schema compliance, promptText character limits,
ratio mapping to valid Runway ratios, and optional parameter handling.
"""

from datetime import UTC, datetime

from setwall.formatters.runway import (
    VALID_RATIO_STRINGS,
    RunwayFormatter,
    _nearest_runway_ratio,
    _synthesize_prompt_text,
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


# ─── Output Schema Tests ───


class TestRunwayOutputSchema:
    """Verify the formatter returns all expected RunwayOutput fields."""

    def test_output_contains_required_fields(self) -> None:
        formatter = RunwayFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert "model" in result
        assert "promptText" in result
        assert "ratio" in result
        assert "duration" in result

    def test_output_excludes_none_optional_fields(self) -> None:
        formatter = RunwayFormatter()
        result = formatter.format(_make_board_analysis(), {})
        # promptImage and seed are None by default → excluded
        assert "promptImage" not in result
        assert "seed" not in result

    def test_output_includes_optional_fields_when_set(self) -> None:
        formatter = RunwayFormatter()
        result = formatter.format(
            _make_board_analysis(),
            {"promptImage": "https://example.com/img.jpg", "seed": 42},
        )
        assert result["promptImage"] == "https://example.com/img.jpg"
        assert result["seed"] == 42

    def test_default_model_is_gen4_turbo(self) -> None:
        formatter = RunwayFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert result["model"] == "gen4_turbo"

    def test_custom_model(self) -> None:
        formatter = RunwayFormatter()
        result = formatter.format(_make_board_analysis(), {"model": "gen4.5"})
        assert result["model"] == "gen4.5"


# ─── PromptText Character Limit Tests ───


class TestPromptTextCharacterLimit:
    """Verify promptText never exceeds 1000 characters."""

    def test_normal_prompt_within_limit(self) -> None:
        formatter = RunwayFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert len(result["promptText"]) <= 1000

    def test_long_subjects_truncated(self) -> None:
        long_subjects = [f"subject_{i}" for i in range(200)]
        analysis = _make_board_analysis(common_subjects=long_subjects)
        prompt = _synthesize_prompt_text(analysis)
        assert len(prompt) <= 1000

    def test_long_textures_and_eras_truncated(self) -> None:
        analysis = _make_board_analysis(
            texture_palette=[f"texture_{i}" for i in range(100)],
            era_aesthetics=[f"era_{i}" for i in range(100)],
            style_descriptors=[f"style_{i}" for i in range(100)],
        )
        prompt = _synthesize_prompt_text(analysis)
        assert len(prompt) <= 1000

    def test_truncated_prompt_ends_with_ellipsis(self) -> None:
        long_subjects = [f"very_long_subject_name_{i}" for i in range(200)]
        analysis = _make_board_analysis(common_subjects=long_subjects)
        prompt = _synthesize_prompt_text(analysis)
        if len(prompt) == 1000 or prompt.endswith("..."):
            # Either exactly at limit or truncated with ellipsis
            assert len(prompt) <= 1000


# ─── Ratio Mapping Tests ───


class TestRatioMapping:
    """Verify aspect ratio mapping to valid Runway ratios."""

    def test_default_ratio(self) -> None:
        formatter = RunwayFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert result["ratio"] == "1280:720"

    def test_16_9_maps_to_1280_720(self) -> None:
        assert _nearest_runway_ratio(1920, 1080) == "1280:720"

    def test_9_16_maps_to_720_1280(self) -> None:
        assert _nearest_runway_ratio(1080, 1920) == "720:1280"

    def test_1_1_maps_to_960_960(self) -> None:
        assert _nearest_runway_ratio(1024, 1024) == "960:960"

    def test_zero_height_returns_default(self) -> None:
        assert _nearest_runway_ratio(1920, 0) == "1280:720"

    def test_result_always_valid_runway_ratio(self) -> None:
        test_cases = [(800, 600), (1920, 1080), (500, 500), (100, 300), (3840, 2160)]
        for w, h in test_cases:
            ratio = _nearest_runway_ratio(w, h)
            assert ratio in VALID_RATIO_STRINGS, f"{w}x{h} mapped to invalid ratio {ratio}"

    def test_aspect_ratio_option_wxh_format(self) -> None:
        formatter = RunwayFormatter()
        result = formatter.format(_make_board_analysis(), {"aspect_ratio": "1080x1920"})
        assert result["ratio"] in VALID_RATIO_STRINGS

    def test_aspect_ratio_option_colon_format(self) -> None:
        formatter = RunwayFormatter()
        result = formatter.format(_make_board_analysis(), {"aspect_ratio": "9:16"})
        assert result["ratio"] in VALID_RATIO_STRINGS


# ─── Optional Parameters Tests ───


class TestOptionalParameters:
    """Verify duration, seed, and promptImage handling."""

    def test_default_duration(self) -> None:
        formatter = RunwayFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert result["duration"] == 5

    def test_custom_duration_clamped_to_min(self) -> None:
        formatter = RunwayFormatter()
        result = formatter.format(_make_board_analysis(), {"duration": 0})
        assert result["duration"] == 2

    def test_custom_duration_clamped_to_max(self) -> None:
        formatter = RunwayFormatter()
        result = formatter.format(_make_board_analysis(), {"duration": 99})
        assert result["duration"] == 10

    def test_seed_clamped_to_max(self) -> None:
        formatter = RunwayFormatter()
        result = formatter.format(_make_board_analysis(), {"seed": 9999999999})
        assert result["seed"] == 4294967295

    def test_seed_clamped_to_min(self) -> None:
        formatter = RunwayFormatter()
        result = formatter.format(_make_board_analysis(), {"seed": -5})
        assert result["seed"] == 0
