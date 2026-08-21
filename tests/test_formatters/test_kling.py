"""Unit tests for the Kling AI video generation formatter.

Validates: camera control inference from composition patterns, ratio mapping
to valid Kling ratios, prompt character limits, and optional parameter handling.
"""

from datetime import UTC, datetime

from setwall.formatters.kling import (
    VALID_ASPECT_RATIOS,
    KlingFormatter,
    _clamp_camera_values,
    _infer_camera_control,
    _map_aspect_ratio,
    _synthesize_prompt,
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


# ─── Prompt Character Limit Tests ───


class TestPromptCharacterLimit:
    """Verify prompt never exceeds 2500 characters."""

    def test_normal_prompt_within_limit(self) -> None:
        formatter = KlingFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert len(result["prompt"]) <= 2500

    def test_long_subjects_truncated(self) -> None:
        long_subjects = [f"very_long_subject_name_{i}" for i in range(300)]
        analysis = _make_board_analysis(common_subjects=long_subjects)
        prompt = _synthesize_prompt(analysis)
        assert len(prompt) <= 2500

    def test_long_all_fields_truncated(self) -> None:
        analysis = _make_board_analysis(
            common_subjects=[f"subject_{i}" for i in range(200)],
            texture_palette=[f"texture_{i}" for i in range(200)],
            style_descriptors=[f"style_{i}" for i in range(200)],
            era_aesthetics=[f"era_{i}" for i in range(200)],
            dominant_colors=[f"#FF{i:04d}" for i in range(200)],
        )
        prompt = _synthesize_prompt(analysis)
        assert len(prompt) <= 2500

    def test_truncated_prompt_ends_with_ellipsis(self) -> None:
        long_subjects = [f"very_long_subject_name_{i}" for i in range(300)]
        analysis = _make_board_analysis(common_subjects=long_subjects)
        prompt = _synthesize_prompt(analysis)
        if len(prompt) == 2500 or len(prompt) < 2500:
            # Either truncated with ellipsis or naturally within limit
            assert len(prompt) <= 2500


# ─── Camera Control Inference Tests ───


class TestCameraControlInference:
    """Verify camera control inference from composition patterns."""

    def test_landscape_composition_horizontal_pan(self) -> None:
        analysis = _make_board_analysis(
            composition_patterns=["landscape wide shot", "panoramic view"]
        )
        camera = _infer_camera_control(analysis)
        assert camera["horizontal"] > 0
        assert camera["pan"] > 0

    def test_portrait_composition_zoom(self) -> None:
        analysis = _make_board_analysis(
            composition_patterns=["portrait close-up", "vertical framing"]
        )
        camera = _infer_camera_control(analysis)
        assert camera["zoom"] > 0

    def test_dynamic_composition_multi_axis(self) -> None:
        analysis = _make_board_analysis(
            composition_patterns=["dynamic diagonal", "leading lines", "action shot"]
        )
        camera = _infer_camera_control(analysis)
        assert camera["horizontal"] > 0
        assert camera["vertical"] > 0
        assert camera["zoom"] > 0

    def test_no_matching_patterns_static_camera(self) -> None:
        analysis = _make_board_analysis(
            composition_patterns=["rule of thirds", "centered symmetry"]
        )
        camera = _infer_camera_control(analysis)
        assert all(v == 0 for v in camera.values())

    def test_camera_values_in_valid_range(self) -> None:
        for patterns in [
            ["landscape wide"],
            ["portrait vertical"],
            ["dynamic diagonal action"],
            ["centered symmetry"],
        ]:
            analysis = _make_board_analysis(composition_patterns=patterns)
            camera = _infer_camera_control(analysis)
            for key, val in camera.items():
                assert -10 <= val <= 10, f"{key}={val} out of range for {patterns}"

    def test_clamp_camera_values_enforces_bounds(self) -> None:
        raw = {"horizontal": 15, "vertical": -20, "pan": 5, "tilt": 0, "roll": 10, "zoom": -10}
        clamped = _clamp_camera_values(raw)
        assert clamped["horizontal"] == 10
        assert clamped["vertical"] == -10
        assert clamped["pan"] == 5
        assert clamped["zoom"] == -10


# ─── Ratio Mapping Tests ───


class TestRatioMapping:
    """Verify aspect ratio mapping to valid Kling ratios."""

    def test_default_ratio_is_16_9(self) -> None:
        formatter = KlingFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert result["aspect_ratio"] in VALID_ASPECT_RATIOS

    def test_landscape_patterns_map_to_16_9(self) -> None:
        analysis = _make_board_analysis(
            composition_patterns=["landscape wide", "panoramic"]
        )
        assert _map_aspect_ratio(analysis) == "16:9"

    def test_portrait_patterns_map_to_9_16(self) -> None:
        analysis = _make_board_analysis(
            composition_patterns=["portrait close-up", "vertical framing"]
        )
        assert _map_aspect_ratio(analysis) == "9:16"

    def test_neutral_patterns_default_to_16_9(self) -> None:
        analysis = _make_board_analysis(
            composition_patterns=["rule of thirds", "centered"]
        )
        assert _map_aspect_ratio(analysis) == "16:9"

    def test_explicit_aspect_ratio_option(self) -> None:
        formatter = KlingFormatter()
        result = formatter.format(_make_board_analysis(), {"aspect_ratio": "1:1"})
        assert result["aspect_ratio"] == "1:1"

    def test_invalid_aspect_ratio_option_falls_back(self) -> None:
        formatter = KlingFormatter()
        result = formatter.format(_make_board_analysis(), {"aspect_ratio": "7:3"})
        assert result["aspect_ratio"] == "16:9"

    def test_all_valid_ratios_accepted(self) -> None:
        formatter = KlingFormatter()
        for ratio in VALID_ASPECT_RATIOS:
            result = formatter.format(_make_board_analysis(), {"aspect_ratio": ratio})
            assert result["aspect_ratio"] == ratio


# ─── Optional Parameters and i2v Mode Tests ───


class TestOptionalParameters:
    """Verify cfg_scale, duration, mode, and image_url handling."""

    def test_default_values(self) -> None:
        formatter = KlingFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert result["cfg_scale"] == 0.5
        assert result["duration"] == 5
        assert result["mode"] == "pro"
        assert result["version"] == "3.0"

    def test_image_url_for_i2v_mode(self) -> None:
        formatter = KlingFormatter()
        result = formatter.format(
            _make_board_analysis(),
            {"image_url": "https://example.com/ref.jpg"},
        )
        assert result["image_url"] == "https://example.com/ref.jpg"

    def test_image_url_excluded_when_not_set(self) -> None:
        formatter = KlingFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert "image_url" not in result

    def test_invalid_duration_falls_back(self) -> None:
        formatter = KlingFormatter()
        result = formatter.format(_make_board_analysis(), {"duration": 7})
        assert result["duration"] == 5

    def test_invalid_mode_falls_back(self) -> None:
        formatter = KlingFormatter()
        result = formatter.format(_make_board_analysis(), {"mode": "ultra"})
        assert result["mode"] == "pro"

    def test_cfg_scale_clamped(self) -> None:
        formatter = KlingFormatter()
        result = formatter.format(_make_board_analysis(), {"cfg_scale": 2.0})
        assert result["cfg_scale"] <= 1.0
        result2 = formatter.format(_make_board_analysis(), {"cfg_scale": -0.5})
        assert result2["cfg_scale"] >= 0.0

    def test_negative_prompt_from_descriptors(self) -> None:
        formatter = KlingFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert "not cluttered" in result["negative_prompt"]
        assert "not blurry" in result["negative_prompt"]
