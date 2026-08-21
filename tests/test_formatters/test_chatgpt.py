"""Unit tests for the ChatGPT Responses API image generation formatter.

Validates: output schema (model, input_prompt, tools_config, standalone_prompt),
conversational tone of prompts, tools config structure, and size mapping.
"""

from datetime import UTC, datetime

from setwall.formatters.chatgpt import ChatGPTFormatter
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


class TestChatGPTOutputSchema:
    """Verify the formatter returns all expected ChatGPTImageOutput fields."""

    def test_output_contains_model(self) -> None:
        result = ChatGPTFormatter().format(_make_board_analysis(), {})
        assert result["model"] == "gpt-4.1"

    def test_output_contains_input_prompt(self) -> None:
        result = ChatGPTFormatter().format(_make_board_analysis(), {})
        assert "input_prompt" in result
        assert isinstance(result["input_prompt"], str)
        assert len(result["input_prompt"]) > 0

    def test_output_contains_tools_config(self) -> None:
        result = ChatGPTFormatter().format(_make_board_analysis(), {})
        assert "tools_config" in result
        assert isinstance(result["tools_config"], dict)

    def test_output_contains_standalone_prompt(self) -> None:
        result = ChatGPTFormatter().format(_make_board_analysis(), {})
        assert "standalone_prompt" in result
        assert isinstance(result["standalone_prompt"], str)
        assert len(result["standalone_prompt"]) > 0


# ─── Tools Config Structure Tests ───


class TestToolsConfig:
    """Verify the tools_config dict has the correct image_generation structure."""

    def test_tools_config_has_type_image_generation(self) -> None:
        result = ChatGPTFormatter().format(_make_board_analysis(), {})
        assert result["tools_config"]["type"] == "image_generation"

    def test_tools_config_has_quality(self) -> None:
        result = ChatGPTFormatter().format(_make_board_analysis(), {})
        assert "quality" in result["tools_config"]
        assert result["tools_config"]["quality"] == "high"

    def test_tools_config_has_size(self) -> None:
        result = ChatGPTFormatter().format(_make_board_analysis(), {})
        assert "size" in result["tools_config"]
        assert result["tools_config"]["size"] in ["1024x1024", "1536x1024", "1024x1536"]

    def test_tools_config_quality_override(self) -> None:
        result = ChatGPTFormatter().format(_make_board_analysis(), {"quality": "low"})
        assert result["tools_config"]["quality"] == "low"

    def test_tools_config_invalid_quality_falls_back(self) -> None:
        result = ChatGPTFormatter().format(_make_board_analysis(), {"quality": "ultra"})
        assert result["tools_config"]["quality"] == "high"


# ─── Conversational Tone Tests ───


class TestConversationalTone:
    """Verify prompts use conversational language, not terse prompt syntax."""

    def test_input_prompt_is_conversational(self) -> None:
        result = ChatGPTFormatter().format(_make_board_analysis(), {})
        prompt = result["input_prompt"]
        # Conversational prompts use natural phrases, not bare keyword lists
        assert any(
            phrase in prompt.lower()
            for phrase in ["i'd love", "please", "should be", "create"]
        )

    def test_input_prompt_incorporates_visual_dna(self) -> None:
        result = ChatGPTFormatter().format(_make_board_analysis(), {})
        prompt = result["input_prompt"]
        assert "dramatic" in prompt
        assert "portrait" in prompt or "shadow" in prompt

    def test_standalone_prompt_is_conversational(self) -> None:
        result = ChatGPTFormatter().format(_make_board_analysis(), {})
        prompt = result["standalone_prompt"]
        assert any(
            phrase in prompt.lower()
            for phrase in ["please", "generate", "should", "use"]
        )

    def test_standalone_prompt_differs_from_input_prompt(self) -> None:
        result = ChatGPTFormatter().format(_make_board_analysis(), {})
        assert result["standalone_prompt"] != result["input_prompt"]


# ─── Size Mapping Tests ───


class TestSizeMapping:
    """Verify size is inferred from composition or overridden."""

    def test_landscape_composition_maps_to_wide(self) -> None:
        analysis = _make_board_analysis(composition_patterns=["landscape panoramic"])
        result = ChatGPTFormatter().format(analysis, {})
        assert result["tools_config"]["size"] == "1536x1024"

    def test_portrait_composition_maps_to_tall(self) -> None:
        analysis = _make_board_analysis(composition_patterns=["portrait vertical"])
        result = ChatGPTFormatter().format(analysis, {})
        assert result["tools_config"]["size"] == "1024x1536"

    def test_neutral_composition_maps_to_square(self) -> None:
        analysis = _make_board_analysis(composition_patterns=["rule of thirds"])
        result = ChatGPTFormatter().format(analysis, {})
        assert result["tools_config"]["size"] == "1024x1024"

    def test_explicit_size_override(self) -> None:
        result = ChatGPTFormatter().format(_make_board_analysis(), {"size": "1024x1536"})
        assert result["tools_config"]["size"] == "1024x1536"

    def test_invalid_size_falls_back_to_default(self) -> None:
        result = ChatGPTFormatter().format(_make_board_analysis(), {"size": "999x999"})
        assert result["tools_config"]["size"] == "1024x1024"
