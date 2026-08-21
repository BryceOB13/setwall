"""Property-based tests for the OpenAI Images formatter.

Feature: setwall-mcp, Property 8: OpenAI model-size-quality constraint enforcement

**Validates: Requirements 9.2, 9.3**
"""

from datetime import UTC, datetime

from hypothesis import given, settings
from hypothesis import strategies as st

from setwall.formatters.openai_images import (
    DALLE3_QUALITIES,
    DALLE3_SIZES,
    GPT_IMAGE_QUALITIES,
    GPT_IMAGE_SIZES,
    VALID_QUALITIES,
    VALID_SIZES,
    OpenAIImagesFormatter,
)
from setwall.models import (
    BoardAnalysis,
    ColorTemperature,
    SaturationLevel,
)

# ─── Strategies ───

_descriptive_text_st = st.text(
    alphabet=st.characters(whitelist_categories=("L", "N", "P", "Z")),
    min_size=1,
    max_size=200,
).filter(lambda s: s.strip())

_descriptive_list_st = st.lists(_descriptive_text_st, min_size=1, max_size=30)

_hex_color_st = st.from_regex(r"\A#[0-9A-Fa-f]{6}\Z", fullmatch=True)

_mood_distribution_st = st.dictionaries(
    keys=_descriptive_text_st,
    values=st.integers(min_value=1, max_value=100),
    min_size=1,
    max_size=10,
)

board_analysis_st = st.builds(
    BoardAnalysis,
    board_url=st.just("https://www.pinterest.com/user/board/"),
    board_title=st.one_of(st.none(), _descriptive_text_st),
    total_pins=st.integers(min_value=1, max_value=500),
    analyzed_pins=st.integers(min_value=0, max_value=500),
    failed_pins=st.integers(min_value=0, max_value=100),
    dominant_colors=st.lists(_hex_color_st, min_size=1, max_size=10),
    primary_mood=_descriptive_text_st,
    mood_distribution=_mood_distribution_st,
    primary_style=_descriptive_text_st,
    style_descriptors=_descriptive_list_st,
    common_subjects=_descriptive_list_st,
    composition_patterns=_descriptive_list_st,
    texture_palette=_descriptive_list_st,
    overall_color_temperature=st.sampled_from(list(ColorTemperature)),
    overall_saturation=st.sampled_from(list(SaturationLevel)),
    era_aesthetics=_descriptive_list_st,
    aggregate_negative_descriptors=_descriptive_list_st,
    computed_at=st.just(datetime.now(tz=UTC)),
)

# Known valid models and arbitrary junk model names for stress-testing
_known_models_st = st.sampled_from(["gpt-image-1", "gpt-image-1.5", "dall-e-3"])
_arbitrary_model_st = st.one_of(
    _known_models_st,
    st.text(min_size=0, max_size=50),
)

# Arbitrary size and quality strings to stress-test validation
_arbitrary_size_st = st.one_of(
    st.sampled_from(GPT_IMAGE_SIZES + DALLE3_SIZES),
    st.text(min_size=0, max_size=30),
)
_arbitrary_quality_st = st.one_of(
    st.sampled_from(GPT_IMAGE_QUALITIES + DALLE3_QUALITIES),
    st.text(min_size=0, max_size=30),
)


# ─── Property Tests ───


class TestOpenAIModelSizeQualityConstraintEnforcement:
    """Property 8: OpenAI model-size-quality constraint enforcement.

    **Validates: Requirements 9.2, 9.3**

    For any combination of model and options, the OpenAI formatter should
    only produce size and quality values that are valid for the selected
    model (e.g., dall-e-3 never gets quality "low" or size "auto").
    """

    @given(
        analysis=board_analysis_st,
        model=_known_models_st,
        size=_arbitrary_size_st,
        quality=_arbitrary_quality_st,
    )
    @settings(max_examples=200)
    def test_known_model_with_arbitrary_options_produces_valid_output(
        self,
        analysis: BoardAnalysis,
        model: str,
        size: str,
        quality: str,
    ) -> None:
        """For any known model with arbitrary size/quality options, the output
        size and quality must be valid for that model."""
        formatter = OpenAIImagesFormatter()
        result = formatter.format(
            analysis, {"model": model, "size": size, "quality": quality}
        )

        valid_sizes = VALID_SIZES[model]
        valid_qualities = VALID_QUALITIES[model]

        assert result["model"] == model
        assert result["size"] in valid_sizes, (
            f"size '{result['size']}' not valid for {model}; "
            f"valid: {valid_sizes}"
        )
        assert result["quality"] in valid_qualities, (
            f"quality '{result['quality']}' not valid for {model}; "
            f"valid: {valid_qualities}"
        )

    @given(
        analysis=board_analysis_st,
        model=_arbitrary_model_st,
        size=_arbitrary_size_st,
        quality=_arbitrary_quality_st,
    )
    @settings(max_examples=200)
    def test_arbitrary_model_always_produces_valid_output(
        self,
        analysis: BoardAnalysis,
        model: str,
        size: str,
        quality: str,
    ) -> None:
        """For any arbitrary model string (including junk), the formatter
        should fall back gracefully and produce size/quality valid for
        whichever model it resolves to."""
        formatter = OpenAIImagesFormatter()
        result = formatter.format(
            analysis, {"model": model, "size": size, "quality": quality}
        )

        resolved_model = result["model"]
        assert resolved_model in VALID_SIZES, (
            f"resolved model '{resolved_model}' has no size constraints"
        )

        valid_sizes = VALID_SIZES[resolved_model]
        valid_qualities = VALID_QUALITIES[resolved_model]

        assert result["size"] in valid_sizes, (
            f"size '{result['size']}' not valid for resolved model "
            f"'{resolved_model}'; valid: {valid_sizes}"
        )
        assert result["quality"] in valid_qualities, (
            f"quality '{result['quality']}' not valid for resolved model "
            f"'{resolved_model}'; valid: {valid_qualities}"
        )

    @given(analysis=board_analysis_st)
    @settings(max_examples=200)
    def test_default_options_produce_valid_output(
        self,
        analysis: BoardAnalysis,
    ) -> None:
        """With no options at all, the formatter defaults must be valid for
        the default model."""
        formatter = OpenAIImagesFormatter()
        result = formatter.format(analysis, {})

        resolved_model = result["model"]
        valid_sizes = VALID_SIZES[resolved_model]
        valid_qualities = VALID_QUALITIES[resolved_model]

        assert result["size"] in valid_sizes
        assert result["quality"] in valid_qualities
