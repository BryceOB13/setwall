"""Property-based tests for the Runway Gen-4/4.5 formatter.

Feature: setwall-mcp, Property 5: Runway promptText character limit

**Validates: Requirements 6.1, 6.2**
"""

from datetime import UTC, datetime

from hypothesis import given, settings
from hypothesis import strategies as st

from setwall.formatters.runway import (
    VALID_RATIO_STRINGS,
    RunwayFormatter,
)
from setwall.models import (
    BoardAnalysis,
    ColorTemperature,
    SaturationLevel,
)

# ─── Strategies ───

# Descriptive text: non-empty printable strings
_descriptive_text_st = st.text(
    alphabet=st.characters(whitelist_categories=("L", "N", "P", "Z")),
    min_size=1,
    max_size=200,
).filter(lambda s: s.strip())

# Lists of descriptive strings (subjects, textures, etc.)
_descriptive_list_st = st.lists(_descriptive_text_st, min_size=1, max_size=30)

# Hex color codes
_hex_color_st = st.from_regex(r"\A#[0-9A-Fa-f]{6}\Z", fullmatch=True)

# Mood distribution: at least one entry
_mood_distribution_st = st.dictionaries(
    keys=_descriptive_text_st,
    values=st.integers(min_value=1, max_value=100),
    min_size=1,
    max_size=10,
)

# Full BoardAnalysis strategy with constrained but diverse inputs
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


# ─── Property Tests ───


class TestRunwayPromptTextCharacterLimit:
    """Property 5: Runway promptText character limit.

    **Validates: Requirements 6.1, 6.2**

    For any BoardAnalysis input, the Runway formatter should produce a
    promptText that is at most 1000 UTF-16 characters and a ratio that is
    one of the valid Runway ratios.
    """

    @given(analysis=board_analysis_st)
    @settings(max_examples=200)
    def test_prompt_text_at_most_1000_utf16_chars(self, analysis: BoardAnalysis) -> None:
        """promptText never exceeds 1000 UTF-16 characters for any input."""
        formatter = RunwayFormatter()
        result = formatter.format(analysis, {})

        prompt_text = result["promptText"]
        # UTF-16 length: each char is 1 unit unless it's a surrogate pair (2 units).
        utf16_length = len(prompt_text.encode("utf-16-le")) // 2
        assert utf16_length <= 1000, (
            f"promptText has {utf16_length} UTF-16 chars, exceeds 1000 limit"
        )

    @given(analysis=board_analysis_st)
    @settings(max_examples=200)
    def test_ratio_is_valid_runway_ratio(self, analysis: BoardAnalysis) -> None:
        """ratio is always one of the valid Runway ratio strings."""
        formatter = RunwayFormatter()
        result = formatter.format(analysis, {})

        assert result["ratio"] in VALID_RATIO_STRINGS, (
            f"ratio '{result['ratio']}' is not a valid Runway ratio"
        )
