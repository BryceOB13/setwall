"""Property-based tests for formatter registry completeness.

Feature: setwall-mcp, Property 10: Formatter registry completeness

**Validates: Requirements 12.1**
"""

from datetime import UTC, datetime

from hypothesis import given, settings
from hypothesis import strategies as st

from setwall.formatters import FORMATTERS
from setwall.models import (
    BoardAnalysis,
    ColorTemperature,
    SaturationLevel,
    TargetModel,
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

# Strategy that draws a random TargetModel enum value
target_model_st = st.sampled_from(list(TargetModel))


# ─── Property Tests ───


class TestFormatterRegistryCompleteness:
    """Property 10: Formatter registry completeness.

    **Validates: Requirements 12.1**

    For any valid TargetModel enum value, the formatter registry should
    contain a registered formatter that can be dispatched to without error.
    """

    @given(target=target_model_st)
    @settings(max_examples=100)
    def test_every_target_model_has_registered_formatter(self, target: TargetModel) -> None:
        """Every TargetModel enum value has a corresponding entry in FORMATTERS."""
        assert target.value in FORMATTERS, (
            f"TargetModel.{target.name} ('{target.value}') has no registered formatter"
        )

    @given(target=target_model_st, analysis=board_analysis_st)
    @settings(max_examples=100)
    def test_registered_formatter_produces_dict_without_error(
        self, target: TargetModel, analysis: BoardAnalysis
    ) -> None:
        """Dispatching format() on any registered formatter returns a dict."""
        formatter = FORMATTERS[target.value]
        result = formatter.format(analysis, {})
        assert isinstance(result, dict), (
            f"Formatter for '{target.value}' returned {type(result).__name__}, expected dict"
        )
