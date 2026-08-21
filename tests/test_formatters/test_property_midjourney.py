"""Property-based tests for the Midjourney prompt string builder.

Feature: setwall-mcp, Property 6: Midjourney prompt structure

**Validates: Requirements 7.1, 7.3**
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

from hypothesis import given, settings
from hypothesis import strategies as st

from setwall.formatters.midjourney import MidjourneyFormatter
from setwall.models import (
    BoardAnalysis,
    ColorTemperature,
    SaturationLevel,
)

# ─── Strategies (reused pattern from test_property_runway.py) ───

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


# ─── Property Tests ───


class TestMidjourneyPromptStructure:
    """Property 6: Midjourney prompt structure.

    **Validates: Requirements 7.1, 7.3**

    For any BoardAnalysis input, the Midjourney formatter should produce a
    prompt string that ends with ``--v 7`` and contains ``--ar``, ``--s``,
    ``--chaos``, and ``--no`` parameters with values within their valid
    ranges (s: 0-1000, chaos: 0-100).
    """

    @given(analysis=board_analysis_st)
    @settings(max_examples=200)
    def test_prompt_ends_with_version_7(self, analysis: BoardAnalysis) -> None:
        """Prompt string always ends with --v 7."""
        formatter = MidjourneyFormatter()
        result = formatter.format(analysis, {})
        assert result["prompt_string"].rstrip().endswith("--v 7"), (
            f"Prompt does not end with --v 7: {result['prompt_string']!r}"
        )

    @given(analysis=board_analysis_st)
    @settings(max_examples=200)
    def test_prompt_contains_required_parameters(self, analysis: BoardAnalysis) -> None:
        """Prompt string contains --ar, --s, --chaos, and --no flags."""
        formatter = MidjourneyFormatter()
        result = formatter.format(analysis, {})
        prompt = result["prompt_string"]

        assert "--ar " in prompt, f"Missing --ar in: {prompt!r}"
        assert "--s " in prompt, f"Missing --s in: {prompt!r}"
        assert "--chaos " in prompt, f"Missing --chaos in: {prompt!r}"
        assert "--no " in prompt, f"Missing --no in: {prompt!r}"

    @given(analysis=board_analysis_st)
    @settings(max_examples=200)
    def test_stylize_value_in_range(self, analysis: BoardAnalysis) -> None:
        """--s value is always between 0 and 1000 inclusive."""
        formatter = MidjourneyFormatter()
        result = formatter.format(analysis, {})

        s_value = result["parameters"]["s"]
        assert isinstance(s_value, int), f"--s value is not int: {s_value!r}"
        assert 0 <= s_value <= 1000, f"--s value {s_value} out of range [0, 1000]"

    @given(analysis=board_analysis_st)
    @settings(max_examples=200)
    def test_chaos_value_in_range(self, analysis: BoardAnalysis) -> None:
        """--chaos value is always between 0 and 100 inclusive."""
        formatter = MidjourneyFormatter()
        result = formatter.format(analysis, {})

        chaos_value = result["parameters"]["chaos"]
        assert isinstance(chaos_value, int), f"--chaos value is not int: {chaos_value!r}"
        assert 0 <= chaos_value <= 100, f"--chaos value {chaos_value} out of range [0, 100]"

    @given(analysis=board_analysis_st)
    @settings(max_examples=200)
    def test_prompt_string_matches_structured_parameters(self, analysis: BoardAnalysis) -> None:
        """Parameter values in the prompt string match the structured dict."""
        formatter = MidjourneyFormatter()
        result = formatter.format(analysis, {})
        prompt = result["prompt_string"]
        params = result["parameters"]

        # Extract --s value from prompt string
        s_match = re.search(r"--s (\d+)", prompt)
        assert s_match is not None, f"Could not parse --s from prompt: {prompt!r}"
        assert int(s_match.group(1)) == params["s"]

        # Extract --chaos value from prompt string
        chaos_match = re.search(r"--chaos (\d+)", prompt)
        assert chaos_match is not None, f"Could not parse --chaos from prompt: {prompt!r}"
        assert int(chaos_match.group(1)) == params["chaos"]
