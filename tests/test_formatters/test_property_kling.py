"""Property-based tests for the Kling AI video generation formatter.

Feature: setwall-mcp, Property 9: Kling prompt length and camera control bounds

**Validates: Requirements 10.1, 10.2**
"""

from __future__ import annotations

from datetime import UTC, datetime

from hypothesis import given, settings
from hypothesis import strategies as st

from setwall.formatters.kling import KlingFormatter
from setwall.models import (
    BoardAnalysis,
    ColorTemperature,
    SaturationLevel,
)

# ─── Strategies (reused board_analysis_st pattern) ───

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

CAMERA_CONTROL_KEYS = {"horizontal", "vertical", "pan", "tilt", "roll", "zoom"}


# ─── Property Tests ───


class TestKlingPromptLengthAndCameraControlBounds:
    """Property 9: Kling prompt length and camera control bounds.

    **Validates: Requirements 10.1, 10.2**

    For any BoardAnalysis input, the Kling formatter should produce a prompt
    of at most 2500 characters, and all camera_control values should be
    integers in the range [-10, 10].
    """

    @given(analysis=board_analysis_st)
    @settings(max_examples=200)
    def test_prompt_at_most_2500_chars(self, analysis: BoardAnalysis) -> None:
        """Prompt never exceeds 2500 characters for any input."""
        formatter = KlingFormatter()
        result = formatter.format(analysis, {})

        prompt = result["prompt"]
        assert len(prompt) <= 2500, (
            f"Prompt has {len(prompt)} chars, exceeds 2500 limit"
        )

    @given(analysis=board_analysis_st)
    @settings(max_examples=200)
    def test_camera_control_values_are_integers_in_range(self, analysis: BoardAnalysis) -> None:
        """All camera_control values are integers in [-10, 10]."""
        formatter = KlingFormatter()
        result = formatter.format(analysis, {})

        camera = result.get("camera_control")
        assert camera is not None, "camera_control should be present in output"

        for key, value in camera.items():
            assert isinstance(value, int), (
                f"camera_control[{key!r}] = {value!r} is not an int"
            )
            assert -10 <= value <= 10, (
                f"camera_control[{key!r}] = {value} is outside [-10, 10]"
            )

    @given(analysis=board_analysis_st)
    @settings(max_examples=200)
    def test_camera_control_has_all_required_keys(self, analysis: BoardAnalysis) -> None:
        """camera_control contains all six expected axes."""
        formatter = KlingFormatter()
        result = formatter.format(analysis, {})

        camera = result.get("camera_control")
        assert camera is not None, "camera_control should be present in output"
        assert set(camera.keys()) == CAMERA_CONTROL_KEYS, (
            f"camera_control keys {set(camera.keys())} != expected {CAMERA_CONTROL_KEYS}"
        )
