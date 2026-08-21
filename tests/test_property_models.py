"""Property-based tests for Pydantic data models.

Feature: setwall-mcp
"""

import json

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from setwall.models import (
    ColorTemperature,
    ImageAnalysis,
    SaturationLevel,
)

# ─── Strategies ───

# Hex color codes: # followed by exactly 6 hex digits
hex_color_st = st.from_regex(r"\A#[0-9A-Fa-f]{6}\Z", fullmatch=True)

# Color palette: 5-8 hex colors as specified in the model description
color_palette_st = st.lists(hex_color_st, min_size=5, max_size=8)

# Short descriptive text fields (mood, atmosphere, composition, style, lighting, era_aesthetic)
descriptive_text_st = st.text(
    alphabet=st.characters(whitelist_categories=("L", "N", "P", "Z")),
    min_size=1,
    max_size=100,
).filter(lambda s: s.strip())

# Lists of descriptive strings (subjects, textures, negative_descriptors)
descriptive_list_st = st.lists(descriptive_text_st, min_size=1, max_size=10)

# Enum strategies
color_temperature_st = st.sampled_from(list(ColorTemperature))
saturation_level_st = st.sampled_from(list(SaturationLevel))

# Full ImageAnalysis strategy
image_analysis_st = st.builds(
    ImageAnalysis,
    color_palette=color_palette_st,
    mood=descriptive_text_st,
    atmosphere=descriptive_text_st,
    composition=descriptive_text_st,
    subjects=descriptive_list_st,
    style=descriptive_text_st,
    textures=descriptive_list_st,
    lighting=descriptive_text_st,
    color_temperature=color_temperature_st,
    saturation_level=saturation_level_st,
    era_aesthetic=descriptive_text_st,
    negative_descriptors=descriptive_list_st,
)


# ─── Property Tests ───


class TestImageAnalysisRoundTrip:
    """Property 2: Vision analysis structured output round-trip.

    **Validates: Requirements 4.2**

    For any valid ImageAnalysis object, serializing it to JSON and parsing
    it back should produce an equivalent ImageAnalysis object with all
    fields preserved.
    """

    @given(analysis=image_analysis_st)
    @settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_json_round_trip_model_dump_json(self, analysis: ImageAnalysis) -> None:
        """Serializing via model_dump_json and parsing back preserves all fields."""
        json_str = analysis.model_dump_json()
        restored = ImageAnalysis.model_validate_json(json_str)
        assert restored == analysis

    @given(analysis=image_analysis_st)
    @settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_json_round_trip_via_dict(self, analysis: ImageAnalysis) -> None:
        """model_dump, json.dumps, json.loads and model_validate preserve every field."""
        data = analysis.model_dump()
        json_str = json.dumps(data)
        parsed = json.loads(json_str)
        restored = ImageAnalysis.model_validate(parsed)
        assert restored == analysis

    @given(analysis=image_analysis_st)
    @settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_all_fields_present_after_round_trip(self, analysis: ImageAnalysis) -> None:
        """Every field in the original is present and equal in the restored object."""
        json_str = analysis.model_dump_json()
        restored = ImageAnalysis.model_validate_json(json_str)

        for field_name in ImageAnalysis.model_fields:
            assert getattr(restored, field_name) == getattr(analysis, field_name), (
                f"Field '{field_name}' mismatch after round-trip"
            )
