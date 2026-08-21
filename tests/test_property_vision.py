"""Property-based tests for Claude Vision board aggregation.

Feature: setwall-mcp, Property 3: Board aggregation preserves pin data
"""

from datetime import UTC, datetime

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from setwall.models import (
    AnalysisStatus,
    ColorTemperature,
    ImageAnalysis,
    Pin,
    PinAnalysis,
    SaturationLevel,
)
from setwall.vision import compute_board_analysis

# ─── Strategies ───

hex_color_st = st.from_regex(r"\A#[0-9A-Fa-f]{6}\Z", fullmatch=True)

color_palette_st = st.lists(hex_color_st, min_size=5, max_size=8)

descriptive_text_st = st.text(
    alphabet=st.characters(whitelist_categories=("L", "N", "P", "Z")),
    min_size=1,
    max_size=50,
).filter(lambda s: s.strip())

descriptive_list_st = st.lists(descriptive_text_st, min_size=1, max_size=5)

color_temperature_st = st.sampled_from(list(ColorTemperature))
saturation_level_st = st.sampled_from(list(SaturationLevel))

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

pin_st = st.builds(
    Pin,
    pin_url=st.from_regex(r"\Ahttps://www\.pinterest\.com/pin/[0-9]{6,18}/\Z", fullmatch=True),
    title=st.none() | descriptive_text_st,
    description=st.none() | descriptive_text_st,
    image_url=st.from_regex(
        r"\Ahttps://i\.pinimg\.com/originals/[a-f0-9]{2}/[a-f0-9]{2}/img\.jpg\Z",
        fullmatch=True,
    ),
)


def _successful_pin_analysis_st() -> st.SearchStrategy[PinAnalysis]:
    """Strategy for a PinAnalysis with SUCCESS status and valid ImageAnalysis."""
    return st.builds(
        PinAnalysis,
        pin=pin_st,
        analysis=image_analysis_st,
        status=st.just(AnalysisStatus.SUCCESS),
        error_message=st.none(),
        analyzed_at=st.just(datetime.now(UTC)),
        model_used=st.just("claude-sonnet-4-20250514"),
    )


def _failed_pin_analysis_st() -> st.SearchStrategy[PinAnalysis]:
    """Strategy for a PinAnalysis with FAILED status (no analysis data)."""
    return st.builds(
        PinAnalysis,
        pin=pin_st,
        analysis=st.none(),
        status=st.just(AnalysisStatus.FAILED),
        error_message=st.just("API error"),
        analyzed_at=st.none(),
        model_used=st.none(),
    )


# At least 2 successful pins so common_subjects filtering (count > 1) can produce results
pin_analyses_st = st.lists(
    st.one_of(_successful_pin_analysis_st(), _failed_pin_analysis_st()),
    min_size=1,
    max_size=15,
).filter(lambda pas: any(pa.status == AnalysisStatus.SUCCESS for pa in pas))


# ─── Property Tests ───


class TestBoardAggregationSubsetInvariant:
    """Property 3: Board aggregation preserves pin data.

    **Validates: Requirements 4.5**

    For any set of PinAnalysis results, the computed BoardAnalysis
    dominant_colors should be a subset of the union of all individual pin
    color_palettes, and common_subjects should be a subset of the union of
    all individual pin subjects.
    """

    @given(pin_analyses=pin_analyses_st)
    @settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_dominant_colors_subset_of_pin_palettes(
        self, pin_analyses: list[PinAnalysis]
    ) -> None:
        """Every dominant color in the board analysis came from some pin's color_palette."""
        board = compute_board_analysis(
            board_url="https://www.pinterest.com/test/board/",
            board_title="Test Board",
            pin_analyses=pin_analyses,
        )

        all_pin_colors: set[str] = set()
        for pa in pin_analyses:
            if pa.status == AnalysisStatus.SUCCESS and pa.analysis:
                all_pin_colors.update(pa.analysis.color_palette)

        dominant_set = set(board.dominant_colors)
        assert dominant_set.issubset(all_pin_colors), (
            f"dominant_colors has colors not in any pin palette: "
            f"{dominant_set - all_pin_colors}"
        )

    @given(pin_analyses=pin_analyses_st)
    @settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_common_subjects_subset_of_pin_subjects(
        self, pin_analyses: list[PinAnalysis]
    ) -> None:
        """Every common subject in the board analysis came from some pin's subjects list."""
        board = compute_board_analysis(
            board_url="https://www.pinterest.com/test/board/",
            board_title="Test Board",
            pin_analyses=pin_analyses,
        )

        all_pin_subjects: set[str] = set()
        for pa in pin_analyses:
            if pa.status == AnalysisStatus.SUCCESS and pa.analysis:
                all_pin_subjects.update(pa.analysis.subjects)

        common_set = set(board.common_subjects)
        assert common_set.issubset(all_pin_subjects), (
            f"common_subjects has subjects not in any pin: "
            f"{common_set - all_pin_subjects}"
        )

    @given(pin_analyses=pin_analyses_st)
    @settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_common_subjects_appear_in_multiple_pins(
        self, pin_analyses: list[PinAnalysis]
    ) -> None:
        """Every common subject appears in more than one pin's subjects list."""
        board = compute_board_analysis(
            board_url="https://www.pinterest.com/test/board/",
            board_title="Test Board",
            pin_analyses=pin_analyses,
        )

        from collections import Counter

        subject_counter: Counter[str] = Counter()
        for pa in pin_analyses:
            if pa.status == AnalysisStatus.SUCCESS and pa.analysis:
                subject_counter.update(pa.analysis.subjects)

        for subject in board.common_subjects:
            assert subject_counter[subject] > 1, (
                f"common_subject '{subject}' only appears {subject_counter[subject]} time(s)"
            )
