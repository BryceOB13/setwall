"""Unit tests for the Claude Vision integration module.

Tests use mocked Anthropic API responses — no real API calls are made.
"""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from setwall.exceptions import VisionAnalysisError
from setwall.models import (
    AnalysisStatus,
    BoardAnalysis,
    ColorTemperature,
    ImageAnalysis,
    Pin,
    PinAnalysis,
    SaturationLevel,
)
from setwall.vision import (
    analyze_board_images,
    analyze_image,
    compute_board_analysis,
)

# ─── Fixtures ───

SAMPLE_ANALYSIS_JSON = """{
    "color_palette": ["#FF5733", "#C70039", "#900C3F", "#581845", "#FFC300"],
    "mood": "dramatic",
    "atmosphere": "moody golden hour with deep shadows",
    "composition": "rule of thirds",
    "subjects": ["mountain", "lake", "sunset"],
    "style": "landscape photography",
    "textures": ["rough stone", "smooth water"],
    "lighting": "dramatic rim light",
    "color_temperature": "warm",
    "saturation_level": "vibrant",
    "era_aesthetic": "contemporary nature",
    "negative_descriptors": ["not urban", "not cluttered", "not desaturated"]
}"""


def _make_mock_response(text: str) -> SimpleNamespace:
    """Build a mock Anthropic messages.create response."""
    content_block = SimpleNamespace(text=text)
    return SimpleNamespace(content=[content_block])


def _make_pin(index: int = 0, *, local_path: str | None = "/tmp/img.jpg") -> Pin:
    """Create a test Pin with sensible defaults."""
    return Pin(
        pin_url=f"https://www.pinterest.com/pin/{index}/",
        title=f"Pin {index}",
        image_url=f"https://i.pinimg.com/originals/img{index}.jpg",
        local_image_path=local_path,
    )


def _make_image_analysis(**overrides: object) -> ImageAnalysis:
    """Create a test ImageAnalysis with sensible defaults."""
    defaults: dict[str, object] = {
        "color_palette": ["#FF5733", "#C70039", "#900C3F", "#581845", "#FFC300"],
        "mood": "dramatic",
        "atmosphere": "moody golden hour",
        "composition": "rule of thirds",
        "subjects": ["mountain", "lake"],
        "style": "landscape photography",
        "textures": ["rough stone", "smooth water"],
        "lighting": "dramatic rim light",
        "color_temperature": ColorTemperature.WARM,
        "saturation_level": SaturationLevel.VIBRANT,
        "era_aesthetic": "contemporary nature",
        "negative_descriptors": ["not urban", "not cluttered"],
    }
    defaults.update(overrides)
    return ImageAnalysis(**defaults)  # type: ignore[arg-type]


def _make_pin_analysis(
    index: int = 0,
    *,
    status: AnalysisStatus = AnalysisStatus.SUCCESS,
    analysis: ImageAnalysis | None = None,
) -> PinAnalysis:
    """Create a test PinAnalysis."""
    if analysis is None and status == AnalysisStatus.SUCCESS:
        analysis = _make_image_analysis()
    return PinAnalysis(
        pin=_make_pin(index),
        analysis=analysis,
        status=status,
        analyzed_at=datetime.now(UTC) if status == AnalysisStatus.SUCCESS else None,
        model_used="claude-sonnet-4-20250514" if status == AnalysisStatus.SUCCESS else None,
    )


# ─── analyze_image tests ───


class TestAnalyzeImage:
    """Tests for analyze_image with mocked Anthropic client."""

    async def test_analyze_image_success(self, tmp_path: object) -> None:
        """Valid API response is parsed into an ImageAnalysis model."""
        import pathlib

        img_file = pathlib.Path(str(tmp_path)) / "test.jpg"
        img_file.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)

        client = AsyncMock()
        client.messages.create = AsyncMock(
            return_value=_make_mock_response(SAMPLE_ANALYSIS_JSON)
        )

        result = await analyze_image(str(img_file), client)

        assert isinstance(result, ImageAnalysis)
        assert result.mood == "dramatic"
        assert result.color_temperature == ColorTemperature.WARM
        assert result.saturation_level == SaturationLevel.VIBRANT
        assert len(result.color_palette) == 5
        assert "mountain" in result.subjects
        client.messages.create.assert_awaited_once()

    async def test_analyze_image_strips_markdown_fencing(self, tmp_path: object) -> None:
        """Response wrapped in markdown code fences is still parsed correctly."""
        import pathlib

        img_file = pathlib.Path(str(tmp_path)) / "test.jpg"
        img_file.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)

        fenced = f"```json\n{SAMPLE_ANALYSIS_JSON}\n```"
        client = AsyncMock()
        client.messages.create = AsyncMock(return_value=_make_mock_response(fenced))

        result = await analyze_image(str(img_file), client)

        assert isinstance(result, ImageAnalysis)
        assert result.mood == "dramatic"

    async def test_analyze_image_file_not_found(self) -> None:
        """Missing image file raises VisionAnalysisError."""
        client = AsyncMock()

        with pytest.raises(VisionAnalysisError, match="Image not found"):
            await analyze_image("/nonexistent/path.jpg", client)

    async def test_analyze_image_api_failure(self, tmp_path: object) -> None:
        """API exception is wrapped in VisionAnalysisError."""
        import pathlib

        img_file = pathlib.Path(str(tmp_path)) / "test.jpg"
        img_file.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)

        client = AsyncMock()
        client.messages.create = AsyncMock(side_effect=RuntimeError("API rate limited"))

        with pytest.raises(VisionAnalysisError, match="API call failed"):
            await analyze_image(str(img_file), client)

    async def test_analyze_image_invalid_json_response(self, tmp_path: object) -> None:
        """Malformed JSON response raises VisionAnalysisError."""
        import pathlib

        img_file = pathlib.Path(str(tmp_path)) / "test.jpg"
        img_file.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)

        client = AsyncMock()
        client.messages.create = AsyncMock(
            return_value=_make_mock_response("not valid json {{{")
        )

        with pytest.raises(VisionAnalysisError, match="Failed to parse"):
            await analyze_image(str(img_file), client)


# ─── analyze_board_images tests ───


class TestAnalyzeBoardImages:
    """Tests for analyze_board_images with mocked API."""

    @patch("setwall.vision.analyze_image")
    async def test_analyze_board_images_all_succeed(
        self, mock_analyze: AsyncMock
    ) -> None:
        """All pins analyzed successfully returns SUCCESS statuses."""
        mock_analyze.return_value = _make_image_analysis()
        pins = [_make_pin(i) for i in range(3)]

        results = await analyze_board_images(pins, AsyncMock())

        assert len(results) == 3
        assert all(r.status == AnalysisStatus.SUCCESS for r in results)
        assert all(r.analysis is not None for r in results)

    @patch("setwall.vision.analyze_image")
    async def test_analyze_board_images_partial_failure(
        self, mock_analyze: AsyncMock
    ) -> None:
        """One failing pin doesn't block the others."""

        async def side_effect(path: str, client: object) -> ImageAnalysis:
            # Fail for pin 0's image path, succeed for pin 1
            if "img0" in path:
                raise VisionAnalysisError("API error")
            return _make_image_analysis()

        mock_analyze.side_effect = side_effect
        pins = [
            _make_pin(0, local_path="/tmp/img0.jpg"),
            _make_pin(1, local_path="/tmp/img1.jpg"),
        ]

        results = await analyze_board_images(pins, AsyncMock())

        assert len(results) == 2
        failed = [r for r in results if r.status == AnalysisStatus.FAILED]
        succeeded = [r for r in results if r.status == AnalysisStatus.SUCCESS]
        assert len(failed) == 1
        assert len(succeeded) == 1

    async def test_analyze_board_images_no_local_path(self) -> None:
        """Pin without local_image_path is marked FAILED immediately."""
        pins = [_make_pin(0, local_path=None)]

        results = await analyze_board_images(pins, AsyncMock())

        assert len(results) == 1
        assert results[0].status == AnalysisStatus.FAILED
        assert "No local image path" in (results[0].error_message or "")

    async def test_analyze_board_images_empty_list(self) -> None:
        """Empty pin list returns empty results."""
        results = await analyze_board_images([], AsyncMock())
        assert results == []


# ─── compute_board_analysis tests ───


class TestComputeBoardAnalysis:
    """Tests for compute_board_analysis aggregation logic."""

    def test_basic_aggregation(self) -> None:
        """Aggregates colors, moods, subjects from multiple pins."""
        pa1 = _make_pin_analysis(0, analysis=_make_image_analysis(
            mood="dramatic",
            subjects=["mountain", "lake"],
            color_palette=["#FF5733", "#C70039"],
        ))
        pa2 = _make_pin_analysis(1, analysis=_make_image_analysis(
            mood="serene",
            subjects=["lake", "forest"],
            color_palette=["#C70039", "#00FF00"],
        ))

        result = compute_board_analysis(
            "https://pinterest.com/user/board/",
            "Test Board",
            [pa1, pa2],
        )

        assert isinstance(result, BoardAnalysis)
        assert result.total_pins == 2
        assert result.analyzed_pins == 2
        assert result.failed_pins == 0
        # "lake" appears in both pins → should be in common_subjects
        assert "lake" in result.common_subjects
        # #C70039 appears in both → should be first in dominant_colors
        assert "#C70039" in result.dominant_colors
        # Mood distribution should have both moods
        assert result.mood_distribution["dramatic"] == 1
        assert result.mood_distribution["serene"] == 1

    def test_failed_pins_excluded_from_aggregation(self) -> None:
        """Failed pin analyses are counted but not included in aggregation."""
        pa_ok = _make_pin_analysis(0)
        pa_fail = _make_pin_analysis(1, status=AnalysisStatus.FAILED)

        result = compute_board_analysis(
            "https://pinterest.com/user/board/",
            None,
            [pa_ok, pa_fail],
        )

        assert result.total_pins == 2
        assert result.analyzed_pins == 1
        assert result.failed_pins == 1

    def test_empty_pin_analyses(self) -> None:
        """Empty input produces a valid BoardAnalysis with zero counts."""
        result = compute_board_analysis(
            "https://pinterest.com/user/board/",
            None,
            [],
        )

        assert result.total_pins == 0
        assert result.analyzed_pins == 0
        assert result.dominant_colors == []
        assert result.primary_mood == ""

    def test_dominant_colors_top_10(self) -> None:
        """Only top 10 colors by frequency are kept."""
        # Create analyses with 12 unique colors each appearing once,
        # plus 2 colors appearing twice
        analyses = []
        for i in range(3):
            colors = [f"#{i:02x}{j:02x}00" for j in range(5)]
            analyses.append(_make_pin_analysis(i, analysis=_make_image_analysis(
                color_palette=colors,
            )))

        result = compute_board_analysis(
            "https://pinterest.com/user/board/",
            None,
            analyses,
        )

        assert len(result.dominant_colors) <= 10

    def test_style_descriptors_unique(self) -> None:
        """Style descriptors are deduplicated."""
        pa1 = _make_pin_analysis(0, analysis=_make_image_analysis(style="minimalist"))
        pa2 = _make_pin_analysis(1, analysis=_make_image_analysis(style="minimalist"))
        pa3 = _make_pin_analysis(2, analysis=_make_image_analysis(style="brutalist"))

        result = compute_board_analysis(
            "https://pinterest.com/user/board/",
            None,
            [pa1, pa2, pa3],
        )

        assert result.style_descriptors == ["minimalist", "brutalist"]
        assert result.primary_style == "minimalist"
