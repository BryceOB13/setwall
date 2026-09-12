"""Integration tests for MCP server tool handlers via direct invocation.

Tests call the tool handler functions directly with a mocked MCP Context,
using a real in-memory SQLite database but mocked Playwright and Anthropic
clients. No real browser launches or API calls are made.
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest

from setwall.database import (
    init_db,
    upsert_board,
    upsert_board_analysis,
    upsert_pin,
    upsert_pin_analysis,
)
from setwall.models import (
    BoardAnalysis,
    ColorTemperature,
    ImageAnalysis,
    SaturationLevel,
)
from setwall.server import (
    format_for_model,
    get_board_analysis,
    list_boards,
)

# ─── Fixtures ───


@pytest.fixture
async def db(tmp_path):
    """Provide an initialized in-memory SQLite database."""
    db_path = str(tmp_path / "test_server.sqlite")
    conn = await init_db(db_path)
    yield conn
    await conn.close()


@pytest.fixture
def mock_ctx(db):
    """Build a mock MCP Context whose lifespan_context holds real db + mock browser/client."""
    ctx = MagicMock()
    ctx.request_context.lifespan_context = {
        "browser": MagicMock(),
        "db": db,
        "anthropic_client": MagicMock(),
    }
    return ctx


def _sample_board_analysis(
    board_url: str = "https://www.pinterest.com/user/board/",
) -> BoardAnalysis:
    """Create a minimal valid BoardAnalysis for testing."""
    return BoardAnalysis(
        board_url=board_url,
        board_title="Test Board",
        total_pins=3,
        analyzed_pins=3,
        failed_pins=0,
        dominant_colors=["#FF5733", "#33FF57"],
        primary_mood="serene",
        mood_distribution={"serene": 2, "dramatic": 1},
        primary_style="minimalist",
        style_descriptors=["minimalist", "editorial"],
        common_subjects=["landscape", "ocean"],
        composition_patterns=["rule of thirds"],
        texture_palette=["smooth", "matte"],
        overall_color_temperature=ColorTemperature.WARM,
        overall_saturation=SaturationLevel.NATURAL,
        era_aesthetics=["contemporary minimal"],
        aggregate_negative_descriptors=["not cluttered"],
        computed_at=datetime.now(UTC),
    )


def _sample_image_analysis() -> ImageAnalysis:
    """Create a minimal valid ImageAnalysis for testing."""
    return ImageAnalysis(
        color_palette=["#FF5733", "#33FF57", "#3357FF", "#FFFF00", "#FF00FF"],
        mood="serene",
        atmosphere="soft diffused natural light",
        composition="rule of thirds",
        subjects=["landscape", "ocean"],
        style="minimalist",
        textures=["smooth", "matte"],
        lighting="soft diffused natural",
        color_temperature=ColorTemperature.WARM,
        saturation_level=SaturationLevel.NATURAL,
        era_aesthetic="contemporary minimal",
        negative_descriptors=["not cluttered", "not high contrast"],
    )


# ─── list_boards tests ───


async def test_list_boards_empty_db(mock_ctx):
    """list_boards should return an empty list on a fresh database."""
    result = await list_boards(ctx=mock_ctx)

    assert result["count"] == 0
    assert result["boards"] == []


async def test_list_boards_with_boards(db, mock_ctx):
    """list_boards should return boards that exist in the database."""
    await upsert_board(db, "https://pinterest.com/u/board1/", "Board 1", 5, "2024-01-01T00:00:00Z")
    await upsert_board(db, "https://pinterest.com/u/board2/", "Board 2", 10, "2024-02-01T00:00:00Z")

    result = await list_boards(ctx=mock_ctx)

    assert result["count"] == 2
    urls = {b["board_url"] for b in result["boards"]}
    assert "https://pinterest.com/u/board1/" in urls
    assert "https://pinterest.com/u/board2/" in urls


# ─── get_board_analysis tests ───


async def test_get_board_analysis_not_found(mock_ctx):
    """get_board_analysis should return error for a non-existent board."""
    result = await get_board_analysis(
        board_url="https://www.pinterest.com/nobody/nothing/",
        ctx=mock_ctx,
    )

    assert result["error"] is True
    assert result["error_type"] == "NotFound"


async def test_get_board_analysis_not_analyzed(db, mock_ctx):
    """get_board_analysis should return error when board exists but has no analysis."""
    await upsert_board(db, "https://pinterest.com/u/board/", "Board", 5, "2024-01-01T00:00:00Z")

    result = await get_board_analysis(
        board_url="https://pinterest.com/u/board/",
        ctx=mock_ctx,
    )

    assert result["error"] is True
    assert result["error_type"] == "NotAnalyzed"


async def test_get_board_analysis_success(db, mock_ctx):
    """get_board_analysis should return the analysis when it exists."""
    board_url = "https://pinterest.com/u/board/"
    board_id = await upsert_board(db, board_url, "Board", 3, "2024-01-01T00:00:00Z")

    analysis = _sample_board_analysis(board_url)
    await upsert_board_analysis(
        db, board_id, analysis.model_dump_json(), analysis.computed_at.isoformat()
    )

    result = await get_board_analysis(board_url=board_url, ctx=mock_ctx)

    assert "error" not in result
    assert result["board_analysis"]["board_url"] == board_url
    assert result["board_analysis"]["primary_mood"] == "serene"


# ─── format_for_model tests ───


async def test_format_for_model_invalid_target(mock_ctx):
    """format_for_model should return error for an invalid target_model."""
    result = await format_for_model(
        board_url="https://pinterest.com/u/board/",
        target_model="invalid_model",
        ctx=mock_ctx,
    )

    assert result["error"] is True
    assert result["error_type"] == "InvalidModel"
    assert "valid_models" in result


async def test_format_for_model_board_not_found(mock_ctx):
    """format_for_model should return error when the board doesn't exist."""
    result = await format_for_model(
        board_url="https://pinterest.com/u/nonexistent/",
        target_model="runway",
        ctx=mock_ctx,
    )

    assert result["error"] is True
    assert result["error_type"] == "NotFound"


async def test_format_for_model_not_analyzed(db, mock_ctx):
    """format_for_model should return error when board exists but has no analysis."""
    board_url = "https://pinterest.com/u/board/"
    await upsert_board(db, board_url, "Board", 5, "2024-01-01T00:00:00Z")

    result = await format_for_model(
        board_url=board_url,
        target_model="runway",
        ctx=mock_ctx,
    )

    assert result["error"] is True
    assert result["error_type"] == "NotAnalyzed"


@pytest.mark.parametrize(
    "target", ["runway", "midjourney", "comfyui", "openai", "kling", "chatgpt"]
)
async def test_format_for_model_dispatches_correctly(db, mock_ctx, target):
    """format_for_model should dispatch to the correct formatter for each target."""
    board_url = "https://pinterest.com/u/board/"
    board_id = await upsert_board(db, board_url, "Board", 3, "2024-01-01T00:00:00Z")

    analysis = _sample_board_analysis(board_url)
    await upsert_board_analysis(
        db, board_id, analysis.model_dump_json(), analysis.computed_at.isoformat()
    )

    result = await format_for_model(
        board_url=board_url,
        target_model=target,
        ctx=mock_ctx,
    )

    # Should not be an error response
    assert result.get("error") is not True, f"Formatter '{target}' returned error: {result}"


# ─── Helper to seed a board with pins and analyses ───


async def _seed_board_with_analyses(
    db,
    board_url: str = "https://pinterest.com/u/board/",
) -> int:
    """Insert a board, pins, and pin analyses into the database.

    Returns:
        The board_id.
    """
    board_id = await upsert_board(db, board_url, "Seeded Board", 2, "2024-01-01T00:00:00Z")

    analysis = _sample_image_analysis()

    for i in range(1, 3):
        pin_id = await upsert_pin(
            db,
            board_id=board_id,
            pin_url=f"https://pinterest.com/pin/{i}/",
            title=f"Pin {i}",
            description=f"Description {i}",
            image_url=f"https://i.pinimg.com/originals/img{i}.jpg",
        )
        await upsert_pin_analysis(
            db,
            pin_id=pin_id,
            analysis_json=analysis.model_dump_json(),
            mood=analysis.mood,
            style=analysis.style,
            color_temperature=analysis.color_temperature.value,
            composition=analysis.composition,
            saturation_level=analysis.saturation_level.value,
            era_aesthetic=analysis.era_aesthetic,
            status="success",
            model_used="claude-sonnet-4-20250514",
            analyzed_at="2024-01-01T00:00:00Z",
        )

    ba = _sample_board_analysis(board_url)
    await upsert_board_analysis(db, board_id, ba.model_dump_json(), ba.computed_at.isoformat())

    return board_id


# ─── list_boards with analysis status ───


async def test_list_boards_shows_analysis_status(db, mock_ctx):
    """list_boards should reflect whether a board has been analyzed."""
    # Board without analysis
    await upsert_board(db, "https://pinterest.com/u/raw/", "Raw", 5, "2024-01-01T00:00:00Z")

    # Board with analysis
    await _seed_board_with_analyses(db, "https://pinterest.com/u/analyzed/")

    result = await list_boards(ctx=mock_ctx)

    assert result["count"] == 2
    by_url = {b["board_url"]: b for b in result["boards"]}

    raw = by_url["https://pinterest.com/u/raw/"]
    assert raw["has_board_analysis"] is False

    analyzed = by_url["https://pinterest.com/u/analyzed/"]
    assert analyzed["has_board_analysis"] is True


# ─── format_for_model with options passthrough ───


async def test_format_for_model_runway_with_options(db, mock_ctx):
    """format_for_model should pass options through to the Runway formatter."""
    board_url = "https://pinterest.com/u/board/"
    board_id = await upsert_board(db, board_url, "Board", 3, "2024-01-01T00:00:00Z")
    analysis = _sample_board_analysis(board_url)
    await upsert_board_analysis(
        db, board_id, analysis.model_dump_json(), analysis.computed_at.isoformat()
    )

    result = await format_for_model(
        board_url=board_url,
        target_model="runway",
        options={"duration": 8, "model": "gen4.5"},
        ctx=mock_ctx,
    )

    assert result.get("error") is not True
    assert result["duration"] == 8
    assert result["model"] == "gen4.5"


async def test_format_for_model_midjourney_output_structure(db, mock_ctx):
    """format_for_model for midjourney should return prompt_string and parameters."""
    board_url = "https://pinterest.com/u/board/"
    board_id = await upsert_board(db, board_url, "Board", 3, "2024-01-01T00:00:00Z")
    analysis = _sample_board_analysis(board_url)
    await upsert_board_analysis(
        db, board_id, analysis.model_dump_json(), analysis.computed_at.isoformat()
    )

    result = await format_for_model(
        board_url=board_url,
        target_model="midjourney",
        ctx=mock_ctx,
    )

    assert result.get("error") is not True
    assert "prompt_string" in result
    assert "parameters" in result
    assert "--v 7" in result["prompt_string"]


async def test_format_for_model_chatgpt_output_structure(db, mock_ctx):
    """format_for_model for chatgpt should return conversational prompt and tools config."""
    board_url = "https://pinterest.com/u/board/"
    board_id = await upsert_board(db, board_url, "Board", 3, "2024-01-01T00:00:00Z")
    analysis = _sample_board_analysis(board_url)
    await upsert_board_analysis(
        db, board_id, analysis.model_dump_json(), analysis.computed_at.isoformat()
    )

    result = await format_for_model(
        board_url=board_url,
        target_model="chatgpt",
        ctx=mock_ctx,
    )

    assert result.get("error") is not True
    assert "input_prompt" in result
    assert "tools_config" in result
    assert "standalone_prompt" in result
    assert result["model"] == "gpt-4.1"


# ─── get_board_analysis round-trip fidelity ───


async def test_get_board_analysis_preserves_all_fields(db, mock_ctx):
    """get_board_analysis should return all fields from the stored analysis."""
    board_url = "https://pinterest.com/u/board/"
    board_id = await upsert_board(db, board_url, "Board", 3, "2024-01-01T00:00:00Z")
    analysis = _sample_board_analysis(board_url)
    await upsert_board_analysis(
        db, board_id, analysis.model_dump_json(), analysis.computed_at.isoformat()
    )

    result = await get_board_analysis(board_url=board_url, ctx=mock_ctx)

    ba = result["board_analysis"]
    assert ba["dominant_colors"] == ["#FF5733", "#33FF57"]
    assert ba["primary_mood"] == "serene"
    assert ba["primary_style"] == "minimalist"
    assert ba["common_subjects"] == ["landscape", "ocean"]
    assert ba["overall_color_temperature"] == "warm"
    assert ba["overall_saturation"] == "natural"
    assert ba["era_aesthetics"] == ["contemporary minimal"]
    assert ba["aggregate_negative_descriptors"] == ["not cluttered"]


# ─── format_for_model warnings for partial analysis ───


async def test_format_for_model_includes_warnings_for_failed_pins(db, mock_ctx):
    """format_for_model should include warnings when some pins failed analysis."""
    board_url = "https://pinterest.com/u/partial/"
    board_id = await upsert_board(db, board_url, "Partial", 5, "2024-01-01T00:00:00Z")

    analysis = _sample_board_analysis(board_url)
    # Simulate partial analysis: 3 analyzed out of 5, 2 failed
    analysis_with_failures = analysis.model_copy(update={"failed_pins": 2, "analyzed_pins": 3})
    await upsert_board_analysis(
        db, board_id,
        analysis_with_failures.model_dump_json(),
        analysis_with_failures.computed_at.isoformat(),
    )

    result = await format_for_model(
        board_url=board_url,
        target_model="runway",
        ctx=mock_ctx,
    )

    assert result.get("error") is not True
    assert "warnings" in result
    assert any("failed" in w.lower() for w in result["warnings"])
