"""Tests for error handling scenarios.

Validates the custom exception hierarchy, structured error responses from
server tool handlers, and graceful degradation for invalid inputs and
missing data.

Requirements: 13 (Error Handling and Resilience)
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from setwall.database import init_db, upsert_board
from setwall.exceptions import (
    DatabaseError,
    FormatterError,
    ScraperError,
    SetwallError,
    VisionAnalysisError,
)
from setwall.server import (
    _error_response,
    format_for_model,
    get_board_analysis,
)

# ─── Exception Hierarchy ───


class TestExceptionHierarchy:
    """Verify all custom exceptions inherit from SetwallError."""

    @pytest.mark.parametrize(
        "exc_cls",
        [ScraperError, VisionAnalysisError, FormatterError, DatabaseError],
    )
    def test_subclass_of_base(self, exc_cls: type[Exception]) -> None:
        assert issubclass(exc_cls, SetwallError)

    @pytest.mark.parametrize(
        "exc_cls",
        [ScraperError, VisionAnalysisError, FormatterError, DatabaseError],
    )
    def test_catchable_by_base(self, exc_cls: type[Exception]) -> None:
        with pytest.raises(SetwallError):
            raise exc_cls("test error")

    def test_base_is_exception(self) -> None:
        assert issubclass(SetwallError, Exception)


# ─── Structured Error Response ───


class TestErrorResponse:
    """Verify _error_response builds correct structured dicts."""

    def test_basic_error_response(self) -> None:
        resp = _error_response(ScraperError("bot detected"))
        assert resp["error"] is True
        assert resp["error_type"] == "ScraperError"
        assert resp["message"] == "bot detected"
        assert "remediation" in resp

    def test_error_response_with_partial_results(self) -> None:
        partial = {"pins": [{"url": "https://pin.it/abc"}]}
        resp = _error_response(DatabaseError("locked"), partial_results=partial)
        assert resp["partial_results"] == partial

    def test_error_response_with_warnings(self) -> None:
        resp = _error_response(
            VisionAnalysisError("timeout"),
            warnings=["3 pins failed"],
        )
        assert resp["warnings"] == ["3 pins failed"]

    def test_unknown_exception_gets_fallback_remediation(self) -> None:
        resp = _error_response(RuntimeError("unexpected"))
        assert resp["error"] is True
        assert resp["error_type"] == "RuntimeError"
        assert "remediation" in resp


# ─── Server Tool Error Scenarios ───


@pytest.fixture
async def db(tmp_path):
    """Provide an initialized SQLite database for testing."""
    conn = await init_db(str(tmp_path / "test_errors.sqlite"))
    yield conn
    await conn.close()


@pytest.fixture
def mock_ctx(db):
    """Build a mock MCP Context with a real db."""
    ctx = MagicMock()
    ctx.request_context.lifespan_context = {
        "browser": MagicMock(),
        "db": db,
        "anthropic_client": MagicMock(),
    }
    return ctx


class TestFormatForModelErrors:
    """Error scenarios for the format_for_model tool."""

    async def test_invalid_target_model(self, mock_ctx) -> None:
        result = await format_for_model(
            board_url="https://pinterest.com/u/board/",
            target_model="dalle_99",
            ctx=mock_ctx,
        )
        assert result["error"] is True
        assert result["error_type"] == "InvalidModel"
        assert "valid_models" in result

    async def test_board_not_found(self, mock_ctx) -> None:
        result = await format_for_model(
            board_url="https://pinterest.com/nobody/nothing/",
            target_model="runway",
            ctx=mock_ctx,
        )
        assert result["error"] is True
        assert result["error_type"] == "NotFound"

    async def test_board_not_analyzed(self, db, mock_ctx) -> None:
        url = "https://pinterest.com/u/unanalyzed/"
        await upsert_board(db, url, "Unanalyzed", 5, "2024-01-01T00:00:00Z")

        result = await format_for_model(
            board_url=url,
            target_model="midjourney",
            ctx=mock_ctx,
        )
        assert result["error"] is True
        assert result["error_type"] == "NotAnalyzed"


class TestGetBoardAnalysisErrors:
    """Error scenarios for the get_board_analysis tool."""

    async def test_nonexistent_board(self, mock_ctx) -> None:
        result = await get_board_analysis(
            board_url="https://pinterest.com/ghost/board/",
            ctx=mock_ctx,
        )
        assert result["error"] is True
        assert result["error_type"] == "NotFound"
        assert "remediation" in result

    async def test_board_exists_but_no_analysis(self, db, mock_ctx) -> None:
        url = "https://pinterest.com/u/pending/"
        await upsert_board(db, url, "Pending", 3, "2024-01-01T00:00:00Z")

        result = await get_board_analysis(board_url=url, ctx=mock_ctx)
        assert result["error"] is True
        assert result["error_type"] == "NotAnalyzed"
        assert "analyze_board" in result["remediation"]


class TestVisionAnalysisErrorScenarios:
    """Verify VisionAnalysisError carries context correctly."""

    def test_missing_image_error(self) -> None:
        exc = VisionAnalysisError("Image file not found: /tmp/missing.jpg")
        resp = _error_response(exc)
        assert resp["error_type"] == "VisionAnalysisError"
        assert "missing.jpg" in resp["message"]

    def test_api_timeout_error(self) -> None:
        exc = VisionAnalysisError("Claude API request timed out after 30s")
        resp = _error_response(exc)
        assert resp["error_type"] == "VisionAnalysisError"
        assert "timed out" in resp["message"]
