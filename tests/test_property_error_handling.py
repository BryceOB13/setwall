"""Property-based tests for error handling resilience.

Feature: setwall-mcp, Property 11: Error handling never crashes the server

**Validates: Requirements 1.5, 13.1**

For any tool invocation with invalid or malformed input, the system should
return a structured error response containing error type and description,
and the server process should remain running.
"""

from __future__ import annotations

from datetime import UTC
from unittest.mock import MagicMock

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from setwall.database import init_db, upsert_board, upsert_board_analysis
from setwall.exceptions import (
    DatabaseError,
    FormatterError,
    ScraperError,
    SetwallError,
    VisionAnalysisError,
)
from setwall.models import BoardAnalysis, ColorTemperature, SaturationLevel
from setwall.server import (
    _error_response,
    format_for_model,
    get_board_analysis,
)

# ─── Strategies ───

# Arbitrary strings for target_model — most will be invalid
arbitrary_target_model_st = st.text(min_size=0, max_size=200)

# Arbitrary strings for board_url — most will not exist in the DB
arbitrary_board_url_st = st.text(min_size=0, max_size=500)

# All exception types from the custom hierarchy plus common builtins
exception_classes_st = st.sampled_from([
    SetwallError,
    ScraperError,
    VisionAnalysisError,
    FormatterError,
    DatabaseError,
    RuntimeError,
    ValueError,
    TypeError,
    KeyError,
    OSError,
    AttributeError,
    ZeroDivisionError,
    UnicodeDecodeError,
])

# Arbitrary exception messages
exception_message_st = st.text(min_size=0, max_size=300)


# ─── Helpers ───


def _make_sample_board_analysis(board_url: str) -> BoardAnalysis:
    """Create a minimal valid BoardAnalysis for seeding the DB."""
    from datetime import datetime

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
        style_descriptors=["minimalist"],
        common_subjects=["landscape"],
        composition_patterns=["rule of thirds"],
        texture_palette=["smooth"],
        overall_color_temperature=ColorTemperature.WARM,
        overall_saturation=SaturationLevel.NATURAL,
        era_aesthetics=["contemporary minimal"],
        aggregate_negative_descriptors=["not cluttered"],
        computed_at=datetime.now(UTC),
    )


# ─── Property Tests ───


class TestErrorHandlingResilience:
    """Property 11: Error handling never crashes the server.

    **Validates: Requirements 1.5, 13.1**

    For any tool invocation with invalid or malformed input, the system
    should return a structured error response containing error type and
    description, and the server process should remain running.
    """

    @given(
        exc_cls=exception_classes_st,
        message=exception_message_st,
    )
    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_error_response_never_raises(
        self, exc_cls: type[Exception], message: str
    ) -> None:
        """_error_response with arbitrary exception types always returns a
        well-formed dict with error=True, error_type, and message."""
        # UnicodeDecodeError requires special constructor args
        if exc_cls is UnicodeDecodeError:
            exc = UnicodeDecodeError("utf-8", b"", 0, 1, message)
        else:
            exc = exc_cls(message)

        result = _error_response(exc)

        assert isinstance(result, dict)
        assert result["error"] is True
        assert isinstance(result["error_type"], str)
        assert len(result["error_type"]) > 0
        assert "message" in result
        assert "remediation" in result

    @given(board_url=arbitrary_board_url_st)
    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    async def test_get_board_analysis_arbitrary_url_never_raises(
        self, board_url: str
    ) -> None:
        """get_board_analysis with arbitrary board_url strings never raises,
        always returns a dict."""
        db = await init_db(":memory:")
        try:
            ctx = MagicMock()
            ctx.request_context.lifespan_context = {
                "browser": MagicMock(),
                "db": db,
                "anthropic_client": MagicMock(),
            }

            result = await get_board_analysis(board_url=board_url, ctx=ctx)

            assert isinstance(result, dict)
            # Either a successful response or a structured error
            if result.get("error"):
                assert "error_type" in result
                assert "message" in result
        finally:
            await db.close()

    @given(
        target_model=arbitrary_target_model_st,
    )
    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    async def test_format_for_model_arbitrary_target_never_raises(
        self, target_model: str
    ) -> None:
        """format_for_model with arbitrary target_model strings never raises,
        always returns a dict."""
        db = await init_db(":memory:")
        try:
            # Seed a board with analysis so we can reach the formatter dispatch
            board_url = "https://www.pinterest.com/testuser/testboard/"
            board_id = await upsert_board(
                db, board_url, "Test Board", 3, "2024-01-15T10:00:00Z"
            )
            analysis = _make_sample_board_analysis(board_url)
            await upsert_board_analysis(
                db, board_id, analysis.model_dump_json(),
                analysis.computed_at.isoformat(),
            )

            ctx = MagicMock()
            ctx.request_context.lifespan_context = {
                "browser": MagicMock(),
                "db": db,
                "anthropic_client": MagicMock(),
            }

            result = await format_for_model(
                board_url=board_url,
                target_model=target_model,
                ctx=ctx,
            )

            assert isinstance(result, dict)
            # Either a valid formatter output or a structured error
            if result.get("error"):
                assert "error_type" in result
                assert "message" in result
        finally:
            await db.close()

    @given(board_url=arbitrary_board_url_st)
    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    async def test_format_for_model_arbitrary_url_never_raises(
        self, board_url: str
    ) -> None:
        """format_for_model with arbitrary board_url strings (board not in DB)
        never raises, always returns a dict."""
        db = await init_db(":memory:")
        try:
            ctx = MagicMock()
            ctx.request_context.lifespan_context = {
                "browser": MagicMock(),
                "db": db,
                "anthropic_client": MagicMock(),
            }

            result = await format_for_model(
                board_url=board_url,
                target_model="runway",
                ctx=ctx,
            )

            assert isinstance(result, dict)
            if result.get("error"):
                assert "error_type" in result
                assert "message" in result
        finally:
            await db.close()

    @given(
        exc_cls=exception_classes_st,
        message=exception_message_st,
        has_partial=st.booleans(),
        has_warnings=st.booleans(),
    )
    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_error_response_with_optional_fields_never_raises(
        self,
        exc_cls: type[Exception],
        message: str,
        has_partial: bool,
        has_warnings: bool,
    ) -> None:
        """_error_response with arbitrary exceptions and optional partial_results
        / warnings always returns a well-formed dict."""
        if exc_cls is UnicodeDecodeError:
            exc = UnicodeDecodeError("utf-8", b"", 0, 1, message)
        else:
            exc = exc_cls(message)

        partial = {"pins": [], "count": 0} if has_partial else None
        warns = [f"warning: {message}"] if has_warnings else None

        result = _error_response(exc, partial_results=partial, warnings=warns)

        assert isinstance(result, dict)
        assert result["error"] is True
        assert isinstance(result["error_type"], str)
        assert "message" in result
        assert "remediation" in result

        if has_partial:
            assert "partial_results" in result
        if has_warnings:
            assert "warnings" in result
