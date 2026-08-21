"""Custom exception hierarchy for setwall-mcp.

All exceptions inherit from ``SetwallError`` so that callers can
catch the base class for a blanket handler while still distinguishing
specific failure modes.
"""


class SetwallError(Exception):
    """Base exception for all setwall-mcp errors."""

    pass


class AuthRequiredError(SetwallError):
    """The call carried no bearer token, or one that matches no account."""

    pass


class ScraperError(SetwallError):
    """Board-read failures: a challenge page, timeouts, network errors."""

    pass


class VisionAnalysisError(SetwallError):
    """Claude Vision API failures: rate limits, invalid responses."""

    pass


class FormatterError(SetwallError):
    """Formatter failures: invalid/incomplete analysis data."""

    pass


class DatabaseError(SetwallError):
    """SQLite failures: connection errors, constraint violations."""

    pass


class GenerationError(SetwallError):
    """Generative model failures: missing keys, API errors, malformed responses."""

    pass


class WorkflowError(SetwallError):
    """Workflow orchestration failures: missing prerequisites, step errors."""

    pass


class ContentRejectedError(GenerationError):
    """A provider refused the reference images on content-policy grounds.

    Distinct from a transport or auth failure because the remedy is different:
    the request was well-formed and the provider understood it, but declined to
    act on these particular pictures. Retrying unchanged will fail identically;
    retrying with a narrowed reference set may not.

    Attributes:
        rejected_field: The request field the provider blamed, when it says.
        detail: The provider's own message, preserved verbatim.
    """

    def __init__(self, message: str, *, rejected_field: str | None = None, detail: str = ""):
        super().__init__(message)
        self.rejected_field = rejected_field
        self.detail = detail
