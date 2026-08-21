"""The result type every adapter returns, whatever provider produced it."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class JobState(StrEnum):
    """Lifecycle of one generation request."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"

    @property
    def terminal(self) -> bool:
        """Whether no further polling will change this state."""
        return self in (JobState.SUCCEEDED, JobState.FAILED)


@dataclass(frozen=True, slots=True)
class GenerationJob:
    """One generation, plus enough provenance to explain and reproduce it.

    Attributes:
        request_id: The provider's handle for this request.
        state: Where the request got to.
        model_key: Registry key of the model used.
        output_url: Fetchable URL of the result, when the provider returns one.
        output_bytes: Inline result, for providers that return bytes directly.
        mime: Content type of the output.
        duration_s: Actual duration of a video result, when reported.
        cost_usd: Estimated or reported cost.
        substitutions: Aspect/duration changes made to fit the model.
        transport: How each input image reached the provider, by rung.
        error: Failure detail when ``state`` is failed.
        raw: The provider's last response, for debugging.
    """

    request_id: str
    state: JobState
    model_key: str
    output_url: str | None = None
    output_bytes: bytes | None = None
    mime: str | None = None
    duration_s: float | None = None
    cost_usd: float | None = None
    substitutions: dict[str, Any] = field(default_factory=dict)
    transport: list[str] = field(default_factory=list)
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        """Render for tool responses, omitting bytes and raw payloads."""
        out: dict[str, Any] = {
            "request_id": self.request_id,
            "state": self.state.value,
            "model": self.model_key,
        }
        for key, value in (
            ("output_url", self.output_url),
            ("mime", self.mime),
            ("duration_s", self.duration_s),
            ("cost_usd", self.cost_usd),
            ("error", self.error),
        ):
            if value is not None:
                out[key] = value
        if self.output_bytes is not None:
            out["output_bytes"] = len(self.output_bytes)
        if self.substitutions:
            out["substitutions"] = self.substitutions
        if self.transport:
            out["transport"] = self.transport
        return out
