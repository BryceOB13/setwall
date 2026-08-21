"""Formatter registry and base protocol for setwall-mcp.

Provides a Protocol-based formatter interface and a decorator-driven
registry so that each target model formatter self-registers on import.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from ..exceptions import FormatterError

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..models import BoardAnalysis

__all__ = ["FORMATTERS", "Formatter", "FormatterError", "register_formatter"]


class Formatter(Protocol):
    """Protocol that all target-model formatters must satisfy."""

    def format(self, analysis: BoardAnalysis, options: dict[str, Any]) -> dict[str, Any]:
        """Transform a board analysis into a target-model-specific dict.

        Args:
            analysis: Aggregate board analysis computed from pin images.
            options: Target-specific overrides (e.g. model, duration, seed).

        Returns:
            A dict matching the target model's API schema.
        """
        ...


FORMATTERS: dict[str, Formatter] = {}
"""Global registry mapping target model names to formatter instances."""


def register_formatter(name: str) -> Callable[[type], type]:
    """Class decorator that instantiates *cls* and registers it under *name*.

    Args:
        name: Registry key (should match a ``TargetModel`` enum value).

    Returns:
        The original class, unmodified.
    """

    def decorator(cls: type) -> type:
        FORMATTERS[name] = cls()
        return cls

    return decorator


# Import all formatter modules so they self-register via @register_formatter.
from . import chatgpt as chatgpt  # noqa: E402
from . import comfyui as comfyui  # noqa: E402
from . import kling as kling  # noqa: E402
from . import midjourney as midjourney  # noqa: E402
from . import nano_banana as nano_banana  # noqa: E402
from . import openai_images as openai_images  # noqa: E402
from . import runway as runway  # noqa: E402
