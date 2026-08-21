"""Capability vocabulary and fully-variable generation parameters.

Nothing here fixes an aspect ratio or a duration. ``GenParams`` defaults every
dimension to ``None``, meaning "whatever the chosen model does by default" —
callers asking for a square 3-second clip and callers asking for nothing at all
both go down the same path. Providers declare what they support in their
profile; :mod:`.negotiate` maps a request onto that support and reports any
substitution rather than silently rewriting it.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class Capability(StrEnum):
    """What a model can do, expressed as a shape transformation.

    Callers ask for a capability rather than naming a vendor, which is what lets
    the router substitute providers and chain steps (for example inserting a
    fusion when the target only accepts one image).
    """

    TEXT_TO_IMAGE = "text_to_image"
    IMAGE_TO_IMAGE = "image_to_image"
    MULTI_IMAGE_FUSION = "multi_image_fusion"
    IMAGE_TO_VIDEO = "image_to_video"
    MULTI_IMAGE_TO_VIDEO = "multi_image_to_video"
    VIDEO_TO_VIDEO = "video_to_video"

    VIDEO_TO_VIDEO_WITH_IMAGE_REFS = "video_to_video_with_image_refs"
    """Restyle or edit a source video, steered by reference images.

    The headline use case: feed an existing clip plus board images and get the
    clip back wearing that world — background replacement, relighting, a
    consistent look across footage. Distinct from plain video-to-video, which
    takes only a text directive, because here the board images are the point.
    """

    @property
    def produces_video(self) -> bool:
        """True when the output is a video rather than a still."""
        return self in (
            Capability.IMAGE_TO_VIDEO,
            Capability.MULTI_IMAGE_TO_VIDEO,
            Capability.VIDEO_TO_VIDEO,
            Capability.VIDEO_TO_VIDEO_WITH_IMAGE_REFS,
        )

    @property
    def consumes_video(self) -> bool:
        """True when a source video is a required input."""
        return self in (
            Capability.VIDEO_TO_VIDEO,
            Capability.VIDEO_TO_VIDEO_WITH_IMAGE_REFS,
        )

    @property
    def accepts_image_refs(self) -> bool:
        """True when board images can be supplied as conditioning."""
        return self is not Capability.TEXT_TO_IMAGE


# Words people actually use, mapped to ratios. Anything not listed falls through
# to the numeric parsers.
_NAMED_ASPECTS: dict[str, tuple[int, int]] = {
    "square": (1, 1),
    "portrait": (3, 4),
    "landscape": (4, 3),
    "widescreen": (16, 9),
    "vertical": (9, 16),
    "cinemascope": (21, 9),
}

_RATIO_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*[:x/]\s*(\d+(?:\.\d+)?)\s*$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class AspectRatio:
    """A width:height ratio, stored reduced so equal shapes compare equal.

    ``1920:1080``, ``16:9`` and ``1.7777`` all land on the same value, which is
    what lets a caller pass pixel dimensions, a ratio, or a word and still match
    a provider's vocabulary.
    """

    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Aspect ratio must be positive, got {self.width}:{self.height}")

    @classmethod
    def parse(cls, value: AspectRatio | str | float | int | None) -> AspectRatio | None:
        """Parse an aspect ratio from whatever form the caller had to hand.

        Accepts an ``AspectRatio``, ``"16:9"``, ``"1080x1080"``, ``"square"``,
        a float like ``1.777``, or ``None``.

        Args:
            value: The ratio in any supported form.

        Returns:
            The parsed ratio, or ``None`` if ``value`` was ``None``/blank —
            which means "let the model decide", never an implied default.

        Raises:
            ValueError: If the value is non-empty but unparseable.
        """
        if value is None:
            return None
        if isinstance(value, AspectRatio):
            return value
        if isinstance(value, (int, float)):
            return cls.from_float(float(value))

        text = str(value).strip().lower()
        if not text:
            return None
        if text in _NAMED_ASPECTS:
            w, h = _NAMED_ASPECTS[text]
            return cls._reduced(w, h)

        match = _RATIO_RE.match(text)
        if match:
            w_raw, h_raw = float(match.group(1)), float(match.group(2))
            if w_raw <= 0 or h_raw <= 0:
                raise ValueError(f"Aspect ratio must be positive: {value!r}")
            # Scale away any decimals before reducing (2.35:1 -> 235:100 -> 47:20).
            scale = 100 if (w_raw % 1 or h_raw % 1) else 1
            return cls._reduced(round(w_raw * scale), round(h_raw * scale))

        try:
            return cls.from_float(float(text))
        except ValueError:
            raise ValueError(
                f"Unrecognized aspect ratio {value!r}. Use '16:9', '1080x1080', "
                f"a number like 1.78, or one of: {', '.join(sorted(_NAMED_ASPECTS))}."
            ) from None

    @classmethod
    def from_float(cls, ratio: float, *, max_denominator: int = 100) -> AspectRatio:
        """Build a ratio from a width/height float via rational approximation."""
        if ratio <= 0 or not math.isfinite(ratio):
            raise ValueError(f"Aspect ratio must be a positive finite number, got {ratio}")
        frac = _limit_denominator(ratio, max_denominator)
        return cls._reduced(*frac)

    @classmethod
    def _reduced(cls, width: int, height: int) -> AspectRatio:
        divisor = math.gcd(width, height) or 1
        return cls(width // divisor, height // divisor)

    @property
    def value(self) -> float:
        """The ratio as width divided by height."""
        return self.width / self.height

    def distance(self, other: AspectRatio) -> float:
        """Scale-invariant distance to another ratio.

        Uses the absolute log of the quotient so that being twice as wide and
        half as wide are equally far away — a plain difference of floats would
        make wide ratios look artificially distant from each other.
        """
        return abs(math.log(self.value / other.value))

    def __str__(self) -> str:
        return f"{self.width}:{self.height}"


def _limit_denominator(value: float, max_denominator: int) -> tuple[int, int]:
    """Best rational approximation of ``value`` with a bounded denominator."""
    from fractions import Fraction

    frac = Fraction(value).limit_denominator(max_denominator)
    return frac.numerator, frac.denominator


@dataclass(frozen=True, slots=True)
class GenParams:
    """A generation request's variable dimensions.

    Every field defaults to ``None``, meaning "unspecified — use the model's
    own default". Nothing in this system assumes 16:9 or five seconds.

    Attributes:
        aspect: Desired output shape, or None to accept the model's default.
        duration_s: Desired video length in seconds, or None. Ignored by
            still-image capabilities.
        seed: Deterministic seed, when the model supports one.
        strict: When True, a model that cannot deliver the requested aspect or
            duration exactly is rejected instead of substituting the nearest
            supported value.
    """

    aspect: AspectRatio | None = None
    duration_s: float | None = None
    seed: int | None = None
    strict: bool = False

    @classmethod
    def of(
        cls,
        aspect: AspectRatio | str | float | None = None,
        duration_s: float | None = None,
        seed: int | None = None,
        strict: bool = False,
    ) -> GenParams:
        """Build params from loose user input, parsing the aspect ratio."""
        return cls(
            aspect=AspectRatio.parse(aspect),
            duration_s=duration_s,
            seed=seed,
            strict=strict,
        )

    def describe(self) -> dict[str, Any]:
        """Render for tool responses — omits unspecified dimensions."""
        out: dict[str, Any] = {}
        if self.aspect is not None:
            out["aspect"] = str(self.aspect)
        if self.duration_s is not None:
            out["duration_s"] = self.duration_s
        if self.seed is not None:
            out["seed"] = self.seed
        if self.strict:
            out["strict"] = True
        return out
