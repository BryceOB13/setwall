"""Reconciling a request's aspect ratio and duration with what a model supports.

Neither dimension is fixed anywhere in this system. A caller asks for a square
three-second clip, or asks for nothing at all, and both go through here: the
request is matched against the profile's declared support, and any substitution
is *reported* rather than silently applied. Callers who cannot tolerate a
substitution set ``strict`` and get an error instead.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..exceptions import GenerationError

if TYPE_CHECKING:
    from .capabilities import AspectRatio, GenParams
    from .registry import ModelProfile

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Negotiated[T]:
    """The value a model will actually be asked for, and how it was reached.

    Attributes:
        value: What to send, or None when the request left it to the model.
        requested: What the caller asked for, if anything.
        substituted: True when ``value`` differs from ``requested``.
        reason: Why the substitution happened, for surfacing to the user.
    """

    value: T | None
    requested: T | None = None
    substituted: bool = False
    reason: str | None = None

    def describe(self) -> dict[str, object] | None:
        """Render for tool responses, or None when nothing notable happened."""
        if not self.substituted:
            return None
        return {
            "requested": str(self.requested),
            "used": str(self.value),
            "reason": self.reason,
        }


def negotiate_aspect(profile: ModelProfile, params: GenParams) -> Negotiated[AspectRatio]:
    """Choose the aspect ratio to request from ``profile``.

    A profile with no declared aspect list is treated as accepting anything —
    an incomplete list would reject valid requests, which is the worse failure.

    Note that for image-to-video the output shape usually follows the
    conditioning image rather than any parameter, so the durable way to honour
    an unusual aspect is to fit the input image (see :mod:`.fitting`). This
    function handles the parameter half.

    Raises:
        GenerationError: If ``params.strict`` and the ratio is unsupported.
    """
    requested = params.aspect
    if requested is None:
        return Negotiated(value=None)
    if not profile.aspects:
        return Negotiated(value=requested, requested=requested)
    if requested in profile.aspects:
        return Negotiated(value=requested, requested=requested)

    nearest = min(profile.aspects, key=requested.distance)
    if params.strict:
        raise GenerationError(
            f"{profile.key} does not support aspect {requested}; it offers "
            f"{', '.join(str(a) for a in profile.aspects)}. Nearest is {nearest}. "
            f"Retry without strict=true to accept it, or choose another model."
        )
    reason = (
        f"{profile.key} supports {', '.join(str(a) for a in profile.aspects)}; "
        f"{nearest} is closest to the requested {requested}"
    )
    logger.info("Aspect substituted for %s: %s -> %s", profile.key, requested, nearest)
    return Negotiated(value=nearest, requested=requested, substituted=True, reason=reason)


def negotiate_duration(profile: ModelProfile, params: GenParams) -> Negotiated[float]:
    """Choose the duration to request from ``profile``.

    Handles both shapes a provider can declare: a fixed set of options, or a
    continuous range.

    Raises:
        GenerationError: If ``params.strict`` and the duration is unsupported.
    """
    requested = params.duration_s
    if requested is None:
        return Negotiated(value=None)
    if requested <= 0:
        raise GenerationError(f"Duration must be positive, got {requested}")

    if profile.durations:
        if requested in profile.durations:
            return Negotiated(value=requested, requested=requested)
        nearest = min(profile.durations, key=lambda d: abs(d - requested))
        options = ", ".join(f"{d:g}s" for d in sorted(profile.durations))
        if params.strict:
            raise GenerationError(
                f"{profile.key} supports only {options}; {requested:g}s was requested. "
                f"Nearest is {nearest:g}s. Retry without strict=true, or choose another model."
            )
        logger.info("Duration substituted for %s: %gs -> %gs", profile.key, requested, nearest)
        return Negotiated(
            value=nearest,
            requested=requested,
            substituted=True,
            reason=f"{profile.key} offers {options}",
        )

    if profile.duration_range:
        low, high = profile.duration_range
        if low <= requested <= high:
            return Negotiated(value=requested, requested=requested)
        clamped = min(max(requested, low), high)
        if params.strict:
            raise GenerationError(
                f"{profile.key} accepts {low:g}-{high:g}s; {requested:g}s was requested."
            )
        logger.info("Duration clamped for %s: %gs -> %gs", profile.key, requested, clamped)
        return Negotiated(
            value=clamped,
            requested=requested,
            substituted=True,
            reason=f"{profile.key} accepts {low:g}-{high:g}s",
        )

    return Negotiated(value=requested, requested=requested)


def negotiate_seed(profile: ModelProfile, params: GenParams) -> Negotiated[int]:
    """Carry the seed only where the model's schema has somewhere to put it.

    "Deterministic seed where supported" is the documented contract; most
    schemas have no seed field, and both wired providers can reject unknown
    keys. Dropping it here — recorded as a substitution — is what lets a
    seeded request survive a fallback reroute onto a seedless model.

    Raises:
        GenerationError: If ``params.strict`` and the model takes no seed.
    """
    requested = params.seed
    if requested is None:
        return Negotiated(value=None)
    if profile.seed_arg is not None:
        return Negotiated(value=requested, requested=requested)
    if params.strict:
        raise GenerationError(
            f"{profile.key} takes no seed — its schema has no seed field. "
            f"Retry without strict=true to proceed unseeded, or choose a model "
            f"that declares seed_arg."
        )
    logger.info("Seed dropped for %s: schema has no seed field", profile.key)
    return Negotiated(
        value=None,
        requested=requested,
        substituted=True,
        reason=f"{profile.key} has no seed field; the request proceeds unseeded",
    )


@dataclass(frozen=True, slots=True)
class ResolvedParams:
    """A request reconciled against one model, with substitutions recorded."""

    aspect: Negotiated[AspectRatio]
    duration: Negotiated[float]
    seed: Negotiated[int]

    @property
    def substitutions(self) -> dict[str, object]:
        """Every substitution made, for reporting back to the caller."""
        out: dict[str, object] = {}
        if (a := self.aspect.describe()) is not None:
            out["aspect"] = a
        if (d := self.duration.describe()) is not None:
            out["duration_s"] = d
        if (s := self.seed.describe()) is not None:
            out["seed"] = s
        return out


def resolve_params(profile: ModelProfile, params: GenParams) -> ResolvedParams:
    """Reconcile a full request against one model.

    Must be re-run per profile when a fallback chain reroutes: each model's
    declared facts differ, and a value the primary accepted (a 4:3 aspect, a
    12s duration, a seed) can be illegal on the fallback. Resolving once and
    reusing converts a recoverable refusal into a mid-chain crash.
    """
    return ResolvedParams(
        aspect=negotiate_aspect(profile, params),
        duration=negotiate_duration(profile, params),
        seed=negotiate_seed(profile, params),
    )
