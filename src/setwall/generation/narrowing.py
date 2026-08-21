"""Recovering when a provider refuses a set of reference images.

A content-policy refusal is not a bug in the request — the provider understood
it and declined these particular pictures. Retrying unchanged fails identically,
so the only useful response is to send a different set.

Which raises the question of *which* smaller set. Bisecting to find the single
offending image is tempting and wrong: every probe is a real submission against
a real account, so isolating one picture out of twenty can cost twenty attempts
to save information the user mostly does not need. Selection has already ranked
the references, and the lowest-ranked ones contribute least to the result — so
the cheap, defensible move is to keep the strongest prefix and shrink it.

The ladder halves each time and stops early. Three attempts on a set of twenty
try 20, 10 and 5 — enough to drop a single declined picture near the tail,
while a board that is refused wholesale fails fast instead of grinding through
every subset.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..exceptions import ContentRejectedError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from .transport import ImageRef

logger = logging.getLogger(__name__)

DEFAULT_ATTEMPTS = 3
MIN_REFERENCES = 1


@dataclass(frozen=True, slots=True)
class NarrowingReport:
    """What was tried on the way to a result, or to giving up."""

    attempts: list[int] = field(default_factory=list)
    """Reference count used on each attempt, in order."""

    succeeded_with: int | None = None
    dropped: int = 0
    provider_detail: str = ""

    @property
    def narrowed(self) -> bool:
        """Whether recovery was needed at all."""
        return len(self.attempts) > 1

    def describe(self) -> dict[str, object]:
        """Render for tool responses."""
        out: dict[str, object] = {"attempts": self.attempts}
        if self.succeeded_with is not None:
            out["succeeded_with"] = self.succeeded_with
        if self.narrowed:
            out["dropped_references"] = self.dropped
            out["note"] = (
                f"The provider refused the full set of {self.attempts[0]} references. "
                f"Succeeded with the {self.succeeded_with} strongest."
                if self.succeeded_with is not None
                else f"Refused at every size tried ({', '.join(map(str, self.attempts))})."
            )
        if self.provider_detail:
            out["provider_said"] = self.provider_detail[:200]
        return out


def narrowing_ladder(total: int, attempts: int = DEFAULT_ATTEMPTS) -> list[int]:
    """Reference counts to try, largest first, halving each step.

    Args:
        total: How many references selection produced.
        attempts: Maximum submissions to make.

    Returns:
        Descending sizes, e.g. ``[20, 10, 5]``. Never returns duplicates and
        never goes below one reference.
    """
    if total <= 0:
        return []
    sizes = [total]
    current = total
    while len(sizes) < max(1, attempts):
        current = max(MIN_REFERENCES, current // 2)
        if current == sizes[-1]:
            break
        sizes.append(current)
    return sizes


async def generate_with_narrowing[T](
    images: list[ImageRef],
    call: Callable[[list[ImageRef]], Awaitable[T]],
    *,
    attempts: int = DEFAULT_ATTEMPTS,
) -> tuple[T, NarrowingReport]:
    """Run ``call``, shrinking the reference set if content policy refuses it.

    Only :class:`ContentRejectedError` triggers a retry. Transport failures,
    auth problems and provider outages are raised immediately, because sending
    fewer pictures would not help and each retry costs money.

    Args:
        images: References in rank order, strongest first.
        call: Performs one generation with the references it is given.
        attempts: Maximum submissions, including the first.

    Returns:
        The successful result and a report of what was tried.

    Raises:
        ContentRejectedError: If every size in the ladder was refused. The final
            message names the sizes attempted so the failure is legible.
        ValueError: If ``images`` is empty.
    """
    if not images:
        raise ValueError("Cannot generate without at least one reference image")

    sizes = narrowing_ladder(len(images), attempts)
    tried: list[int] = []
    last: ContentRejectedError | None = None

    for size in sizes:
        tried.append(size)
        try:
            result = await call(images[:size])
        except ContentRejectedError as exc:
            last = exc
            logger.warning(
                "Content policy refused %d reference(s); %s",
                size,
                "narrowing" if size != sizes[-1] else "no smaller set left to try",
            )
            continue
        return result, NarrowingReport(
            attempts=tried,
            succeeded_with=size,
            dropped=len(images) - size,
            provider_detail=last.detail if last else "",
        )

    raise ContentRejectedError(
        f"Every reference set was refused on content policy (tried "
        f"{', '.join(str(t) for t in tried)} images). This board may be unusable with "
        f"this provider — boards of people are refused most often. Exclude the "
        f"images carrying recognisable faces, or try another model.",
        rejected_field=last.rejected_field if last else None,
        detail=last.detail if last else "",
    )


@dataclass(frozen=True, slots=True)
class RoutingReport:
    """Which providers were tried, and what each said."""

    attempted: tuple[str, ...] = ()
    succeeded_with: str | None = None
    narrowing: NarrowingReport | None = None

    @property
    def rerouted(self) -> bool:
        return len(self.attempted) > 1

    def describe(self) -> dict[str, object]:
        out: dict[str, object] = {"providers_tried": list(self.attempted)}
        if self.succeeded_with:
            out["succeeded_with"] = self.succeeded_with
        if self.rerouted:
            out["note"] = (
                f"{self.attempted[0]} declined this reference set; the "
                f"fallback {self.succeeded_with} ran."
                if self.succeeded_with
                else f"Refused by every provider tried: {', '.join(self.attempted)}."
            )
        if self.narrowing and self.narrowing.narrowed:
            out["narrowing"] = self.narrowing.describe()
        return out


async def generate_with_routing[T](
    images: list[ImageRef],
    profiles: list[Any],
    call: Callable[[Any, list[ImageRef]], Awaitable[T]],
    *,
    attempts: int = DEFAULT_ATTEMPTS,
) -> tuple[T, RoutingReport]:
    """Run the narrowing ladder, then move to the next provider if it is exhausted.

    Retrying a declined request unchanged returns the same answer. Measured
    on this corpus: a board was declined by one model at 24, 12 and 6
    references, so narrowing alone can end in a failure. The fallback when a
    provider declines is the next profile in the chain, with a reference set
    refitted to that profile's capacity.

    The order matters and is the caller's: shrinking the reference set is
    cheaper than switching model, so every rung of the ladder is spent before
    the next provider is tried.

    Args:
        images: References in rank order, strongest first.
        profiles: The primary model followed by its fallbacks, in order.
        call: Performs one generation for a given profile and reference subset.
        attempts: Narrowing rungs per provider.

    Returns:
        The successful result and a report naming every provider tried.

    Raises:
        ContentRejectedError: If every provider refused. The message names the
            whole path, because "content policy" alone does not tell a caller
            whether to change the board or change the model.
        ValueError: If no profiles were supplied.
    """
    if not profiles:
        raise ValueError("generate_with_routing needs at least one model profile")

    tried: list[str] = []
    last: ContentRejectedError | None = None

    for profile in profiles:
        key = getattr(profile, "key", str(profile))
        tried.append(key)
        # Re-fit the reference set to THIS profile's capacity. The fallback is
        # usually smaller than the primary — seedance packs 30 where vidu takes
        # 7 — and handing it the primary-sized list crashes on the capacity
        # check instead of routing, which converts a recoverable refusal into
        # a hard failure. Found empirically with the real fallback chain.
        ceiling = getattr(profile, "max_images", None)
        fitted = images[: int(ceiling)] if ceiling else images
        # The profile is bound per iteration, not captured by reference: a
        # closure over the loop variable would send every attempt to the last
        # profile in the chain.
        def attempt(subset: list[ImageRef], p: Any = profile) -> Awaitable[T]:
            return call(p, subset)

        try:
            result, narrowing = await generate_with_narrowing(
                fitted, attempt, attempts=attempts
            )
        except ContentRejectedError as exc:
            last = exc
            logger.warning(
                "%s refused this reference set entirely; %s",
                key,
                f"routing to {getattr(profiles[len(tried)], 'key', '?')}"
                if len(tried) < len(profiles)
                else "no fallback left",
            )
            continue
        return result, RoutingReport(
            attempted=tuple(tried), succeeded_with=key, narrowing=narrowing
        )

    raise ContentRejectedError(
        f"Refused on content policy by every provider tried ({', '.join(tried)}). "
        f"The board itself is the problem rather than the routing — boards carrying "
        f"recognisable faces trip this most often. Exclude those images, or add "
        f"another profile to this model's fallbacks.",
        rejected_field=last.rejected_field if last else None,
        detail=last.detail if last else "",
    )
