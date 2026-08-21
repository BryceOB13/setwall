"""Deciding which of the selected images actually go to a model.

Selection produces the best images for a scene. A model accepts at most K of
them. This module reconciles the two, and the default is deliberately boring:
**send the best K**. When K is one, that means the single strongest image.

Fusing several board images into one composite is available, but it is opt-in.
It costs an extra generation, it takes time, and it interposes a synthesized
picture between the board and the result — worth it when you want the whole
universe compressed into one frame, wrong as a silent default. So the packer
truncates, says that fusion was available, and lets the caller ask for it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from ..exceptions import GenerationError

if TYPE_CHECKING:
    from .registry import ModelProfile
    from .transport import ImageRef

logger = logging.getLogger(__name__)


class OverflowPolicy(StrEnum):
    """What to do when more images were selected than the model accepts."""

    TRUNCATE = "truncate"
    """Send the best K and report the rest as dropped. The default."""

    FUSE = "fuse"
    """Combine the selection into one composite first, then send that.
    Costs an extra generation."""

    FAIL = "fail"
    """Refuse, rather than quietly narrowing the request."""


@dataclass(frozen=True, slots=True)
class DroppedImage:
    """One image that did not make it onto the wire, and why."""

    index: int
    origin: str
    reason: str
    score: float | None = None


@dataclass(frozen=True, slots=True)
class PackResult:
    """The images to send, plus an honest account of what happened to the rest.

    Attributes:
        images: What to hand the provider, in order.
        dropped: Selected images that did not fit.
        policy: The policy that was applied.
        capacity: The model's K.
        fusion_available: Whether a fusion model could have combined the
            selection into one image instead of dropping any.
        advice: A one-line, user-facing note when a different policy would
            plausibly have served better.
    """

    images: list[ImageRef]
    dropped: list[DroppedImage] = field(default_factory=list)
    policy: OverflowPolicy = OverflowPolicy.TRUNCATE
    capacity: int = 0
    fusion_available: bool = False
    advice: str | None = None

    @property
    def truncated(self) -> bool:
        """Whether anything was left behind."""
        return bool(self.dropped)

    def describe(self) -> dict[str, Any]:
        """Render for tool responses."""
        out: dict[str, Any] = {
            "sent": len(self.images),
            "capacity": self.capacity,
            "policy": self.policy.value,
        }
        if self.dropped:
            out["dropped"] = [
                {"index": d.index, "reason": d.reason, "score": d.score} for d in self.dropped
            ]
        if self.fusion_available and self.truncated:
            out["fusion_available"] = True
        if self.advice:
            out["advice"] = self.advice
        return out


def pack_for_model(
    images: list[ImageRef],
    profile: ModelProfile,
    *,
    policy: OverflowPolicy = OverflowPolicy.TRUNCATE,
    scores: list[float] | None = None,
    fusion_available: bool = False,
) -> PackResult:
    """Fit a ranked selection to one model's image capacity.

    ``images`` must arrive best-first — the packer trusts that order and keeps a
    prefix, so the single image a one-image model receives is the strongest one.

    Args:
        images: Selected images, best first.
        profile: Target model, whose ``max_images`` is K.
        policy: What to do about overflow. Defaults to keeping the best K.
        scores: Optional relevance scores, echoed in the dropped report.
        fusion_available: Whether a multi-image model is registered, so the
            result can mention fusion as an option.

    Returns:
        A :class:`PackResult`. Under :attr:`OverflowPolicy.FUSE` the images are
        returned unchanged with ``policy`` set — the caller runs the fusion and
        sends its single output, because fusing means generating, and this
        module does not generate.

    Raises:
        GenerationError: If the model takes no images but some were supplied,
            or under :attr:`OverflowPolicy.FAIL` when the selection overflows.
    """
    capacity = profile.max_images

    if capacity <= 0:
        if images:
            raise GenerationError(
                f"{profile.key} takes no reference images, but {len(images)} were selected. "
                f"Use a model whose profile declares image capacity."
            )
        return PackResult(images=[], capacity=0, policy=policy)

    if len(images) <= capacity:
        return PackResult(
            images=list(images),
            policy=policy,
            capacity=capacity,
            fusion_available=fusion_available,
        )

    if policy is OverflowPolicy.FAIL:
        raise GenerationError(
            f"{len(images)} images were selected but {profile.key} accepts {capacity}. "
            f"Re-run with policy=truncate to send the best {capacity}, or policy=fuse to "
            f"combine them into one image first."
        )

    if policy is OverflowPolicy.FUSE:
        if not fusion_available:
            raise GenerationError(
                "policy=fuse was requested but no multi-image fusion model is registered. "
                "Register one, or use policy=truncate."
            )
        logger.info(
            "Fusing %d images for %s (capacity %d)", len(images), profile.key, capacity
        )
        return PackResult(
            images=list(images),
            policy=OverflowPolicy.FUSE,
            capacity=capacity,
            fusion_available=True,
        )

    kept = list(images[:capacity])
    dropped = [
        DroppedImage(
            index=i,
            origin=img.origin or "unknown",
            reason=f"{profile.key} accepts {capacity} image(s)",
            score=scores[i] if scores and i < len(scores) else None,
        )
        for i, img in enumerate(images[capacity:], start=capacity)
    ]

    advice = None
    if fusion_available:
        advice = (
            f"Sent the top {capacity} of {len(images)} selected images. To carry the whole "
            f"selection instead, re-run with policy=fuse — it combines them into one image "
            f"first, at the cost of an extra generation."
        )
    logger.info(
        "Truncated selection for %s: sent %d of %d", profile.key, len(kept), len(images)
    )
    return PackResult(
        images=kept,
        dropped=dropped,
        policy=OverflowPolicy.TRUNCATE,
        capacity=capacity,
        fusion_available=fusion_available,
        advice=advice,
    )
