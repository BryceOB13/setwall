"""Ranking a project's images by how well they serve a given role.

Because images and text share one vector space, a role can be described in words
once — "a portrait of a person, their face, styling and presence" — and every
image scored against it by dot product. No classifier, no labels, no training.

**What this deliberately does not do is auto-assign roles**, because it was
measured against real board images and it is not good enough. Raw zero-shot
classification got zero of six right, and was confidently wrong twice: a wedding
photograph came back as "lighting", a concert poster as "character". Two effects
explain it:

*Hubness.* Some images sit close to everything. One richly-lit portrait won five
of seven roles outright, not because it is all of those things but because its
vector is a hub. Subtracting each role's mean score across the candidate set
removes that global popularity component, and it lifted accuracy from 0/6 to
3/6 with one more defensible.

*Role is about intent, not appearance.* Whether a portrait is a character
reference, a lighting reference or a wardrobe reference depends on what you mean
to do with it. No amount of visual similarity resolves that, so a classifier is
the wrong shape of tool.

What survives is genuinely useful: **ranking**. "Show me this project's images
ordered by how much they look like settings" works — settings and characters
rank correctly — and it turns filling a collection from scrolling two hundred
pins into confirming a sorted shortlist. The person stays the classifier, which
is right, because a mis-assigned role silently corrupts every generation that
fills a slot from it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np

from .store import ROLE_PROTOTYPES, Role

if TYPE_CHECKING:
    from ..embedding.base import Embedder

logger = logging.getLogger(__name__)

# Calibrated scores are centred near zero, so these bars are much smaller than
# raw cosines. Below them, "we do not know" beats a guess.
MIN_CONFIDENCE = 0.01

# How far ahead of the runner-up a role must be to be worth proposing. Images
# genuinely sitting between two roles — a costumed figure in a location — should
# come back ambiguous rather than arbitrarily resolved.
MIN_MARGIN = 0.02


@dataclass(frozen=True, slots=True)
class RoleSuggestion:
    """A proposed role for one image, and how sure the score was."""

    content_hash: str
    role: Role | None
    confidence: float
    runner_up: Role | None = None
    margin: float = 0.0

    @property
    def confident(self) -> bool:
        """Whether this is worth proposing at all."""
        return (
            self.role is not None
            and self.confidence >= MIN_CONFIDENCE
            and self.margin >= MIN_MARGIN
        )

    def describe(self) -> dict[str, object]:
        """Render for tool responses."""
        return {
            "content_hash": self.content_hash,
            "role": self.role.value if self.role else None,
            "confidence": round(self.confidence, 4),
            "runner_up": self.runner_up.value if self.runner_up else None,
            "confident": self.confident,
        }


class RoleTagger:
    """Scores images against role descriptions in the shared embedding space."""

    def __init__(self, embedder: Embedder, roles: dict[Role, str] | None = None):
        """
        Args:
            embedder: Must place images and text in one comparable space.
            roles: Override the prototype phrases, e.g. for a studio whose
                vocabulary differs from the defaults.
        """
        self._embedder = embedder
        self._roles = roles or ROLE_PROTOTYPES
        self._prototypes: np.ndarray | None = None
        self._order: list[Role] = []

    async def _ensure_prototypes(self) -> None:
        """Embed the role descriptions once per process."""
        if self._prototypes is not None:
            return
        self._order = list(self._roles)
        vectors = [await self._embedder.embed_text(self._roles[r]) for r in self._order]
        self._prototypes = np.vstack(vectors).astype(np.float32)
        logger.info("Embedded %d role prototypes", len(self._order))

    async def _calibrated_scores(
        self, vectors: np.ndarray
    ) -> np.ndarray:
        """Score every image against every role, with hubness removed.

        Subtracting each role's mean across the candidate set cancels the part
        of a score that reflects "this image is close to everything" rather
        than "this image serves this role".
        """
        await self._ensure_prototypes()
        assert self._prototypes is not None
        raw = np.asarray(vectors, dtype=np.float32) @ self._prototypes.T
        if raw.shape[0] < 2:
            return cast("np.ndarray", raw)
        return cast("np.ndarray", raw - raw.mean(axis=0, keepdims=True))

    async def rank_for_role(
        self, role: Role, hashes: list[str], vectors: np.ndarray, *, limit: int = 20
    ) -> list[tuple[str, float]]:
        """Order a project's images by how well they serve one role.

        This is the reliable operation and the one the product should use: it
        turns filling a collection into confirming a shortlist rather than
        scrolling a whole board.

        Args:
            role: The role to rank against.
            hashes: Content hashes, aligned to ``vectors``.
            vectors: Unit-normalized image embeddings.
            limit: How many to return.

        Returns:
            ``(content_hash, calibrated_score)`` pairs, best first.

        Raises:
            ValueError: If the role has no prototype description.
        """
        if not hashes:
            return []
        if role not in self._roles:
            raise ValueError(f"No prototype phrase configured for role {role.value!r}")

        scores = await self._calibrated_scores(vectors)
        column = self._order.index(role)
        order = np.argsort(-scores[:, column])[:limit]
        return [(hashes[int(i)], float(scores[int(i), column])) for i in order]

    async def suggest(
        self, hashes: list[str], vectors: np.ndarray
    ) -> list[RoleSuggestion]:
        """Propose a role per image — advisory only, never auto-assigned.

        Measured at roughly half right on real board images even with
        calibration, so treat every result as a prompt for a human decision.
        Prefer :meth:`rank_for_role` when filling a collection.

        Returns:
            One suggestion per image, in input order. Ambiguous or weakly
            matched images come back with ``role=None`` rather than a guess.
        """
        if not hashes:
            return []
        scores = await self._calibrated_scores(vectors)

        out: list[RoleSuggestion] = []
        for i, content_hash in enumerate(hashes):
            row = scores[i]
            order = np.argsort(-row)
            best = int(order[0])
            second = int(order[1]) if len(order) > 1 else None
            confidence = float(row[best])
            margin = confidence - float(row[second]) if second is not None else confidence
            confident = confidence >= MIN_CONFIDENCE and margin >= MIN_MARGIN
            out.append(
                RoleSuggestion(
                    content_hash=content_hash,
                    role=self._order[best] if confident else None,
                    confidence=confidence,
                    runner_up=self._order[best] if not confident
                    else (self._order[second] if second is not None else None),
                    margin=margin,
                )
            )

        logger.info(
            "Role suggestions: %d of %d cleared the confidence bar",
            sum(s.confident for s in out), len(out),
        )
        return out
