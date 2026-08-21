"""Learning which references actually work, without training anything.

Two signals, both cheap enough to update on every interaction and both
interpretable enough to debug by reading the numbers.

**A steered query.** Classic Rocchio relevance feedback: nudge the query vector
toward references the user kept and away from ones they threw out. One vector
per project, updated by arithmetic, applied by addition. No model, no training
job, no GPU — and the effect is immediate rather than arriving next retrain.

**A per-image reputation.** Each image carries a Beta posterior over "does this
get kept". Sampling from it rather than reading its mean is what keeps the loop
from eating itself: an image nobody has tried yet has a wide posterior and will
occasionally outrank a proven one, so the board keeps getting explored instead
of collapsing onto the same six pictures forever.

Negative feedback is weighted lower than positive on purpose. "I didn't pick it"
usually means "I only had four slots", not "this is wrong" — treating those as
equally informative teaches the system things the user never said.

Status: an experiment with unit tests. ``rank_references`` accepts a
``ProjectPreference``, but the server pipeline does not construct or pass one,
so no selection is steered by feedback today.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)

# Rocchio weights. Positive feedback outweighs negative because a rejection is
# a much weaker statement than a selection.
ALPHA_QUERY = 1.0
BETA_ACCEPTED = 0.75
GAMMA_REJECTED = 0.25

# How much a sampled reputation can move a score. Small: relevance to the scene
# should dominate, reputation only breaks near-ties.
REPUTATION_WEIGHT = 0.15


@dataclass
class ImageReputation:
    """Beta posterior over whether one image gets kept when offered.

    Starts at Beta(1, 1) — uniform, meaning "no idea" — so an untried image is
    genuinely uncertain rather than assumed bad.
    """

    kept: int = 0
    passed: int = 0

    @property
    def alpha(self) -> float:
        return 1.0 + self.kept

    @property
    def beta(self) -> float:
        return 1.0 + self.passed

    @property
    def mean(self) -> float:
        """Expected keep rate. Use for display, not for ranking."""
        return self.alpha / (self.alpha + self.beta)

    def sample(self, rng: np.random.Generator) -> float:
        """Draw a plausible keep rate.

        Ranking on a sample rather than the mean is what buys exploration: a
        wide posterior sometimes draws high, so unproven images get their turn.
        """
        return float(rng.beta(self.alpha, self.beta))

    def observe(self, kept: bool) -> None:
        """Record one outcome."""
        if kept:
            self.kept += 1
        else:
            self.passed += 1


@dataclass
class ProjectPreference:
    """Everything learned about one project's taste.

    Attributes:
        dim: Embedding width, so vectors can be validated on the way in.
        accepted: Running sum of vectors the user kept.
        rejected: Running sum of vectors the user passed over.
        n_accepted: How many kept.
        n_rejected: How many passed.
        reputations: Per-image posteriors, keyed by content hash.
    """

    dim: int
    accepted: np.ndarray | None = None
    rejected: np.ndarray | None = None
    n_accepted: int = 0
    n_rejected: int = 0
    reputations: dict[str, ImageReputation] = field(default_factory=dict)

    @property
    def has_signal(self) -> bool:
        """Whether anything has been learned yet."""
        return self.n_accepted > 0 or self.n_rejected > 0

    def steer(self, query: np.ndarray) -> np.ndarray:
        """Apply learned taste to a query vector.

        Returns the query unchanged when nothing has been learned, so a brand
        new project behaves exactly like pure semantic search.
        """
        if not self.has_signal:
            return query

        steered = ALPHA_QUERY * np.asarray(query, dtype=np.float32)
        if self.n_accepted and self.accepted is not None:
            steered = steered + BETA_ACCEPTED * (self.accepted / self.n_accepted)
        if self.n_rejected and self.rejected is not None:
            steered = steered - GAMMA_REJECTED * (self.rejected / self.n_rejected)

        norm = float(np.linalg.norm(steered))
        if norm == 0.0:
            return query
        return (steered / norm).astype(np.float32)

    def record(
        self,
        *,
        kept: dict[str, np.ndarray] | None = None,
        passed: dict[str, np.ndarray] | None = None,
    ) -> None:
        """Learn from one round of selection.

        Args:
            kept: content_hash -> vector, for references the user used.
            passed: content_hash -> vector, for references offered and not used.
        """
        for content_hash, vector in (kept or {}).items():
            self._add(vector, positive=True)
            self.reputations.setdefault(content_hash, ImageReputation()).observe(True)
        for content_hash, vector in (passed or {}).items():
            self._add(vector, positive=False)
            self.reputations.setdefault(content_hash, ImageReputation()).observe(False)

        if kept or passed:
            logger.info(
                "Preference updated: +%d kept, +%d passed (totals %d/%d)",
                len(kept or {}), len(passed or {}), self.n_accepted, self.n_rejected,
            )

    def reputation_bonus(self, hashes: list[str], rng: np.random.Generator) -> np.ndarray:
        """Sampled reputation for each hash, scaled to its ranking weight.

        Unknown images sample from Beta(1,1), so they are neither favoured nor
        buried — they simply vary, which is what gives them a route in.
        """
        default = ImageReputation()
        return np.array(
            [REPUTATION_WEIGHT * self.reputations.get(h, default).sample(rng) for h in hashes],
            dtype=np.float32,
        )

    def _add(self, vector: np.ndarray, *, positive: bool) -> None:
        vec = np.asarray(vector, dtype=np.float32)
        if vec.shape != (self.dim,):
            raise ValueError(
                f"Preference expects {self.dim}-dimensional vectors, got {vec.shape}"
            )
        if positive:
            self.accepted = vec.copy() if self.accepted is None else self.accepted + vec
            self.n_accepted += 1
        else:
            self.rejected = vec.copy() if self.rejected is None else self.rejected + vec
            self.n_rejected += 1

    def describe(self) -> dict[str, object]:
        """Render for tool responses."""
        return {
            "learned_from": {"kept": self.n_accepted, "passed": self.n_rejected},
            "images_rated": len(self.reputations),
            "steering_active": self.has_signal,
        }
