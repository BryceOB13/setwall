"""Choosing which reference images to send, and in what order.

Four stages, each doing one thing:

1. **Retrieve** — cosine similarity of every candidate against the query
   vector. An optional ``preference`` can steer the query; the server does
   not pass one today (see ``feedback.py``).
2. **Diversify** — Maximal Marginal Relevance, because the top-K by raw
   similarity on a real board is six near-identical crops of the same idea, and
   spending a model's scarce reference slots on one idea wastes them.
3. **Order** — position is not decoration. Kling addresses references as
   ``@Image1``/``@Image2``, and most models weight earlier references more
   heavily, so the sequence is part of the instruction.
4. **Explain** — every image comes back with why it was chosen, so a person can
   disagree with a specific decision rather than with a black box.

Retrieval scans the candidate matrix. Diversification runs over a relevance
shortlist; its cost depends on the requested reference count and dimensions.
Use the offline benchmark to measure latency on the target hardware.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .feedback import ProjectPreference

logger = logging.getLogger(__name__)

DEFAULT_DIVERSITY = 0.7
DEFAULT_POOL_MULTIPLIER = 4


class OrderStrategy(StrEnum):
    """How the chosen references get sequenced before they go on the wire."""

    RELEVANCE = "relevance"
    """Strongest match first. The default, because most models weight earlier
    references more heavily, so the best match should get the loudest voice."""

    ANCHOR_FIRST = "anchor_first"
    """The image most typical of the whole selection leads, then the rest by
    relevance. Better when references should establish one coherent world
    rather than push a specific subject — the anchor sets the room and the
    others furnish it."""

    DIVERSE_FIRST = "diverse_first"
    """Maximise the spread between consecutive references. Useful when a model
    blends everything anyway and you want its early attention to see the full
    range rather than three variations of one thing."""

    AS_SELECTED = "as_selected"
    """Leave MMR's own order alone — relevance and novelty already interleaved."""


@dataclass(frozen=True, slots=True)
class ScoredImage:
    """One chosen reference, with the reasoning attached.

    Attributes:
        content_hash: Identity of the image.
        position: Final index on the wire; 0 is the first reference.
        relevance: Cosine against the steered query.
        novelty: How unlike the already-chosen references this is, 0-1.
        reputation: Sampled keep-rate contribution, if feedback exists.
        score: What actually decided the pick.
        reason: One human-readable sentence.
    """

    content_hash: str
    position: int
    relevance: float
    novelty: float
    reputation: float
    score: float
    reason: str

    def describe(self) -> dict[str, object]:
        """Render for tool responses."""
        return {
            "content_hash": self.content_hash,
            "position": self.position,
            "relevance": round(self.relevance, 4),
            "novelty": round(self.novelty, 4),
            "score": round(self.score, 4),
            "why": self.reason,
        }


@dataclass(frozen=True, slots=True)
class Selection:
    """A ranked, ordered set of references plus how it was arrived at."""

    images: list[ScoredImage]
    strategy: OrderStrategy
    diversity: float
    pool_size: int
    steered: bool
    notes: list[str] = field(default_factory=list)

    @property
    def hashes(self) -> list[str]:
        """Content hashes in wire order."""
        return [i.content_hash for i in self.images]

    def describe(self) -> dict[str, object]:
        """Render for tool responses."""
        out: dict[str, object] = {
            "images": [i.describe() for i in self.images],
            "order": self.strategy.value,
            "diversity": self.diversity,
            "considered": self.pool_size,
            "preference_steering": self.steered,
        }
        if self.notes:
            out["notes"] = self.notes
        return out


def select_references(
    query: np.ndarray,
    vectors: np.ndarray,
    hashes: list[str],
    *,
    k: int,
    diversity: float = DEFAULT_DIVERSITY,
    order: OrderStrategy = OrderStrategy.RELEVANCE,
    preference: ProjectPreference | None = None,
    rng: np.random.Generator | None = None,
) -> Selection:
    """Pick and sequence up to ``k`` references for one request.

    Args:
        query: Query vector, unit-normalized, in the same space as ``vectors``.
        vectors: Candidate matrix, shape (N, dim), rows unit-normalized.
        hashes: Content hashes, aligned to the rows of ``vectors``.
        k: How many references the target model will accept.
        diversity: 0 to 1. At 1.0 this is plain top-K; lower values trade
            relevance for spread. 0.7 keeps picks on-scene while stopping the
            selection collapsing onto one idea.
        order: How to sequence the result.
        preference: Optional :class:`~.feedback.ProjectPreference`, applied both
            to steer the query and to break near-ties by reputation.
        rng: Seeded generator for reproducible exploration.

    Returns:
        A :class:`Selection`, at most ``k`` long — shorter only when the board
        holds fewer candidates.

    Raises:
        ValueError: On shape mismatches or a non-positive ``k``.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if vectors.ndim != 2:
        raise ValueError(f"vectors must be 2-D, got shape {vectors.shape}")
    if len(hashes) != vectors.shape[0]:
        raise ValueError(
            f"{len(hashes)} hashes but {vectors.shape[0]} vectors — they must align"
        )
    if not 0.0 <= diversity <= 1.0:
        raise ValueError(f"diversity must be in [0, 1], got {diversity}")

    rng = rng or np.random.default_rng()
    notes: list[str] = []

    if vectors.shape[0] == 0:
        return Selection([], order, diversity, 0, False, ["no candidates"])

    steered_query = query
    steered = False
    if preference is not None and preference.has_signal:
        steered_query = preference.steer(query)
        steered = True
        notes.append(
            f"query steered by {preference.n_accepted} kept and "
            f"{preference.n_rejected} passed references"
        )

    relevance = vectors @ np.asarray(steered_query, dtype=np.float32)

    reputation = np.zeros_like(relevance)
    if preference is not None and preference.reputations:
        reputation = preference.reputation_bonus(hashes, rng)

    base = relevance + reputation

    # Bound diversification work to the top 4k candidates. This is a quality/
    # latency tradeoff: a more novel image outside this pool can be excluded.
    pool_size = min(len(hashes), max(k * DEFAULT_POOL_MULTIPLIER, k))
    pool = np.argsort(-base)[:pool_size]

    chosen = _mmr(pool, base, vectors, k=k, diversity=diversity)
    ordered = _apply_order(chosen, base, vectors, order)

    if len(ordered) < k:
        notes.append(f"board offered {len(ordered)} usable references, {k} requested")

    images: list[ScoredImage] = []
    picked_so_far: list[int] = []
    for position, idx in enumerate(ordered):
        novelty = _novelty(idx, picked_so_far, vectors)
        images.append(
            ScoredImage(
                content_hash=hashes[idx],
                position=position,
                relevance=float(relevance[idx]),
                novelty=novelty,
                reputation=float(reputation[idx]),
                score=float(base[idx]),
                reason=_explain(position, float(relevance[idx]), novelty, order),
            )
        )
        picked_so_far.append(idx)

    logger.info(
        "Selected %d/%d references (diversity=%.2f, order=%s, steered=%s)",
        len(images), len(hashes), diversity, order.value, steered,
    )
    return Selection(images, order, diversity, int(pool_size), steered, notes)


def _mmr(
    pool: np.ndarray,
    base: np.ndarray,
    vectors: np.ndarray,
    *,
    k: int,
    diversity: float,
) -> list[int]:
    """Maximal Marginal Relevance over a shortlisted pool.

    Each step takes the candidate maximising
    ``diversity*relevance - (1-diversity)*max_similarity_to_already_chosen``.
    """
    if diversity >= 1.0:
        return [int(i) for i in pool[:k]]

    if not len(pool):
        return []
    # Each candidate only needs its greatest similarity to a chosen image.
    # Update that value once per pick instead of recomputing all picked pairs.
    candidates = vectors[pool]
    available = np.ones(len(pool), dtype=bool)
    redundancy = np.full(len(pool), -np.inf, dtype=np.float32)
    chosen: list[int] = []
    for step in range(min(k, len(pool))):
        scores = (
            base[pool].astype(np.float64)
            if step == 0
            else diversity * base[pool].astype(np.float64) - (1.0 - diversity) * redundancy
        )
        scores[~available] = -np.inf
        best = int(np.argmax(scores))
        chosen.append(int(pool[best]))
        available[best] = False
        np.maximum(redundancy, candidates @ candidates[best], out=redundancy)
    return chosen


def _apply_order(
    chosen: list[int],
    base: np.ndarray,
    vectors: np.ndarray,
    order: OrderStrategy,
) -> list[int]:
    """Sequence the chosen references, since position carries meaning."""
    if not chosen or order is OrderStrategy.AS_SELECTED:
        return chosen

    if order is OrderStrategy.RELEVANCE:
        return sorted(chosen, key=lambda i: -base[i])

    if order is OrderStrategy.ANCHOR_FIRST:
        # The anchor is the pick closest to the selection's own centroid: the
        # image that best represents what this set has in common.
        centroid = vectors[chosen].mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm:
            centroid = centroid / norm
        anchor = max(chosen, key=lambda i: float(vectors[i] @ centroid))
        rest = sorted((i for i in chosen if i != anchor), key=lambda i: -base[i])
        return [anchor, *rest]

    # DIVERSE_FIRST — greedily walk to the least similar next reference, so the
    # model's early attention spans the full range of the selection.
    remaining = list(chosen)
    ordered = [max(remaining, key=lambda i: base[i])]
    remaining.remove(ordered[0])
    while remaining:
        last = vectors[ordered[-1]]
        nxt = min(remaining, key=lambda i: float(last @ vectors[i]))
        ordered.append(nxt)
        remaining.remove(nxt)
    return ordered


def _novelty(idx: int, already: list[int], vectors: np.ndarray) -> float:
    """How unlike the already-chosen references this one is, 0 to 1."""
    if not already:
        return 1.0
    closest = float(np.max(vectors[already] @ vectors[idx]))
    return float(np.clip((1.0 - closest) / 2.0 + 0.5, 0.0, 1.0))


def _explain(position: int, relevance: float, novelty: float, order: OrderStrategy) -> str:
    """One sentence a person can agree or disagree with."""
    if position == 0:
        lead = {
            OrderStrategy.ANCHOR_FIRST: "leads as the anchor — most typical of the set",
            OrderStrategy.DIVERSE_FIRST: "leads with the strongest match",
            OrderStrategy.RELEVANCE: "leads on the strongest match to the scene",
            OrderStrategy.AS_SELECTED: "leads on the strongest match to the scene",
        }[order]
        return f"{lead} (relevance {relevance:.3f})"
    if novelty > 0.75:
        return f"adds a distinct angle (relevance {relevance:.3f}, novelty {novelty:.2f})"
    return f"reinforces the look (relevance {relevance:.3f}, novelty {novelty:.2f})"
