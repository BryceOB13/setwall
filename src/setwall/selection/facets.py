"""Retrieving for a prompt that asks for several different things at once.

A scene is rarely one demand. "A woman in a red coat crossing a brutalist
courtyard at dusk" is at least three: a character, an architecture, a light.
Today those are averaged into one query vector, and **the average lands between
the facets, where no image lives.** That is the mechanism behind the worst
measured result on the corpus — a four-facet prompt whose best board match
scored 0.195, barely above noise, on a board that plainly contains the subject.

An adversarial review established that exactly three things can move
``max(board_vectors @ query)``: change the board, change the embedder, or
**change the query**. Every design that annotated the board while leaving the
query alone was refuted for that reason. This changes the query — it replaces
one averaged vector with several focused ones — which is why it is the shape
that survives the proof.

Practitioner evidence points the same way and adds the harder constraint. Field
guidance on indexed reference slots is blunt about two things: a model must be
*told* which reference is a character and which is a place — "combine these"
fails — and **advertised reference ceilings are wildly optimistic, with 3-4
references per role before diminishing returns and more actively degrading
identity.** So the goal is not to fill a model's capacity. It is to cover each
facet with a few strong references and to keep the facets legible.

That reframes coverage, which failed as a gate. Refusing to generate because a
score looked low was measured to point at the wrong cause. But the same number
is exactly right as an **allocator**: a facet the corpus serves well earns
slots, a facet it cannot serve earns none and is reported. Coverage was the
wrong thing to veto on and the right thing to budget with.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .ranking import OrderStrategy, select_references

if TYPE_CHECKING:
    from ..projects.store import Role

logger = logging.getLogger(__name__)

# Field working figure for references per role before identity degrades. The
# product's instinct is to fill a model's advertised capacity — Runway bills 30
# reference images at zero — but "free" is the wrong frame if the extra
# references make the result worse. Overridable, deliberately conservative.
PER_FACET_CAP = 4

# Below this, a facet's best match carries no usable signal and slots spent on
# it are slots stolen from a facet the corpus can actually serve. Calibrated
# against the measured corpus, where weak prompts topped out near 0.20 and
# strong ones cleared 0.38. Not a veto — an allocation floor.
FACET_FLOOR = 0.22


@dataclass(frozen=True, slots=True)
class Facet:
    """One demand inside a prompt, and where it should be satisfied from."""

    text: str
    role: Role | None = None
    weight: float = 1.0
    """Relative claim on the reference budget, before coverage is considered."""

    scope: tuple[str, ...] = ()
    """Content hashes this facet may draw from. Empty means the whole corpus.

    This is how a character facet gets answered from a character collection and
    a location facet from a location board, without either one polluting the
    other's shortlist.
    """


@dataclass(frozen=True, slots=True)
class FacetResult:
    """What one facet retrieved, and how well the corpus served it."""

    facet: Facet
    hashes: tuple[str, ...]
    coverage: float
    """Best cosine this facet found. The allocator's input, not a verdict."""

    allocated: int
    served: bool

    def describe(self) -> dict[str, Any]:
        return {
            "facet": self.facet.text,
            "role": self.facet.role.value if self.facet.role else None,
            "coverage": round(self.coverage, 4),
            "allocated": self.allocated,
            "returned": len(self.hashes),
            "served": self.served,
        }


@dataclass(slots=True)
class MultiSelection:
    """References for a multi-facet prompt, grouped so the facets stay legible."""

    results: list[FacetResult] = field(default_factory=list)
    order: list[str] = field(default_factory=list)
    unserved: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.order)

    def slots(self) -> list[dict[str, Any]]:
        """Position-to-role map, one entry per reference actually sent.

        This is the payoff of grouping rather than interleaving: models that
        address references by handle can be told *which* handles carry the
        character, because the positions are contiguous and known.
        """
        by_hash: dict[str, FacetResult] = {}
        for result in self.results:
            for content_hash in result.hashes:
                by_hash.setdefault(content_hash, result)
        return [
            {
                "position": i + 1,
                "content_hash": h,
                "role": (role.value if (role := by_hash[h].facet.role) else None),
                "facet": by_hash[h].facet.text,
            }
            for i, h in enumerate(self.order)
            if h in by_hash
        ]

    def describe(self) -> dict[str, Any]:
        return {
            "facets": [r.describe() for r in self.results],
            "references": self.total,
            "unserved_facets": self.unserved,
            "slots": self.slots(),
        }


def allocate(
    coverages: list[float],
    weights: list[float],
    k: int,
    *,
    per_facet_cap: int = PER_FACET_CAP,
    floor: float = FACET_FLOOR,
) -> list[int]:
    """Split a reference budget across facets by how well each is served.

    Two rules, both from measurement rather than taste. A facet whose best match
    is below ``floor`` gets nothing, because those slots would be taken from a
    facet the corpus can actually answer. And no facet exceeds ``per_facet_cap``,
    because references past roughly four per role stop helping and start
    degrading identity — so a budget of thirty is better spent covering more
    facets than piling references onto one.

    Args:
        coverages: Best cosine found per facet, aligned with ``weights``.
        weights: Relative claim per facet before coverage is applied.
        k: Total references the model will accept.
        per_facet_cap: Ceiling per facet.
        floor: Coverage below which a facet is not worth spending on.

    Returns:
        Slots per facet, summing to at most ``k``.
    """
    n = len(coverages)
    if n == 0 or k <= 0:
        return [0] * n

    eligible = [i for i, c in enumerate(coverages) if c >= floor]
    if not eligible:
        # Nothing clears the floor. Rather than return an empty hand, serve the
        # single best facet — a weak reference set still beats none, and the
        # caller is told every facet was under-served.
        best = max(range(n), key=lambda i: coverages[i])
        return [min(k, per_facet_cap) if i == best else 0 for i in range(n)]

    alloc = [0] * n
    # Every eligible facet gets one slot before any facet gets two: breadth of
    # coverage beats depth on any one demand.
    for i in eligible:
        if sum(alloc) < k:
            alloc[i] = 1

    scores = {i: max(coverages[i], 0.0) * max(weights[i], 0.0) for i in eligible}
    total = sum(scores.values())
    while sum(alloc) < k and any(alloc[i] < per_facet_cap for i in eligible):
        room = [i for i in eligible if alloc[i] < per_facet_cap]
        if not room:
            break
        if total <= 0:
            alloc[room[0]] += 1
            continue
        # Award the next slot to whoever is furthest below their fair share.
        deficit = max(room, key=lambda i: scores[i] / total - alloc[i] / max(sum(alloc), 1))
        alloc[deficit] += 1
    return alloc


def select_across_facets(
    facets: list[Facet],
    vectors: np.ndarray,
    hashes: list[str],
    facet_queries: list[np.ndarray],
    *,
    k: int,
    diversity: float = 0.7,
    per_facet_cap: int = PER_FACET_CAP,
    floor: float = FACET_FLOOR,
    rng: np.random.Generator | None = None,
) -> MultiSelection:
    """Retrieve for every facet, then spend one budget across all of them.

    Args:
        facets: The demands inside the prompt, in the order they should appear.
        vectors: Unit-normalized corpus embeddings, may span several boards.
        hashes: Content hashes aligned with ``vectors``.
        facet_queries: One embedded query per facet, aligned with ``facets``.
        k: The model's reference capacity.
        diversity: MMR spread inside each facet.
        per_facet_cap: Maximum references any one facet may claim.
        floor: Coverage below which a facet is skipped.
        rng: Passed through to ranking.

    Returns:
        Grouped references plus a per-facet account of what was and was not
        served.

    Raises:
        ValueError: If ``facets`` and ``facet_queries`` disagree in length.
    """
    if len(facets) != len(facet_queries):
        raise ValueError(
            f"{len(facets)} facet(s) but {len(facet_queries)} query vector(s); "
            f"they must correspond."
        )
    if not facets or vectors.shape[0] == 0:
        return MultiSelection()

    index = {h: i for i, h in enumerate(hashes)}
    coverages: list[float] = []
    pools: list[tuple[np.ndarray, list[str]]] = []

    for facet, query in zip(facets, facet_queries, strict=True):
        rows = (
            [index[h] for h in facet.scope if h in index]
            if facet.scope
            else list(range(len(hashes)))
        )
        if not rows:
            coverages.append(0.0)
            pools.append((np.zeros((0, vectors.shape[1]), dtype=np.float32), []))
            continue
        sub = vectors[rows]
        sub_hashes = [hashes[i] for i in rows]
        coverages.append(float(np.max(sub @ np.asarray(query, dtype=np.float32))))
        pools.append((sub, sub_hashes))

    allocation = allocate(
        coverages, [f.weight for f in facets], k, per_facet_cap=per_facet_cap, floor=floor
    )

    selection = MultiSelection()
    taken: set[str] = set()
    for facet, query, (sub, sub_hashes), cover, slots in zip(
        facets, facet_queries, pools, coverages, allocation, strict=True
    ):
        picked: list[str] = []
        if slots > 0 and len(sub_hashes) > 0:
            # Ask for extra, then drop anything an earlier facet already claimed —
            # a single image satisfying two facets should occupy one slot, not two.
            ranked = select_references(
                query, sub, sub_hashes, k=min(len(sub_hashes), slots + len(taken)),
                diversity=diversity, order=OrderStrategy.RELEVANCE, rng=rng,
            )
            for image in ranked.images:
                if image.content_hash not in taken:
                    picked.append(image.content_hash)
                    taken.add(image.content_hash)
                if len(picked) >= slots:
                    break

        served = bool(picked)
        selection.results.append(
            FacetResult(
                facet=facet, hashes=tuple(picked), coverage=cover,
                allocated=slots, served=served,
            )
        )
        if not served:
            selection.unserved.append(facet.text)
        selection.order.extend(picked)

    logger.info(
        "Multi-facet selection: %d reference(s) across %d/%d facet(s) served",
        selection.total, sum(1 for r in selection.results if r.served), len(facets),
    )
    return selection
