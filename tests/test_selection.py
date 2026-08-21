"""Tests for reference selection, ordering, and the feedback loop.

The scenario throughout mimics a real board: a few tight clusters of
near-duplicates, because that is what people actually pin and it is what makes
plain top-K the wrong answer.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from setwall.embedding import normalize
from setwall.selection import (
    ImageReputation,
    OrderStrategy,
    ProjectPreference,
    select_references,
)

DIM = 8


def _axis(i: int) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[i] = 1.0
    return v


def _cluster(center: np.ndarray, n: int, seed: int, spread: float = 0.08) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return normalize(center + spread * rng.standard_normal((n, DIM)).astype(np.float32))


@pytest.fixture
def board():
    """Three clusters of six near-duplicates each — A, B and C."""
    vectors = np.vstack([
        _cluster(_axis(0), 6, seed=1),
        _cluster(_axis(1), 6, seed=2),
        _cluster(_axis(2), 6, seed=3),
    ])
    hashes = [f"{tag}{i}" for tag in "ABC" for i in range(6)]
    return vectors, hashes


def _rng():
    return np.random.default_rng(42)


# ─── Retrieval and diversity ───


def test_plain_top_k_collapses_onto_one_idea(board):
    """The failure mode MMR exists to fix: six pins of the same shot."""
    vectors, hashes = board
    result = select_references(
        _axis(0), vectors, hashes, k=4, diversity=1.0, rng=_rng()
    )
    assert all(h.startswith("A") for h in result.hashes)


def test_diversity_spans_more_than_one_cluster(board):
    vectors, hashes = board
    query = normalize(_axis(0) * 0.8 + _axis(1) * 0.4)
    result = select_references(query, vectors, hashes, k=4, diversity=0.5, rng=_rng())
    assert len({h[0] for h in result.hashes}) > 1


def test_selection_respects_capacity(board):
    vectors, hashes = board
    assert len(select_references(_axis(0), vectors, hashes, k=3, rng=_rng()).images) == 3


def test_selection_cannot_exceed_the_board(board):
    vectors, hashes = board
    result = select_references(_axis(0), vectors[:2], hashes[:2], k=10, rng=_rng())
    assert len(result.images) == 2
    assert any("requested" in n for n in result.notes)


def test_empty_board_returns_empty_not_an_error():
    result = select_references(
        _axis(0), np.zeros((0, DIM), dtype=np.float32), [], k=4, rng=_rng()
    )
    assert result.images == []


def test_no_duplicate_images_in_one_selection(board):
    vectors, hashes = board
    result = select_references(_axis(0), vectors, hashes, k=6, diversity=0.5, rng=_rng())
    assert len(set(result.hashes)) == len(result.hashes)


# ─── Ordering: position is part of the instruction ───


def test_relevance_order_puts_the_strongest_match_first(board):
    vectors, hashes = board
    result = select_references(
        _axis(0), vectors, hashes, k=4, diversity=0.6,
        order=OrderStrategy.RELEVANCE, rng=_rng(),
    )
    scores = [i.score for i in result.images]
    assert scores == sorted(scores, reverse=True)


def test_anchor_first_leads_with_the_most_typical_image(board):
    """The anchor sets the room; the rest furnish it."""
    vectors, hashes = board
    query = normalize(_axis(0) * 0.7 + _axis(1) * 0.5)
    result = select_references(
        query, vectors, hashes, k=4, diversity=0.5,
        order=OrderStrategy.ANCHOR_FIRST, rng=_rng(),
    )
    chosen = [hashes.index(h) for h in result.hashes]
    centroid = normalize(vectors[chosen].mean(axis=0))
    best = max(chosen, key=lambda i: float(vectors[i] @ centroid))
    assert result.hashes[0] == hashes[best]


def test_diverse_first_separates_consecutive_references(board):
    vectors, hashes = board
    query = normalize(_axis(0) + _axis(1) + _axis(2))
    diverse = select_references(
        query, vectors, hashes, k=4, diversity=0.5,
        order=OrderStrategy.DIVERSE_FIRST, rng=_rng(),
    )
    relevance = select_references(
        query, vectors, hashes, k=4, diversity=0.5,
        order=OrderStrategy.RELEVANCE, rng=_rng(),
    )

    def adjacency(sel):
        idx = [hashes.index(h) for h in sel.hashes]
        return float(np.mean([vectors[a] @ vectors[b] for a, b in pairwise(idx)]))

    assert adjacency(diverse) <= adjacency(relevance)


def test_as_selected_preserves_mmr_order(board):
    vectors, hashes = board
    result = select_references(
        _axis(0), vectors, hashes, k=4, diversity=0.5,
        order=OrderStrategy.AS_SELECTED, rng=_rng(),
    )
    assert result.strategy is OrderStrategy.AS_SELECTED
    assert [i.position for i in result.images] == [0, 1, 2, 3]


def test_positions_are_contiguous_from_zero(board):
    vectors, hashes = board
    result = select_references(_axis(0), vectors, hashes, k=5, rng=_rng())
    assert [i.position for i in result.images] == list(range(len(result.images)))


# ─── Validation ───


@pytest.mark.parametrize("k", [0, -1])
def test_non_positive_capacity_rejected(board, k):
    vectors, hashes = board
    with pytest.raises(ValueError, match="k must be positive"):
        select_references(_axis(0), vectors, hashes, k=k)


def test_misaligned_hashes_rejected(board):
    vectors, hashes = board
    with pytest.raises(ValueError, match="must align"):
        select_references(_axis(0), vectors, hashes[:-1], k=2)


def test_out_of_range_diversity_rejected(board):
    vectors, hashes = board
    with pytest.raises(ValueError, match="diversity must be"):
        select_references(_axis(0), vectors, hashes, k=2, diversity=1.5)


# ─── Feedback: Rocchio steering ───


def test_untouched_project_does_not_steer(board):
    vectors, hashes = board
    pref = ProjectPreference(dim=DIM)
    assert not pref.has_signal
    result = select_references(_axis(0), vectors, hashes, k=3, preference=pref, rng=_rng())
    assert not result.steered


def test_keeping_images_pulls_selection_toward_them(board):
    """The point of the loop: what you kept last time shapes what you see next."""
    vectors, hashes = board
    query = normalize(_axis(0) * 0.9 + _axis(2) * 0.1)

    before = select_references(query, vectors, hashes, k=3, diversity=0.7, rng=_rng())
    assert not any(h.startswith("C") for h in before.hashes)

    pref = ProjectPreference(dim=DIM)
    pref.record(kept={h: vectors[hashes.index(h)] for h in ("C0", "C1", "C2")})
    after = select_references(
        query, vectors, hashes, k=3, diversity=0.7, preference=pref, rng=_rng()
    )
    assert any(h.startswith("C") for h in after.hashes)
    assert after.steered


def test_steering_is_reported_not_hidden(board):
    vectors, hashes = board
    pref = ProjectPreference(dim=DIM)
    pref.record(kept={"A0": vectors[0]})
    result = select_references(_axis(0), vectors, hashes, k=2, preference=pref, rng=_rng())
    assert any("steered" in n for n in result.notes)


def test_rejection_is_weighted_below_acceptance():
    """'I didn't pick it' is a weaker statement than 'I picked it'."""
    from setwall.selection.feedback import BETA_ACCEPTED, GAMMA_REJECTED

    assert GAMMA_REJECTED < BETA_ACCEPTED


def test_preference_rejects_wrong_dimension():
    pref = ProjectPreference(dim=DIM)
    with pytest.raises(ValueError, match="dimensional"):
        pref.record(kept={"x": np.zeros(3, dtype=np.float32)})


def test_preference_describes_what_it_learned(board):
    vectors, _ = board
    pref = ProjectPreference(dim=DIM)
    pref.record(kept={"A0": vectors[0]}, passed={"B0": vectors[6]})
    d = pref.describe()
    assert d["learned_from"] == {"kept": 1, "passed": 1}
    assert d["images_rated"] == 2


# ─── Feedback: reputation and exploration ───


def test_untried_image_starts_genuinely_uncertain():
    rep = ImageReputation()
    assert rep.mean == pytest.approx(0.5)


def test_reputation_moves_with_evidence():
    rep = ImageReputation()
    for _ in range(5):
        rep.observe(True)
    assert rep.mean > 0.7
    for _ in range(20):
        rep.observe(False)
    assert rep.mean < 0.35


def test_sampling_explores_where_the_mean_would_not():
    """A proven image should not permanently shut out an untried one."""
    rng = np.random.default_rng(7)
    unknown = ImageReputation()
    proven = ImageReputation(kept=8, passed=1)
    upsets = sum(unknown.sample(rng) > proven.sample(rng) for _ in range(400))
    assert upsets > 0, "sampling must let unproven images through sometimes"
    assert upsets < 400, "and must not do so most of the time"


def test_reputation_bonus_is_bounded_by_its_weight():
    from setwall.selection.feedback import REPUTATION_WEIGHT

    pref = ProjectPreference(dim=DIM)
    pref.record(kept={"a": np.zeros(DIM, dtype=np.float32)})
    bonus = pref.reputation_bonus(["a", "unseen"], np.random.default_rng(3))
    assert np.all(bonus >= 0) and np.all(bonus <= REPUTATION_WEIGHT)


def test_reputation_never_outweighs_relevance(board):
    """Taste breaks ties; it does not override what the scene asked for."""
    from setwall.selection.feedback import REPUTATION_WEIGHT

    vectors, hashes = board
    pref = ProjectPreference(dim=DIM)
    for h in ("C0", "C1", "C2", "C3"):
        pref.reputations.setdefault(h, ImageReputation()).kept = 50

    result = select_references(
        _axis(0), vectors, hashes, k=2, diversity=1.0, preference=pref, rng=_rng()
    )
    # Cluster A sits ~1.0 on relevance and C ~0.0; a bonus capped at 0.15
    # cannot bridge that.
    assert REPUTATION_WEIGHT < 0.5
    assert result.hashes[0].startswith("A")


# ─── Explanations ───


def test_every_pick_explains_itself(board):
    vectors, hashes = board
    result = select_references(_axis(0), vectors, hashes, k=3, diversity=0.6, rng=_rng())
    assert all(i.reason for i in result.images)
    assert "leads" in result.images[0].reason


def test_selection_renders_for_a_tool_response(board):
    vectors, hashes = board
    payload = select_references(_axis(0), vectors, hashes, k=2, rng=_rng()).describe()
    assert set(payload) >= {"images", "order", "diversity", "considered"}
    assert "why" in payload["images"][0]


@pytest.mark.parametrize("diversity", [0.0, 0.3, 0.7, 1.0])
@pytest.mark.parametrize("seed", [1, 17, 81])
def test_incremental_mmr_matches_exhaustive_definition(diversity, seed):
    """A performance change must preserve picks, including negative cosine pairs."""
    from setwall.selection.ranking import _mmr

    rng = np.random.default_rng(seed)
    vectors = normalize(rng.standard_normal((120, 32)).astype(np.float32))
    base = vectors @ normalize(rng.standard_normal(32).astype(np.float32))
    pool = np.argsort(-base)[:48]
    expected = []
    remaining = list(pool)
    while remaining and len(expected) < 12:
        if not expected:
            best = max(remaining, key=lambda i: base[i])
        else:
            best = max(remaining, key=lambda i: diversity * float(base[i]) -
                       (1 - diversity) * float(np.max(vectors[expected] @ vectors[i])))
        expected.append(int(best))
        remaining.remove(best)
    assert _mmr(pool, base, vectors, k=12, diversity=diversity) == expected


def test_incremental_mmr_ties_keep_pool_order():
    from setwall.selection.ranking import _mmr

    vectors = np.ones((8, 4), dtype=np.float32) / 2
    pool = np.array([3, 1, 4, 2, 0])
    assert _mmr(pool, np.ones(8), vectors, k=4, diversity=0.7) == [3, 1, 4, 2]
