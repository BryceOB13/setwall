"""Tests for multi-facet retrieval and budget allocation."""

from __future__ import annotations

import numpy as np
import pytest

from setwall.selection import Facet, allocate, select_across_facets
from setwall.selection.facets import FACET_FLOOR, PER_FACET_CAP


def _unit(rows: list[list[float]]) -> np.ndarray:
    m = np.asarray(rows, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def test_breadth_before_depth():
    """Every eligible facet is served before any facet gets a second slot."""
    assert allocate([0.5, 0.5, 0.5], [1, 1, 1], 3) == [1, 1, 1]


def test_a_facet_the_corpus_cannot_serve_gets_nothing():
    """Slots spent below the floor are stolen from a facet that could use them."""
    alloc = allocate([0.60, 0.05], [1, 1], 8)
    assert alloc[1] == 0
    assert alloc[0] > 0


def test_no_facet_exceeds_the_per_facet_cap():
    """Past ~4 references per role, identity degrades — capacity is not the goal."""
    alloc = allocate([0.9, 0.9], [1, 1], 30)
    assert max(alloc) <= PER_FACET_CAP
    assert sum(alloc) <= 2 * PER_FACET_CAP


def test_a_thirty_slot_budget_is_not_spent_on_one_facet():
    """Runway bills 30 references free; free is the wrong frame if it hurts."""
    assert sum(allocate([0.8], [1], 30)) <= PER_FACET_CAP


def test_better_served_facets_earn_more_slots():
    alloc = allocate([0.8, 0.3], [1, 1], 6)
    assert alloc[0] >= alloc[1]


def test_when_nothing_clears_the_floor_the_best_facet_is_still_served():
    """A weak reference set beats an empty hand; the caller is told."""
    alloc = allocate([0.10, 0.05], [1, 1], 4)
    assert sum(alloc) > 0
    assert alloc[0] > alloc[1]


def test_allocation_never_exceeds_the_budget():
    for k in (1, 2, 3, 7, 12, 30):
        assert sum(allocate([0.5, 0.6, 0.7], [1, 1, 1], k)) <= k


def test_empty_inputs_are_safe():
    assert allocate([], [], 10) == []
    assert allocate([0.5], [1], 0) == [0]


def test_facets_and_queries_must_correspond():
    with pytest.raises(ValueError, match="must correspond"):
        select_across_facets(
            [Facet("a"), Facet("b")], _unit([[1, 0]]), ["h1"], [np.array([1.0, 0.0])], k=2
        )


def test_one_image_satisfying_two_facets_occupies_one_slot():
    """Deduplication across facets, or the model receives the same picture twice."""
    vectors = _unit([[1, 0], [0, 1], [1, 1]])
    hashes = ["a", "b", "c"]
    q = [np.array([1.0, 0.0], dtype=np.float32), np.array([1.0, 0.0], dtype=np.float32)]
    sel = select_across_facets([Facet("x"), Facet("y")], vectors, hashes, q, k=4)
    assert len(sel.order) == len(set(sel.order))


def test_scope_confines_a_facet_to_its_own_collection():
    """A character facet answers from the character collection, not the whole board."""
    vectors = _unit([[1, 0], [0, 1]])
    hashes = ["char", "place"]
    q = [np.array([1.0, 1.0], dtype=np.float32) / np.sqrt(2)]
    sel = select_across_facets([Facet("x", scope=("place",))], vectors, hashes, q, k=2)
    assert sel.order == ["place"]


def test_slot_map_reports_contiguous_roles():
    """Grouping is what lets an @Image-addressing model be told what it has."""
    vectors = _unit([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]])
    hashes = ["a1", "a2", "b1", "b2"]
    q = [np.array([1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)]
    sel = select_across_facets([Facet("alpha"), Facet("beta")], vectors, hashes, q, k=4)
    slots = sel.slots()
    assert [s["position"] for s in slots] == list(range(1, len(slots) + 1))
    facets_in_order = [s["facet"] for s in slots]
    assert facets_in_order == sorted(facets_in_order, key=lambda f: 0 if f == "alpha" else 1)


def test_unserved_facets_are_named_not_silently_dropped():
    vectors = _unit([[1, 0], [0.99, 0.01]])
    hashes = ["a", "b"]
    q = [np.array([1.0, 0.0], dtype=np.float32),
         np.array([0.0, 1.0], dtype=np.float32)]
    sel = select_across_facets([Facet("served"), Facet("hopeless")], vectors, hashes, q, k=4)
    assert "hopeless" in sel.unserved
    assert FACET_FLOOR > 0.0
