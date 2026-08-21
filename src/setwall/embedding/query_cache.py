"""Caching query vectors, because the embedding call is the interactive path.

Local retrieval over a board is a few milliseconds; a hosted embedding round
trip is one or two hundred. So on a cache miss the network call *is* the request
budget, and the cheapest win available is not making it twice.

The access pattern rewards this heavily. Iterating on one scene — same
description against different universes, models, aspect ratios — repeats the
identical query string over and over, and only the first call costs anything.
"""

from __future__ import annotations

import logging
import re
import threading
from collections import OrderedDict

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_CAPACITY = 512

_WHITESPACE = re.compile(r"\s+")


def normalize_query(query: str) -> str:
    """Fold trivially different spellings of the same query onto one key.

    Case and whitespace only. Nothing semantic: two genuinely different
    descriptions must never collide, so this stays deliberately timid.
    """
    return _WHITESPACE.sub(" ", query.strip().lower())


class QueryVectorCache:
    """Bounded LRU of query text to its embedding, scoped per model.

    Entries are keyed by model as well as text, so switching embedding models
    cannot serve a vector from the wrong space.
    """

    def __init__(self, capacity: int = DEFAULT_CAPACITY):
        self._capacity = max(1, capacity)
        self._entries: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def get(self, model_key: str, query: str) -> np.ndarray | None:
        """Return a cached vector, or None."""
        key = (model_key, normalize_query(query))
        with self._lock:
            vector = self._entries.get(key)
            if vector is None:
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return vector

    def put(self, model_key: str, query: str, vector: np.ndarray) -> None:
        """Cache a vector, evicting the least recently used if full."""
        key = (model_key, normalize_query(query))
        with self._lock:
            self._entries[key] = np.asarray(vector, dtype=np.float32)
            self._entries.move_to_end(key)
            while len(self._entries) > self._capacity:
                evicted, _ = self._entries.popitem(last=False)
                logger.debug("Evicted cached query vector for %r", evicted[1][:40])

    def invalidate_model(self, model_key: str) -> int:
        """Drop everything for one model, after a switch. Returns entries removed."""
        with self._lock:
            doomed = [k for k in self._entries if k[0] == model_key]
            for k in doomed:
                del self._entries[k]
        if doomed:
            logger.info("Dropped %d cached query vectors for %s", len(doomed), model_key)
        return len(doomed)

    def clear(self) -> None:
        """Empty the cache and reset counters."""
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0

    @property
    def stats(self) -> dict[str, float | int]:
        """Hit rate and size, for judging whether the cache is earning its place."""
        with self._lock:
            total = self._hits + self._misses
            return {
                "entries": len(self._entries),
                "capacity": self._capacity,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 3) if total else 0.0,
            }
