"""Persisting vectors, keyed by image content and stamped with their model.

Two decisions carry most of the weight here.

**Vectors are keyed by ``content_hash``, not by pin id.** The same picture
pinned to two boards is embedded once; re-scraping a board re-embeds nothing;
and Pinterest rotating its CDN paths costs nothing, because the key is the bytes
rather than the address.

**Every vector records the model that produced it.** Cosine similarity between
vectors from two different models is meaningless and — the dangerous part — does
not raise. It returns confidently wrong pictures. So retrieval filters on the
active model, and a corpus embedded by an older model reports as stale rather
than being silently mixed in.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np

from .base import EmbeddingError

if TYPE_CHECKING:
    import aiosqlite

logger = logging.getLogger(__name__)

CREATE_EMBEDDINGS_SQL = """
CREATE TABLE IF NOT EXISTS pin_embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content_hash TEXT NOT NULL,
    model_key TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    embedded_at TEXT NOT NULL,
    UNIQUE(content_hash, model_key)
);
CREATE INDEX IF NOT EXISTS idx_pin_embeddings_model ON pin_embeddings(model_key);
CREATE INDEX IF NOT EXISTS idx_pin_embeddings_hash ON pin_embeddings(content_hash);
"""


def vector_to_blob(vector: np.ndarray) -> bytes:
    """Serialize a float32 vector for SQLite."""
    return np.asarray(vector, dtype=np.float32).tobytes()


def blob_to_vector(blob: bytes, dim: int) -> np.ndarray:
    """Deserialize a vector, checking it is the length we expected.

    Raises:
        EmbeddingError: If the stored bytes do not match ``dim``.
    """
    vector = np.frombuffer(blob, dtype=np.float32)
    if vector.size != dim:
        raise EmbeddingError(
            f"Stored vector has {vector.size} dimensions but {dim} were expected — "
            f"the row was probably written by a different model."
        )
    return vector


@dataclass(frozen=True, slots=True)
class Coverage:
    """How much of a set of images the active model has embedded.

    Attributes:
        model_key: The model asked about.
        total: Images considered.
        embedded: How many have a vector from this model.
        missing_hashes: Content hashes still needing work.
        stale_hashes: Hashes embedded by some *other* model — present, but
            unusable until re-embedded.
    """

    model_key: str
    total: int
    embedded: int
    missing_hashes: tuple[str, ...] = ()
    stale_hashes: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        """Whether every image is usable with the active model."""
        return self.embedded == self.total

    def describe(self) -> dict[str, Any]:
        """Render for tool responses."""
        out: dict[str, Any] = {
            "model": self.model_key,
            "embedded": self.embedded,
            "total": self.total,
            "complete": self.complete,
        }
        if self.missing_hashes:
            out["missing"] = len(self.missing_hashes)
        if self.stale_hashes:
            out["embedded_by_another_model"] = len(self.stale_hashes)
        return out


class VectorStore:
    """Reads and writes vectors, refusing to mix models."""

    def __init__(self, db: aiosqlite.Connection, model_key: str, dim: int):
        """
        Args:
            db: Open connection.
            model_key: The active embedding model. Everything read or written
                through this store belongs to it.
            dim: Vector length for that model.
        """
        self._db = db
        self._model_key = model_key
        self._dim = dim

    @property
    def model_key(self) -> str:
        """The active model."""
        return self._model_key

    async def init_schema(self) -> None:
        """Create the embeddings table, moving aside an incompatible namesake."""
        from ..database import ensure_table_shape

        await ensure_table_shape(
            self._db,
            "pin_embeddings",
            {"content_hash", "model_key", "dim", "vector", "embedded_at"},
        )
        await self._db.executescript(CREATE_EMBEDDINGS_SQL)
        await self._db.commit()

    async def put_many(self, hashes: list[str], vectors: np.ndarray) -> int:
        """Store vectors for the given content hashes.

        Re-embedding the same image with the same model overwrites in place, so
        a retried batch is harmless.

        Raises:
            EmbeddingError: On a count or dimension mismatch.
        """
        array = np.asarray(vectors, dtype=np.float32)
        if array.ndim != 2:
            raise EmbeddingError(f"Expected a 2-D array of vectors, got shape {array.shape}")
        if len(hashes) != array.shape[0]:
            raise EmbeddingError(
                f"{len(hashes)} hashes but {array.shape[0]} vectors — refusing to guess "
                f"which belongs to which."
            )
        if array.shape[1] != self._dim:
            raise EmbeddingError(
                f"{self._model_key} produces {self._dim}-dimensional vectors but "
                f"{array.shape[1]} arrived."
            )

        now = datetime.now(UTC).isoformat()
        await self._db.executemany(
            """
            INSERT INTO pin_embeddings (content_hash, model_key, dim, vector, embedded_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(content_hash, model_key) DO UPDATE SET
                vector = excluded.vector,
                dim = excluded.dim,
                embedded_at = excluded.embedded_at
            """,
            [
                (h, self._model_key, self._dim, vector_to_blob(array[i]), now)
                for i, h in enumerate(hashes)
            ],
        )
        await self._db.commit()
        logger.info("Stored %d vectors for %s", len(hashes), self._model_key)
        return len(hashes)

    async def get_matrix(self, hashes: list[str]) -> tuple[np.ndarray, list[str]]:
        """Load vectors for the hashes that have them under the active model.

        Returns:
            ``(matrix, found_hashes)`` where matrix has shape
            (len(found_hashes), dim) and row order matches ``found_hashes``.
            Hashes without a vector are simply absent — callers should check
            :meth:`coverage` first if that matters.
        """
        if not hashes:
            return np.zeros((0, self._dim), dtype=np.float32), []

        placeholders = ",".join("?" for _ in hashes)
        cursor = await self._db.execute(
            f"""
            SELECT content_hash, dim, vector FROM pin_embeddings
            WHERE model_key = ? AND content_hash IN ({placeholders})
            """,
            (self._model_key, *hashes),
        )
        rows = await cursor.fetchall()
        if not rows:
            return np.zeros((0, self._dim), dtype=np.float32), []

        found: list[str] = []
        vectors: list[np.ndarray] = []
        for row in rows:
            content_hash, dim, blob = row[0], row[1], row[2]
            vectors.append(blob_to_vector(blob, dim))
            found.append(content_hash)
        return np.vstack(vectors).astype(np.float32), found

    async def coverage(self, hashes: list[str]) -> Coverage:
        """Report which images are usable with the active model.

        Distinguishes "never embedded" from "embedded by a different model",
        because the second case means a provider or version changed and the
        board needs re-embedding rather than first-time work.
        """
        if not hashes:
            return Coverage(model_key=self._model_key, total=0, embedded=0)

        placeholders = ",".join("?" for _ in hashes)
        cursor = await self._db.execute(
            f"""
            SELECT content_hash, model_key FROM pin_embeddings
            WHERE content_hash IN ({placeholders})
            """,
            tuple(hashes),
        )
        rows = await cursor.fetchall()

        mine: set[str] = set()
        others: set[str] = set()
        for content_hash, model_key in rows:
            (mine if model_key == self._model_key else others).add(content_hash)

        missing = [h for h in hashes if h not in mine]
        stale = [h for h in missing if h in others]
        return Coverage(
            model_key=self._model_key,
            total=len(hashes),
            embedded=len(hashes) - len(missing),
            missing_hashes=tuple(missing),
            stale_hashes=tuple(stale),
        )

    async def models_present(self) -> dict[str, int]:
        """Every model with vectors in this database, and how many each has.

        Useful for spotting a half-migrated corpus after a provider switch.
        """
        cursor = await self._db.execute(
            "SELECT model_key, COUNT(*) FROM pin_embeddings GROUP BY model_key"
        )
        return {row[0]: row[1] for row in await cursor.fetchall()}
