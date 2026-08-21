"""Hosted image and text embedding, and the vectors it produces.

Images are embedded once, offline, and cached against their content hash
forever. Query text is embedded on the interactive path, so it is cached too.
Both come from the same model — they have to, since a text vector is only
comparable to an image vector when one model produced both.
"""

from __future__ import annotations

from .adapters import CohereEmbedder
from .base import Embedder, EmbedderProfile, EmbeddingError, normalize
from .query_cache import QueryVectorCache, normalize_query
from .registry import EmbedderRegistry, get_embedder_registry
from .store import Coverage, VectorStore, blob_to_vector, vector_to_blob

__all__ = [
    "CohereEmbedder",
    "Coverage",
    "Embedder",
    "EmbedderProfile",
    "EmbedderRegistry",
    "EmbeddingError",
    "QueryVectorCache",
    "VectorStore",
    "blob_to_vector",
    "get_embedder_registry",
    "normalize",
    "normalize_query",
    "vector_to_blob",
]
