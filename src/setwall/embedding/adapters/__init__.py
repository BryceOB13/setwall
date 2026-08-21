"""Embedding provider adapters.

Each turns an :class:`~..base.EmbedderProfile` into calls against one hosted
API. Adapters stay thin because what merely differs between providers —
dimensions, batch size, price, whether URLs are accepted — lives in
``embedders.toml``.
"""

from __future__ import annotations

from .cohere import CohereEmbedder

__all__ = ["CohereEmbedder"]
