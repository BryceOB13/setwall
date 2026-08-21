"""Loading embedder profiles from ``embedders.toml``.

Same pattern as the generation registry: the facts are data, so switching
models is a config change. That is safe here only because every stored vector
records the model that produced it — see :mod:`.store`.
"""

from __future__ import annotations

import logging
import os
import tomllib
from pathlib import Path
from typing import Any

from .base import EmbedderProfile, EmbeddingError

logger = logging.getLogger(__name__)

DEFAULT_PROFILE_PATH = Path(__file__).with_name("embedders.toml")
DEFAULT_EMBEDDER = "cohere/embed-v4"
ENV_EMBEDDER = "EMBEDDING_MODEL"


class EmbedderRegistry:
    """Loaded embedder profiles."""

    def __init__(self, profiles: dict[str, EmbedderProfile]):
        self._profiles = profiles

    @classmethod
    def load(cls, path: Path | None = None) -> EmbedderRegistry:
        """Load profiles from TOML.

        Raises:
            EmbeddingError: If the file is missing, malformed, or empty.
        """
        target = path or DEFAULT_PROFILE_PATH
        try:
            raw = tomllib.loads(target.read_text())
        except FileNotFoundError as exc:
            raise EmbeddingError(f"Embedder profiles not found: {target}") from exc
        except tomllib.TOMLDecodeError as exc:
            raise EmbeddingError(f"Malformed embedder profiles in {target}: {exc}") from exc

        profiles: dict[str, EmbedderProfile] = {}
        for key, body in (raw.get("embedder") or {}).items():
            profiles[key] = _profile_from_toml(key, body)
        if not profiles:
            raise EmbeddingError(f"No embedders defined in {target}")
        return cls(profiles)

    def get(self, key: str) -> EmbedderProfile:
        """Look up one profile.

        Raises:
            EmbeddingError: If it is not registered.
        """
        try:
            return self._profiles[key]
        except KeyError:
            raise EmbeddingError(
                f"Unknown embedder {key!r}. Registered: {', '.join(sorted(self._profiles))}"
            ) from None

    def all(self) -> list[EmbedderProfile]:
        """Every registered profile."""
        return list(self._profiles.values())

    def active(self) -> EmbedderProfile:
        """The profile this process should use.

        Chosen by ``EMBEDDING_MODEL`` when set, otherwise the default. The
        result is validated for a shared image-text space, so a model that
        cannot serve text-to-image retrieval fails at startup rather than
        returning nonsense at query time.
        """
        key = os.environ.get(ENV_EMBEDDER) or DEFAULT_EMBEDDER
        profile = self.get(key)
        profile.require_shared_space()
        return profile

    def cheapest(self) -> EmbedderProfile:
        """The lowest per-image profile with a known price."""
        priced = [p for p in self._profiles.values() if p.cost_per_1k_images_usd is not None]
        if not priced:
            raise EmbeddingError("No embedder profile carries a price")
        return min(priced, key=lambda p: p.cost_per_1k_images_usd or float("inf"))

    def fastest_ingest(self) -> EmbedderProfile:
        """The profile with the largest image batch, which dominates backfill time."""
        return max(self._profiles.values(), key=lambda p: p.max_batch_images)


def _profile_from_toml(key: str, body: dict[str, Any]) -> EmbedderProfile:
    """Build one profile, requiring the fields that cannot be guessed."""
    for required in ("dimensions", "shared_image_text_space"):
        if required not in body:
            raise EmbeddingError(f"Embedder {key!r} is missing {required!r}")

    return EmbedderProfile(
        key=key,
        provider=body.get("provider", key.split("/", 1)[0]),
        endpoint=body.get("endpoint", ""),
        dimensions=int(body["dimensions"]),
        shared_image_text_space=bool(body["shared_image_text_space"]),
        truncatable_dims=bool(body.get("truncatable_dims", False)),
        max_batch_images=int(body.get("max_batch_images", 1)),
        max_image_bytes=body.get("max_image_bytes"),
        accepts_image_url=bool(body.get("accepts_image_url", False)),
        cost_per_1k_images_usd=body.get("cost_per_1k_images_usd"),
        cost_per_1m_text_tokens_usd=body.get("cost_per_1m_text_tokens_usd"),
        typical_text_latency_ms=body.get("typical_text_latency_ms"),
        rate_limit_note=body.get("rate_limit_note", ""),
        verified=bool(body.get("verified", False)),
        source=body.get("source", ""),
        notes=body.get("notes", ""),
    )


_REGISTRY: EmbedderRegistry | None = None


def get_embedder_registry(path: Path | None = None, *, reload: bool = False) -> EmbedderRegistry:
    """Process-wide registry, loaded once."""
    global _REGISTRY
    if _REGISTRY is None or reload or path is not None:
        _REGISTRY = EmbedderRegistry.load(path)
    return _REGISTRY
