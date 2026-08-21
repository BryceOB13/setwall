"""The embedder contract and the facts about each hosted embedding model.

Same shape as the generation layer: what merely differs between providers is
data, and adapters stay thin. The one non-negotiable property is
``shared_image_text_space`` — this system retrieves images using a text
description, which is only meaningful when both come from a model that puts
them in one comparable space. A profile without it cannot serve the product.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

from ..exceptions import SetwallError

if TYPE_CHECKING:
    import numpy as np

    from ..generation.transport import ImageRef


class EmbeddingError(SetwallError):
    """Raised when embedding fails or is configured incoherently."""


@dataclass(frozen=True, slots=True)
class EmbedderProfile:
    """What one hosted embedding model does, and what it costs.

    Attributes:
        key: Stable identifier, ``provider/model``. Stored beside every vector,
            so changing it invalidates the corpus by design.
        provider: Adapter that serves this profile.
        endpoint: Provider-specific model id or path.
        dimensions: Length of the vectors produced.
        shared_image_text_space: Whether a text vector is cosine-comparable to
            an image vector from this model. Required — retrieval is meaningless
            without it.
        truncatable_dims: Whether shorter prefixes of the vector remain valid
            (Matryoshka-style), which would let us trade recall for storage.
        max_batch_images: Images per request.
        max_image_bytes: Per-image ceiling.
        accepts_image_url: Whether an image can be passed as a URL the provider
            fetches. When true, board pins never leave this machine — their
            Pinterest addresses are already public.
        cost_per_1k_images_usd: For sizing an initial index.
        cost_per_1m_text_tokens_usd: For the query path.
        typical_text_latency_ms: Observed round trip for one short query. This
            lands directly on the interactive path, so it drives model choice
            more than price does.
        rate_limit_note: Free-text limits worth honouring when batching.
        verified: Whether these facts came from official documentation.
        source: Where they came from.
        notes: Human-facing description.
    """

    key: str
    provider: str
    endpoint: str
    dimensions: int
    shared_image_text_space: bool
    truncatable_dims: bool = False
    max_batch_images: int = 1
    max_image_bytes: int | None = None
    accepts_image_url: bool = False
    cost_per_1k_images_usd: float | None = None
    cost_per_1m_text_tokens_usd: float | None = None
    typical_text_latency_ms: float | None = None
    rate_limit_note: str = ""
    verified: bool = False
    source: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if self.dimensions <= 0:
            raise EmbeddingError(f"{self.key}: dimensions must be positive")

    def require_shared_space(self) -> None:
        """Reject a model that cannot support text-to-image retrieval.

        Raises:
            EmbeddingError: If image and text vectors are not comparable.
        """
        if not self.shared_image_text_space:
            raise EmbeddingError(
                f"{self.key} does not place images and text in one comparable space, so a "
                f"scene description cannot retrieve board images. Choose a multimodal "
                f"(CLIP-style) embedding model."
            )

    def estimate_index_cost_usd(self, image_count: int) -> float | None:
        """Rough cost of embedding a corpus once."""
        if self.cost_per_1k_images_usd is None:
            return None
        return round(self.cost_per_1k_images_usd * image_count / 1000, 4)

    def describe(self) -> dict[str, Any]:
        """Render for listing tools."""
        return {
            "key": self.key,
            "dimensions": self.dimensions,
            "shared_image_text_space": self.shared_image_text_space,
            "max_batch_images": self.max_batch_images,
            "accepts_image_url": self.accepts_image_url,
            "cost_per_1k_images_usd": self.cost_per_1k_images_usd,
            "typical_text_latency_ms": self.typical_text_latency_ms,
            "verified": self.verified,
            "notes": self.notes,
        }


@runtime_checkable
class Embedder(Protocol):
    """What every embedding adapter provides.

    Implementations return **unit-normalized** vectors so cosine similarity is a
    plain dot product, which is what makes brute-force retrieval fast enough to
    skip a vector database entirely.
    """

    @property
    def profile(self) -> EmbedderProfile:
        """The model this embedder speaks for."""
        ...

    async def embed_images(self, refs: list[ImageRef]) -> np.ndarray:
        """Embed images, batching internally. Returns shape (len(refs), dim)."""
        ...

    async def embed_text(self, query: str) -> np.ndarray:
        """Embed one query string. Returns shape (dim,)."""
        ...


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale vectors to unit length so dot product equals cosine similarity.

    Zero-length vectors are left alone rather than producing NaN — a degenerate
    embedding should score zero against everything, not poison the ranking.
    """
    import numpy as np

    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim == 1:
        norm = float(np.linalg.norm(array))
        return array if norm == 0.0 else (array / norm).astype(np.float32)

    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return cast("np.ndarray", (array / norms).astype(np.float32))
