"""Cohere Embed v4 adapter.

Chosen as the default because its own semantic-search documentation performs
exactly this product's operation end to end: images embedded as
``search_document``, a natural-language scene embedded as ``search_query``, and
the text vector compared directly against the image vectors. Retrieval by
description is the whole product, so being able to point at a first-party
example of it mattered more than price.

Two properties shape this code. Images go as base64 data URIs — the Embed API
takes no URLs, unlike Cohere's Chat API — which costs little because the
scraper already caches every pin on disk. And ``input_type`` must differ
between indexing and querying; sending the wrong one silently degrades
retrieval rather than failing, so it is not left to callers.
"""

from __future__ import annotations

import base64
import logging
import os
from typing import TYPE_CHECKING, Any, cast

import httpx
import numpy as np

from ..base import EmbedderProfile, EmbeddingError, normalize

if TYPE_CHECKING:
    from ...generation.transport import ImageRef

logger = logging.getLogger(__name__)

API_URL = "https://api.cohere.com/v2/embed"
TIMEOUT_S = 120.0

INPUT_TYPE_DOCUMENT = "search_document"
INPUT_TYPE_QUERY = "search_query"


def _api_key() -> str:
    """Read the Cohere credential.

    Raises:
        EmbeddingError: If it is absent.
    """
    key = os.environ.get("COHERE_API_KEY")
    if not key:
        raise EmbeddingError(
            "Cohere embeddings require COHERE_API_KEY. Get one at "
            "https://dashboard.cohere.com/api-keys"
        )
    return key


class CohereEmbedder:
    """Embeds images and text into Cohere's shared multimodal space."""

    def __init__(self, profile: EmbedderProfile, *, output_dimension: int | None = None):
        """
        Args:
            profile: The registered Cohere profile.
            output_dimension: Optional Matryoshka truncation (1024/512/256).
                Shorter vectors cost less to store and search, at some recall.

        Raises:
            EmbeddingError: If the profile cannot serve text-to-image retrieval,
                or truncation is requested on a model that lacks it.
        """
        profile.require_shared_space()
        if output_dimension is not None and not profile.truncatable_dims:
            raise EmbeddingError(
                f"{profile.key} does not support dimension truncation; drop output_dimension."
            )
        self._profile = profile
        self._output_dimension = output_dimension

    @property
    def profile(self) -> EmbedderProfile:
        """The model this embedder speaks for."""
        return self._profile

    @property
    def dimensions(self) -> int:
        """Vector length actually produced, accounting for truncation."""
        return self._output_dimension or self._profile.dimensions

    @property
    def model_key(self) -> str:
        """Registry key, stored beside every vector."""
        return self._profile.key

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {_api_key()}",
            "Content-Type": "application/json",
        }

    def _body(self, *, input_type: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self._profile.endpoint,
            "input_type": input_type,
            "embedding_types": ["float"],
        }
        if self._output_dimension is not None:
            body["output_dimension"] = self._output_dimension
        return body

    def _data_uri(self, ref: ImageRef) -> str:
        """Encode one image the way the Embed API requires.

        Raises:
            EmbeddingError: If the image exceeds the per-image ceiling.
        """
        data = ref.read_bytes()
        limit = self._profile.max_image_bytes
        if limit is not None and len(data) > limit:
            raise EmbeddingError(
                f"Image is {len(data)} bytes, over {self._profile.key}'s {limit}-byte limit. "
                f"Embed a smaller Pinterest size variant — retrieval does not need the "
                f"resolution that generation does."
            )
        return f"data:{ref.mime};base64,{base64.b64encode(data).decode('ascii')}"

    async def embed_images(self, refs: list[ImageRef]) -> np.ndarray:
        """Embed images, batching to the profile's limit.

        Returns:
            Unit-normalized vectors, shape ``(len(refs), dimensions)``, in the
            order the refs were given.
        """
        if not refs:
            return np.zeros((0, self.dimensions), dtype=np.float32)

        batch_size = max(1, self._profile.max_batch_images)
        chunks: list[np.ndarray] = []
        for start in range(0, len(refs), batch_size):
            batch = refs[start : start + batch_size]
            body = self._body(input_type=INPUT_TYPE_DOCUMENT)
            body["inputs"] = [
                {"content": [{"type": "image", "image": self._data_uri(r)}]} for r in batch
            ]
            logger.info(
                "Cohere embed: %d image(s) [%d-%d of %d]",
                len(batch), start, start + len(batch), len(refs),
            )
            chunks.append(await self._post(body))
        return np.vstack(chunks).astype(np.float32)

    async def embed_text(self, query: str) -> np.ndarray:
        """Embed one scene description as a retrieval query.

        Uses ``search_query`` rather than ``search_document``. The distinction
        is not cosmetic — Cohere embeds the two asymmetrically, and using the
        document type for a query quietly worsens ranking instead of erroring.
        """
        if not query.strip():
            raise EmbeddingError("Cannot embed an empty query")
        body = self._body(input_type=INPUT_TYPE_QUERY)
        body["inputs"] = [{"content": [{"type": "text", "text": query}]}]
        return cast("np.ndarray", (await self._post(body))[0])

    async def _post(self, body: dict[str, Any]) -> np.ndarray:
        """Call the Embed API and return normalized vectors."""
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT_S) as http:
                resp = await http.post(API_URL, headers=self._headers(), json=body)
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"Cohere embed request failed: {exc}") from exc

        if resp.status_code == 429:
            raise EmbeddingError(
                f"Cohere rate limit hit ({self._profile.rate_limit_note or 'see docs'}). "
                f"Back off and resume — vectors already stored are keyed by content hash, "
                f"so nothing is re-embedded."
            )
        if resp.status_code >= 400:
            raise EmbeddingError(
                f"Cohere embed HTTP {resp.status_code}: {resp.text[:400]}"
            )

        vectors = _extract_vectors(resp.json())
        if vectors.shape[1] != self.dimensions:
            raise EmbeddingError(
                f"{self._profile.key} returned {vectors.shape[1]}-dimensional vectors but "
                f"{self.dimensions} were expected."
            )
        return normalize(vectors)


def _extract_vectors(body: dict[str, Any]) -> np.ndarray:
    """Pull float vectors out of an Embed response.

    Raises:
        EmbeddingError: If the response carries no float embeddings.
    """
    embeddings = body.get("embeddings")
    floats = None
    if isinstance(embeddings, dict):
        floats = embeddings.get("float")
    elif isinstance(embeddings, list):
        floats = embeddings

    if not floats:
        raise EmbeddingError(
            f"Cohere response contained no float embeddings: {str(body)[:300]}"
        )
    return np.asarray(floats, dtype=np.float32)
