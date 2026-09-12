"""Where images come from, as a protocol rather than eight bespoke clients.

Pinterest was the first source and is not the interesting one. What matters is
that a reference library lives wherever its owner already keeps it — Are.na, a
Figma file, a Dropbox folder, a local Eagle library — and that adding the next
one is a small class, not a new ingestion path.

This is the same move ``providers.toml`` made for generation: everything that
merely *differs* between sources (auth shape, pagination, which field holds the
full-resolution URL) is data or a thin adapter, while the pipeline behind it —
download, content-hash, embed, rank — never learns any source's name.

Two distinctions the protocol has to carry, because getting either wrong is
expensive:

**Whose library is it.** A user's own curated references and a public museum
corpus are both images, and they are not the same asset. Only the second may be
embedded once and shared across every tenant, because only the second is
public-domain. That is the dedup privacy boundary, and it is a column here
rather than a convention.

**Whether the source can be searched or only listed.** A board is enumerated:
you fetch all of it. A 502,257-object museum collection is queried: you filter
first and fetch what survives. Conflating the two produces either a $400
embedding bill or a source that cannot answer a question.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable


class Ownership(StrEnum):
    """Who the images belong to, which decides whether vectors may be pooled."""

    USER = "user"
    """The user's own library. Never shared across tenants."""

    PUBLIC_DOMAIN = "public_domain"
    """CC0 or equivalent. Embed once, serve every tenant, forever."""

    PUBLIC_WEB = "public_web"
    """Publicly reachable but not licence-cleared. Poolable, rights ride on the user."""

    @property
    def poolable(self) -> bool:
        """Whether one embedding may serve more than one account."""
        return self is not Ownership.USER


@dataclass(frozen=True, slots=True)
class SourceImage:
    """One image from any source, in the only shape ingestion needs.

    ``metadata`` is deliberately untyped and deliberately kept. A museum object
    carries date, culture, medium and department; that structure is what makes a
    half-million-object corpus usable as a *filtered* corpus rather than a
    haystack, and discarding it at the adapter boundary would be the expensive
    mistake.
    """

    source_id: str
    image_url: str
    title: str | None = None
    description: str | None = None
    page_url: str | None = None
    width: int | None = None
    height: int | None = None
    variants: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def embed_url(self, prefer: str = "474x") -> str:
        """The variant worth embedding.

        Retrieval does not need the resolution generation needs, and on sources
        that expose several widths the small one is a real cost dial — roughly
        four times cheaper per image on Cohere's pixel-based pricing.
        """
        return self.variants.get(prefer) or self.image_url


@dataclass(slots=True)
class SourceResult:
    """What one fetch returned, and what it cost to get."""

    source: str
    ref: str
    ownership: Ownership
    images: list[SourceImage] = field(default_factory=list)
    pages: int = 0
    truncated: bool = False
    cursor: str | None = None
    """Resume token. A job that dies mid-fetch continues rather than restarts."""

    def describe(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "ref": self.ref,
            "ownership": self.ownership.value,
            "images": len(self.images),
            "pages": self.pages,
            "truncated": self.truncated,
            "poolable": self.ownership.poolable,
        }


@runtime_checkable
class Source(Protocol):
    """Resolves a reference into images. The whole contract."""

    name: str
    ownership: Ownership
    requires_credential: str | None

    def handles(self, ref: str) -> bool:
        """Whether this source recognises the reference."""
        ...

    async def fetch(self, ref: str, *, limit: int = 250) -> SourceResult:
        """Resolve a reference into images."""
        ...


@runtime_checkable
class SearchableSource(Source, Protocol):
    """A corpus too large to enumerate, which must be filtered before it is fetched.

    The museum collections are the reason this exists. The Met alone holds
    502,257 objects; embedding all of them would cost several hundred dollars and
    produce a haystack. Structured filters — period, culture, medium, department
    — turn that into a corpus you can actually aim.
    """

    async def search(
        self, query: str, *, filters: dict[str, Any] | None = None, limit: int = 50
    ) -> SourceResult:
        """Find images matching a text query and structured filters."""
        ...
