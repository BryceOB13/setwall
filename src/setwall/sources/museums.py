"""Museum open-access collections as a filterable stock corpus.

These collections publish their open-access objects as CC0 through documented
APIs, which is why they are the fill-the-gap corpus here. Only objects marked
public domain or CC0 are returned.

**The corpus problem, and why enumeration is the wrong instinct.** The Met holds
**502,257 objects** (measured 2026-08-19). Embedding all of them costs roughly
$400 and produces a haystack — a half-million vectors in which "a chair" matches
four thousand things equally well. Ranking does not fix that; it never sees the
distinction between a Ming dynasty chair and a Shaker one because the query
vector cannot express "Ming".

The metadata can. Museum objects are catalogued by people, over decades, with
period, culture, medium, department and classification attached. **Filter on that
structure first, embed what survives.** A search for eighteenth-century European
paintings of interiors returns a handful of objects, not a haystack, and costs
cents to embed.

So the corpus is *queried*, never *ingested*:

    "an 18th century French salon"
        -> filter: dateBegin=1700 dateEnd=1799, medium=Paintings, hasImages
        -> ~40 candidate objects
        -> embed those, rank against the facet, keep the best 4

**And the embeddings pool.** These are public-domain images, so one embedding
serves every tenant forever — the dedup boundary the billing design already
draws: an image already embedded costs nothing to index again.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

import httpx

from ..exceptions import SetwallError
from .base import Ownership, SourceImage, SourceResult

logger = logging.getLogger(__name__)

MET_BASE = "https://collectionapi.metmuseum.org/public/collection/v1"
SI_BASE = "https://api.si.edu/openaccess/api/v1.0"

USER_AGENT = "Setwall/0.1 (reference indexing; contact via repository)"
TIMEOUT_S = 30.0

# The Met asks for no key and publishes no hard limit, but it is a free public
# service and a burst of five hundred object lookups is rude. Object detail is
# one request per object, so this is the number that decides how hard we lean.
MET_CONCURRENCY = 8

# Filters the Met's search endpoint understands. Confirmed live 2026-08-19:
# hasImages + dateBegin + dateEnd + medium narrowed 'interior' to a single
# object, so these compose rather than being ignored.
MET_FILTERS = (
    "hasImages", "dateBegin", "dateEnd", "medium", "geoLocation",
    "departmentId", "isHighlight", "artistOrCulture", "title", "tags",
)


class MetMuseumSource:
    """The Metropolitan Museum of Art open-access collection.

    Keyless, CC0 on public-domain objects, and the images are full-resolution
    originals on a durable host.
    """

    name = "met"
    ownership = Ownership.PUBLIC_DOMAIN
    requires_credential = None

    def __init__(self, *, concurrency: int = MET_CONCURRENCY):
        self._sem = asyncio.Semaphore(concurrency)

    def handles(self, ref: str) -> bool:
        return ref.startswith(("met:", "https://www.metmuseum.org/art/collection/"))

    async def fetch(self, ref: str, *, limit: int = 250) -> SourceResult:
        """Resolve explicit object ids — ``met:436105,437133``.

        Enumeration of the whole collection is deliberately not offered. Half a
        million objects is a search problem, not a listing problem.
        """
        ids = [p for p in ref.removeprefix("met:").replace("/", ",").split(",") if p.isdigit()]
        if not ids:
            raise SetwallError(
                f"{ref!r} names no Met object ids. Use met:436105 or search() instead — "
                f"the collection has over 500,000 objects and is not enumerable."
            )
        async with httpx.AsyncClient(
            timeout=TIMEOUT_S, headers={"user-agent": USER_AGENT}
        ) as client:
            images = await self._objects(client, ids[:limit])
        return SourceResult(
            source=self.name, ref=ref, ownership=self.ownership, images=images, pages=1
        )

    async def search(
        self, query: str, *, filters: dict[str, Any] | None = None, limit: int = 50
    ) -> SourceResult:
        """Filter the collection by metadata, then fetch what survives.

        Args:
            query: Free text, matched against the catalogue.
            filters: Any of ``MET_FILTERS``. ``hasImages`` defaults on, because
                an object with no image cannot serve as a reference and fetching
                it wastes a request.
            limit: Objects to resolve. Each costs one request, so this is the
                real cost dial.

        Returns:
            Public-domain objects only. Rights-restricted objects are dropped
            rather than returned with a warning: this source returns
            public-domain objects or nothing.
        """
        params: dict[str, Any] = {"q": query, "hasImages": "true"}
        for key, value in (filters or {}).items():
            if key not in MET_FILTERS:
                raise SetwallError(
                    f"The Met does not filter on {key!r}. Available: {', '.join(MET_FILTERS)}"
                )
            params[key] = value

        async with httpx.AsyncClient(
            timeout=TIMEOUT_S, headers={"user-agent": USER_AGENT}
        ) as client:
            resp = await client.get(f"{MET_BASE}/search", params=params)
            if resp.status_code >= 400:
                raise SetwallError(f"Met search returned HTTP {resp.status_code}")
            body = resp.json()
            ids = [str(i) for i in (body.get("objectIDs") or [])]
            total = int(body.get("total") or 0)
            images = await self._objects(client, ids[:limit])

        logger.info(
            "Met search %r matched %d object(s); resolved %d, kept %d public-domain",
            query, total, min(len(ids), limit), len(images),
        )
        return SourceResult(
            source=self.name, ref=f"search:{query}", ownership=self.ownership,
            images=images, pages=1, truncated=total > limit,
        )

    async def _objects(self, client: httpx.AsyncClient, ids: list[str]) -> list[SourceImage]:
        async def one(object_id: str) -> SourceImage | None:
            async with self._sem:
                try:
                    resp = await client.get(f"{MET_BASE}/objects/{object_id}")
                except httpx.HTTPError:
                    return None
            if resp.status_code != 200:
                return None
            return _met_image(resp.json())

        results = await asyncio.gather(*(one(i) for i in ids))
        return [r for r in results if r is not None]


def _met_image(obj: dict[str, Any]) -> SourceImage | None:
    """Turn a Met object into a reference, or drop it.

    Two objects are dropped and both would otherwise be silent failures: one
    with no primary image (the catalogue lists many), and one that is not public
    domain (its image cannot be sent to a model at all).
    """
    image_url = obj.get("primaryImage")
    if not image_url or not obj.get("isPublicDomain"):
        return None

    variants: dict[str, str] = {}
    if obj.get("primaryImageSmall"):
        variants["small"] = obj["primaryImageSmall"]

    return SourceImage(
        source_id=f"met:{obj.get('objectID')}",
        image_url=image_url,
        title=obj.get("title") or None,
        description=(obj.get("objectName") or None),
        page_url=obj.get("objectURL") or None,
        variants=variants,
        # Kept in full: this structure is what makes half a million objects
        # aimable instead of a haystack.
        metadata={
            "date": obj.get("objectDate"),
            "date_begin": obj.get("objectBeginDate"),
            "date_end": obj.get("objectEndDate"),
            "culture": obj.get("culture") or None,
            "period": obj.get("period") or None,
            "medium": obj.get("medium") or None,
            "classification": obj.get("classification") or None,
            "department": obj.get("department") or None,
            "artist": obj.get("artistDisplayName") or None,
            "additional_images": len(obj.get("additionalImages") or []),
            "license": "CC0",
        },
    )


class SmithsonianSource:
    """Smithsonian Open Access — millions of CC0 objects across 19 museums.

    Needs a free key from api.data.gov. Unlike the Met it exposes a ``cc0``
    filter directly in the query language, so rights filtering happens server
    side rather than by discarding results after paying for them.
    """

    name = "smithsonian"
    ownership = Ownership.PUBLIC_DOMAIN
    requires_credential = "SMITHSONIAN_API_KEY"

    def handles(self, ref: str) -> bool:
        return ref.startswith("si:")

    def _key(self) -> str:
        key = os.environ.get("SMITHSONIAN_API_KEY", "").strip()
        if not key:
            raise SetwallError(
                "Smithsonian Open Access needs SMITHSONIAN_API_KEY. It is free and "
                "issued immediately at https://api.data.gov/signup/ — no review."
            )
        return key

    async def fetch(self, ref: str, *, limit: int = 250) -> SourceResult:
        return await self.search(ref.removeprefix("si:"), limit=limit)

    async def search(
        self, query: str, *, filters: dict[str, Any] | None = None, limit: int = 50
    ) -> SourceResult:
        """Search CC0 objects that actually carry an online image.

        The ``online_media_type`` and ``media_usage`` terms are what separate a
        catalogue record from a usable reference; without them most results are
        objects with no picture.
        """
        terms = [query, 'online_media_type:"Images"', "media_usage:CC0"]
        for key, value in (filters or {}).items():
            terms.append(f'{key}:"{value}"')

        # The key rides in a HEADER, never the URL: httpx INFO-logs every
        # request URL, so a ?api_key=... query param writes the credential to
        # the server log in cleartext on every successful search.
        # api.data.gov accepts X-Api-Key.
        async with httpx.AsyncClient(
            timeout=TIMEOUT_S,
            headers={"user-agent": USER_AGENT, "X-Api-Key": self._key()},
        ) as client:
            resp = await client.get(
                f"{SI_BASE}/search",
                params={"q": " AND ".join(terms), "rows": min(limit, 100)},
            )
        if resp.status_code == 403:
            raise SetwallError("Smithsonian rejected SMITHSONIAN_API_KEY (HTTP 403).")
        if resp.status_code >= 400:
            raise SetwallError(f"Smithsonian search returned HTTP {resp.status_code}")

        rows = ((resp.json().get("response") or {}).get("rows")) or []
        images = [img for img in (_si_image(r) for r in rows) if img is not None]
        logger.info("Smithsonian search %r -> %d usable image(s)", query, len(images))
        return SourceResult(
            source=self.name, ref=f"search:{query}", ownership=self.ownership,
            images=images, pages=1,
        )


def _si_image(row: dict[str, Any]) -> SourceImage | None:
    """Pull the first usable image out of a Smithsonian record."""
    descriptive = ((row.get("content") or {}).get("descriptiveNonRepeating")) or {}
    media = (descriptive.get("online_media") or {}).get("media") or []
    chosen = next((m for m in media if m.get("content") and m.get("type") == "Images"), None)
    if not chosen:
        return None
    content = chosen["content"]
    # IDS deliveryService returns FULL-RESOLUTION museum scans — measured 79M
    # pixels on a garment scan, over Cohere's 50M-pixel ceiling. The service
    # takes a max longest-edge parameter, so a bounded variant is one query
    # param: retrieval never needs scan resolution, and every pixel embedded is
    # billed. The untouched original stays as image_url for generation.
    separator = "&" if "?" in content else "?"
    variants = {"small": f"{content}{separator}max=800"}
    if chosen.get("thumbnail"):
        variants["thumbnail"] = chosen["thumbnail"]
    return SourceImage(
        source_id=f"si:{row.get('id')}",
        image_url=content,
        title=row.get("title") or None,
        page_url=descriptive.get("record_link") or None,
        variants=variants,
        metadata={
            "unit": row.get("unitCode"),
            "usage": (chosen.get("usage") or {}).get("access"),
            "license": "CC0",
        },
    )
