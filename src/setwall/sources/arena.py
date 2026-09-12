"""Are.na channels — the highest-value source after Pinterest, and the easiest.

Research on 2026-08-19 rated this the best-fitting candidate: a documented
API; unsigned, non-expiring, full-resolution image URLs; public *and* "closed"
channels readable without authentication; and it is where this product's
users already keep references. ("Closed" restricts who may *add* to a channel,
not who may read it — only ``private`` needs a token.)

**The empty-body case.** The image host can answer **HTTP 202 with an empty
body**. A downloader that trusts a non-4xx status would write a blank image,
embed it, and index the board with holes in it. The downloader treats a 202
or zero bytes as a failed download.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from ..exceptions import SetwallError
from .base import Ownership, SourceImage, SourceResult

logger = logging.getLogger(__name__)

API_BASE = "https://api.are.na/v2"
TIMEOUT_S = 30.0

# The API caps page size at 100 — asking for more is a 400, not a silent clamp.
MAX_PER_PAGE = 100

# Guest tier is 30 requests/minute, so a 2,000-block channel is 20 requests and
# comfortably inside the window. Authenticated tiers go far higher.
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/150.0.0.0 Safari/537.36"
)

_SLUG_RE = re.compile(r"are\.na/(?:[^/]+/)?([a-z0-9][a-z0-9-]*)/?$", re.I)


def channel_slug(ref: str) -> str:
    """Extract a channel slug from a URL, an ``arena:`` ref, or a bare slug.

    Raises:
        SetwallError: If nothing slug-shaped can be found.
    """
    ref = ref.strip().rstrip("/")
    if ref.startswith("arena:"):
        return ref.removeprefix("arena:").strip("/").split("/")[-1]
    match = _SLUG_RE.search(ref)
    if match:
        return match.group(1)
    if re.fullmatch(r"[a-z0-9][a-z0-9-]*", ref, re.I):
        return ref
    raise SetwallError(
        f"{ref!r} is not an Are.na channel. Expected a channel URL, arena:<slug>, "
        f"or a bare slug."
    )


class ArenaSource:
    """Reads image blocks out of an Are.na channel."""

    name = "arena"
    ownership = Ownership.PUBLIC_WEB
    requires_credential = None
    """Optional. ARENA_ACCESS_TOKEN is only needed for a user's *private*
    channels; public and closed channels read anonymously."""

    def handles(self, ref: str) -> bool:
        return "are.na" in ref or ref.startswith("arena:")

    def _headers(self, token: str | None) -> dict[str, str]:
        headers = {"user-agent": USER_AGENT, "accept": "application/json"}
        if token:
            headers["authorization"] = f"Bearer {token}"
        return headers

    async def fetch(
        self, ref: str, *, limit: int = 250, token: str | None = None
    ) -> SourceResult:
        """Page a channel's contents and keep the image blocks.

        Args:
            ref: Channel URL, ``arena:<slug>``, or a bare slug.
            limit: Stop after this many images.
            token: Personal access token, only for private channels.

        Raises:
            SetwallError: If the channel is missing or unreadable.
        """
        slug = channel_slug(ref)
        result = SourceResult(source=self.name, ref=slug, ownership=self.ownership)
        page = 1

        async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
            while len(result.images) < limit:
                resp = await client.get(
                    f"{API_BASE}/channels/{slug}/contents",
                    params={"page": page, "per": MAX_PER_PAGE},
                    headers=self._headers(token),
                )
                if resp.status_code == 404:
                    raise SetwallError(
                        f"No Are.na channel {slug!r}. Private channels need "
                        f"ARENA_ACCESS_TOKEN; public and closed channels do not."
                    )
                if resp.status_code >= 400:
                    raise SetwallError(
                        f"Are.na returned HTTP {resp.status_code} for {slug!r}"
                    )

                body = resp.json()
                blocks = body.get("contents") or []
                result.pages += 1
                for block in blocks:
                    image = _arena_image(block)
                    if image is not None:
                        result.images.append(image)
                    if len(result.images) >= limit:
                        break

                total_pages = int(body.get("total_pages") or 1)
                if page >= total_pages or not blocks:
                    break
                page += 1

        result.truncated = len(result.images) >= limit
        logger.info(
            "Are.na %s -> %d image block(s) over %d page(s)",
            slug, len(result.images), result.pages,
        )
        return result


def _arena_image(block: dict[str, Any]) -> SourceImage | None:
    """Keep image blocks; drop text, links and nested channels.

    A channel interleaves block classes. Treating a link block as an image is
    how a channel silently gains members it does not have.
    """
    if (block.get("class") or "").lower() != "image":
        return None
    image = block.get("image") or {}
    original = (image.get("original") or {}).get("url") or image.get("src")
    if not original:
        return None

    variants = {
        size: (image.get(size) or {}).get("url")
        for size in ("thumb", "square", "display", "large")
        if isinstance(image.get(size), dict) and (image.get(size) or {}).get("url")
    }
    # v2 carries no pixel dimensions anywhere — `original` is {url, file_size}
    # only, and the sized variants hold a bare url. Verified against the live API
    # 2026-08-19. Dimensions therefore come from the downloaded file, which is
    # where they are authoritative anyway; reading them from the API here would
    # silently yield None and look like missing data rather than an absent field.
    original_meta = image.get("original") or {}
    return SourceImage(
        source_id=f"arena:{block.get('id')}",
        image_url=original,
        title=block.get("title") or None,
        description=(block.get("description") or None),
        page_url=f"https://www.are.na/block/{block.get('id')}",
        variants={k: v for k, v in variants.items() if v},
        metadata={
            "content_type": image.get("content_type"),
            "file_size": original_meta.get("file_size"),
            "filename": image.get("filename"),
            "updated_at": block.get("updated_at"),
        },
    )
