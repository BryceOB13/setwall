"""Directors' Library — an open WordPress REST index of music videos,
commercials and shorts with full crew credits.

What it gives us that nothing else does: the credit block (Director, DoP,
Editor, Colorist, Production Company…) and taxonomies for aspect ratio,
location, agency, label, festival, award and film school. Credits live in
the rendered post body, not in a field, so they are read with
``label_values``. Thumbnails are the site's ``og:image``; recorded as a URL,
never fetched.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from ._html import first_embed, label_values, parse_html, year_of

if TYPE_CHECKING:
    from ._polite import PoliteFetcher

BASE = "https://directorslibrary.com"
SOURCE = "directors_library"
CREDIT_LABELS = [
    "Director", "DoP", "DOP", "Director of Photography", "Cinematographer", "Editor",
    "Colorist", "Colourist", "Production Company", "Producer", "Agency", "Artist", "Client",
    "VFX", "Production Designer",
]
_CREDIT_ALIASES = {"DoP": "DoP", "DOP": "DoP", "Director of Photography": "DoP",
                   "Cinematographer": "DoP", "Colourist": "Colorist"}
_KIND_BY_CATEGORY = (("commercial", "campaign"), ("advert", "campaign"), ("brand", "campaign"))


def _terms(video: dict[str, Any]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for group in (video.get("_embedded") or {}).get("wp:term") or []:
        for term in group or []:
            tax = str(term.get("taxonomy") or "")
            name = str(term.get("name") or "").strip()
            if tax and name:
                out.setdefault(tax, []).append(name)
    return out


def _first(terms: dict[str, list[str]], key: str) -> str | None:
    values = terms.get(key) or []
    return values[0] if values else None


def video_to_ref(video: dict[str, Any]) -> dict[str, Any] | None:
    """One ``/wp-json/wp/v2/video/{id}?_embed=1`` document as a reference row."""
    vid = video.get("id")
    title = parse_html(str((video.get("title") or {}).get("rendered") or "")).text.strip()
    if not vid or not title:
        return None
    body = parse_html(str((video.get("content") or {}).get("rendered") or ""))
    credits = label_values(body.lines, CREDIT_LABELS)
    creators = {_CREDIT_ALIASES.get(k, k): v for k, v in credits.items()}
    terms = _terms(video)
    categories = [c.lower() for c in terms.get("category", [])]
    kind = "film"
    for needle, k in _KIND_BY_CATEGORY:
        if any(needle in c for c in categories):
            kind = k
            break
    yoast = video.get("yoast_head_json") or {}
    og = yoast.get("og_image") or []
    thumbnail = og[0].get("url") if og and isinstance(og[0], dict) else None
    if not thumbnail:
        media = (video.get("_embedded") or {}).get("wp:featuredmedia") or []
        if media and isinstance(media[0], dict):
            thumbnail = media[0].get("source_url")
    tags = [*terms.get("category", []), *terms.get("post_tag", []), *terms.get("location", []),
            *terms.get("agency", []), *terms.get("record_label", []),
            *terms.get("festival", []), *terms.get("award", []), *terms.get("film-school", [])]
    synopsis = yoast.get("og_description") or yoast.get("description") or (
        body.lines[0] if body.lines else None
    )
    return {
        "source": SOURCE,
        "source_ref": f"{SOURCE}:{vid}",
        "url": video.get("link"),
        "title": title,
        "kind": kind,
        "creators": creators,
        "techniques": [],
        "format": "music video" if any("music" in c for c in categories) else None,
        "aspect_ratio": _first(terms, "aspect_ratio"),
        "year": year_of(str(video.get("date") or "")),
        "country": _first(terms, "location"),
        "synopsis": synopsis,
        "thumbnail_url": thumbnail,
        "embed_url": first_embed(body.iframes),
        "tags": tags,
    }


async def _video(fetcher: PoliteFetcher, video_id: int) -> dict[str, Any] | None:
    doc = await fetcher.get_json(f"{BASE}/wp-json/wp/v2/video/{int(video_id)}",
                                 params={"_embed": "1"})
    return video_to_ref(doc) if isinstance(doc, dict) else None


async def search(fetcher: PoliteFetcher, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
    """``/wp-json/wp/v2/search?subtype=any`` then one video document per hit."""
    hits = await fetcher.get_json(
        f"{BASE}/wp-json/wp/v2/search",
        params={"search": query, "subtype": "any", "per_page": max(1, min(int(limit), 50))},
    )
    rows: list[dict[str, Any]] = []
    for hit in hits or []:
        if not isinstance(hit, dict) or str(hit.get("subtype")) != "video":
            continue
        if len(rows) >= limit or fetcher.remaining == 0:
            break
        ref = await _video(fetcher, int(hit["id"]))
        if ref:
            rows.append(ref)
    return rows


async def by_url(fetcher: PoliteFetcher, url: str) -> list[dict[str, Any]]:
    """A film page URL → its video document, via the slug."""
    path = urlsplit(url).path.rstrip("/")
    slug = path.rsplit("/", 1)[-1]
    if not slug or not re.fullmatch(r"[A-Za-z0-9\-_%]+", slug):
        return []
    docs = await fetcher.get_json(f"{BASE}/wp-json/wp/v2/video",
                                  params={"slug": slug, "_embed": "1"})
    rows = []
    for doc in docs or []:
        ref = video_to_ref(doc) if isinstance(doc, dict) else None
        if ref:
            rows.append(ref)
    return rows
