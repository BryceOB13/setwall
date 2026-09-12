"""Eyecandy (eyecannndy.com) — the technique taxonomy, with exemplar films.

The only site in the sweep with a *named vocabulary* of camera and editing
techniques (dolly zoom, whip pan, match cut…), each page a definition plus
studio-footage GIFs as exemplars. The GIFs are the studios' and are served
from ``asset.eyecannndy.com``; that host is never requested. What we keep:
the technique as a ``kind="technique"`` row, and each exemplar as a
``kind="film"`` row tagged with the technique slug.

Page structure is read defensively — headings, ``og:`` meta, links into
``/breakdown/``, ``/film/`` or ``/director/``, and figure captions of the
shape ``Title (Year) — dir. Name``.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin, urlsplit

from ._html import parse_html, year_of

if TYPE_CHECKING:
    from ._polite import PoliteFetcher

BASE = "https://eyecannndy.com"
ASSET_HOST = "asset.eyecannndy.com"
SOURCE = "eyecandy"
_EXEMPLAR_PATHS = ("/breakdown/", "/film/", "/films/")
_CAPTION_RE = re.compile(
    r"^(?P<title>.+?)\s*(?:\((?P<year>19\d\d|20\d\d)\))?\s*(?:[—–\-|]\s*(?:dir\.?|directed by)?\s*"  # noqa: RUF001
    r"(?P<director>[^—–|]+))?$",  # noqa: RUF001
    re.IGNORECASE,
)


def technique_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")


def _is_asset(url: str) -> bool:
    return urlsplit(url).netloc == ASSET_HOST


def parse_caption(text: str) -> dict[str, Any] | None:
    text = " ".join((text or "").split())
    if len(text) < 2 or len(text) > 160:
        return None
    m = _CAPTION_RE.match(text)
    if not m or not m.group("title"):
        return None
    out: dict[str, Any] = {"title": m.group("title").strip(" -—–")}  # noqa: RUF001
    if m.group("year"):
        out["year"] = int(m.group("year"))
    director = (m.group("director") or "").strip(" .")
    if director:
        out["director"] = director
    return out if out["title"] else None


def _exemplars_from_page(page: Any, technique: str, *, limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for href, text in page.links:
        if not any(p in href for p in _EXEMPLAR_PATHS):
            continue
        url = urljoin(BASE, href)
        cap = parse_caption(text)
        if not cap:
            continue
        key = url.rstrip("/")
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            "source": SOURCE,
            "source_ref": f"{SOURCE}:{urlsplit(url).path.strip('/')}",
            "url": url,
            "title": cap["title"],
            "kind": "film",
            "creators": {"Director": cap["director"]} if cap.get("director") else {},
            "techniques": [technique],
            "year": cap.get("year") or year_of(text),
            "tags": [technique],
        })
        if len(rows) >= limit:
            break
    return rows


def technique_page_to_refs(html: str, slug: str, *, limit: int = 10) -> list[dict[str, Any]]:
    """A ``/technique/<slug>`` page as one technique row plus exemplar films."""
    page = parse_html(html)
    title = page.h1 or page.og("title") or page.title or slug.replace("-", " ").title()
    title = re.sub(r"\s*[|–—-]\s*eyecandy.*$", "", title, flags=re.IGNORECASE).strip() or slug  # noqa: RUF001
    synopsis = page.og("description") or page.meta.get("description")
    thumb = next((u for u in page.images if _is_asset(u)), None)
    rows = [{
        "source": SOURCE,
        "source_ref": f"{SOURCE}:technique:{slug}",
        "url": f"{BASE}/technique/{slug}",
        "title": title,
        "kind": "technique",
        "techniques": [slug],
        "synopsis": synopsis,
        "thumbnail_url": thumb,  # recorded, never fetched
        "tags": ["technique", slug],
    }]
    rows.extend(_exemplars_from_page(page, slug, limit=limit))
    return rows


def director_page_to_refs(html: str, slug: str, *, limit: int = 10) -> list[dict[str, Any]]:
    page = parse_html(html)
    name = page.h1 or page.og("title") or slug.replace("-", " ").title()
    name = re.sub(r"\s*[|–—-]\s*eyecandy.*$", "", name, flags=re.IGNORECASE).strip() or slug  # noqa: RUF001
    rows = [{
        "source": SOURCE,
        "source_ref": f"{SOURCE}:director:{slug}",
        "url": f"{BASE}/director/{slug}/",
        "title": name,
        "kind": "director",
        "synopsis": page.og("description") or page.meta.get("description"),
        "tags": ["director"],
    }]
    # Technique links on a director page are the director's vocabulary.
    techniques = []
    for href, _text in page.links:
        m = re.search(r"/technique/([a-z0-9\-]+)", href)
        if m and m.group(1) not in techniques:
            techniques.append(m.group(1))
    rows[0]["techniques"] = techniques[:20]
    for ex in _exemplars_from_page(page, "", limit=limit):
        ex["techniques"] = []
        ex["tags"] = [f"director:{slug}"]
        ex.setdefault("creators", {}).setdefault("Director", name)
        rows.append(ex)
    return rows


async def technique(fetcher: PoliteFetcher, name_or_slug: str, *, limit: int = 10
                    ) -> list[dict[str, Any]]:
    slug = technique_slug(name_or_slug)
    if not slug:
        return []
    html = await fetcher.get_text(f"{BASE}/technique/{slug}")
    return technique_page_to_refs(html, slug, limit=limit) if html else []


async def director(fetcher: PoliteFetcher, name_or_slug: str, *, limit: int = 10
                   ) -> list[dict[str, Any]]:
    slug = technique_slug(name_or_slug)
    if not slug:
        return []
    html = await fetcher.get_text(f"{BASE}/director/{slug}/")
    return director_page_to_refs(html, slug, limit=limit) if html else []


async def by_url(fetcher: PoliteFetcher, url: str, *, limit: int = 10) -> list[dict[str, Any]]:
    path = urlsplit(url).path
    m = re.search(r"/technique/([a-z0-9\-]+)", path)
    if m:
        return await technique(fetcher, m.group(1), limit=limit)
    m = re.search(r"/director/([a-z0-9\-]+)", path)
    if m:
        return await director(fetcher, m.group(1), limit=limit)
    return []
