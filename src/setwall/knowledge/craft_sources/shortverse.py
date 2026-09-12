"""Shortverse and Short of the Week — curated shorts with a technique vocabulary.

Shortverse film pages carry ``<dt>/<dd>`` facts (Genres, Techniques,
Duration, Country, Topics) and a credit block; Short of the Week is an
editorial site with an RSS feed whose items link to film pages of the same
shape (Shortverse is its catalogue). Thumbnails are ``og:image`` URLs,
recorded and never fetched; the film itself is an embed URL for a UI.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from ._html import duration_seconds, first_embed, label_values, parse_html, year_of

if TYPE_CHECKING:
    from ._polite import PoliteFetcher

SHORTVERSE = "https://www.shortverse.com"
SOTW = "https://www.shortoftheweek.com"
SOURCE_SHORTVERSE = "shortverse"
SOURCE_SOTW = "short_of_the_week"
CREDIT_LABELS = ["Directed by", "Director", "Written by", "Writer", "Produced by", "Producer",
                 "Cinematography", "Director of Photography", "DoP", "Editor", "Music",
                 "Starring", "Cast"]
_CREDIT_ALIASES = {"Directed by": "Director", "Written by": "Writer", "Produced by": "Producer",
                   "Cinematography": "DoP", "Director of Photography": "DoP", "Starring": "Cast"}


def _split(value: str | None) -> list[str]:
    if not value:
        return []
    return [p.strip() for p in re.split(r"[,/|•]", value) if p.strip()]


def _dd(page: Any, *names: str) -> str | None:
    wanted = {n.lower() for n in names}
    for key, value in page.dt_dd.items():
        if key.strip().lower() in wanted:
            return str(value)
    return None


def _source_for(url: str) -> str:
    host = urlsplit(url).netloc.lower()
    return SOURCE_SOTW if "shortoftheweek" in host else SOURCE_SHORTVERSE


def film_page_to_ref(html: str, url: str) -> dict[str, Any] | None:
    """A film page (either site) as a reference row."""
    page = parse_html(html)
    title = page.og("title") or page.h1 or page.title
    if not title:
        return None
    title = re.sub(r"\s*[|–—]\s*(Short of the Week|Shortverse).*$", "", title,  # noqa: RUF001
                   flags=re.IGNORECASE).strip()
    credits = label_values(page.lines, CREDIT_LABELS)
    creators = {_CREDIT_ALIASES.get(k, k): v for k, v in credits.items()}
    for block in page.ld_json:
        if isinstance(block, dict) and block.get("@type") in ("Movie", "VideoObject"):
            d = block.get("director")
            name = d.get("name") if isinstance(d, dict) else d if isinstance(d, str) else None
            if name and "Director" not in creators:
                creators["Director"] = str(name)
    genres = _split(_dd(page, "Genres", "Genre"))
    techniques = _split(_dd(page, "Techniques", "Technique"))
    topics = _split(_dd(page, "Topics", "Topic", "Themes"))
    duration = duration_seconds(_dd(page, "Duration", "Runtime", "Length"))
    if duration is None:
        for block in page.ld_json:
            if isinstance(block, dict) and block.get("duration"):
                duration = duration_seconds(str(block["duration"]))
                break
    country = _dd(page, "Country", "Countries")
    year = year_of(_dd(page, "Year", "Released")) or year_of(
        page.meta.get("article:published_time")
    )
    source = _source_for(url)
    path = urlsplit(url).path.strip("/")
    return {
        "source": source,
        "source_ref": f"{source}:{path}",
        "url": url,
        "title": title,
        "kind": "film",
        "creators": creators,
        "techniques": techniques,
        "format": "short",
        "year": year,
        "country": country,
        "runtime_s": duration,
        "synopsis": page.og("description") or page.meta.get("description"),
        "thumbnail_url": page.og("image"),
        "embed_url": first_embed(page.iframes),
        "tags": [*genres, *topics],
    }


def parse_feed(xml_text: str) -> list[dict[str, str]]:
    """RSS items as ``{title, link, description, published}``."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    items = []
    for item in root.iter("item"):
        link = (item.findtext("link") or "").strip()
        title = " ".join((item.findtext("title") or "").split())
        if not link or not title:
            continue
        items.append({
            "title": title, "link": link,
            "description": " ".join(parse_html(item.findtext("description") or "").text.split()),
            "published": (item.findtext("pubDate") or "").strip(),
        })
    return items


async def film(fetcher: PoliteFetcher, url: str) -> list[dict[str, Any]]:
    html = await fetcher.get_text(url)
    ref = film_page_to_ref(html, url) if html else None
    return [ref] if ref else []


async def sotw_feed(fetcher: PoliteFetcher, *, limit: int = 10) -> list[dict[str, Any]]:
    """The Short of the Week feed, each item resolved to its film page while
    the budget lasts; an item whose page cannot be read still lands from
    the feed's own title and blurb."""
    xml_text = await fetcher.get_text(f"{SOTW}/feed/")
    rows: list[dict[str, Any]] = []
    for item in parse_feed(xml_text or "")[:limit]:
        refs = await film(fetcher, item["link"]) if fetcher.remaining else []
        if refs:
            rows.extend(refs)
            continue
        rows.append({
            "source": SOURCE_SOTW,
            "source_ref": f"{SOURCE_SOTW}:{urlsplit(item['link']).path.strip('/')}",
            "url": item["link"], "title": item["title"], "kind": "film", "format": "short",
            "synopsis": item["description"] or None, "year": year_of(item["published"]),
            "tags": [],
        })
    return rows
