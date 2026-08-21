"""Fetching a board over plain HTTP, with no browser at all.

Measured 2026-08-19 against real boards: **25 pins in under 700ms**, against
one to three minutes for the same board through Playwright. That is not an
optimisation, it changes what the system is — the browser was the only reason
acquisition needed a worker pool, a RAM budget and a hosted browser fleet.

Three findings from getting here:

**No browser is needed.** A public board page and its feed resource answer a
plain HTTP client that sends the headers the page itself sends, so this path
carries no Chromium at all.

**Authentication is not required for public boards.** A board that answered
"Board not found" while private returned its pins anonymously once it was made
public, with no login cookie of any kind. So this path needs no credentials,
stores none, and cannot leak any. Private boards are not read.

**The board id is the whole problem.** Pins do not appear in the served HTML —
that markup carries configuration only. They come from a resource endpoint that
needs a numeric board id, and that id is not exposed as a tidy field: it appears
as a *key* in the embedded state's board map. Everything else is headers.

Falls back to nothing. The caller decides whether to try a browser next; this
module either returns pins or raises.

Scope note (NOTICE, docs/SOURCES_2026-09.md): this reads public boards
without an account, the way a browser would, and never touches a login or a
private board. The operator who runs an import is responsible for it. A hosted
deployment can cap imports per account per day or switch them off
(``SETWALL_MAX_IMPORTS_PER_DAY``, ``SETWALL_HOSTED_IMPORT``) and offer the
user's own export archive instead.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from .exceptions import ScraperError

logger = logging.getLogger(__name__)

BASE = "https://www.pinterest.com"
FEED = "/resource/BoardFeedResource/get/"
PAGE_SIZE = 25
DEFAULT_TIMEOUT_S = 30.0

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/150.0.0.0 Safari/537.36"
)

# The board id is a KEY in the embedded state's board map, not a labelled
# field. Every "board_id": pattern in the markup belongs to something else.
_BOARD_ID_RE = re.compile(r'"boards"\s*:\s*\{\s*"(\d{6,})"')
_APP_VERSION_RE = re.compile(r'"appVersion"\s*:\s*"([0-9a-f]{6,})"')
# The board's own pin count rides in the same embedded state; it is the cheap
# half of a change probe (sync.py). Absent on some renders, hence optional.
_PIN_COUNT_RE = re.compile(r'"pin_count"\s*:\s*(\d+)')
_PIN_ID_RE = re.compile(r"/pin/(\d+)/?$")

# Pinterest serves each pin at several widths. Retrieval and generation want
# different ones — embedding a small variant is a real cost dial — so keep the
# whole set and let the caller choose.
_PREFERRED_SIZES = ("orig", "736x", "474x", "236x", "170x", "136x136")


@dataclass(frozen=True, slots=True)
class BoardHandle:
    """What one page load yields: the ids and tokens the feed endpoint wants."""

    board_url: str
    board_id: str
    app_version: str
    csrf_token: str
    pin_count: int | None = None


def pin_id_of(pin_url: str) -> str | None:
    """The numeric pin id a stored ``pin_url`` carries, or None for non-pins."""
    m = _PIN_ID_RE.search(pin_url.strip())
    return m.group(1) if m else None


@dataclass(slots=True)
class FetchedBoard:
    """Pins from one board, plus what it cost to get them."""

    board_url: str
    board_id: str
    pins: list[dict[str, Any]] = field(default_factory=list)
    pages: int = 0
    truncated: bool = False
    pin_count: int | None = None  # the board's own count, when the page carried it

    def describe(self) -> dict[str, Any]:
        return {
            "board_url": self.board_url,
            "pins": len(self.pins),
            "pages": self.pages,
            "truncated": self.truncated,
        }


def board_path(board_url: str) -> str:
    """Normalise any Pinterest board URL to the leading path the API wants.

    Pinterest serves boards from several hosts — ``www``, ``at``, and country
    subdomains — and the resource endpoint keys on the path, not the host.

    Raises:
        ScraperError: If the URL has no ``/user/board/`` shape.
    """
    path = re.sub(r"^https?://[^/]+", "", board_url.strip())
    if not path.startswith("/"):
        path = "/" + path
    if not path.endswith("/"):
        path += "/"
    if len([p for p in path.split("/") if p]) < 2:
        raise ScraperError(
            f"{board_url!r} does not look like a board URL. Expected the shape "
            f"https://www.pinterest.com/<user>/<board>/"
        )
    return path


def _headers(handle: BoardHandle) -> dict[str, str]:
    """The header set the feed endpoint actually validates."""
    return {
        "accept": "application/json, text/javascript, */*, q=0.01",
        "accept-language": "en-US,en;q=0.9",
        "user-agent": USER_AGENT,
        "referer": f"{BASE}{handle.board_url}",
        "x-app-version": handle.app_version,
        "x-csrftoken": handle.csrf_token,
        "x-pinterest-appstate": "active",
        "x-pinterest-pws-handler": "www/[username]/[slug].js",
        "x-pinterest-source-url": handle.board_url,
        "x-requested-with": "XMLHttpRequest",
        "sec-fetch-site": "same-origin",
        "sec-fetch-mode": "cors",
    }


async def open_board(client: httpx.AsyncClient, board_url: str) -> BoardHandle:
    """Load the board page once, for its id and its tokens.

    Raises:
        ScraperError: If the page cannot be read, or carries no board id —
            which is what a private, renamed or deleted board looks like.
    """
    path = board_path(board_url)
    resp = await client.get(
        f"{BASE}{path}", headers={"user-agent": USER_AGENT}, follow_redirects=True
    )
    if resp.status_code >= 400:
        raise ScraperError(f"Board page returned HTTP {resp.status_code} for {board_url}")

    html = resp.text
    id_match = _BOARD_ID_RE.search(html)
    if not id_match:
        raise ScraperError(
            f"No board id in the page for {board_url}. The board is most likely "
            f"private — a private board is invisible to this path and cannot be "
            f"read without being made public."
        )
    version_match = _APP_VERSION_RE.search(html)
    count_match = _PIN_COUNT_RE.search(html, id_match.start())
    return BoardHandle(
        board_url=path,
        board_id=id_match.group(1),
        app_version=version_match.group(1) if version_match else "",
        csrf_token=client.cookies.get("csrftoken") or "",
        pin_count=int(count_match.group(1)) if count_match else None,
    )


def _options(handle: BoardHandle, bookmark: str | None) -> dict[str, Any]:
    options: dict[str, Any] = {
        "board_id": handle.board_id,
        "board_url": handle.board_url,
        "currentFilter": -1,
        "field_set_key": "react_grid_pin",
        "filter_section_pins": True,
        "sort": "default",
        "layout": "default",
        "page_size": PAGE_SIZE,
        "redux_normalize_feed": True,
    }
    if bookmark:
        options["bookmarks"] = [bookmark]
    return options


def parse_pin(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Reduce one feed entry to the fields the pin table stores.

    Returns ``None`` for entries that are not pins — the feed interleaves
    section headers and recommendation cards, and treating those as pins is how
    a board silently gains members it does not have.
    """
    pin_id = raw.get("id")
    images = raw.get("images") or {}
    if not pin_id or not isinstance(images, dict) or not images:
        return None

    chosen = next((images[s] for s in _PREFERRED_SIZES if isinstance(images.get(s), dict)), None)
    if chosen is None:
        chosen = next((v for v in images.values() if isinstance(v, dict) and v.get("url")), None)
    if not chosen or not chosen.get("url"):
        return None

    grid = raw.get("grid_title") or raw.get("title") or ""
    return {
        "pin_url": f"{BASE}/pin/{pin_id}/",
        "title": (grid or None),
        "description": (raw.get("description") or "").strip() or None,
        "image_url": chosen["url"],
        "image_width": chosen.get("width"),
        "image_height": chosen.get("height"),
        "variants": {k: v.get("url") for k, v in images.items() if isinstance(v, dict)},
    }


async def fetch_page(
    client: httpx.AsyncClient, handle: BoardHandle, bookmark: str | None
) -> tuple[list[dict[str, Any]], str | None]:
    """One feed page: the parsed pins on it and the bookmark for the next
    (``None`` once the feed is exhausted — Pinterest's sentinel bookmark is
    folded into that).

    Raises:
        ScraperError: If the feed rejects the page.
    """
    params = {
        "source_url": handle.board_url,
        "data": json.dumps({"options": _options(handle, bookmark), "context": {}}),
    }
    resp = await client.get(f"{BASE}{FEED}", params=params, headers=_headers(handle))
    if resp.status_code >= 400:
        raise ScraperError(
            f"Board feed returned HTTP {resp.status_code} for {handle.board_url}: "
            f"{resp.text[:200]}"
        )
    body = resp.json().get("resource_response") or {}
    if body.get("error"):
        raise ScraperError(
            f"Board feed refused {handle.board_url}: {body['error'].get('message')}"
        )
    raw_page = [p for p in (body.get("data") or []) if isinstance(p, dict)]
    pins = [parsed for parsed in (parse_pin(raw) for raw in raw_page) if parsed]
    next_bookmark = body.get("bookmark")
    if not next_bookmark or "-end-" in str(next_bookmark):
        next_bookmark = None
    return pins, next_bookmark


async def fetch_board(
    board_url: str, max_pins: int = 250, *, client: httpx.AsyncClient | None = None
) -> FetchedBoard:
    """Fetch a public board's pins over HTTP, paging until it runs out.

    Args:
        board_url: Any Pinterest board URL, on any host.
        max_pins: Stop after this many. The page size is fixed by the API, so
            this rounds up to the next page boundary.
        client: Reuse an existing client — worth doing when a proxy is
            configured, since the session cookie is per client.

    Raises:
        ScraperError: If the board cannot be opened, or the feed rejects a page.
    """
    owns = client is None
    client = client or httpx.AsyncClient(timeout=DEFAULT_TIMEOUT_S, follow_redirects=True)
    try:
        handle = await open_board(client, board_url)
        result = FetchedBoard(
            board_url=handle.board_url, board_id=handle.board_id, pin_count=handle.pin_count
        )
        bookmark: str | None = None
        seen: set[str] = set()

        while len(result.pins) < max_pins:
            page, bookmark = await fetch_page(client, handle, bookmark)
            result.pages += 1
            for parsed in page:
                if parsed["pin_url"] not in seen:
                    seen.add(parsed["pin_url"])
                    result.pins.append(parsed)
            # Pinterest signals exhaustion with a sentinel bookmark rather than
            # an empty page, so checking for pins alone loops forever.
            if not bookmark or not page:
                break

        result.truncated = len(result.pins) >= max_pins and bool(bookmark)
        logger.info(
            "Fetched %d pins from %s over HTTP in %d page(s)",
            len(result.pins), handle.board_url, result.pages,
        )
        return result
    finally:
        if owns:
            await client.aclose()
