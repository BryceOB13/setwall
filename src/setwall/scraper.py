"""Browser path for reading a public Pinterest board.

Loads a public board in headless Chromium (Playwright, with the
playwright-stealth package's default patches on local browsers), scrolls to
load pins, extracts pin data, resolves high-resolution image URLs, and
downloads images with local caching. If the page presents a challenge instead
of the board, the read reports it and returns what it has, or raises when it
has nothing. This is the local fallback; ``http_fetch`` is the primary path.
"""

import asyncio
import hashlib
import logging
import mimetypes
import os
import random
from pathlib import Path

import httpx
from PIL import Image
from playwright.async_api import Browser, Page, ViewportSize, async_playwright
from playwright_stealth import Stealth

from .browser import load_config as load_browser_config
from .browser import open_browser
from .exceptions import ScraperError
from .models import Pin

logger = logging.getLogger(__name__)

# ─── Constants ───

_USER_AGENTS: list[str] = [
    (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 "
        "Safari/537.36"
    ),
    (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/130.0.0.0 Safari/537.36"
    ),
    (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/130.0.0.0 Safari/537.36"
    ),
    (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/129.0.0.0 Safari/537.36"
    ),
    (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 "
        "Safari/537.36"
    ),
    (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/129.0.0.0 Safari/537.36"
    ),
]

_CDN_RESOLUTION_CHAIN: list[str] = ["236x", "474x", "564x", "736x", "originals"]

_CAPTCHA_INDICATORS: list[str] = [
    "captcha",
    "challenge-running",
    "px-captcha",
    "recaptcha",
    "hcaptcha",
    "blocked",
    "unusual traffic",
    "verify you are human",
    "access denied",
    "rate limit",
]


# ─── Configuration helpers ───


def _get_headless() -> bool:
    """Get headless mode from environment variable."""
    return os.environ.get("SCRAPER_HEADLESS", "true").lower() in ("true", "1", "yes")


def _get_max_scroll_attempts() -> int:
    """Get max scroll attempts from environment variable."""
    return int(os.environ.get("SCRAPER_MAX_SCROLL_ATTEMPTS", "20"))


def _get_scroll_delay_ms() -> int:
    """Get base scroll delay in milliseconds from environment variable."""
    return int(os.environ.get("SCRAPER_SCROLL_DELAY_MS", "2500"))


def _random_viewport() -> ViewportSize:
    """Generate randomized viewport dimensions."""
    return ViewportSize(
        width=random.randint(1280, 1920),
        height=random.randint(720, 1080),
    )


# ─── Challenge-page detection ───


async def _check_bot_detection(page: Page) -> bool:
    """Check whether the page is a challenge page rather than the board.

    Args:
        page: The Playwright page to inspect.

    Returns:
        True if a challenge indicator is found, False otherwise.
    """
    try:
        content = await page.content()
        content_lower = content.lower()
        for indicator in _CAPTCHA_INDICATORS:
            if indicator in content_lower:
                logger.warning("Bot detection indicator found: %s", indicator)
                return True
    except Exception:
        logger.warning("Failed to check page content for bot detection")
    return False


# ─── Image URL resolution ───


async def resolve_image_url(image_url: str) -> str:
    """Resolve the highest available resolution for a Pinterest CDN image URL.

    Attempts to upgrade the image URL through the Pinterest CDN resolution
    chain: 236x → 474x → 564x → 736x → originals. Uses HEAD requests to
    verify availability, falling back through the chain on 404.

    Args:
        image_url: The original Pinterest image URL.

    Returns:
        The highest resolution URL that returns a successful response.
    """
    if "i.pinimg.com" not in image_url:
        return image_url

    # Find current resolution prefix
    current_prefix: str | None = None
    current_index = -1
    for i, prefix in enumerate(_CDN_RESOLUTION_CHAIN):
        if f"/{prefix}/" in image_url:
            current_prefix = prefix
            current_index = i
            break

    if current_prefix is None:
        return image_url

    # Try upgrading from highest to current+1
    async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
        for i in range(len(_CDN_RESOLUTION_CHAIN) - 1, current_index, -1):
            target_prefix = _CDN_RESOLUTION_CHAIN[i]
            candidate_url = image_url.replace(f"/{current_prefix}/", f"/{target_prefix}/")
            try:
                response = await client.head(candidate_url)
                if response.status_code == 200:
                    logger.debug(
                        "Upgraded image URL: %s -> %s", current_prefix, target_prefix
                    )
                    return candidate_url
            except httpx.HTTPError:
                continue

    return image_url


# ─── Image download and caching ───


def _max_image_bytes() -> int:
    """Per-image download ceiling (SETWALL_MAX_IMAGE_MB, default 30).

    Smithsonian's bounded max=800 variant and every Pinterest 474px file fit
    with two orders of magnitude to spare; a body past this is either an
    unbounded original nobody meant to cache or a hostile payload.
    """
    raw = os.environ.get("SETWALL_MAX_IMAGE_MB", "30")
    try:
        return max(1, int(float(raw))) * 1024 * 1024
    except ValueError:
        return 30 * 1024 * 1024


def _read_local_image(image_url: str, max_bytes: int) -> tuple[bytes, str]:
    """The ``file://`` branch: bytes and a mime type from the extension."""
    from urllib.parse import unquote, urlsplit
    from urllib.request import url2pathname

    from .exceptions import SetwallError

    path = Path(url2pathname(unquote(urlsplit(image_url).path)))
    if not path.is_file():
        raise SetwallError(f"No image file at {path}")
    size = path.stat().st_size
    if size > max_bytes:
        raise SetwallError(
            f"{path.name} is {size // (1024 * 1024)} MB; the per-image cap is "
            f"{max_bytes // (1024 * 1024)} MB (SETWALL_MAX_IMAGE_MB)."
        )
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return path.read_bytes(), mime


async def download_image(
    image_url: str, database_dir: str, *, local_ok: bool = False
) -> tuple[str, str, int, int, int, str]:
    """Download an image and cache it locally using content-hash naming.

    ``file://`` URLs are read from disk only when the caller passes
    ``local_ok=True`` — the archive source does, for the user's own export;
    a URL that arrived in a feed or a tool argument never gets there.

    Downloads the image from the given URL, computes a SHA-256 hash of the
    content, and stores it in ``{database_dir}/images/{content_hash}.{ext}``.
    Skips download if a file with the same hash already exists. Retries up to
    2 times with exponential backoff on failure.

    Args:
        image_url: The URL of the image to download.
        database_dir: Base directory for storing cached images.

    Returns:
        A tuple of (local_path, content_hash, width, height, file_size, mime_type).

    Raises:
        httpx.HTTPError: If the download fails after all retries.
    """
    from .netsafety import fetch_bytes_guarded

    images_dir = Path(database_dir) / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    max_image_bytes = _max_image_bytes()
    backoff_delays = [1.0, 3.0]
    last_error: Exception | None = None
    content_type = ""

    if image_url.startswith("file:"):
        if not local_ok:
            from .exceptions import SetwallError

            raise SetwallError(
                "Refusing to read a file:// image: only the archive source reads local "
                "files, and only for the account's own export."
            )
        image_bytes, content_type = _read_local_image(image_url, max_image_bytes)
    for attempt in range(0 if image_url.startswith("file:") else 3):  # initial + 2 retries
        try:
            # SSRF-guarded and size-capped: image URLs arrive from third-party
            # feeds (boards, Are.na channels, museum records), so this fetch
            # must not reach private addresses or buffer unbounded bodies.
            image_bytes, ctype = await fetch_bytes_guarded(
                image_url,
                max_bytes=max_image_bytes,
                timeout=30.0,
                expect_prefixes=("image/", "application/octet-stream", "binary/"),
            )
            content_type = ctype or ""
            break
        except (httpx.HTTPError, httpx.StreamError) as exc:
            last_error = exc
            if attempt < 2:
                delay = backoff_delays[attempt]
                logger.warning(
                    "Image download attempt %d failed for %s, retrying in %.1fs: %s",
                    attempt + 1,
                    image_url,
                    delay,
                    exc,
                )
                await asyncio.sleep(delay)
            else:
                logger.error("Image download failed after 3 attempts for %s: %s", image_url, exc)
                raise
    else:
        if not image_url.startswith("file:"):
            # Should not reach here, but satisfy type checker
            raise last_error  # type: ignore[misc]

    content_hash = hashlib.sha256(image_bytes).hexdigest()
    ext = mimetypes.guess_extension(content_type.split(";")[0].strip()) or ""
    if not ext:
        # Fallback: extract from URL
        url_path = image_url.split("?")[0]
        if "." in url_path.split("/")[-1]:
            ext = "." + url_path.split("/")[-1].rsplit(".", 1)[-1]
        else:
            ext = ".jpg"

    local_path = images_dir / f"{content_hash}{ext}"

    # Skip download if cached
    if local_path.exists():
        logger.debug("Image already cached: %s", local_path)
    else:
        local_path.write_bytes(image_bytes)
        logger.debug("Saved image: %s (%d bytes)", local_path, len(image_bytes))

    # Get image dimensions using Pillow
    with Image.open(local_path) as img:
        width, height = img.size

    file_size = local_path.stat().st_size
    mime_type = content_type.split(";")[0].strip() or "image/jpeg"

    return str(local_path), content_hash, width, height, file_size, mime_type


# ─── Pin extraction ───


async def _extract_pins(page: Page, max_pins: int) -> list[Pin]:
    """Extract pin data from the current page state.

    Uses ``data-test-id="pinWrapper"`` as the primary selector, falling back
    to ``a[href*="/pin/"]`` if the primary selector returns zero results.

    Args:
        page: The Playwright page with loaded Pinterest board content.
        max_pins: Maximum number of pins to extract.

    Returns:
        A list of Pin model instances.
    """
    pins: list[Pin] = []
    seen_urls: set[str] = set()

    # Primary selector
    pin_elements = await page.query_selector_all('div[data-test-id="pinWrapper"]')
    logger.debug("Primary selector found %d pin wrappers", len(pin_elements))

    if not pin_elements:
        # Fallback selector
        logger.info("Primary selector returned 0 results, using fallback selector")
        pin_elements = await page.query_selector_all('a[href*="/pin/"]')
        logger.debug("Fallback selector found %d pin links", len(pin_elements))

    for element in pin_elements:
        if len(pins) >= max_pins:
            break

        try:
            # Extract pin URL
            pin_url: str | None = None
            link = await element.query_selector("a[href*='/pin/']")
            if link:
                href = await link.get_attribute("href")
                if href:
                    pin_url = href if href.startswith("http") else f"https://www.pinterest.com{href}"
            else:
                # Element itself might be the link (fallback selector case)
                href = await element.get_attribute("href")
                if href and "/pin/" in href:
                    pin_url = (
                        href if href.startswith("http") else f"https://www.pinterest.com{href}"
                    )

            if not pin_url or pin_url in seen_urls:
                continue
            seen_urls.add(pin_url)

            # Extract image URL
            image_url: str | None = None
            img = await element.query_selector("img")
            if img:
                image_url = await img.get_attribute("src")
                if not image_url:
                    image_url = await img.get_attribute("srcset")
                    if image_url:
                        # Take the highest resolution from srcset
                        image_url = image_url.split(",")[-1].strip().split(" ")[0]

            if not image_url:
                logger.debug("No image URL found for pin: %s", pin_url)
                continue

            # Extract title
            title: str | None = None
            if img:
                title = await img.get_attribute("alt")

            # Extract description
            description: str | None = None
            desc_el = await element.query_selector(
                '[data-test-id="pinDescription"], '
                '[data-test-id="truncated-description"]'
            )
            if desc_el:
                description = await desc_el.inner_text()

            pins.append(
                Pin(
                    pin_url=pin_url,
                    title=title,
                    description=description,
                    image_url=image_url,
                )
            )
        except Exception:
            logger.debug("Failed to extract pin data from element", exc_info=True)
            continue

    logger.info("Extracted %d pins from page", len(pins))
    return pins


# ─── Scroll loop ───


async def _scroll_board(page: Page, max_pins: int) -> None:
    """Scroll the Pinterest board page to load more pins.

    Scrolls incrementally, monitoring ``document.body.scrollHeight`` for
    changes. Stops after 3 consecutive scrolls with no height change, when
    enough pins are detected, or when max scroll attempts is exhausted.

    Args:
        page: The Playwright page to scroll.
        max_pins: Target number of pins — used to check early stop.
    """
    max_scroll_attempts = _get_max_scroll_attempts()
    base_delay_ms = _get_scroll_delay_ms()
    no_change_count = 0
    max_no_change = 3

    previous_height: int = await page.evaluate("document.body.scrollHeight")

    for attempt in range(1, max_scroll_attempts + 1):
        # Scroll to bottom
        await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")

        # Randomized delay: base ± 1000ms (so 2500 base → 1500-3500, clamped to 2000-4000)
        delay_ms = random.randint(
            max(2000, base_delay_ms - 1000),
            min(4000, base_delay_ms + 1500),
        )
        await page.wait_for_timeout(delay_ms)

        current_height: int = await page.evaluate("document.body.scrollHeight")

        if current_height == previous_height:
            no_change_count += 1
            logger.debug(
                "Scroll %d/%d: no height change (%d consecutive)",
                attempt,
                max_scroll_attempts,
                no_change_count,
            )
            if no_change_count >= max_no_change:
                logger.info(
                    "Stopping scroll: %d consecutive scrolls with no height change",
                    max_no_change,
                )
                break
        else:
            no_change_count = 0
            logger.debug(
                "Scroll %d/%d: height changed %d -> %d",
                attempt,
                max_scroll_attempts,
                previous_height,
                current_height,
            )

        previous_height = current_height

        # Check if we have enough pins already
        pin_count: int = await page.evaluate(
            """() => {
                const primary = document.querySelectorAll('div[data-test-id="pinWrapper"]');
                if (primary.length > 0) return primary.length;
                return document.querySelectorAll('a[href*="/pin/"]').length;
            }"""
        )
        if pin_count >= max_pins:
            logger.info("Stopping scroll: found %d pins (target: %d)", pin_count, max_pins)
            break
    else:
        logger.info("Stopping scroll: exhausted %d max scroll attempts", max_scroll_attempts)


# ─── Main scrape function ───


async def scrape_board(
    board_url: str,
    max_pins: int = 50,
    browser: Browser | None = None,
) -> dict[str, object]:
    """Scrape a Pinterest board and extract pin data.

    Launches a Playwright browser (or reuses the provided one), navigates to
    the board URL, scrolls to load pins, extracts pin metadata, and returns
    structured results.

    Args:
        board_url: Full Pinterest board URL.
        max_pins: Maximum number of pins to extract (default 50).
        browser: Optional pre-launched Playwright Browser instance. If None,
            a new browser is launched and closed after scraping.

    Returns:
        A dict with keys: ``board_url``, ``board_title``, ``pins`` (list of
        Pin dicts), ``pin_count``, and ``warnings`` (list of strings).
    """
    warnings: list[str] = []
    pins: list[Pin] = []
    board_title: str | None = None
    owns_browser = browser is None
    playwright_instance = None

    try:
        browser_config = load_browser_config()
        if browser is None:
            playwright_instance = await async_playwright().start()
            browser, browser_config = await open_browser(playwright_instance, browser_config)

        # A remote provider supplies its own browser context settings.
        # Applying a local user-agent, viewport and patches on top would
        # conflict with them, so the local set is for local browsers only.
        if browser_config.applies_local_stealth:
            viewport = _random_viewport()
            user_agent = random.choice(_USER_AGENTS)
            context = await browser.new_context(viewport=viewport, user_agent=user_agent)
            await Stealth().apply_stealth_async(context)
            logger.debug("Local context: viewport=%s, UA=%s", viewport, user_agent[:50])
        else:
            context = await browser.new_context()
            logger.debug("Remote context: settings supplied by the provider")

        page = await context.new_page()

        try:
            # Navigate to board
            logger.info("Navigating to board: %s", board_url)
            await page.goto(board_url, wait_until="domcontentloaded", timeout=30000)

            # Check for bot detection after initial load
            if await _check_bot_detection(page):
                warnings.append(
                    "Bot detection triggered on initial page load. "
                    "Results may be incomplete."
                )
                # Still try to extract whatever is on the page

            # Extract board title
            try:
                title_el = await page.query_selector(
                    'h1, [data-test-id="board-header"] h1, '
                    '[data-test-id="boardName"]'
                )
                if title_el:
                    board_title = await title_el.inner_text()
                    board_title = board_title.strip() if board_title else None
            except Exception:
                logger.debug("Failed to extract board title", exc_info=True)

            # Scroll to load pins
            await _scroll_board(page, max_pins)

            # Check for bot detection after scrolling
            if await _check_bot_detection(page) and not warnings:
                warnings.append(
                    "Bot detection triggered during scrolling. "
                    "Returning partial results."
                )

            # Extract pins
            pins = await _extract_pins(page, max_pins)

            if not pins and warnings:
                # Bot detection triggered and no pins extracted
                raise ScraperError(
                    f"Bot detection triggered and no pins could be extracted "
                    f"from {board_url}"
                )

            if not pins:
                warnings.append("No pins were extracted from the board page.")

        finally:
            await context.close()

    except ScraperError:
        raise
    except Exception as exc:
        logger.error("Scraping failed for %s: %s", board_url, exc, exc_info=True)
        raise ScraperError(f"Scraping failed for {board_url}: {exc}") from exc
    finally:
        if owns_browser and browser is not None:
            await browser.close()
            logger.debug("Closed owned browser instance")
        if playwright_instance is not None:
            await playwright_instance.stop()

    logger.info(
        "Scrape complete: %d pins from %s (warnings: %d)",
        len(pins),
        board_url,
        len(warnings),
    )

    return {
        "board_url": board_url,
        "board_title": board_title,
        "pins": [pin.model_dump() for pin in pins],
        "pin_count": len(pins),
        "warnings": warnings,
    }
