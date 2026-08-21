"""Unit tests for the Pinterest board scraper with mocked Playwright and httpx."""

import hashlib
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from setwall.exceptions import ScraperError
from setwall.scraper import (
    _check_bot_detection,
    _extract_pins,
    download_image,
    resolve_image_url,
    scrape_board,
)

# ─── Fixtures ───


@pytest.fixture
def mock_page() -> AsyncMock:
    """Create a mock Playwright page with sensible defaults."""
    page = AsyncMock()
    page.content = AsyncMock(return_value="<html><body>Normal page</body></html>")
    page.goto = AsyncMock()
    page.evaluate = AsyncMock(return_value=0)
    page.wait_for_timeout = AsyncMock()
    page.query_selector = AsyncMock(return_value=None)
    page.query_selector_all = AsyncMock(return_value=[])
    return page


def _make_pin_element(
    pin_url: str = "/pin/12345/",
    image_src: str = "https://i.pinimg.com/236x/ab/cd/ef.jpg",
    alt_text: str | None = "A nice pin",
    description: str | None = None,
) -> AsyncMock:
    """Build a mock pin wrapper element with nested link, image, and description."""
    element = AsyncMock()

    # Link child
    link = AsyncMock()
    link.get_attribute = AsyncMock(return_value=pin_url)
    element.query_selector = AsyncMock(
        side_effect=lambda sel: {
            "a[href*='/pin/']": link,
            "img": _make_img(image_src, alt_text),
        }.get(sel.split(",")[0].strip())
    )

    return element


def _make_img(src: str, alt: str | None) -> AsyncMock:
    """Build a mock <img> element."""
    img = AsyncMock()
    img.get_attribute = AsyncMock(
        side_effect=lambda attr: {"src": src, "alt": alt, "srcset": None}.get(attr)
    )
    return img


# ─── Bot detection tests ───


class TestBotDetection:
    """Tests for _check_bot_detection."""

    async def test_no_detection_on_normal_page(self, mock_page: AsyncMock) -> None:
        assert await _check_bot_detection(mock_page) is False

    async def test_detects_captcha(self, mock_page: AsyncMock) -> None:
        mock_page.content = AsyncMock(
            return_value="<html><body><div class='captcha'>Solve this</div></body></html>"
        )
        assert await _check_bot_detection(mock_page) is True

    async def test_detects_rate_limit(self, mock_page: AsyncMock) -> None:
        mock_page.content = AsyncMock(
            return_value="<html><body>rate limit exceeded</body></html>"
        )
        assert await _check_bot_detection(mock_page) is True

    async def test_detects_access_denied(self, mock_page: AsyncMock) -> None:
        mock_page.content = AsyncMock(
            return_value="<html><body>Access Denied</body></html>"
        )
        assert await _check_bot_detection(mock_page) is True

    async def test_handles_content_error_gracefully(self, mock_page: AsyncMock) -> None:
        mock_page.content = AsyncMock(side_effect=Exception("Page crashed"))
        assert await _check_bot_detection(mock_page) is False


# ─── Pin extraction tests ───


class TestExtractPins:
    """Tests for _extract_pins with mocked page elements."""

    async def test_extracts_pins_from_primary_selector(self, mock_page: AsyncMock) -> None:
        """Pin extraction using data-test-id='pinWrapper' selector."""
        el1 = _make_pin_element("/pin/111/", "https://i.pinimg.com/236x/a.jpg", "Pin A")
        el2 = _make_pin_element("/pin/222/", "https://i.pinimg.com/236x/b.jpg", "Pin B")
        mock_page.query_selector_all = AsyncMock(return_value=[el1, el2])

        pins = await _extract_pins(mock_page, max_pins=10)

        assert len(pins) == 2
        assert pins[0].pin_url == "https://www.pinterest.com/pin/111/"
        assert pins[1].pin_url == "https://www.pinterest.com/pin/222/"
        assert pins[0].image_url == "https://i.pinimg.com/236x/a.jpg"

    async def test_respects_max_pins_limit(self, mock_page: AsyncMock) -> None:
        elements = [
            _make_pin_element(f"/pin/{i}/", f"https://i.pinimg.com/236x/{i}.jpg")
            for i in range(10)
        ]
        mock_page.query_selector_all = AsyncMock(return_value=elements)

        pins = await _extract_pins(mock_page, max_pins=3)

        assert len(pins) == 3

    async def test_deduplicates_pin_urls(self, mock_page: AsyncMock) -> None:
        el1 = _make_pin_element("/pin/111/", "https://i.pinimg.com/236x/a.jpg")
        el2 = _make_pin_element("/pin/111/", "https://i.pinimg.com/236x/b.jpg")
        mock_page.query_selector_all = AsyncMock(return_value=[el1, el2])

        pins = await _extract_pins(mock_page, max_pins=10)

        assert len(pins) == 1

    async def test_fallback_selector_when_primary_empty(self, mock_page: AsyncMock) -> None:
        """Falls back to a[href*='/pin/'] when pinWrapper returns nothing."""
        fallback_el = AsyncMock()
        fallback_el.get_attribute = AsyncMock(return_value="/pin/999/")
        fallback_el.query_selector = AsyncMock(
            side_effect=lambda sel: {
                "a[href*='/pin/']": None,
                "img": _make_img("https://i.pinimg.com/236x/z.jpg", "Fallback"),
            }.get(sel.split(",")[0].strip())
        )

        call_count = 0

        async def selector_side_effect(sel: str) -> list[AsyncMock]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return []  # Primary selector returns empty
            return [fallback_el]  # Fallback selector returns result

        mock_page.query_selector_all = AsyncMock(side_effect=selector_side_effect)

        pins = await _extract_pins(mock_page, max_pins=10)

        assert len(pins) == 1
        assert pins[0].pin_url == "https://www.pinterest.com/pin/999/"

    async def test_skips_elements_without_image(self, mock_page: AsyncMock) -> None:
        """Elements with no image URL are skipped."""
        el = AsyncMock()
        link = AsyncMock()
        link.get_attribute = AsyncMock(return_value="/pin/123/")
        no_img = AsyncMock()
        no_img.get_attribute = AsyncMock(return_value=None)
        el.query_selector = AsyncMock(
            side_effect=lambda sel: {
                "a[href*='/pin/']": link,
                "img": no_img,
            }.get(sel.split(",")[0].strip())
        )
        mock_page.query_selector_all = AsyncMock(return_value=[el])

        pins = await _extract_pins(mock_page, max_pins=10)

        assert len(pins) == 0

    async def test_extracts_image_from_srcset_fallback(self, mock_page: AsyncMock) -> None:
        """When img src is None, falls back to srcset parsing."""
        el = AsyncMock()
        link = AsyncMock()
        link.get_attribute = AsyncMock(return_value="/pin/555/")

        img = AsyncMock()
        img.get_attribute = AsyncMock(
            side_effect=lambda attr: {
                "src": None,
                "srcset": "https://i.pinimg.com/236x/a.jpg 1x, https://i.pinimg.com/474x/a.jpg 2x",
                "alt": "Srcset pin",
            }.get(attr)
        )
        el.query_selector = AsyncMock(
            side_effect=lambda sel: {
                "a[href*='/pin/']": link,
                "img": img,
            }.get(sel.split(",")[0].strip())
        )
        mock_page.query_selector_all = AsyncMock(return_value=[el])

        pins = await _extract_pins(mock_page, max_pins=10)

        assert len(pins) == 1
        assert pins[0].pin_url == "https://www.pinterest.com/pin/555/"
        # Should pick the last (highest res) entry from srcset
        assert "474x" in pins[0].image_url

    async def test_handles_absolute_pin_url(self, mock_page: AsyncMock) -> None:
        """Pin URLs that are already absolute are used as-is."""
        el = _make_pin_element(
            "https://www.pinterest.com/pin/777/",
            "https://i.pinimg.com/236x/x.jpg",
            "Absolute URL pin",
        )
        mock_page.query_selector_all = AsyncMock(return_value=[el])

        pins = await _extract_pins(mock_page, max_pins=10)

        assert len(pins) == 1
        assert pins[0].pin_url == "https://www.pinterest.com/pin/777/"


# ─── Image URL resolution tests ───


class TestResolveImageUrl:
    """Tests for resolve_image_url with mocked httpx HEAD requests."""

    async def test_non_pinterest_url_returned_unchanged(self) -> None:
        url = "https://example.com/image.jpg"
        assert await resolve_image_url(url) == url

    async def test_upgrades_to_originals(self) -> None:
        original = "https://i.pinimg.com/236x/ab/cd/ef.jpg"
        expected = "https://i.pinimg.com/originals/ab/cd/ef.jpg"

        mock_response = MagicMock()
        mock_response.status_code = 200

        with patch("setwall.scraper.httpx.AsyncClient") as mock_client_cls:
            client_instance = AsyncMock()
            client_instance.head = AsyncMock(return_value=mock_response)
            client_instance.__aenter__ = AsyncMock(return_value=client_instance)
            client_instance.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = client_instance

            result = await resolve_image_url(original)

        assert result == expected

    async def test_falls_back_on_404(self) -> None:
        original = "https://i.pinimg.com/236x/ab/cd/ef.jpg"

        resp_404 = MagicMock()
        resp_404.status_code = 404
        resp_736 = MagicMock()
        resp_736.status_code = 200

        with patch("setwall.scraper.httpx.AsyncClient") as mock_client_cls:
            client_instance = AsyncMock()
            # originals → 404, 736x → 200
            client_instance.head = AsyncMock(side_effect=[resp_404, resp_736])
            client_instance.__aenter__ = AsyncMock(return_value=client_instance)
            client_instance.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = client_instance

            result = await resolve_image_url(original)

        assert result == "https://i.pinimg.com/736x/ab/cd/ef.jpg"

    async def test_returns_original_when_no_prefix_match(self) -> None:
        url = "https://i.pinimg.com/custom/ab/cd/ef.jpg"
        result = await resolve_image_url(url)
        assert result == url

    async def test_returns_original_on_http_error(self) -> None:
        """Network errors during HEAD requests fall back to original URL."""
        original = "https://i.pinimg.com/236x/ab/cd/ef.jpg"

        with patch("setwall.scraper.httpx.AsyncClient") as mock_client_cls:
            client_instance = AsyncMock()
            client_instance.head = AsyncMock(side_effect=httpx.ConnectError("timeout"))
            client_instance.__aenter__ = AsyncMock(return_value=client_instance)
            client_instance.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = client_instance

            result = await resolve_image_url(original)

        assert result == original


# ─── Image download tests ───


class TestDownloadImage:
    """Tests for download_image, mocking the guarded fetch seam.

    download_image now routes every fetch through
    ``setwall.netsafety.fetch_bytes_guarded`` (SSRF + size + shape guards),
    so that function is the seam to mock — not
    httpx, which download_image no longer touches directly.
    """

    async def test_downloads_and_caches_image(self, tmp_path: MagicMock) -> None:
        image_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
        expected_hash = hashlib.sha256(image_bytes).hexdigest()

        with (
            patch(
                "setwall.netsafety.fetch_bytes_guarded",
                new=AsyncMock(return_value=(image_bytes, "image/png")),
            ),
            patch("setwall.scraper.Image") as mock_pil,
        ):
            mock_img = MagicMock()
            mock_img.size = (800, 600)
            mock_img.__enter__ = MagicMock(return_value=mock_img)
            mock_img.__exit__ = MagicMock(return_value=False)
            mock_pil.open.return_value = mock_img

            local_path, content_hash, w, h, _size, mime = await download_image(
                "https://i.pinimg.com/originals/ab/cd/ef.png",
                str(tmp_path),
            )

        assert content_hash == expected_hash
        assert w == 800
        assert h == 600
        assert mime == "image/png"
        assert expected_hash in local_path

    async def test_retries_on_failure(self, tmp_path: MagicMock) -> None:
        image_bytes = b"\xff\xd8\xff\xe0" + b"\x00" * 50

        with (
            patch(
                "setwall.netsafety.fetch_bytes_guarded",
                new=AsyncMock(
                    side_effect=[httpx.ConnectError("fail"), (image_bytes, "image/jpeg")]
                ),
            ),
            patch("setwall.scraper.Image") as mock_pil,
            patch("setwall.scraper.asyncio.sleep", new_callable=AsyncMock),
        ):
            mock_img = MagicMock()
            mock_img.size = (400, 300)
            mock_img.__enter__ = MagicMock(return_value=mock_img)
            mock_img.__exit__ = MagicMock(return_value=False)
            mock_pil.open.return_value = mock_img

            _local_path, _content_hash, w, h, _size, _mime = await download_image(
                "https://i.pinimg.com/originals/test.jpg",
                str(tmp_path),
            )

        assert w == 400
        assert h == 300

    async def test_skips_download_when_cached(self, tmp_path: MagicMock) -> None:
        """Existing file with same content hash is reused (Req 3.2)."""
        image_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 80
        expected_hash = hashlib.sha256(image_bytes).hexdigest()

        # Pre-create the cached file
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        cached_file = images_dir / f"{expected_hash}.png"
        cached_file.write_bytes(image_bytes)

        with (
            patch(
                "setwall.netsafety.fetch_bytes_guarded",
                new=AsyncMock(return_value=(image_bytes, "image/png")),
            ),
            patch("setwall.scraper.Image") as mock_pil,
        ):
            mock_img = MagicMock()
            mock_img.size = (640, 480)
            mock_img.__enter__ = MagicMock(return_value=mock_img)
            mock_img.__exit__ = MagicMock(return_value=False)
            mock_pil.open.return_value = mock_img

            local_path, content_hash, _w, _h, _size, _mime = await download_image(
                "https://i.pinimg.com/originals/ab/cd/ef.png",
                str(tmp_path),
            )

        assert content_hash == expected_hash
        assert expected_hash in local_path
        # File should still exist and not have been re-written
        assert cached_file.exists()

    async def test_raises_after_all_retries_exhausted(self, tmp_path: MagicMock) -> None:
        """All 3 attempts fail → raises httpx error (Req 3.3)."""
        with (
            patch(
                "setwall.netsafety.fetch_bytes_guarded",
                new=AsyncMock(side_effect=httpx.ConnectError("network down")),
            ),
            patch("setwall.scraper.asyncio.sleep", new_callable=AsyncMock),
            pytest.raises(httpx.ConnectError),
        ):
            await download_image(
                "https://i.pinimg.com/originals/fail.jpg",
                str(tmp_path),
            )


# ─── scrape_board integration test ───


class TestScrapeBoard:
    """Tests for scrape_board with fully mocked browser."""

    async def test_scrape_board_returns_pins(self) -> None:
        """Full scrape_board flow with mocked browser/context/page."""
        mock_browser = AsyncMock()
        mock_context = AsyncMock()
        mock_page = AsyncMock()

        mock_browser.new_context = AsyncMock(return_value=mock_context)
        mock_context.new_page = AsyncMock(return_value=mock_page)
        mock_context.close = AsyncMock()

        # Page behavior
        mock_page.goto = AsyncMock()
        mock_page.content = AsyncMock(return_value="<html><body>Board</body></html>")
        mock_page.wait_for_timeout = AsyncMock()

        # Scroll: return same height to stop quickly (3 no-change → stop)
        mock_page.evaluate = AsyncMock(return_value=1000)

        # Title extraction
        title_el = AsyncMock()
        title_el.inner_text = AsyncMock(return_value="My Board")
        mock_page.query_selector = AsyncMock(return_value=title_el)

        # Pin extraction: return one pin element
        pin_el = _make_pin_element("/pin/42/", "https://i.pinimg.com/236x/test.jpg", "Test Pin")
        mock_page.query_selector_all = AsyncMock(return_value=[pin_el])

        with patch.dict("os.environ", {"SCRAPER_MAX_SCROLL_ATTEMPTS": "5"}):
            result = await scrape_board(
                "https://www.pinterest.com/user/board/",
                max_pins=10,
                browser=mock_browser,
            )

        assert result["pin_count"] == 1
        assert result["board_title"] == "My Board"
        assert result["board_url"] == "https://www.pinterest.com/user/board/"
        assert len(result["warnings"]) == 0

    async def test_scrape_board_bot_detection_returns_partial(self) -> None:
        """Bot detection returns partial results with warnings."""
        mock_browser = AsyncMock()
        mock_context = AsyncMock()
        mock_page = AsyncMock()

        mock_browser.new_context = AsyncMock(return_value=mock_context)
        mock_context.new_page = AsyncMock(return_value=mock_page)
        mock_context.close = AsyncMock()

        mock_page.goto = AsyncMock()
        mock_page.content = AsyncMock(
            return_value="<html><body>captcha challenge</body></html>"
        )
        mock_page.wait_for_timeout = AsyncMock()
        mock_page.evaluate = AsyncMock(return_value=1000)
        mock_page.query_selector = AsyncMock(return_value=None)

        # Still return a pin despite bot detection
        pin_el = _make_pin_element("/pin/99/", "https://i.pinimg.com/236x/x.jpg", "Partial")
        mock_page.query_selector_all = AsyncMock(return_value=[pin_el])

        with patch.dict("os.environ", {"SCRAPER_MAX_SCROLL_ATTEMPTS": "5"}):
            result = await scrape_board(
                "https://www.pinterest.com/user/board/",
                max_pins=10,
                browser=mock_browser,
            )

        assert result["pin_count"] == 1
        assert len(result["warnings"]) > 0
        assert any("bot detection" in w.lower() for w in result["warnings"])

    async def test_scrape_board_empty_board_warns(self) -> None:
        """Empty board (no pins, no bot detection) includes a warning."""
        mock_browser = AsyncMock()
        mock_context = AsyncMock()
        mock_page = AsyncMock()

        mock_browser.new_context = AsyncMock(return_value=mock_context)
        mock_context.new_page = AsyncMock(return_value=mock_page)
        mock_context.close = AsyncMock()

        mock_page.goto = AsyncMock()
        mock_page.content = AsyncMock(return_value="<html><body>Empty board</body></html>")
        mock_page.wait_for_timeout = AsyncMock()
        mock_page.evaluate = AsyncMock(return_value=1000)
        mock_page.query_selector = AsyncMock(return_value=None)
        mock_page.query_selector_all = AsyncMock(return_value=[])

        with patch.dict("os.environ", {"SCRAPER_MAX_SCROLL_ATTEMPTS": "5"}):
            result = await scrape_board(
                "https://www.pinterest.com/user/empty-board/",
                max_pins=10,
                browser=mock_browser,
            )

        assert result["pin_count"] == 0
        assert any("no pins" in w.lower() for w in result["warnings"])

    async def test_scrape_board_navigation_error_raises_scraper_error(self) -> None:
        """General exceptions during scraping are wrapped in ScraperError."""
        mock_browser = AsyncMock()
        mock_context = AsyncMock()
        mock_page = AsyncMock()

        mock_browser.new_context = AsyncMock(return_value=mock_context)
        mock_context.new_page = AsyncMock(return_value=mock_page)
        mock_context.close = AsyncMock()

        mock_page.goto = AsyncMock(side_effect=TimeoutError("Navigation timeout"))

        with pytest.raises(ScraperError, match="Scraping failed"):
            await scrape_board(
                "https://www.pinterest.com/user/board/",
                max_pins=10,
                browser=mock_browser,
            )

    async def test_scrape_board_bot_detection_no_pins_raises(self) -> None:
        """Bot detection with zero pins raises ScraperError."""
        mock_browser = AsyncMock()
        mock_context = AsyncMock()
        mock_page = AsyncMock()

        mock_browser.new_context = AsyncMock(return_value=mock_context)
        mock_context.new_page = AsyncMock(return_value=mock_page)
        mock_context.close = AsyncMock()

        mock_page.goto = AsyncMock()
        mock_page.content = AsyncMock(
            return_value="<html><body>captcha verify you are human</body></html>"
        )
        mock_page.wait_for_timeout = AsyncMock()
        mock_page.evaluate = AsyncMock(return_value=1000)
        mock_page.query_selector = AsyncMock(return_value=None)
        mock_page.query_selector_all = AsyncMock(return_value=[])

        with (
            patch.dict("os.environ", {"SCRAPER_MAX_SCROLL_ATTEMPTS": "5"}),
            pytest.raises(ScraperError, match="Bot detection"),
        ):
            await scrape_board(
                "https://www.pinterest.com/user/board/",
                max_pins=10,
                browser=mock_browser,
            )
