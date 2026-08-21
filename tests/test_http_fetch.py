"""Tests for the browserless board fetch.

These guard the three things that each cost a probe to discover: the board id
is a map key rather than a labelled field, the feed interleaves non-pin cards,
and exhaustion is signalled by a sentinel bookmark rather than an empty page.
"""

from __future__ import annotations

import json

import httpx
import pytest

from setwall.exceptions import ScraperError
from setwall.http_fetch import (
    BoardHandle,
    board_path,
    fetch_board,
    fetch_page,
    open_board,
    parse_pin,
    pin_id_of,
)
from setwall.sync import HttpBoardSource, signature_of


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("https://www.pinterest.com/director/night-exteriors/", "/director/night-exteriors/"),
        ("https://at.pinterest.com/director/night-exteriors/", "/director/night-exteriors/"),
        ("https://www.pinterest.co.uk/director/night-exteriors", "/director/night-exteriors/"),
        ("/director/night-exteriors/", "/director/night-exteriors/"),
        ("director/night-exteriors", "/director/night-exteriors/"),
    ],
)
def test_any_host_normalises_to_the_same_path(raw, expected):
    """Boards are served from www, at and country subdomains; the API keys on path."""
    assert board_path(raw) == expected


def test_a_url_that_is_not_a_board_is_rejected():
    with pytest.raises(ScraperError, match="does not look like a board URL"):
        board_path("https://www.pinterest.com/director/")


def test_pin_is_parsed_with_every_variant_kept():
    """The variant set is a cost dial — embed small, generate large."""
    parsed = parse_pin({
        "id": "12345",
        "grid_title": "A title",
        "description": "  some words  ",
        "images": {
            "236x": {"url": "https://i.pinimg.com/236x/a.jpg", "width": 236, "height": 300},
            "474x": {"url": "https://i.pinimg.com/474x/a.jpg", "width": 474, "height": 600},
            "orig": {"url": "https://i.pinimg.com/originals/a.jpg", "width": 1000, "height": 1200},
        },
    })
    assert parsed is not None
    assert parsed["pin_url"] == "https://www.pinterest.com/pin/12345/"
    assert parsed["title"] == "A title"
    assert parsed["description"] == "some words"
    # orig is preferred for the canonical image_url
    assert parsed["image_url"] == "https://i.pinimg.com/originals/a.jpg"
    assert parsed["image_width"] == 1000
    assert set(parsed["variants"]) == {"236x", "474x", "orig"}


def test_falls_back_when_orig_is_absent():
    parsed = parse_pin({"id": "1", "images": {"474x": {"url": "https://i.pinimg.com/474x/b.jpg"}}})
    assert parsed is not None
    assert parsed["image_url"].endswith("474x/b.jpg")


def test_non_pin_cards_are_dropped_not_counted():
    """The feed interleaves section headers and recommendations.

    Treating those as pins is how a board silently gains members it does not
    have — and every one of them would be embedded and billed.
    """
    assert parse_pin({"type": "board_section", "id": "9"}) is None
    assert parse_pin({"id": "9", "images": {}}) is None
    assert parse_pin({"images": {"orig": {"url": "https://x/y.jpg"}}}) is None
    assert parse_pin({"id": "9", "images": {"orig": {"width": 10}}}) is None


def test_blank_title_and_description_become_none_not_empty_string():
    parsed = parse_pin({"id": "1", "grid_title": "", "description": "   ",
                        "images": {"orig": {"url": "https://i.pinimg.com/originals/c.jpg"}}})
    assert parsed is not None
    assert parsed["title"] is None
    assert parsed["description"] is None


# ─── the sync seam: fetch_page, pin ids, HttpBoardSource on a mock transport ───


@pytest.mark.parametrize("url,pin_id", [
    ("https://www.pinterest.com/pin/12345/", "12345"),
    ("https://www.pinterest.com/pin/12345", "12345"),
    ("https://www.pinterest.com/director/night-exteriors/", None),
    ("arena:some-slug", None),
    ("", None),
])
def test_pin_id_of(url, pin_id):
    assert pin_id_of(url) == pin_id


def _board_html(board_id: str = "123456789", pin_count: int | None = 3) -> str:
    count = f', "pin_count": {pin_count}' if pin_count is not None else ""
    return (
        '<html><script>{"appVersion": "abcdef0123", "boards": {"'
        + board_id + '": {"id": "' + board_id + '"' + count + '}}}</script></html>'
    )


def _feed_pin(i: int) -> dict:
    return {"id": str(i), "grid_title": f"pin {i}",
            "images": {"474x": {"url": f"https://i.pinimg.com/474x/{i}.jpg", "width": 474,
                                "height": 600},
                       "orig": {"url": f"https://i.pinimg.com/originals/{i}.jpg",
                                "width": 1000, "height": 1200}}}


def _mock_transport(pages: list[list[dict]], *, pin_count: int | None = 3,
                    calls: list[str] | None = None) -> httpx.MockTransport:
    """The board page plus a paged feed ending in Pinterest's sentinel bookmark."""

    def handler(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(request.url.path)
        if request.url.path.startswith("/resource/BoardFeedResource"):
            options = json.loads(request.url.params["data"])["options"]
            marks = options.get("bookmarks") or []
            index = int(marks[0].removeprefix("page-")) if marks else 0
            last = index == len(pages) - 1
            body = {"resource_response": {
                "data": [*pages[index], {"type": "board_section", "id": "s"}],
                "bookmark": "Pz1QaW5-end-" if last else f"page-{index + 1}",
            }}
            return httpx.Response(200, json=body)
        return httpx.Response(200, text=_board_html(pin_count=pin_count))

    return httpx.MockTransport(handler)


async def test_open_board_reads_the_pin_count_when_the_page_carries_it():
    async with httpx.AsyncClient(transport=_mock_transport([[]], pin_count=42)) as client:
        handle = await open_board(client, "https://www.pinterest.com/t/b/")
    assert handle.board_id == "123456789" and handle.pin_count == 42
    async with httpx.AsyncClient(transport=_mock_transport([[]], pin_count=None)) as client:
        handle = await open_board(client, "https://www.pinterest.com/t/b/")
    assert handle.pin_count is None


async def test_fetch_page_folds_the_sentinel_bookmark():
    pages = [[_feed_pin(1), _feed_pin(2)], [_feed_pin(3)]]
    async with httpx.AsyncClient(transport=_mock_transport(pages)) as client:
        handle = await open_board(client, "https://www.pinterest.com/t/b/")
        first, bookmark = await fetch_page(client, handle, None)
        assert [p["pin_url"] for p in first] == ["https://www.pinterest.com/pin/1/",
                                                 "https://www.pinterest.com/pin/2/"]
        assert bookmark == "page-1"
        second, end = await fetch_page(client, handle, bookmark)
        assert len(second) == 1 and end is None
        fetched = await fetch_board("https://www.pinterest.com/t/b/", client=client)
    assert len(fetched.pins) == 3 and fetched.pages == 2 and not fetched.truncated
    assert fetched.pin_count == 3


async def test_fetch_page_surfaces_a_refusal():
    def handler(request):
        if request.url.path.startswith("/resource/"):
            return httpx.Response(200, json={"resource_response": {
                "error": {"message": "Board not found"}}})
        return httpx.Response(200, text=_board_html())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        handle = await open_board(client, "https://www.pinterest.com/t/b/")
        with pytest.raises(ScraperError, match="Board not found"):
            await fetch_page(client, handle, None)
    handle = BoardHandle(board_url="/t/b/", board_id="1", app_version="", csrf_token="")

    def http_error(request):
        return httpx.Response(429, text="slow down")

    async with httpx.AsyncClient(transport=httpx.MockTransport(http_error)) as client:
        with pytest.raises(ScraperError, match="HTTP 429"):
            await fetch_page(client, handle, None)


async def test_http_board_source_probe_is_two_requests_and_list_is_the_feed():
    pages = [[_feed_pin(1), _feed_pin(2)], [_feed_pin(3)]]
    calls: list[str] = []
    transport = _mock_transport(pages, calls=calls)
    src = HttpBoardSource(client_factory=lambda: httpx.AsyncClient(transport=transport))
    probe = await src.probe({"url": "https://www.pinterest.com/t/b/"})
    assert probe["requests"] == 2 and len(calls) == 2
    assert probe["pin_count"] == 3 and probe["board_id"] == "123456789"
    assert probe["signature"] == signature_of(["1", "2"], 3)
    images, truncated, requests = await src.list_pins({"url": "https://www.pinterest.com/t/b/"},
                                                      limit=10)
    assert [i.source_id for i in images] == ["1", "2", "3"] and not truncated
    assert requests == 3  # page load + two feed pages
    assert images[0].variants["474x"].endswith("474x/1.jpg")
    assert images[0].page_url == "https://www.pinterest.com/pin/1/"
    images, truncated, _ = await src.list_pins({"url": "https://www.pinterest.com/t/b/"},
                                               limit=2)
    assert len(images) == 2 and truncated
