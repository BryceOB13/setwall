"""Craft references: schema, rows, search, the brief hook, the adapters on
fixture pages, and the polite fetcher's rules.

What these guard: the metadata-only invariant (an Eyecandy run that touches
the asset host fails the test), robots/crawl-delay/budget pacing, the
credit and dt/dd readers on realistic markup, and the brief staying within
its character budget with reference lines appended.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from setwall.database import init_db
from setwall.exceptions import SetwallError
from setwall.knowledge import craft, craft_refs
from setwall.knowledge.craft_sources import (
    BudgetExhaustedError,
    PoliteFetcher,
    _html,
    directors_library,
    eyecandy,
    fetch_refs,
    shortverse,
)
from setwall.knowledge.craft_sources._polite import RobotsPolicy


@pytest.fixture
async def db(tmp_path):
    conn = await init_db(str(tmp_path / "refs.sqlite"))
    await craft.init_craft_schema(conn)
    await craft_refs.init_refs_schema(conn)
    yield conn
    await conn.close()


def _ctx(db) -> SimpleNamespace:
    return SimpleNamespace(
        request_context=SimpleNamespace(lifespan_context={"db": db}, request=None)
    )


FILM = {
    "source": "shortverse", "source_ref": "shortverse:films/the-long-take",
    "title": "The Long Take",
    "url": "https://www.shortverse.com/films/the-long-take", "kind": "film",
    "creators": {"Director": "Ana Ruiz", "DoP": "Kim Lee"},
    "techniques": ["Long Take", "dolly-zoom"], "year": "2024", "runtime_s": 720,
    "country": "Spain", "synopsis": "A night shift in one unbroken shot.",
    "tags": ["Drama", "Night"],
}


# ─── schema and rows ───


async def test_schema_is_guarded_and_repeatable(tmp_path):
    conn = await init_db(str(tmp_path / "shape.sqlite"))
    try:
        await conn.execute("CREATE TABLE craft_refs (id INTEGER PRIMARY KEY, blob TEXT)")
        await conn.commit()
        await craft_refs.init_refs_schema(conn)
        await craft_refs.init_refs_schema(conn)
        cur = await conn.execute(
            "SELECT name FROM sqlite_master WHERE name LIKE 'craft_refs%' ORDER BY name"
        )
        names = [r[0] for r in await cur.fetchall()]
        assert "craft_refs" in names and "craft_refs_legacy" in names
        assert "craft_refs_fts" in names
        assert await craft_refs.ensure_refs_ready(conn) is None
    finally:
        await conn.close()


def test_normalize_ref_defaults_and_validation():
    row = craft_refs.normalize_ref(FILM)
    assert row["year"] == 2024 and json.loads(row["techniques_json"]) == ["long-take",
                                                                          "dolly-zoom"]
    assert json.loads(row["creators_json"]) == {"Director": "Ana Ruiz", "DoP": "Kim Lee"}
    assert row["kind"] == "film" and row["fetched_at"]
    with pytest.raises(SetwallError, match="needs source"):
        craft_refs.normalize_ref({"source": "x", "title": "t"})
    with pytest.raises(SetwallError, match="Unknown reference kind"):
        craft_refs.normalize_ref({**FILM, "kind": "pixels"})
    assert craft_refs.normalize_ref({**FILM, "techniques": '["Whip Pan"]'})["techniques_json"] \
        == '["whip-pan"]'


async def test_upsert_search_and_stats(db):
    ref_id, inserted = await craft_refs.upsert_ref(db, FILM)
    assert inserted and ref_id
    again, inserted = await craft_refs.upsert_ref(db, {**FILM, "synopsis": "Updated."})
    assert again == ref_id and not inserted
    counts = await craft_refs.upsert_refs(db, [
        {"source": "eyecandy", "source_ref": "eyecandy:technique:whip-pan", "title": "Whip pan",
         "kind": "technique", "techniques": ["whip-pan"]},
        {"source": "bad"},  # rejected, not fatal
    ])
    assert counts == {"inserted": 1, "updated": 0, "rejected": 1}
    hits = await craft_refs.search_refs(db, "unbroken night shift")
    assert [h["title"] for h in hits] == ["The Long Take"]
    assert hits[0]["synopsis"] == "Updated." and hits[0]["creators"]["Director"] == "Ana Ruiz"
    assert hits[0]["techniques"] == ["long-take", "dolly-zoom"] and "creators_json" not in hits[0]
    assert [h["title"] for h in await craft_refs.search_refs(db, None, technique="Whip Pan")] \
        == ["Whip pan"]
    assert [h["title"] for h in await craft_refs.search_refs(db, "Ruiz", kind="technique")] == []
    assert len(await craft_refs.search_refs(db, None, source="shortverse")) == 1
    stats = await craft_refs.refs_stats(db)
    assert stats["refs"] == 2 and stats["by_source"]["shortverse"] == {"film": 1}
    assert stats["techniques"] == {"dolly-zoom": 1, "long-take": 1, "whip-pan": 1}
    assert stats["ledger"]["cosmos"] == "archive_source" and stats["fts_enabled"] is True


async def test_like_fallback_matches_the_same_rows(db, monkeypatch):
    await craft_refs.upsert_ref(db, FILM)

    async def no_fts(_db):
        return False

    monkeypatch.setattr(craft_refs, "has_refs_fts", no_fts)
    hits = await craft_refs.search_refs(db, "Ruiz night")
    assert [h["title"] for h in hits] == ["The Long Take"]
    assert await craft_refs.search_refs(db, "nothing-here") == []


def test_brief_lines_stay_within_budget():
    ref = {"title": "The Long Take", "year": 2024, "creators": {"Director": "Ana Ruiz"},
           "techniques": ["long-take"], "url": "https://www.shortverse.com/films/the-long-take"}
    line = craft_refs.brief_line(ref)
    assert line == ("- The Long Take (2024, dir. Ana Ruiz) — long-take; "
                    "https://www.shortverse.com/films/the-long-take")
    lines = craft_refs.brief_lines([ref, ref, ref, ref], budget=10_000)
    assert lines[0] == "Reference films:" and len(lines) == 4  # capped at three refs
    assert craft_refs.brief_lines([ref], budget=20) == []  # nothing fits: no header alone
    long_ref = {**ref, "title": "x" * 300}
    assert len(craft_refs.brief_line(long_ref)) == 200


async def test_craft_brief_and_search_craft_cite_references(db):
    await craft.seed_if_empty(db)
    await craft_refs.upsert_ref(db, FILM)
    brief = await craft.craft_brief(db, provider="runway", categories=["camera"],
                                    query="long take", refs=True)
    assert len(brief) <= craft._BRIEF_MAX_CHARS
    assert "Reference films:" in brief and "The Long Take (2024, dir. Ana Ruiz)" in brief
    plain = await craft.craft_brief(db, provider="runway", categories=["camera"],
                                    query="long take")
    assert "Reference films:" not in plain
    only_refs = await craft.craft_brief(db, provider="nonesuch", query="unbroken shot", refs=True)
    assert only_refs.startswith("Reference films:")
    out = await craft.search_craft("long take", ctx=_ctx(db))
    assert [r["title"] for r in out["refs"]] == ["The Long Take"]
    stats = await craft.craft_stats(db)
    assert stats["refs"]["refs"] == 1


async def test_tools_scope(db, monkeypatch):
    from setwall.identity import Account

    out = await craft_refs.craft_refs(query="anything", ctx=_ctx(db))
    assert out["count"] == 0 and out["sources"]["same_energy"] == "do_not_build"
    hosted = Account(id="acct-1", email="h@x.y", tier="studio")

    async def fake_resolve(ctx):
        return hosted

    monkeypatch.setattr(craft_refs, "resolve_cached", fake_resolve)
    out = await craft_refs.index_craft_source("eyecandy", query="whip pan", ctx=_ctx(db))
    assert out["error"] and "owner-only" in out["message"]
    out = await craft_refs.craft_refs(query="x", ctx=_ctx(db))
    assert not out.get("error")


# ─── the page reader ───


PAGE = """<html><head><title>Dolly Zoom | Eyecandy</title>
<meta property="og:title" content="Dolly Zoom">
<meta name="description" content="Push in, zoom out.">
<script type="application/ld+json">{"@type": "Movie", "director": {"name": "Ana Ruiz"}}</script>
<script>var x = "ignored";</script></head><body>
<h1>Dolly Zoom</h1><p>The camera dollies in while the lens zooms out.</p>
<dl><dt>Genres</dt><dd>Drama</dd><dd>Thriller</dd><dt>Techniques:</dt><dd>Dolly Zoom, Long Take</dd>
<dt>Duration</dt><dd>12 min</dd><dt>Country</dt><dd>Spain</dd></dl>
<div>Director: Ana Ruiz</div><div>DoP</div><div>Kim Lee</div><div>Editor - Sam Cho</div>
<a href="/breakdown/vertigo-1958">Vertigo (1958) — dir. Alfred Hitchcock</a>
<a href="/breakdown/jaws">Jaws (1975) - Steven Spielberg</a>
<a href="/technique/whip-pan">Whip pan</a>
<img src="https://asset.eyecannndy.com/dolly.gif"><video poster="https://asset.eyecannndy.com/p.jpg"></video>
<iframe src="https://player.vimeo.com/video/123"></iframe>
</body></html>"""


def test_parse_html_collects_what_the_adapters_need():
    page = _html.parse_html(PAGE)
    assert page.title == "Dolly Zoom | Eyecandy" and page.h1 == "Dolly Zoom"
    assert page.og("title") == "Dolly Zoom" and page.meta["description"] == "Push in, zoom out."
    assert page.dt_dd == {"Genres": "Drama, Thriller", "Techniques": "Dolly Zoom, Long Take",
                          "Duration": "12 min", "Country": "Spain"}
    assert page.ld_json[0]["director"]["name"] == "Ana Ruiz"
    assert "ignored" not in page.text and "dollies in" in page.text
    assert ("/technique/whip-pan", "Whip pan") in page.links
    assert page.iframes == ["https://player.vimeo.com/video/123"]
    assert page.images == ["https://asset.eyecannndy.com/dolly.gif",
                           "https://asset.eyecannndy.com/p.jpg"]
    credits = _html.label_values(page.lines, ["Director", "DoP", "Editor", "Colorist"])
    assert credits == {"Director": "Ana Ruiz", "DoP": "Kim Lee", "Editor": "Sam Cho"}
    assert _html.first_embed(page.iframes) == "https://player.vimeo.com/video/123"
    assert _html.year_of("Released 2024-03-01") == 2024 and _html.year_of("none") is None
    assert _html.duration_seconds("12 min") == 720 and _html.duration_seconds("1:02:03") == 3723
    assert _html.duration_seconds("PT12M34S") == 754 and _html.duration_seconds("12:34") == 754
    assert _html.duration_seconds("1h 2m") == 3720 and _html.duration_seconds("soon") is None
    assert _html.parse_html("").text == "" and _html.strip_tags("<b>hi</b> there") == "hi there"


# ─── the adapters on fixture pages ───


def _transport(routes, *, robots="User-agent: *\nDisallow: /private/\nCrawl-delay: 3\n",
               calls=None):
    def handler(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(str(request.url))
        if request.url.host == "asset.eyecannndy.com":
            raise AssertionError("the asset host must never be requested")
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text=robots)
        key = request.url.path
        for route, body in routes.items():
            if key == route or (route.endswith("*") and key.startswith(route[:-1])):
                if isinstance(body, (dict, list)):
                    return httpx.Response(200, json=body)
                return httpx.Response(200, text=body)
        return httpx.Response(404, text="nope")

    return httpx.MockTransport(handler)


def _fetcher(transport, **kw) -> PoliteFetcher:
    async def no_sleep(s):
        pass

    return PoliteFetcher(client_factory=lambda: httpx.AsyncClient(transport=transport),
                         sleep=kw.pop("sleep", no_sleep), min_delay=0.0, **kw)


@pytest.fixture(autouse=True)
def _public_urls(monkeypatch):
    # The fixture hosts never resolve; skip DNS while keeping the scheme/host checks.
    monkeypatch.setenv("SETWALL_ALLOW_PRIVATE_URLS", "1")


async def test_eyecandy_technique_page_never_touches_the_asset_host():
    calls: list[str] = []
    transport = _transport({"/technique/dolly-zoom": PAGE}, calls=calls)
    async with _fetcher(transport) as fetcher:
        rows = await eyecandy.technique(fetcher, "Dolly Zoom", limit=5)
    assert [r["kind"] for r in rows] == ["technique", "film", "film"]
    tech = rows[0]
    assert tech["source_ref"] == "eyecandy:technique:dolly-zoom" and tech["title"] == "Dolly Zoom"
    assert tech["thumbnail_url"] == "https://asset.eyecannndy.com/dolly.gif"  # recorded only
    assert rows[1]["title"] == "Vertigo" and rows[1]["year"] == 1958
    assert rows[1]["creators"] == {"Director": "Alfred Hitchcock"}
    assert rows[1]["techniques"] == ["dolly-zoom"]
    assert rows[2]["creators"] == {"Director": "Steven Spielberg"} and rows[2]["year"] == 1975
    assert all("asset.eyecannndy.com" not in c for c in calls)
    assert eyecandy.parse_caption("x" * 200) is None and eyecandy.parse_caption("") is None
    async with _fetcher(transport) as fetcher:
        assert await eyecandy.by_url(fetcher, "https://eyecannndy.com/technique/dolly-zoom")
        assert await eyecandy.by_url(fetcher, "https://eyecannndy.com/about") == []
        assert await eyecandy.technique(fetcher, "   ") == []
        assert await eyecandy.technique(fetcher, "missing") == []


async def test_eyecandy_director_page():
    html = ('<html><head><title>Ana Ruiz — Eyecandy</title></head><body><h1>Ana Ruiz</h1>'
            '<a href="/technique/whip-pan">Whip pan</a><a href="/technique/dolly-zoom">DZ</a>'
            '<a href="/breakdown/night-shift">Night Shift (2024)</a></body></html>')
    async with _fetcher(_transport({"/director/ana-ruiz/": html})) as fetcher:
        rows = await eyecandy.director(fetcher, "Ana Ruiz")
    assert rows[0]["kind"] == "director" and rows[0]["techniques"] == ["whip-pan", "dolly-zoom"]
    assert rows[1]["title"] == "Night Shift" and rows[1]["creators"]["Director"] == "Ana Ruiz"
    assert rows[1]["tags"] == ["director:ana-ruiz"]


VIDEO = {
    "id": 42, "date": "2023-05-04T10:00:00", "link": "https://directorslibrary.com/video/neon/",
    "title": {"rendered": "Neon &amp; Rain"},
    "content": {"rendered": "<p>A commercial for a car.</p><p>Director: Ana Ruiz<br>"
                            "Director of Photography: Kim Lee<br>Colorist: Sam Cho</p>"
                            '<iframe src="https://www.youtube.com/embed/abc"></iframe>'},
    "yoast_head_json": {"og_image": [{"url": "https://directorslibrary.com/t.jpg"}],
                        "og_description": "Rain on neon."},
    "_embedded": {"wp:term": [[{"taxonomy": "category", "name": "Commercials"}],
                              [{"taxonomy": "aspect_ratio", "name": "2.39:1"}],
                              [{"taxonomy": "location", "name": "Tokyo"}],
                              [{"taxonomy": "agency", "name": "W+K"}]]},
}


async def test_directors_library_search_and_by_url():
    routes = {
        "/wp-json/wp/v2/search": [{"id": 42, "subtype": "video"}, {"id": 7, "subtype": "post"}],
        "/wp-json/wp/v2/video/42": VIDEO,
        "/wp-json/wp/v2/video": [VIDEO],
    }
    async with _fetcher(_transport(routes)) as fetcher:
        rows = await directors_library.search(fetcher, "neon", limit=5)
        assert fetcher.pages == 2  # search + one video (the post hit is skipped)
    assert len(rows) == 1
    ref = rows[0]
    assert ref["source_ref"] == "directors_library:42" and ref["title"] == "Neon & Rain"
    assert ref["kind"] == "campaign" and ref["aspect_ratio"] == "2.39:1"
    assert ref["country"] == "Tokyo" and ref["year"] == 2023
    assert ref["creators"] == {"Director": "Ana Ruiz", "DoP": "Kim Lee", "Colorist": "Sam Cho"}
    assert ref["embed_url"] == "https://www.youtube.com/embed/abc"
    assert ref["thumbnail_url"] == "https://directorslibrary.com/t.jpg"
    assert "Commercials" in ref["tags"] and "W+K" in ref["tags"]
    async with _fetcher(_transport(routes)) as fetcher:
        rows = await directors_library.by_url(fetcher, "https://directorslibrary.com/video/neon/")
        assert rows[0]["source_ref"] == "directors_library:42"
        assert await directors_library.by_url(fetcher, "https://directorslibrary.com/") == []
    assert directors_library.video_to_ref({"id": 1, "title": {"rendered": ""}}) is None


SV_PAGE = """<html><head><title>The Long Take - Shortverse</title>
<meta property="og:title" content="The Long Take | Shortverse">
<meta property="og:description" content="A night shift in one unbroken shot.">
<meta property="og:image" content="https://www.shortverse.com/thumb.jpg"></head><body>
<h1>The Long Take</h1><p>Directed by Ana Ruiz</p>
<dl><dt>Genres</dt><dd>Drama</dd><dt>Techniques</dt><dd>Long Take, Dolly Zoom</dd>
<dt>Duration</dt><dd>12 min</dd><dt>Country</dt><dd>Spain</dd><dt>Topics</dt><dd>Work</dd>
<dt>Year</dt><dd>2024</dd></dl>
<iframe src="https://player.vimeo.com/video/9"></iframe></body></html>"""

RSS = """<?xml version="1.0"?><rss><channel><title>Short of the Week</title>
<item><title>The Long Take</title><link>https://www.shortoftheweek.com/2024/05/01/the-long-take/</link>
<description><![CDATA[<p>One <b>unbroken</b> shot.</p>]]></description>
<pubDate>Wed, 01 May 2024 10:00:00 +0000</pubDate></item>
<item><title>Missing Page</title><link>https://www.shortoftheweek.com/2024/05/02/missing/</link>
<description>From the feed only.</description><pubDate>Thu, 02 May 2024 10:00:00 +0000</pubDate>
</item><item><title></title><link></link></item></channel></rss>"""


async def test_shortverse_film_page_and_sotw_feed():
    routes = {"/films/the-long-take": SV_PAGE, "/feed/": RSS,
              "/2024/05/01/the-long-take/": SV_PAGE}
    async with _fetcher(_transport(routes)) as fetcher:
        rows = await shortverse.film(fetcher, "https://www.shortverse.com/films/the-long-take")
    ref = rows[0]
    assert ref["source"] == "shortverse" and ref["source_ref"] == "shortverse:films/the-long-take"
    assert ref["title"] == "The Long Take" and ref["creators"] == {"Director": "Ana Ruiz"}
    assert ref["techniques"] == ["Long Take", "Dolly Zoom"] and ref["runtime_s"] == 720
    assert ref["country"] == "Spain" and ref["year"] == 2024 and ref["tags"] == ["Drama", "Work"]
    assert ref["thumbnail_url"] == "https://www.shortverse.com/thumb.jpg"
    assert ref["embed_url"] == "https://player.vimeo.com/video/9"
    async with _fetcher(_transport(routes)) as fetcher:
        rows = await shortverse.sotw_feed(fetcher, limit=5)
    assert [r["title"] for r in rows] == ["The Long Take", "Missing Page"]
    assert rows[0]["source"] == "short_of_the_week" and rows[0]["runtime_s"] == 720
    assert rows[1]["synopsis"] == "From the feed only." and rows[1]["year"] == 2024
    assert shortverse.parse_feed("<not xml") == []
    assert shortverse.film_page_to_ref("<html></html>", "https://x/y") is None


async def test_fetch_refs_dispatch_and_upsert_end_to_end(db):
    routes = {"/technique/dolly-zoom": PAGE}
    transport = _transport(routes)
    rows, meta = await fetch_refs("eyecandy", query="dolly zoom", limit=2,
                                  fetcher_factory=lambda: _fetcher(transport))
    assert len(rows) == 3 and meta["fetch"]["pages_fetched"] == 1
    counts = await craft_refs.upsert_refs(db, rows)
    assert counts["inserted"] == 3
    hits = await craft_refs.search_refs(db, "hitchcock")
    assert hits[0]["title"] == "Vertigo" and hits[0]["techniques"] == ["dolly-zoom"]
    with pytest.raises(SetwallError, match="Unknown craft source"):
        await fetch_refs("same_energy", query="x")
    with pytest.raises(SetwallError, match="needs a query"):
        await fetch_refs("directors_library", fetcher_factory=lambda: _fetcher(transport))
    with pytest.raises(SetwallError, match="film URL"):
        await fetch_refs("shortverse", query="x", fetcher_factory=lambda: _fetcher(transport))
    with pytest.raises(SetwallError, match="technique name"):
        await fetch_refs("eyecandy", fetcher_factory=lambda: _fetcher(transport))


# ─── the polite fetcher ───


def test_robots_policy_answers_allow_and_delay():
    policy = RobotsPolicy("User-agent: *\nDisallow: /private/\nCrawl-delay: 10\n")
    assert policy.allowed("https://site/x") and not policy.allowed("https://site/private/y")
    assert policy.crawl_delay() == 10.0
    assert RobotsPolicy(None).allowed("https://site/private/y")
    assert RobotsPolicy(None).crawl_delay() is None


async def test_fetcher_paces_refuses_and_stops_at_the_budget(monkeypatch):
    slept: list[float] = []

    async def sleep(s):
        slept.append(s)

    calls: list[str] = []
    transport = _transport({"/a": "A", "/b": "B", "/private/c": "C"}, calls=calls)
    async with PoliteFetcher(client_factory=lambda: httpx.AsyncClient(transport=transport),
                             sleep=sleep, max_pages=2, min_delay=0.5) as fetcher:
        assert await fetcher.get_text("https://example.test/a") == "A"
        assert calls[0].endswith("/robots.txt")  # fetched once, before the first page
        assert await fetcher.get_text("https://example.test/private/c") is None  # robots
        assert fetcher.refused == ["https://example.test/private/c"]
        assert await fetcher.get_text("https://example.test/b") == "B"
        assert slept and 2.5 <= slept[0] <= 3.0  # crawl-delay 3 wins over min_delay 0.5
        with pytest.raises(BudgetExhaustedError):
            await fetcher.get_text("https://example.test/a")
        assert fetcher.remaining == 0 and fetcher.describe()["pages_fetched"] == 2
        assert calls.count("https://example.test/robots.txt") == 1
    with pytest.raises(SetwallError, match="only http"):
        async with PoliteFetcher(client_factory=lambda: httpx.AsyncClient(transport=transport),
                                 max_pages=5) as fetcher:
            await fetcher.get_text("file:///etc/passwd")
    async with PoliteFetcher(client_factory=lambda: httpx.AsyncClient(transport=transport),
                             max_pages=5, min_delay=0.0, sleep=sleep) as fetcher:
        assert await fetcher.get_text("https://example.test/missing") is None  # 404
        assert await fetcher.get_json("https://example.test/a") is None  # not JSON
    monkeypatch.setenv("SETWALL_CRAFT_MAX_PAGES_PER_RUN", "junk")
    monkeypatch.setenv("SETWALL_CRAFT_MIN_DELAY_S", "junk")
    f = PoliteFetcher()
    assert f.budget == 25 and f.min_delay == 2.0
