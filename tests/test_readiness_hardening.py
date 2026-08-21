"""Tests for the readiness-audit hardening: redaction, fetch guards, log gates."""

from __future__ import annotations

import aiosqlite
import pytest

from setwall.exceptions import SetwallError
from setwall.netsafety import assert_public_http_url
from setwall.redact import redact
from setwall.selection import propensity as prop

# ─── redact: the two channels that can echo a credential ───


def test_redact_strips_proxy_password_from_userinfo():
    """A hosted-browser CDP URL embeds the password; Playwright errors echo it."""
    leaked = (
        "connect_over_cdp failed: <ws connecting> "
        "wss://zone-user:SECRETPASS123@proxy.example.com:9222/cdp"
    )
    out = redact(leaked, 400)
    assert "SECRETPASS123" not in out
    assert "zone-user:<redacted>@" in out


def test_redact_strips_query_strings_from_urls():
    """Signed provider URLs and ?api_key=... credentials ride the query string."""
    out = redact("fetched https://v3.fal.media/files/x/out.mp4?se=2026&sig=SIGNATURE done")
    assert "SIGNATURE" not in out
    assert "https://v3.fal.media/files/x/out.mp4?<redacted>" in out


def test_redact_caps_length():
    assert len(redact("x" * 10_000, 300)) == 300


def test_redact_leaves_clean_text_alone():
    msg = "Kling submit HTTP 400: invalid duration"
    assert redact(msg) == msg


# ─── netsafety: destination guard ───


async def test_non_http_schemes_are_refused():
    with pytest.raises(SetwallError, match="only http"):
        await assert_public_http_url("file:///etc/passwd")
    with pytest.raises(SetwallError, match="only http"):
        await assert_public_http_url("ftp://example.com/x")


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/admin",
        "http://localhost/x",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal",
        "http://192.168.1.1/router",
        "http://[::1]/x",
    ],
)
async def test_private_and_metadata_destinations_are_refused(url, monkeypatch):
    monkeypatch.delenv("SETWALL_ALLOW_PRIVATE_URLS", raising=False)
    with pytest.raises(SetwallError, match=r"non-public|no host"):
        await assert_public_http_url(url)


async def test_local_dev_override_permits_private(monkeypatch):
    monkeypatch.setenv("SETWALL_ALLOW_PRIVATE_URLS", "1")
    await assert_public_http_url("http://127.0.0.1:9999/fixture")  # no raise


# ─── feedback validation: outcomes only on slots that were served ───


@pytest.fixture
async def db():
    async with aiosqlite.connect(":memory:") as conn:
        await prop.init_schema(conn)
        yield conn


@pytest.mark.asyncio
async def test_served_positions_names_the_real_slots(db):
    event_id = await prop.record(
        db,
        prop.SelectionEvent(
            board_url="b", scene="s", embedder="e", dimensions=4, pool_size=9,
            k_requested=2, k_resolved=2, diversity=0.5, order_strategy="relevance",
            slots=[prop.ServedSlot(0, "h0", 0.9), prop.ServedSlot(1, "h1", 0.8)],
        ),
    )
    assert await prop.served_positions(db, event_id) == {0, 1}


@pytest.mark.asyncio
async def test_served_positions_is_none_for_a_fabricated_event(db):
    """Event ids are guessable integers; a nonexistent one must be
    distinguishable from an event that served zero slots."""
    assert await prop.served_positions(db, 999_999) is None
