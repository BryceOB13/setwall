"""Tests for browser provider selection.

The provider decides which network a board read leaves from and which side
supplies the browser context settings. Getting it wrong is silent, so these
check the boundaries rather than the happy path.
"""

from __future__ import annotations

import pytest

from setwall.browser import (
    BrowserConfig,
    BrowserProvider,
    load_config,
    session_username,
)
from setwall.exceptions import ScraperError


def test_default_is_local_so_development_is_unchanged(monkeypatch):
    """Nothing should silently start routing through a paid network."""
    for var in ("SETWALL_BROWSER", "BROWSER_CDP_URL", "BROWSER_PROXY_SERVER"):
        monkeypatch.delenv(var, raising=False)
    config = load_config()
    assert config.provider is BrowserProvider.LOCAL
    assert config.applies_local_stealth


def test_remote_without_an_endpoint_fails_at_load(monkeypatch):
    """Better than discovering it inside a half-finished scrape."""
    monkeypatch.setenv("SETWALL_BROWSER", "remote")
    monkeypatch.delenv("BROWSER_CDP_URL", raising=False)
    with pytest.raises(ScraperError, match="BROWSER_CDP_URL"):
        load_config()


def test_proxy_without_a_server_fails_at_load(monkeypatch):
    monkeypatch.setenv("SETWALL_BROWSER", "proxy")
    monkeypatch.delenv("BROWSER_PROXY_SERVER", raising=False)
    with pytest.raises(ScraperError, match="BROWSER_PROXY_SERVER"):
        load_config()


def test_unknown_provider_lists_the_real_options(monkeypatch):
    monkeypatch.setenv("SETWALL_BROWSER", "residential")
    with pytest.raises(ScraperError, match="local, proxy, remote"):
        load_config()


def test_remote_suppresses_local_stealth(monkeypatch):
    """The provider supplies the context settings; a second set is worse."""
    monkeypatch.setenv("SETWALL_BROWSER", "remote")
    monkeypatch.setenv("BROWSER_CDP_URL", "wss://user:pass@proxy.example.com:9222")
    config = load_config()
    assert config.provider.is_remote
    assert not config.applies_local_stealth


def test_proxy_keeps_local_stealth(monkeypatch):
    """A proxied local browser still needs our own patches."""
    monkeypatch.setenv("SETWALL_BROWSER", "proxy")
    monkeypatch.setenv("BROWSER_PROXY_SERVER", "http://proxy.example.com:22225")
    monkeypatch.setenv("BROWSER_PROXY_USERNAME", "zone-user")
    monkeypatch.setenv("BROWSER_PROXY_PASSWORD", "secret")
    config = load_config()
    assert config.applies_local_stealth
    assert config.proxy_username == "zone-user"


def test_describe_never_leaks_the_password(monkeypatch):
    monkeypatch.setenv("SETWALL_BROWSER", "proxy")
    monkeypatch.setenv("BROWSER_PROXY_SERVER", "http://proxy.example.com:22225")
    monkeypatch.setenv("BROWSER_PROXY_PASSWORD", "hunter2")
    rendered = repr(load_config().describe())
    assert "hunter2" not in rendered
    assert "proxied" in rendered


def test_session_pinning_keeps_one_ip_per_scrape():
    """One board read stays on one exit address."""
    assert session_username("zone-user", "abc123") == (
        "zone-user-session-abc123"
    )


def test_headless_is_overridable_for_a_human_to_intervene(monkeypatch):
    monkeypatch.setenv("SETWALL_BROWSER", "local")
    monkeypatch.setenv("SCRAPER_HEADLESS", "false")
    assert load_config().headless is False


def test_config_is_frozen():
    """Settings resolved once per scrape should not drift underneath it."""
    config = BrowserConfig(provider=BrowserProvider.LOCAL)
    with pytest.raises((AttributeError, TypeError, ValueError)):
        config.provider = BrowserProvider.REMOTE  # type: ignore[misc]
