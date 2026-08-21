"""Where the browser comes from, and whose network it sits on.

The browser path (``scraper.py``, the local fallback behind ``http_fetch``)
needs three things decided explicitly: which machine runs Chromium, which
network it leaves from, and which side supplies the browser context settings
(user-agent, viewport, patches).

Three providers, in increasing order of what they take off your hands:

``local``
    A Chromium on this machine and this machine's network, with the local
    context settings. The default, and the right one for development.

``proxy``
    A Chromium on this machine, routed through a configured HTTP proxy. The
    browser fleet (RAM, crashes, concurrency) remains the operator's problem.

``remote``
    No local browser at all. Playwright connects over CDP to a browser running
    in a provider's cloud, which supplies its own context settings. Browser
    concurrency stops being an infrastructure question and becomes the
    provider's.

**A detail worth stating because getting it wrong is silent:** when the browser
is remote, the provider's context settings apply, and layering a local
user-agent, viewport and patches on top produces an inconsistent client. The
local settings are therefore applied for local providers only.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from .exceptions import ScraperError

if TYPE_CHECKING:
    from playwright.async_api import Browser, Playwright

logger = logging.getLogger(__name__)


class BrowserProvider(StrEnum):
    """Where the browser runs and whose network it uses."""

    LOCAL = "local"
    PROXY = "proxy"
    REMOTE = "remote"

    @property
    def is_remote(self) -> bool:
        """Whether the provider also supplies the browser context settings."""
        return self is BrowserProvider.REMOTE


@dataclass(frozen=True, slots=True)
class BrowserConfig:
    """Resolved browser settings for one scrape."""

    provider: BrowserProvider
    cdp_url: str | None = None
    proxy_server: str | None = None
    proxy_username: str | None = None
    proxy_password: str | None = None
    headless: bool = True

    @property
    def applies_local_stealth(self) -> bool:
        """Whether to apply the local patches, user-agent and viewport.

        False when the browser is remote: the provider supplies its own context
        settings, and a second, disagreeing set is worse than none.
        """
        return not self.provider.is_remote

    def describe(self) -> dict[str, object]:
        """Render for diagnostics. Never includes the password."""
        return {
            "provider": self.provider.value,
            "egress": "provider cloud" if self.provider.is_remote else "this machine",
            "proxied": bool(self.proxy_server) or self.provider.is_remote,
            "local_stealth": self.applies_local_stealth,
        }


def _env(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None


def load_config() -> BrowserConfig:
    """Read browser settings from the environment.

    Defaults to ``local`` so development behaviour is unchanged and nothing
    starts silently routing through a paid network.

    Raises:
        ScraperError: If a provider is selected without the credentials it
            needs. Failing at load is far better than discovering it inside a
            scrape that has already half-run.
    """
    raw = (_env("SETWALL_BROWSER") or "local").lower()
    try:
        provider = BrowserProvider(raw)
    except ValueError:
        raise ScraperError(
            f"Unknown SETWALL_BROWSER {raw!r}. "
            f"Expected one of: {', '.join(p.value for p in BrowserProvider)}."
        ) from None

    headless = (_env("SCRAPER_HEADLESS") or "true").lower() not in ("false", "0", "no")

    if provider is BrowserProvider.REMOTE:
        cdp = _env("BROWSER_CDP_URL")
        if not cdp:
            raise ScraperError(
                "SETWALL_BROWSER=remote needs BROWSER_CDP_URL, the wss:// CDP "
                "endpoint for your hosted browser, e.g. "
                "wss://<USER>:<PASSWORD>@<cdp-host>:<port>"
            )
        return BrowserConfig(provider=provider, cdp_url=cdp, headless=headless)

    if provider is BrowserProvider.PROXY:
        server = _env("BROWSER_PROXY_SERVER")
        if not server:
            raise ScraperError(
                "SETWALL_BROWSER=proxy needs BROWSER_PROXY_SERVER, e.g. "
                "http://<proxy-host>:<port>, plus BROWSER_PROXY_USERNAME and "
                "BROWSER_PROXY_PASSWORD."
            )
        return BrowserConfig(
            provider=provider,
            proxy_server=server,
            proxy_username=_env("BROWSER_PROXY_USERNAME"),
            proxy_password=_env("BROWSER_PROXY_PASSWORD"),
            headless=headless,
        )

    return BrowserConfig(provider=provider, headless=headless)


def session_username(username: str, session_id: str) -> str:
    """Keep a rotating proxy on one exit address for a whole board read.

    Rotating proxies change address per request by default, which is wrong for
    this workload: loading a board is one scrolling session and should come
    from one address throughout. Providers express stickiness as a suffix on
    the username.

    Args:
        username: The zone username.
        session_id: Any stable token for this read — a board's content hash
            works well, since retrying the same board reuses the same exit node.
    """
    return f"{username}-session-{session_id}"


async def open_browser(
    playwright: Playwright, config: BrowserConfig | None = None
) -> tuple[Browser, BrowserConfig]:
    """Get a browser from whichever provider is configured.

    Returns:
        The browser and the config that produced it, so the caller can decide
        whether to apply the local context settings without re-reading the
        environment.

    Raises:
        ScraperError: If the provider is configured but unreachable. The message
            names the provider, because "connection refused" alone sends people
            looking in the wrong place.
    """
    config = config or load_config()

    if config.provider is BrowserProvider.REMOTE:
        assert config.cdp_url is not None
        try:
            browser = await playwright.chromium.connect_over_cdp(config.cdp_url)
        except Exception as exc:
            # Playwright's error echoes the full CDP URL — which embeds the
            # proxy password as userinfo. Reproduced live: redact before the
            # text can reach a tool response or the log.
            from .redact import redact

            logger.debug("CDP connect failure (unredacted): %s", exc)
            raise ScraperError(
                f"Could not reach the hosted browser over CDP: "
                f"{redact(str(exc), 400)}. Check BROWSER_CDP_URL's customer id, "
                f"zone and password, and that the zone is active."
            ) from exc
        logger.info("Connected to hosted browser over CDP")
        return browser, config

    launch: dict[str, object] = {
        "headless": config.headless,
        "args": ["--disable-blink-features=AutomationControlled", "--no-sandbox"],
    }
    if config.proxy_server:
        proxy: dict[str, str] = {"server": config.proxy_server}
        if config.proxy_username:
            proxy["username"] = config.proxy_username
        if config.proxy_password:
            proxy["password"] = config.proxy_password
        launch["proxy"] = proxy

    browser = await playwright.chromium.launch(**launch)  # type: ignore[arg-type]
    logger.info(
        "Launched local browser (headless=%s, proxied=%s)",
        config.headless,
        bool(config.proxy_server),
    )
    return browser, config
