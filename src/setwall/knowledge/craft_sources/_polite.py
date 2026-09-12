"""Polite, bounded fetching for the craft adapters.

Every request: a public http(s) URL (``netsafety``), robots.txt honoured per
host (fetched once), the larger of the site's crawl-delay and
``SETWALL_CRAFT_MIN_DELAY_S`` between requests to a host, a page budget per
run (``SETWALL_CRAFT_MAX_PAGES_PER_RUN``) after which the run stops rather
than the site being hammered, and a User-Agent that names us.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import TYPE_CHECKING, Any
from urllib import robotparser
from urllib.parse import urlsplit

import httpx

from ...exceptions import SetwallError
from ...netsafety import assert_public_http_url

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

logger = logging.getLogger(__name__)

USER_AGENT = "Setwall/0.1 (craft references; contact via repository)"
DEFAULT_MAX_PAGES = 25
DEFAULT_MIN_DELAY_S = 2.0
TIMEOUT_S = 20.0


class BudgetExhaustedError(SetwallError):
    """The per-run page budget is spent; what was fetched is kept."""


def max_pages_per_run() -> int:
    try:
        return max(1, int(os.environ.get("SETWALL_CRAFT_MAX_PAGES_PER_RUN", DEFAULT_MAX_PAGES)))
    except ValueError:
        return DEFAULT_MAX_PAGES


def min_delay_s() -> float:
    try:
        return max(0.0, float(os.environ.get("SETWALL_CRAFT_MIN_DELAY_S", DEFAULT_MIN_DELAY_S)))
    except ValueError:
        return DEFAULT_MIN_DELAY_S


class RobotsPolicy:
    """One host's robots.txt, as the two answers we need."""

    def __init__(self, text: str | None, *, user_agent: str = USER_AGENT) -> None:
        self._ua = user_agent
        self._parser: robotparser.RobotFileParser | None = None
        if text is not None:
            parser = robotparser.RobotFileParser()
            parser.parse(text.splitlines())
            self._parser = parser

    def allowed(self, url: str) -> bool:
        if self._parser is None:
            return True
        return self._parser.can_fetch(self._ua, url)

    def crawl_delay(self) -> float | None:
        if self._parser is None:
            return None
        for agent in (self._ua, "*"):
            delay = self._parser.crawl_delay(agent)
            if delay is not None:
                return float(delay)
        return None


class PoliteFetcher:
    """GET text or JSON under the rules above. ``None`` for a non-2xx or a
    robots refusal; ``BudgetExhaustedError`` once the run's pages are spent."""

    def __init__(
        self,
        *,
        user_agent: str = USER_AGENT,
        max_pages: int | None = None,
        min_delay: float | None = None,
        client_factory: Callable[[], httpx.AsyncClient] | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        honour_robots: bool = True,
    ) -> None:
        self.user_agent = user_agent
        self.budget = max_pages if max_pages is not None else max_pages_per_run()
        self.min_delay = min_delay if min_delay is not None else min_delay_s()
        self._factory = client_factory
        self._sleep = sleep
        self._robots_on = honour_robots
        self._robots: dict[str, RobotsPolicy] = {}
        self._last_at: dict[str, float] = {}
        self.pages = 0
        self.refused: list[str] = []
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> PoliteFetcher:
        self._client = self._factory() if self._factory else httpx.AsyncClient(
            timeout=TIMEOUT_S, follow_redirects=True,
        )
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @property
    def remaining(self) -> int:
        return max(0, self.budget - self.pages)

    async def _robots_for(self, url: str) -> RobotsPolicy:
        parts = urlsplit(url)
        host = f"{parts.scheme}://{parts.netloc}"
        if host in self._robots:
            return self._robots[host]
        text: str | None = None
        if self._robots_on:
            try:
                assert self._client is not None
                resp = await self._client.get(f"{host}/robots.txt",
                                              headers={"user-agent": self.user_agent})
                text = resp.text if resp.status_code == 200 else None
            except httpx.HTTPError as exc:
                logger.info("robots.txt for %s unreadable (%s); proceeding politely", host, exc)
        policy = RobotsPolicy(text, user_agent=self.user_agent)
        self._robots[host] = policy
        return policy

    async def _pace(self, url: str, policy: RobotsPolicy) -> None:
        host = urlsplit(url).netloc
        delay = max(self.min_delay, policy.crawl_delay() or 0.0)
        last = self._last_at.get(host)
        if last is not None:
            wait = delay - (time.monotonic() - last)
            if wait > 0:
                await self._sleep(wait)
        self._last_at[host] = time.monotonic()

    async def get(self, url: str, *, params: dict[str, Any] | None = None) -> httpx.Response | None:
        if self._client is None:
            raise SetwallError("PoliteFetcher is used as an async context manager.")
        await assert_public_http_url(url)
        if self.pages >= self.budget:
            raise BudgetExhaustedError(
                f"Page budget of {self.budget} spent this run "
                f"(SETWALL_CRAFT_MAX_PAGES_PER_RUN); run again to continue."
            )
        policy = await self._robots_for(url)
        if self._robots_on and not policy.allowed(url):
            self.refused.append(url)
            logger.info("robots.txt disallows %s; skipped", url)
            return None
        await self._pace(url, policy)
        self.pages += 1
        try:
            resp = await self._client.get(url, params=params,
                                          headers={"user-agent": self.user_agent,
                                                   "accept": "text/html,application/json"})
        except httpx.HTTPError as exc:
            logger.warning("craft fetch failed for %s: %s", url, exc)
            return None
        if resp.status_code >= 300:
            logger.info("craft fetch %s -> HTTP %d; skipped", url, resp.status_code)
            return None
        return resp

    async def get_text(self, url: str, *, params: dict[str, Any] | None = None) -> str | None:
        resp = await self.get(url, params=params)
        return resp.text if resp is not None else None

    async def get_json(self, url: str, *, params: dict[str, Any] | None = None) -> Any | None:
        resp = await self.get(url, params=params)
        if resp is None:
            return None
        try:
            return resp.json()
        except ValueError:
            logger.info("craft fetch %s did not return JSON; skipped", url)
            return None

    def describe(self) -> dict[str, Any]:
        return {"pages_fetched": self.pages, "page_budget": self.budget,
                "robots_refused": list(self.refused), "min_delay_s": self.min_delay}
