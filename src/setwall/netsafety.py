"""One guarded fetch for every caller-influenced URL this host downloads.

A hosted MCP server that fetches URLs from tool arguments is a proxy into its
own network unless every fetch checks three things:

- **Destination** — private, loopback, link-local, and cloud-metadata
  addresses are refused, and refused again on every redirect hop (a public
  URL that 302s to 169.254.169.254 is the classic bypass).
- **Size** — the body is streamed against a hard byte ceiling, never buffered
  blind; a multi-GB response is a memory bomb locally and permanent disk in
  the never-evicted artifacts directory.
- **Shape** — a declared content-type far from what the caller asked to store
  is refused, and a zero-byte 2xx body is an error, not a file (Are.na's image
  host can answer HTTP 202 with an empty body, the case this check exists
  for).

``SETWALL_ALLOW_PRIVATE_URLS=1`` disables the destination check for local
development against localhost fixtures; the size and shape checks always run.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import socket
from urllib.parse import urlsplit

import httpx

from .exceptions import SetwallError

logger = logging.getLogger(__name__)

MAX_REDIRECTS = 5
USER_AGENT = "Setwall/0.1 (reference indexing; contact via repository)"


def _private_allowed() -> bool:
    return os.environ.get("SETWALL_ALLOW_PRIVATE_URLS", "").strip().lower() in (
        "1", "true", "yes",
    )


async def assert_public_http_url(url: str) -> None:
    """Refuse URLs that point anywhere but the public internet.

    Raises:
        SetwallError: On a non-http(s) scheme, a missing host, or a host
            that resolves to any private/loopback/link-local/reserved address.
    """
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise SetwallError(
            f"Refusing to fetch {parts.scheme or 'schemeless'} URL — only http(s) "
            f"is fetched from tool arguments."
        )
    host = parts.hostname
    if not host:
        raise SetwallError("Refusing to fetch a URL with no host.")
    if _private_allowed():
        return
    try:
        loop = asyncio.get_running_loop()
        infos = await loop.run_in_executor(
            None, socket.getaddrinfo, host, None, socket.AF_UNSPEC, socket.SOCK_STREAM
        )
    except socket.gaierror as exc:
        raise SetwallError(f"Cannot resolve host {host!r}: {exc}") from exc
    for info in infos:
        addr = ipaddress.ip_address(info[4][0])
        if (
            addr.is_private or addr.is_loopback or addr.is_link_local
            or addr.is_reserved or addr.is_multicast or addr.is_unspecified
        ):
            raise SetwallError(
                f"Refusing to fetch {host!r}: it resolves to {addr}, a non-public "
                f"address. Set SETWALL_ALLOW_PRIVATE_URLS=1 only for local "
                f"development."
            )


async def fetch_bytes_guarded(
    url: str,
    *,
    max_bytes: int,
    timeout: float = 60.0,
    expect_prefixes: tuple[str, ...] = (),
) -> tuple[bytes, str | None]:
    """Fetch a URL with SSRF, size, and shape guards. Returns (bytes, content_type).

    Redirects are followed manually so every hop is re-validated against the
    destination check — auto-follow would validate only the first URL.

    Raises:
        SetwallError: On a guarded condition (destination, size, shape,
            empty body, redirect depth).
        httpx.HTTPError: On transport failures, so callers' existing retry
            logic keeps working.
    """
    current = url
    async with httpx.AsyncClient(
        timeout=timeout, follow_redirects=False, headers={"user-agent": USER_AGENT}
    ) as http:
        for _hop in range(MAX_REDIRECTS + 1):
            await assert_public_http_url(current)
            async with http.stream("GET", current) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    target = resp.headers.get("location")
                    if not target:
                        raise SetwallError(f"Redirect with no location from {current}")
                    current = str(resp.url.join(target))
                    continue
                if resp.status_code >= 400:
                    raise SetwallError(
                        f"Fetch failed: HTTP {resp.status_code} from "
                        f"{urlsplit(current).hostname}"
                    )
                declared = resp.headers.get("content-length")
                if declared and int(declared) > max_bytes:
                    raise SetwallError(
                        f"Refusing {int(declared) / 1_048_576:.0f}MB body — the cap "
                        f"is {max_bytes / 1_048_576:.0f}MB."
                    )
                ctype = (resp.headers.get("content-type") or "").split(";")[0].strip()
                if expect_prefixes and ctype and not any(
                    ctype.startswith(p) for p in expect_prefixes
                ):
                    raise SetwallError(
                        f"Expected {' or '.join(expect_prefixes)} content, got "
                        f"{ctype!r} from {urlsplit(current).hostname}."
                    )
                chunks: list[bytes] = []
                received = 0
                async for chunk in resp.aiter_bytes():
                    received += len(chunk)
                    if received > max_bytes:
                        raise SetwallError(
                            f"Body exceeded the {max_bytes / 1_048_576:.0f}MB cap "
                            f"mid-stream; aborted."
                        )
                    chunks.append(chunk)
                data = b"".join(chunks)
                if not data:
                    # HTTP 202-with-zero-bytes is Are.na's measured failure
                    # shape: an empty file, not an error, unless caught here.
                    raise SetwallError(
                        f"Empty body (HTTP {resp.status_code}) from "
                        f"{urlsplit(current).hostname} — treating as a failed fetch."
                    )
                return data, ctype or None
    raise SetwallError(f"More than {MAX_REDIRECTS} redirects fetching {url}")
