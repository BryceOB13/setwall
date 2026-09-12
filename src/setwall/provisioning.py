"""Account provisioning over HTTP: the pieces around ``AccountStore.create_account``.

An account is created in one of three ways, and all end in the same store
call (``identity.AccountStore.create_account``):

- ``POST /api/v1/accounts`` (``server._create_account_http``): unauthenticated,
  JSON in and JSON out, always opens the account on the ``free`` tier, and is
  rate limited by the limiter in this module.
- ``POST /api/v1/admin/accounts`` (``server._admin_create_accounts``): the
  operator's route. It exists only when ``SETWALL_ADMIN_TOKEN`` is set, takes
  that token as its bearer, creates up to ``MAX_BATCH`` accounts per request
  on any tier, and does not pass through the limiter.
- the ``create_account`` MCP tool (``pipeline.create_account``): owner only,
  any tier, reached over stdio by whoever operates the server.

This module holds what the HTTP paths need besides the store: the tiers a
request may name, the refusal messages, the rate limiter, how the client
address is decided, the operator-token check, and the two helpers that tell a
new account where its token goes. It renders nothing; every reply is JSON.

The limiter is in-process state. It bounds one server process and is not
shared between replicas; an operator running more than one process puts the
real limit at the proxy in front of them.
"""

from __future__ import annotations

import hmac
import ipaddress
import os
import time
from typing import Any

__all__ = [
    "ERRORS",
    "MAX_BATCH",
    "TIERS",
    "admin_enabled",
    "admin_token_ok",
    "billing_configured",
    "client_address",
    "creation_allowed",
    "creation_limits",
    "mcp_config",
    "mcp_url_for",
    "reset_creation_limiter",
]

TIERS: tuple[str, ...] = ("free", "studio", "auteur")
"""The tiers a creation request may name. The account always opens on the first."""

ERRORS: dict[str, str] = {
    "not_json": 'Send an email address as JSON: {"email": "you@example.com"}.',
    "bad_email": "A valid email address is required.",
    "bad_tier": "Tier must be free, studio or auteur.",
    "rate": "Too many account creation attempts. Try again later.",
    "closed": (
        "Account creation is unavailable: the account store is not configured "
        "on this server."
    ),
    "duplicate": (
        "That email already has an account. Tokens are shown once and stored as a "
        "hash, so it cannot be looked up again."
    ),
    "unavailable": "The account store did not answer. Try again in a minute.",
    "admin_off": "Operator provisioning is not enabled on this server.",
    "admin_auth": "Send the operator token: Authorization: Bearer <SETWALL_ADMIN_TOKEN>.",
    "admin_body": (
        'Send {"accounts": [{"email": "a@example.com", "tier": "free"}, ...]} '
        "with between 1 and 100 entries."
    ),
}
"""Every message account creation can refuse with."""

DEFAULT_PER_IP_HOUR = 3
DEFAULT_PER_DAY = 200

PER_IP_HOUR_ENV = "SETWALL_ACCOUNTS_PER_IP_HOUR"
PER_DAY_ENV = "SETWALL_ACCOUNTS_PER_DAY"

TRUSTED_PROXIES_ENV = "SETWALL_TRUSTED_PROXIES"
ADMIN_TOKEN_ENV = "SETWALL_ADMIN_TOKEN"
ADMIN_TOKEN_MIN_LENGTH = 32
MAX_BATCH = 100
"""Accounts one operator request may create."""

_HITS: dict[str, list[float]] = {}
_DAY: dict[str, int] = {}
_MAX_TRACKED_IPS = 10_000

_Network = ipaddress.IPv4Network | ipaddress.IPv6Network


def trusted_proxies() -> tuple[_Network, ...]:
    """Networks whose ``X-Forwarded-For`` header is believed.

    ``SETWALL_TRUSTED_PROXIES`` is a comma-separated list of addresses or
    CIDR ranges. Empty (the default) trusts nobody. An entry that does not
    parse is ignored, so a typo narrows trust rather than widening it.
    """
    nets: list[_Network] = []
    for raw in os.environ.get(TRUSTED_PROXIES_ENV, "").split(","):
        entry = raw.strip()
        if not entry:
            continue
        try:
            nets.append(ipaddress.ip_network(entry, strict=False))
        except ValueError:
            continue
    return tuple(nets)


def _is_trusted(address: str, nets: tuple[_Network, ...]) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    return any(ip.version == net.version and ip in net for net in nets)


def client_address(request: Any) -> str:
    """The address the creation limit is keyed on.

    The socket peer, unless the peer is a trusted proxy. Then it is the
    right-most ``X-Forwarded-For`` entry that is not itself a trusted proxy:
    the last hop the operator's own infrastructure vouches for. Entries to
    the left of that are client-supplied and are never used. With no trusted
    proxy configured the header is ignored entirely.
    """
    peer = str(getattr(getattr(request, "client", None), "host", "") or "?")
    nets = trusted_proxies()
    if not nets or not _is_trusted(peer, nets):
        return peer
    headers = getattr(request, "headers", None) or {}
    hops = [h.strip() for h in (headers.get("x-forwarded-for") or "").split(",") if h.strip()]
    for hop in reversed(hops):
        if not _is_trusted(hop, nets):
            return hop[:64]
    return peer


def admin_enabled() -> bool:
    """Whether the operator route exists: a token of at least 32 characters is set.

    A shorter value is treated as unset, so a placeholder cannot become a
    guessable credential.
    """
    return len(os.environ.get(ADMIN_TOKEN_ENV, "").strip()) >= ADMIN_TOKEN_MIN_LENGTH


def admin_token_ok(authorization: str) -> bool:
    """Whether an ``Authorization`` header carries the operator token.

    Compared in constant time. False whenever the route is not enabled.
    """
    if not admin_enabled():
        return False
    expected = os.environ.get(ADMIN_TOKEN_ENV, "").strip()
    scheme, _, supplied = authorization.partition(" ")
    if scheme.lower() != "bearer":
        return False
    return hmac.compare_digest(supplied.strip().encode(), expected.encode())


def _positive_int(name: str, default: int) -> int:
    """An integer of at least 1 from the environment, else ``default``.

    A missing, unparseable or non-positive value falls back to the default:
    a typo must not switch the limiter off.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value >= 1 else default


def creation_limits() -> tuple[int, int]:
    """``(per address per hour, per process per day)`` for unauthenticated creation.

    Defaults are 3 and 200. ``SETWALL_ACCOUNTS_PER_IP_HOUR`` and
    ``SETWALL_ACCOUNTS_PER_DAY`` override them for an operator whose
    deployment expects a different volume.
    """
    return (
        _positive_int(PER_IP_HOUR_ENV, DEFAULT_PER_IP_HOUR),
        _positive_int(PER_DAY_ENV, DEFAULT_PER_DAY),
    )


def creation_allowed(
    ip: str, *, per_ip_hour: int | None = None, per_day: int | None = None
) -> bool:
    """Whether one more unauthenticated account creation may proceed for ``ip``.

    Two windows, both in process memory: a sliding hour per client address
    and a calendar-day total for the process. A call that returns True is
    counted against both.

    The address table is bounded. When it is full, addresses whose attempts
    have all aged out are dropped; if it is still full, an address not
    already in it is refused. Live counts are never discarded, so filling
    the table cannot reset anyone's window.
    """
    default_ip, default_day = creation_limits()
    per_ip_hour = default_ip if per_ip_hour is None else per_ip_hour
    per_day = default_day if per_day is None else per_day

    now = time.time()
    hits = [t for t in _HITS.get(ip, []) if now - t < 3600]
    if len(hits) >= per_ip_hour:
        return False
    day = time.strftime("%Y-%m-%d")
    if _DAY.get(day, 0) >= per_day:
        return False
    if ip not in _HITS and len(_HITS) >= _MAX_TRACKED_IPS:
        for stale in [k for k, v in _HITS.items() if all(now - t >= 3600 for t in v)]:
            del _HITS[stale]
        if len(_HITS) >= _MAX_TRACKED_IPS:
            return False
    hits.append(now)
    _HITS[ip] = hits
    for old in [d for d in _DAY if d != day]:
        del _DAY[old]
    _DAY[day] = _DAY.get(day, 0) + 1
    return True


def reset_creation_limiter() -> None:
    """Forget every counted attempt. For tests and for an operator's REPL."""
    _HITS.clear()
    _DAY.clear()


def billing_configured() -> bool:
    """Whether Checkout can be offered: the same signal ``billing`` itself keys on."""
    return bool(os.environ.get("STRIPE_SECRET_KEY", ""))


def mcp_url_for(request: Any) -> str:
    """The public endpoint this deployment answers on, with ``/mcp`` appended.

    ``SETWALL_PUBLIC_URL`` wins when set, so a server behind a proxy or a
    tunnel still returns the address a client can reach. Otherwise the
    address is read off the request: the forwarded scheme and host when a
    proxy supplies them, the request's own when it does not.
    """
    public = os.environ.get("SETWALL_PUBLIC_URL", "").rstrip("/")
    if public:
        return f"{public}/mcp"
    headers = getattr(request, "headers", None) or {}
    url = getattr(request, "url", None)
    proto = (headers.get("x-forwarded-proto") or "").split(",")[0].strip()
    if not proto:
        proto = str(getattr(url, "scheme", "") or "http")
    host = (headers.get("x-forwarded-host") or headers.get("host") or "").split(",")[0].strip()
    if not host:
        host = str(getattr(url, "netloc", "") or "localhost:8000")
    return f"{proto}://{host}/mcp"


def mcp_config(mcp_url: str, token: str) -> dict[str, Any]:
    """The ``mcpServers`` block a client config takes, filled in."""
    return {
        "mcpServers": {
            "setwall": {
                "type": "http",
                "url": mcp_url,
                "headers": {"Authorization": f"Bearer {token}"},
            }
        }
    }
