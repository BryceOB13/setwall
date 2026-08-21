"""Scrub secrets out of text bound for a log line or an MCP tool response.

Two channels can carry a credential by default: URL userinfo (a hosted-browser
CDP URL embeds its password, and Playwright's connect error echoes the full
URL) and URL query strings
(api.data.gov keys ride as ?api_key=..., fal/Runway result URLs carry their
signatures there). Every provider body or exception that gets interpolated
into an error message goes through here first; the unscrubbed original may be
logged at DEBUG where an operator explicitly opted in.
"""

from __future__ import annotations

import re

_USERINFO = re.compile(r"\b(wss?|https?)://([^:/@\s]+):[^@\s]+@")
_QUERYSTRING = re.compile(r"(https?://[^\s\"'<>]+?)\?[^\s\"'<>]*")


def redact(text: str, limit: int = 300) -> str:
    """Strip credentials from URLs and cap length.

    Args:
        text: Raw provider body, exception text, or payload repr.
        limit: Hard cap on the returned excerpt — unbounded echoes (an entire
            parsed response dict) are their own leak.
    """
    scrubbed = _USERINFO.sub(r"\1://\2:<redacted>@", text)
    scrubbed = _QUERYSTRING.sub(r"\1?<redacted>", scrubbed)
    return scrubbed[:limit]
