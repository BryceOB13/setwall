"""Craft reference adapters: metadata from the film-grammar sites.

One dispatcher, ``fetch_refs``, so the tool never learns a site's shape.
Every adapter reads through ``PoliteFetcher`` (robots, crawl-delay, page
budget) and returns plain dicts for ``craft_refs.upsert_refs``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ...exceptions import SetwallError
from ._polite import BudgetExhaustedError, PoliteFetcher

if TYPE_CHECKING:
    from collections.abc import Callable

SOURCES = ("directors_library", "eyecandy", "shortverse", "short_of_the_week")


async def fetch_refs(
    source: str,
    *,
    query: str | None = None,
    url: str | None = None,
    limit: int = 10,
    fetcher_factory: Callable[[], PoliteFetcher] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """``(rows, meta)`` for one source. Budget exhaustion ends the run with
    what was gathered; the meta block says so."""
    name = (source or "").strip().lower().replace("-", "_").replace(" ", "_")
    if name not in SOURCES:
        raise SetwallError(f"Unknown craft source {source!r}; one of {', '.join(SOURCES)}.")
    limit = max(1, min(int(limit), 50))
    rows: list[dict[str, Any]] = []
    note = ""
    factory = fetcher_factory or PoliteFetcher
    async with factory() as fetcher:
        try:
            if name == "directors_library":
                from . import directors_library as dl

                if url:
                    rows = await dl.by_url(fetcher, url)
                elif query:
                    rows = await dl.search(fetcher, query, limit=limit)
                else:
                    raise SetwallError("directors_library needs a query or a film URL.")
            elif name == "eyecandy":
                from . import eyecandy as ec

                if url:
                    rows = await ec.by_url(fetcher, url, limit=limit)
                elif query:
                    rows = await ec.technique(fetcher, query, limit=limit)
                else:
                    raise SetwallError(
                        "eyecandy needs a technique name (query) or a technique/director URL."
                    )
            elif name == "shortverse":
                from . import shortverse as sv

                if not url:
                    raise SetwallError("shortverse has no search: pass a film URL.")
                rows = await sv.film(fetcher, url)
            else:  # short_of_the_week
                from . import shortverse as sv

                rows = await sv.film(fetcher, url) if url else await sv.sotw_feed(
                    fetcher, limit=limit,
                )
        except BudgetExhaustedError as exc:
            note = str(exc)
        meta = {"fetch": fetcher.describe(), **({"note": note} if note else {})}
    return rows, meta


__all__ = ["SOURCES", "BudgetExhaustedError", "PoliteFetcher", "fetch_refs"]
