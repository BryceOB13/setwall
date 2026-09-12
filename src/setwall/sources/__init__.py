"""Sources: where a reference library lives.

Adding one is a small class, not a new ingestion path. Everything downstream —
download, content-hash, embed, rank — never learns a source's name.
"""

from __future__ import annotations

from .archive import ArchiveSource
from .arena import ArenaSource
from .base import Ownership, SearchableSource, Source, SourceImage, SourceResult
from .museums import MetMuseumSource, SmithsonianSource

__all__ = [
    "ArchiveSource",
    "ArenaSource",
    "MetMuseumSource",
    "Ownership",
    "SearchableSource",
    "SmithsonianSource",
    "Source",
    "SourceImage",
    "SourceResult",
    "get_source",
    "registry",
]


def registry() -> list[Source]:
    """Every wired source, in the order refs are matched against them."""
    # mypy reads the adapters' class-level ``name``/``ownership`` as read-only
    # against the protocol's settable members; the runtime check in
    # test_sources is the real contract.
    return [ArchiveSource(), ArenaSource(), MetMuseumSource(), SmithsonianSource()]  # type: ignore[list-item]


def get_source(ref: str) -> Source:
    """The source that recognises this reference.

    Raises:
        SetwallError: If nothing claims it.
    """
    from ..exceptions import SetwallError

    for source in registry():
        if source.handles(ref):
            return source
    raise SetwallError(
        f"No source recognises {ref!r}. Wired: "
        f"{', '.join(s.name for s in registry())}."
    )
