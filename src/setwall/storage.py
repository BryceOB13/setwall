"""Disk budget for the directories this server grows.

Two directories grow without bound if left alone, and they are not the same
kind of thing:

- ``{data}/images`` is a CACHE. Every file in it is re-fetchable from the
  origin URL stored on its pin, so evicting under a byte cap costs a future
  re-download, never data. Bounded variants are what land here (Pinterest
  474px, museum max=800), so the average file is ~120KB.
- ``{generated}`` holds ARTIFACTS. Provider output URLs expire within days
  (Runway documents one to two), so once downloaded these bytes are usually
  the only copy. They are never evicted automatically; ``storage_report``
  names them and the owner decides.

Env dials (all optional):
    SETWALL_DATA_DIR        base for the image cache and default DB dir
                                (default ``./data``)
    DATABASE_PATH               where the SQLite file lives (database.py)
    GENERATED_ASSETS_DIR        where artifacts land (asset_store.py)
    SETWALL_IMAGE_CACHE_MB  image-cache cap; default 512, 0 disables
                                eviction entirely
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_IMAGE_CACHE_MB = 512


def data_dir() -> Path:
    """Base directory for the image cache (and the default DB location)."""
    return Path(os.environ.get("SETWALL_DATA_DIR", "data"))


def image_cache_dir() -> Path:
    return data_dir() / "images"


def resolve_cached_image(path: str | None) -> str | None:
    """Return a path that exists for a pin image recorded in the database.

    Pins indexed while ``SETWALL_DATA_DIR`` was the relative default carry
    ``data/images/<hash>.jpg``, which only resolves when the process cwd is
    the repo. The MCP host launches the server from elsewhere, so the recorded
    path is re-anchored by filename inside the live image cache first; the
    recorded path itself is the fallback, and an unknown path is returned
    unchanged so the caller's own missing-file handling still runs.
    """
    if not path:
        return path
    candidate = Path(path)
    if candidate.is_absolute() and candidate.is_file():
        return str(candidate)
    anchored = image_cache_dir() / candidate.name
    if anchored.is_file():
        return str(anchored.resolve())
    if candidate.is_file():
        return str(candidate.resolve())
    return path


def image_cache_cap_bytes() -> int:
    """The cache's byte budget; 0 means never evict."""
    raw = os.environ.get("SETWALL_IMAGE_CACHE_MB", str(DEFAULT_IMAGE_CACHE_MB))
    try:
        return max(0, int(float(raw))) * 1024 * 1024
    except ValueError:
        logger.warning(
            "SETWALL_IMAGE_CACHE_MB=%r is not a number; using default %dMB",
            raw, DEFAULT_IMAGE_CACHE_MB,
        )
        return DEFAULT_IMAGE_CACHE_MB * 1024 * 1024


def directory_bytes(path: Path) -> tuple[int, int]:
    """Total (bytes, file_count) under a directory; (0, 0) when absent."""
    if not path.is_dir():
        return 0, 0
    total = 0
    count = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
                count += 1
            except OSError:
                continue
    return total, count


def enforce_image_cache_cap(
    images_dir: Path | None = None, cap_bytes: int | None = None
) -> int:
    """Evict oldest cache files until the directory fits its budget.

    Safe by construction: only the image CACHE is ever touched, and everything
    in it was downloaded from a URL that is still recorded on the pin — an
    evicted file costs one re-download on next use. Keyframes and generated
    stills live under the artifacts directory precisely so this function can
    never reach them.

    Called once per ingest, not per image, because a directory walk per
    download would dominate the fast HTTP path.

    Returns:
        Bytes evicted (0 when under budget or eviction is disabled).
    """
    target = images_dir if images_dir is not None else image_cache_dir()
    cap = cap_bytes if cap_bytes is not None else image_cache_cap_bytes()
    if cap <= 0 or not target.is_dir():
        return 0

    files: list[tuple[float, int, Path]] = []
    total = 0
    for f in target.iterdir():
        if not f.is_file():
            continue
        try:
            st = f.stat()
        except OSError:
            continue
        files.append((st.st_mtime, st.st_size, f))
        total += st.st_size

    if total <= cap:
        return 0

    evicted = 0
    # Oldest first. mtime, not atime — macOS mounts commonly run noatime, so
    # access time is a lie there.
    for _mtime, size, f in sorted(files):
        if total - evicted <= cap:
            break
        try:
            f.unlink()
            evicted += size
        except OSError:
            continue
    if evicted:
        logger.info(
            "Image cache over its %dMB budget: evicted %.1fMB of re-fetchable "
            "files (oldest first).",
            cap // (1024 * 1024), evicted / (1024 * 1024),
        )
    return evicted


def storage_snapshot(db_path: str | Path | None = None) -> dict[str, Any]:
    """Everything the owner needs to know about where the bytes are."""
    from .generation.asset_store import DEFAULT_GENERATED_DIR

    db = Path(db_path or os.environ.get("DATABASE_PATH", "data/setwall.sqlite"))
    db_bytes = sum(
        p.stat().st_size
        for suffix in ("", "-wal", "-shm")
        if (p := Path(str(db) + suffix)).is_file()
    )
    cache_dir = image_cache_dir()
    cache_bytes, cache_files = directory_bytes(cache_dir)
    generated = Path(os.environ.get("GENERATED_ASSETS_DIR", DEFAULT_GENERATED_DIR))
    gen_bytes, gen_files = directory_bytes(generated)
    cap = image_cache_cap_bytes()

    def mb(n: int) -> float:
        return round(n / (1024 * 1024), 1)

    return {
        "database": {"path": str(db), "mb": mb(db_bytes)},
        "image_cache": {
            "path": str(cache_dir),
            "mb": mb(cache_bytes),
            "files": cache_files,
            "cap_mb": cap // (1024 * 1024) if cap else "unlimited",
            "evictable": "yes — every file re-fetchable from its pin's URL",
        },
        "generated_artifacts": {
            "path": str(generated),
            "mb": mb(gen_bytes),
            "files": gen_files,
            "evictable": "never automatic — provider URLs expire, these bytes "
                         "may be the only copy",
        },
        "total_mb": mb(db_bytes + cache_bytes + gen_bytes),
    }
