"""On-disk asset storage for generated images and videos.

Lays out files under ``./data/generated/{kind}/{hash}.{ext}`` with content-hash
deduplication so re-running a workflow with identical bytes doesn't bloat disk.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_GENERATED_DIR = "./data/generated"

_EXT_BY_MIME = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/quicktime": ".mov",
}


def _generated_root() -> Path:
    root = os.environ.get("GENERATED_ASSETS_DIR", DEFAULT_GENERATED_DIR)
    return Path(root)


def _max_video_bytes() -> int:
    raw = os.environ.get("SETWALL_MAX_VIDEO_MB", "512")
    try:
        return max(1, int(float(raw))) * 1024 * 1024
    except ValueError:
        return 512 * 1024 * 1024


def _guess_ext(mime_type: str | None, fallback: str = ".bin") -> str:
    if mime_type and mime_type.lower() in _EXT_BY_MIME:
        return _EXT_BY_MIME[mime_type.lower()]
    return fallback


def persist_image_bytes(
    data: bytes,
    kind: str,
    mime_type: str = "image/png",
) -> tuple[str, str]:
    """Write image bytes to disk under ``data/generated/{kind}/`` and return path + hash.

    Returns:
        Tuple of ``(local_path, content_hash)``.
    """
    sha = hashlib.sha256(data).hexdigest()
    ext = _guess_ext(mime_type, ".png")
    target_dir = _generated_root() / kind
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{sha}{ext}"
    if not target.exists():
        target.write_bytes(data)
        logger.info("Persisted %s asset to %s (%d bytes)", kind, target, len(data))
    return str(target), sha


async def persist_video_url(
    url: str,
    kind: str,
    mime_type: str = "video/mp4",
    timeout: float = 120.0,
) -> tuple[str, str, int]:
    """Download a video URL to ``data/generated/{kind}/`` and return path/hash/size.

    The fetch is SSRF-guarded and size-capped (``SETWALL_MAX_VIDEO_MB``,
    default 512): these bytes land in the never-evicted artifacts directory,
    so an unbounded body would be unbounded permanent disk — and the URL is a
    tool argument, so an unguarded fetch is a proxy into the host's network.
    """
    from ..netsafety import fetch_bytes_guarded

    # fetch_bytes_guarded returns (bytes, content_type) — passing the whole
    # tuple to sha256 raised "object supporting the buffer API required" and
    # dropped an already-billed, already-downloaded render on the floor.
    data, _ctype = await fetch_bytes_guarded(
        url,
        max_bytes=_max_video_bytes(),
        timeout=timeout,
        expect_prefixes=("video/", "application/octet-stream", "binary/"),
    )
    sha = hashlib.sha256(data).hexdigest()
    ext = _guess_ext(mime_type, ".mp4")
    target_dir = _generated_root() / kind
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{sha}{ext}"
    if not target.exists():
        target.write_bytes(data)
        logger.info("Persisted %s asset to %s (%d bytes)", kind, target, len(data))
    return str(target), sha, len(data)


def read_image_as_data(path: str) -> tuple[bytes, str]:
    """Load an image from disk; return (bytes, mime_type) using extension."""
    p = Path(path)
    suffix = p.suffix.lower()
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(suffix, "application/octet-stream")
    return p.read_bytes(), mime


class AssetStore:
    """Thin facade combining disk persistence with the assets DB table."""

    def __init__(self, db: Any):
        self._db = db

    async def save_image(
        self,
        data: bytes,
        kind: str,
        *,
        mime_type: str = "image/png",
        source_model: str | None = None,
        prompt: str | None = None,
        board_id: int | None = None,
        pin_id: int | None = None,
        parent_asset_id: int | None = None,
        workflow_run_id: int | None = None,
        metadata_json: str = "{}",
        width: int | None = None,
        height: int | None = None,
    ) -> int:
        """Persist image bytes + register an assets row, return asset_id."""
        from ..database import insert_asset

        local_path, _ = persist_image_bytes(data, kind, mime_type)
        return await insert_asset(
            self._db,
            kind=kind,
            local_path=local_path,
            mime_type=mime_type,
            width=width,
            height=height,
            source_model=source_model,
            prompt=prompt,
            board_id=board_id,
            pin_id=pin_id,
            parent_asset_id=parent_asset_id,
            workflow_run_id=workflow_run_id,
            metadata_json=metadata_json,
        )

    async def save_video(
        self,
        url: str,
        kind: str,
        *,
        mime_type: str = "video/mp4",
        duration_seconds: float | None = None,
        source_model: str | None = None,
        prompt: str | None = None,
        board_id: int | None = None,
        parent_asset_id: int | None = None,
        workflow_run_id: int | None = None,
        metadata_json: str = "{}",
    ) -> int:
        """Download a remote video to disk + register an assets row, return asset_id."""
        from ..database import insert_asset

        local_path, _, _ = await persist_video_url(url, kind, mime_type)
        return await insert_asset(
            self._db,
            kind=kind,
            local_path=local_path,
            mime_type=mime_type,
            duration_seconds=duration_seconds,
            source_model=source_model,
            prompt=prompt,
            board_id=board_id,
            parent_asset_id=parent_asset_id,
            workflow_run_id=workflow_run_id,
            metadata_json=metadata_json,
        )
