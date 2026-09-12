"""The export-archive source: a user's own library, dropped as a zip or a folder.

This is the supported path for platforms with no API (the design record,
docs/history/DESIGN_2026-08.md, "ingest exports, not APIs"). Cosmos has no public API but offers
an "images only" export; Milanote, Savee and Eagle export folders; a
photographer's own selects are already a folder. One adapter that accepts
an archive covers all of them, and the images in it are the user's, so the
ownership is ``USER``: never pooled, never shared across tenants.

What it refuses, by design:

* Anything outside the archive (zip-slip entries, symlinks) is skipped.
* Oversize archives (``SETWALL_MAX_ARCHIVE_MB``, ``SETWALL_MAX_ARCHIVE_FILES``)
  are refused before a byte is extracted — the caps are on the *uncompressed*
  size the zip declares, which is what a zip bomb lies about last.
* Non-image entries are ignored, ``__MACOSX`` and dotfiles with them.

Bytes are copied verbatim into the image cache: stripping EXIF would change
the content hash, and the hash is the identity the vectors hang on.
"""

from __future__ import annotations

import hashlib
import logging
import os
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit
from urllib.request import url2pathname

from ..exceptions import SetwallError
from .base import Ownership, SourceImage, SourceResult

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".gif"})
DEFAULT_MAX_ARCHIVE_MB = 1024
DEFAULT_MAX_ARCHIVE_FILES = 5000
EXTRACTED_MARKER = ".setwall-extracted"


def max_archive_bytes() -> int:
    return int(os.environ.get("SETWALL_MAX_ARCHIVE_MB", DEFAULT_MAX_ARCHIVE_MB)) * 1024 * 1024


def max_archive_files() -> int:
    return int(os.environ.get("SETWALL_MAX_ARCHIVE_FILES", DEFAULT_MAX_ARCHIVE_FILES))


def local_path_of(ref: str) -> Path:
    """The filesystem path a reference names: ``file://`` URI, ``archive:``
    prefix, or a bare path. ``upload:<id>`` is resolved by the caller that
    holds the database (``index_source``); here it is an error."""
    ref = ref.strip()
    if ref.startswith("upload:"):
        raise SetwallError(
            f"{ref} names an uploaded asset; index_source resolves it. Pass the "
            f"asset's path (or file:// URI) when calling the source directly."
        )
    if ref.startswith("file:"):
        parts = urlsplit(ref)
        return Path(url2pathname(unquote(parts.path)))
    if ref.startswith("archive:"):
        ref = ref[len("archive:"):]
    return Path(os.path.expanduser(ref))


def _is_symlink_entry(info: zipfile.ZipInfo) -> bool:
    return (info.external_attr >> 16) & 0o170000 == 0o120000


def _wanted(relpath: str) -> bool:
    parts = relpath.replace("\\", "/").split("/")
    if any(p.startswith(".") or p == "__MACOSX" for p in parts):
        return False
    return Path(relpath).suffix.lower() in IMAGE_EXTENSIONS


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_archive(zip_path: Path, root: Path | None = None) -> Path:
    """Extract the image entries of a zip under the archives root, once.

    Returns the extraction directory. A second call on the same bytes finds
    the marker and returns without touching the zip.

    Raises:
        SetwallError: On a missing/invalid zip, or one over the size caps.
    """
    from .. import storage

    if not zip_path.is_file():
        raise SetwallError(f"No archive at {zip_path}")
    if not zipfile.is_zipfile(zip_path):
        raise SetwallError(f"{zip_path.name} is not a zip archive.")
    base = root or (storage.data_dir() / "archives")
    target = base / _sha256_file(zip_path)[:16]
    marker = target / EXTRACTED_MARKER
    if marker.is_file():
        return target

    cap_bytes, cap_files = max_archive_bytes(), max_archive_files()
    with zipfile.ZipFile(zip_path) as zf:
        entries = [
            info for info in zf.infolist()
            if not info.is_dir() and not _is_symlink_entry(info) and _wanted(info.filename)
        ]
        declared = sum(info.file_size for info in entries)
        if declared > cap_bytes:
            raise SetwallError(
                f"{zip_path.name} declares {declared // (1024 * 1024)} MB of images; the "
                f"cap is {cap_bytes // (1024 * 1024)} MB (SETWALL_MAX_ARCHIVE_MB)."
            )
        if len(entries) > cap_files:
            raise SetwallError(
                f"{zip_path.name} holds {len(entries)} image entries; the cap is "
                f"{cap_files} (SETWALL_MAX_ARCHIVE_FILES)."
            )
        target.mkdir(parents=True, exist_ok=True)
        resolved_root = target.resolve()
        skipped = 0
        for info in entries:
            dest = (target / info.filename).resolve()
            if resolved_root not in dest.parents:
                skipped += 1  # zip-slip: an entry that escapes the target
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, dest.open("wb") as out:
                remaining = info.file_size
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    remaining -= len(chunk)
                    if remaining < -(1 << 20):
                        raise SetwallError(
                            f"{info.filename} inflates past its declared size; refusing."
                        )
        if skipped:
            logger.warning("%s: %d entr(y/ies) escaped the archive root and were skipped",
                           zip_path.name, skipped)
    marker.write_text(datetime.now(UTC).isoformat())
    return target


def list_images(root: Path, *, limit: int) -> tuple[list[Path], bool]:
    """Image files under ``root``, sorted, without dotfiles/``__MACOSX``/symlinks."""
    found: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root).as_posix()
        if not _wanted(rel):
            continue
        found.append(path)
    return found[:limit], len(found) > limit


class ArchiveSource:
    """A zip export or a folder of the user's own images."""

    name = "archive"
    ownership = Ownership.USER
    requires_credential = None
    local_paths = True
    retention = "user-export"
    board_source_type = "archive"

    def handles(self, ref: str) -> bool:
        ref = ref.strip()
        if ref.startswith(("file:", "upload:", "archive:")):
            return True
        if ref.lower().endswith(".zip"):
            return True
        p = Path(os.path.expanduser(ref))
        return p.is_absolute() and p.is_dir()

    async def fetch(self, ref: str, *, limit: int = 250) -> SourceResult:
        path = local_path_of(ref)
        if path.is_file() and path.suffix.lower() == ".zip":
            root = extract_archive(path)
            archive_name = path.name
        elif path.is_dir():
            root = path
            archive_name = path.name
        else:
            raise SetwallError(
                f"{ref} is neither a zip archive nor a folder. Drop a platform export "
                f"(Cosmos, Milanote, Savee, Eagle) or a folder of your own images."
            )
        files, truncated = list_images(root, limit=limit)
        result = SourceResult(source=self.name, ref=ref, ownership=self.ownership,
                              pages=1, truncated=truncated)
        for file in files:
            rel = file.relative_to(root).as_posix()
            stat = file.stat()
            result.images.append(SourceImage(
                source_id="archive:" + hashlib.sha256(rel.encode()).hexdigest()[:16],
                image_url=file.as_uri(),
                title=file.stem,
                metadata={
                    "relpath": rel, "bytes": stat.st_size,
                    "mtime": datetime.fromtimestamp(stat.st_mtime, tz=UTC).isoformat(),
                    "archive": archive_name,
                },
            ))
        logger.info("archive %s -> %d image(s)%s", archive_name, len(result.images),
                    " (truncated)" if truncated else "")
        return result


def describe(ref: str) -> dict[str, Any]:
    """What a ref would resolve to, for error messages and tests."""
    try:
        path = local_path_of(ref)
    except SetwallError as exc:
        return {"ref": ref, "error": str(exc)}
    return {"ref": ref, "path": str(path), "exists": path.exists(),
            "kind": "zip" if path.suffix.lower() == ".zip" else "folder" if path.is_dir()
            else "missing"}
