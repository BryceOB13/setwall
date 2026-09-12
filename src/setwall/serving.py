"""Serving bytes to authenticated clients.

Until now nothing on the HTTP surface could hand a file to anyone: a
selection returned Pinterest CDN URLs and server-local paths, and a rendered
clip stayed on the volume. A ComfyUI node, an NLE script or a browser panel
needs the bytes the server holds — the reference images a board indexed (the
exact pixels that were embedded) and the artifacts the server produced
(bundles, exports, uploads, sounds).

Rules that make this safe to expose:

* **Bearer-gated, tenant-scoped.** The owner sees everything; a token
  account sees only rows it owns (``assets.owner_id``, or the ``owner_id``
  older sound rows stashed in ``metadata_json``; a board image through the
  board's owner). A foreign row answers exactly like a missing one.
* **Path containment.** A token account is served only files under the
  server's own roots (image cache, generated artifacts, edits) — a tampered
  database row cannot turn the route into ``file://``.
* **No ``?token=``.** A credential in a URL lands in provider fetch logs,
  referrers and the httpx INFO log this project already had to silence.
  Unauthenticated fetchers (Runway's URL fetch) stay on the transport ladder
  (``generation/transport.py``); signed, expiring URLs are the follow-up.

Every response carries ``Content-Type`` and ``Content-Length``, answers
``HEAD`` and never redirects — the ``url_requirements`` the ``runway_api``
destination row lists, so the same route can serve a provider once signing
lands.
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
from pathlib import Path
from typing import Any

import aiosqlite
from starlette.responses import FileResponse

IMAGE_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def public_base(request: Any) -> str:
    """The origin clients should use for the URLs we hand out.

    ``SETWALL_PUBLIC_URL`` wins: behind a TLS-terminating proxy uvicorn does not trust
    ``X-Forwarded-Proto`` from a non-loopback peer, so ``request.base_url``
    would say ``http://``. Locally the request's own base is right.
    """
    env = os.environ.get("SETWALL_PUBLIC_URL", "").strip().rstrip("/")
    if env:
        return env
    if request is None:
        return ""
    return str(request.base_url).rstrip("/")


def asset_url(base: str, asset_id: int) -> str:
    return f"{base}/api/v1/assets/{int(asset_id)}"


def image_url(base: str, content_hash: str) -> str:
    return f"{base}/api/v1/images/{content_hash}"


def served_roots() -> tuple[Path, ...]:
    """Directories a token account may be served files from."""
    from .edit import _data_root
    from .generation.asset_store import _generated_root
    from .storage import image_cache_dir

    roots = []
    for p in (image_cache_dir(), _generated_root(), _data_root()):
        try:
            roots.append(Path(p).resolve())
        except OSError:
            continue
    return tuple(roots)


def path_is_served(path: str | Path | None, *, is_owner: bool = False) -> bool:
    """True when ``path`` is an existing file this caller may be handed."""
    if not path:
        return False
    try:
        p = Path(path).expanduser().resolve(strict=True)
    except (OSError, RuntimeError):
        return False
    if not p.is_file():
        return False
    if is_owner:
        return True
    return any(p == root or root in p.parents for root in served_roots())


def asset_visible(row: dict[str, Any], account: Any) -> bool:
    """Owner sees all; a token account sees rows it owns (column or metadata)."""
    if account.is_owner:
        return True
    if row.get("owner_id") and row["owner_id"] == account.id:
        return True
    try:
        meta = json.loads(row.get("metadata_json") or "{}")
    except ValueError:
        return False
    return isinstance(meta, dict) and meta.get("owner_id") == account.id


async def image_rows(db: Any, content_hash: str) -> list[dict[str, Any]]:
    """Every board a content hash sits on (dedup means several), with each
    board's owner so visibility can be decided per caller."""
    db.row_factory = aiosqlite.Row
    cur = await db.execute(
        "SELECT p.local_image_path, p.mime_type, b.owner_id AS board_owner "
        "FROM pins p JOIN boards b ON b.id = p.board_id "
        "WHERE p.content_hash = ? AND p.local_image_path IS NOT NULL",
        (content_hash,),
    )
    return [dict(r) for r in await cur.fetchall()]


def visible_image(rows: list[dict[str, Any]], account: Any) -> dict[str, Any] | None:
    """The first row the caller may see (boards without an owner are the
    machine owner's, as ``pipeline._board_hashes`` decides)."""
    for row in rows:
        board_owner = row.get("board_owner") or "local-owner"
        if account.is_owner or board_owner == account.id:
            return row
    return None


def file_response(path: str | Path, mime_type: str | None = None) -> FileResponse:
    """A FileResponse with the headers a fetcher checks: type, length, ETag,
    HEAD-safe, no redirect."""
    media = mime_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    return FileResponse(
        str(path), media_type=media, headers={"Cache-Control": "private, max-age=3600"},
    )
