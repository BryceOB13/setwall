"""The ordered export bundle — bridge build 01.

The universal manual tier: one folder a person drags into any tool that
takes references — Runway's canvas, Kling Elements, LTX, a ComfyUI
``LoadImage``, an NLE bin. Files are named ``NN_role.ext`` by selection rank
so the graph order mirrors the selection order, with ``contact_sheet.png``
(the ranks at a glance) and ``cheatsheet.txt`` (the role-addressed prompt
scaffold) beside them, plus ``selection.json`` (the raw answer) and a zip.

The shape is the ``export_bundle`` row in ``knowledge/destinations.toml``
and the ``ranked_file_bundle`` emission in ``recipes.toml``; this module is
their first reader, and per-destination behaviour (the file cap, the naming
convention it prints) comes from the row, never from code.

Roles are **caller-supplied**, default ``ref``: roles are ranked, never
assigned (a wrong role silently corrupts output — settled decision).
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import re
import shutil
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .exceptions import SetwallError

DEFAULT_ROLE = "ref"
_ROLE_RE = re.compile(r"^[a-z][a-z0-9_-]{0,23}$")
_MONO_FONTS = (
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "/System/Library/Fonts/Courier.ttc",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
)


class BundleError(SetwallError):
    """A destination that cannot take a bundle, or a selection with no files."""


@dataclass(frozen=True)
class BundleItem:
    rank: int  # 1-based selection rank
    role: str
    name: str  # NN_role.ext
    source_path: str
    url: str | None
    why: str
    content_hash: str | None
    relevance: float | None


def slugify(text: str, fallback: str = "bundle") -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:48] or fallback


def bundle_digest(items: list[BundleItem], scene: str) -> str:
    """Same ordered selection + scene → same directory, forever."""
    basis = json.dumps({"scene": scene, "refs": [i.content_hash or i.source_path for i in items]})
    return hashlib.sha256(basis.encode()).hexdigest()[:12]


def normalize_roles(roles: list[str] | None, n: int) -> list[str]:
    """Roles aligned by position; missing → ``ref``; a bad label raises."""
    out: list[str] = []
    for i in range(n):
        raw = (roles[i] if roles and i < len(roles) and roles[i] else DEFAULT_ROLE)
        role = str(raw).strip().lower().replace(" ", "_")
        if not _ROLE_RE.match(role):
            raise BundleError(
                f"Role {raw!r} is not a file-safe label (letters, digits, _ or -)."
            )
        out.append(role)
    return out


def plan_bundle(
    result: dict[str, Any], *, roles: list[str] | None = None, max_refs: int | None = None,
) -> list[BundleItem]:
    """Turn a ``select_references`` answer into ranked, role-named files."""
    images = [img for img in result.get("images", []) if img.get("local_path")]
    if not images:
        raise BundleError(
            "The selection has no local files to bundle — index_board caches "
            "images; if the cache was evicted, re-run index_board."
        )
    images.sort(key=lambda img: int(img.get("position", 0)))
    if max_refs:
        images = images[: int(max_refs)]
    scored = {
        int(s.get("position", -1)): s
        for s in (result.get("selection") or {}).get("images", [])
    }
    labels = normalize_roles(roles, len(images))
    items: list[BundleItem] = []
    for rank, (img, role) in enumerate(zip(images, labels, strict=True), start=1):
        path = str(img["local_path"])
        ext = Path(path).suffix.lower() or (
            mimetypes.guess_extension(str(img.get("mime_type") or "")) or ".jpg"
        )
        s = scored.get(int(img.get("position", -1)), {})
        items.append(BundleItem(
            rank=rank, role=role, name=f"{rank:02d}_{role}{ext}", source_path=path,
            url=img.get("url"), why=str(img.get("why") or ""),
            content_hash=s.get("content_hash"), relevance=s.get("relevance"),
        ))
    return items


def _font(px: int) -> Any:
    from PIL import ImageFont

    for path in _MONO_FONTS:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, px)
            except OSError:
                continue
    return ImageFont.load_default()


def render_ranked_sheet(items: list[BundleItem], out_path: Path) -> Path:
    """One tile per reference in rank order, captioned ``NN role · relevance``."""
    from PIL import Image, ImageDraw

    from .selection.moodboard import LABEL_BAND_PX, SHEET_COLUMNS, THUMB_EDGE

    cols = max(1, min(SHEET_COLUMNS, len(items)))
    rows = -(-len(items) // cols)
    cell_h = THUMB_EDGE + LABEL_BAND_PX
    sheet = Image.new("RGB", (cols * THUMB_EDGE, max(1, rows * cell_h)), (16, 16, 18))
    draw = ImageDraw.Draw(sheet)
    font = _font(14)
    for i, item in enumerate(items):
        x0 = (i % cols) * THUMB_EDGE
        y0 = (i // cols) * cell_h
        try:
            with Image.open(item.source_path) as opened:
                im: Any = opened.convert("RGB")
                im.thumbnail((THUMB_EDGE, THUMB_EDGE), Image.Resampling.LANCZOS)
                sheet.paste(im, (x0 + (THUMB_EDGE - im.width) // 2,
                                 y0 + (THUMB_EDGE - im.height) // 2))
        except OSError:
            draw.rectangle([x0, y0, x0 + THUMB_EDGE, y0 + THUMB_EDGE], fill=(60, 30, 30))
        draw.rectangle([x0, y0 + THUMB_EDGE, x0 + THUMB_EDGE, y0 + cell_h], fill=(28, 28, 32))
        caption = f"{item.rank:02d} {item.role}"
        if item.relevance is not None:
            caption += f" · {item.relevance:.2f}"
        draw.text((x0 + 8, y0 + THUMB_EDGE + 9), caption, fill=(235, 235, 230), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, "PNG")
    return out_path


def cheatsheet_text(
    items: list[BundleItem], *, scene: str, model: str, capacity: int | None,
    destination_title: str, naming_convention: str, guards: tuple[str, ...] = (),
) -> str:
    lines = [
        "SETWALL EXPORT BUNDLE",
        f"scene: {scene}",
        f"model: {model}" + (f" (capacity {capacity})" if capacity else ""),
        f"destination: {destination_title}",
        f"naming: {naming_convention}",
        "order: files are numbered by selection rank — feed them in this order; "
        "most models weight early references harder.",
        "",
        "REFERENCES",
    ]
    for it in items:
        line = f"{it.name}  ({it.role})"
        if it.why:
            line += f" — {it.why}"
        if it.url:
            line += f" — {it.url}"
        lines.append(line)
    lines += ["", "PROMPT SCAFFOLD (role-addressed; fill the brackets, keep the order)"]
    for it in items:
        lines.append(f"@Image{it.rank} ({it.role}): [what this reference contributes]")
    lines.append(
        "Then: [subject] [action], bound to the identities above; one named camera "
        "move; lighting direction and temperature; anchor the final framing."
    )
    if guards:
        lines += ["", "GUARDS"] + [f"- {g}" for g in guards]
    return "\n".join(lines) + "\n"


def write_bundle(
    items: list[BundleItem], out_dir: Path, *, scene: str, model: str, capacity: int | None,
    destination_title: str = "Ordered export bundle", naming_convention: str = "",
    guards: tuple[str, ...] = (), selection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Copy the files, render the sheet, write the cheatsheet and the zip."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, Any]] = []
    for it in items:
        target = out_dir / it.name
        shutil.copyfile(it.source_path, target)
        files.append({"name": it.name, "path": str(target), "bytes": target.stat().st_size,
                      "rank": it.rank, "role": it.role, "content_hash": it.content_hash,
                      "mime_type": mimetypes.guess_type(it.name)[0]})
    sheet = render_ranked_sheet(items, out_dir / "contact_sheet.png")
    cheat = out_dir / "cheatsheet.txt"
    cheat.write_text(cheatsheet_text(
        items, scene=scene, model=model, capacity=capacity,
        destination_title=destination_title, naming_convention=naming_convention, guards=guards,
    ))
    sel = out_dir / "selection.json"
    sel.write_text(json.dumps({
        "scene": scene, "model": model, "items": [asdict(i) for i in items],
        "selection": selection or {},
    }, indent=2, default=str))
    archive = out_dir / "bundle.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f["path"], arcname=f["name"])
        for extra in (sheet, cheat, sel):
            zf.write(extra, arcname=extra.name)
    return {
        "dir": str(out_dir), "files": files, "contact_sheet": str(sheet),
        "cheatsheet": str(cheat), "selection_file": str(sel), "zip": str(archive),
    }


# ---------------------------------------------------------------------------
# MCP tool
# ---------------------------------------------------------------------------

from mcp.server.fastmcp import Context  # noqa: E402, TC002

from .server import _error_response, _get_lifespan_context, mcp, resolve_cached  # noqa: E402


def _destination(key: str) -> Any:
    from .knowledge.registry import Transport, get_knowledge

    reg = get_knowledge()
    dest = reg.destinations.get(key)
    if dest is None:
        raise BundleError(
            f"Unknown destination {key!r}. Bundle-taking destinations: "
            + ", ".join(sorted(k for k, d in reg.destinations.items()
                               if d.transport is Transport.FOLDER_DRAG and not d.retired))
        )
    if getattr(dest, "retired", False):
        raise BundleError(f"Destination {key!r} is retired: {dest.retired_note or ''}")
    if dest.transport is not Transport.FOLDER_DRAG:
        raise BundleError(
            f"Destination {key!r} takes pixels by {dest.transport.value}, not a dragged "
            "folder; a bundle is the folder_drag tier."
        )
    return dest


def _guards() -> tuple[str, ...]:
    from .knowledge.registry import get_knowledge

    recipe = get_knowledge().recipes.get("ordered_refs")
    return tuple(recipe.guards) if recipe is not None else ()


@mcp.tool()
async def export_selection(
    board_url: str,
    scene: str,
    target_model: str = "fal/seedance_2_5_ref2v",
    k: int | None = None,
    diversity: float = 0.7,
    order: str = "relevance",
    roles: list[str] | None = None,
    destination: str = "export_bundle",
    out_dir: str | None = None,
    curate: bool = False,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Select and order references for a scene, then write them as a
    drag-ready bundle: ``NN_role.ext`` by rank, ``contact_sheet.png``,
    ``cheatsheet.txt`` (the role-addressed prompt scaffold), ``selection.json``
    and ``bundle.zip``.

    ``roles`` is optional and aligned by rank (``["hero", "palette"]``); a
    missing role is ``ref`` — roles are never guessed. ``destination`` names a
    ``folder_drag`` row in destinations.toml (its file cap and naming note
    apply). ``out_dir`` is honoured for the owner; token accounts land under
    the server's artifacts and get a URL per file. Spends nothing unless
    ``curate`` is set (the one paid exception, as in select_references).
    """
    from . import pipeline, serving
    from .database import get_board_by_url, insert_asset
    from .generation.asset_store import _generated_root

    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        account = await resolve_cached(ctx)
        dest = _destination(destination)
        result = await pipeline.select_references(
            board_url=board_url, scene=scene, target_model=target_model, k=k,
            diversity=diversity, order=order, curate=curate, ctx=ctx,
        )
        if result.get("error"):
            return dict(result)
        items = plan_bundle(result, roles=roles, max_refs=dest.max_refs)
        digest = bundle_digest(items, scene)
        if out_dir and account.is_owner:
            target_dir = Path(out_dir).expanduser()
        else:
            target_dir = (
                _generated_root() / "bundles" / account.id / f"{slugify(scene)}_{digest}"
            )
        report = write_bundle(
            items, target_dir, scene=scene, model=str(result.get("model") or target_model),
            capacity=result.get("capacity"), destination_title=dest.title,
            naming_convention=dest.naming_convention or "", guards=_guards(),
            selection=result.get("selection"),
        )
        board = await get_board_by_url(db, board_url)
        board_id = int(board["id"]) if board else None
        request = getattr(getattr(ctx, "request_context", None), "request", None)
        base = serving.public_base(request)
        assets: list[dict[str, Any]] = []
        for f in report["files"] + [
            {"name": Path(report[key]).name, "path": report[key], "rank": None, "role": key,
             "content_hash": None, "mime_type": mimetypes.guess_type(report[key])[0],
             "bytes": Path(report[key]).stat().st_size}
            for key in ("contact_sheet", "cheatsheet", "zip")
        ]:
            asset_id = await insert_asset(
                db, kind="bundle_file", local_path=f["path"], mime_type=f.get("mime_type"),
                board_id=board_id, owner_id=account.id,
                metadata_json=json.dumps({
                    "bundle": digest, "rank": f.get("rank"), "role": f.get("role"),
                    "content_hash": f.get("content_hash"), "destination": destination,
                }),
            )
            f["asset_id"] = asset_id
            f["url"] = serving.asset_url(base, asset_id) if base else None
            assets.append(f)
        return {
            "board_url": board_url, "scene": scene, "model": result.get("model"),
            "capacity": result.get("capacity"), "destination": destination,
            "naming_convention": dest.naming_convention, "dir": report["dir"],
            "files": [a for a in assets if a.get("rank")],
            "contact_sheet": next(a for a in assets if a["role"] == "contact_sheet"),
            "cheatsheet": next(a for a in assets if a["role"] == "cheatsheet"),
            "zip": next(a for a in assets if a["role"] == "zip"),
            "selection": result.get("selection"), "curation": result.get("curation"),
            "event_id": result.get("event_id"),
        }
    except SetwallError as exc:
        return _error_response(exc)
