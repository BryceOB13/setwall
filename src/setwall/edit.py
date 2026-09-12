"""The edit: a source video, its cuts, markers where generated material goes,
renders on the caller's key, and an ffmpeg export. No timeline UI — an agent
or an MCP client drives it.

This is the streamlined descendant of the deleted VFX-timeline backend. What
survived is the part that does work: register a file, detect cuts, plan
where transitions belong (cut density, spacing, buffers, non-overlap), place
and move markers, render a marker into a clip through the same routed
generation and ledger as ``generate_video``, attach a sound effect, and
assemble the export with the original audio kept in sync.

Rules inherited from the rest of Setwall:

* Every render bills the caller's own provider key (``pipeline.generate_from_refs``).
* Every completed render is a ledger row (``assets.kind = 'generation'``).
* Token accounts see only their own edits (``owner_id``); the owner sees all.
* ffmpeg/ffprobe are required on the host; their absence is a clear error,
  never a silent no-op.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .exceptions import SetwallError
from .video import _run, _tool, detect_shots

logger = logging.getLogger(__name__)

MARKER_KINDS = ("transition", "vfx_treatment")
MARKER_STATUSES = ("pending", "rendered", "failed")
DEFAULT_MODEL = "fal/kling_v25_turbo"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".m4v"}


class EditError(SetwallError):
    """A bad edit id, marker, or an assembly step that could not run."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _data_root() -> Path:
    return Path(os.environ.get("SETWALL_DATA_DIR", "./data")) / "edits"


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS edits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_id TEXT NOT NULL DEFAULT '',
    name TEXT NOT NULL,
    source_path TEXT NOT NULL,
    duration_ms INTEGER NOT NULL,
    fps REAL,
    width INTEGER,
    height INTEGER,
    board_url TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS edit_cuts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    edit_id INTEGER NOT NULL REFERENCES edits(id) ON DELETE CASCADE,
    cut_index INTEGER NOT NULL,
    timestamp_ms INTEGER NOT NULL,
    cut_gap_ms INTEGER,
    frame_before_path TEXT,
    frame_after_path TEXT,
    UNIQUE(edit_id, cut_index)
);
CREATE TABLE IF NOT EXISTS edit_markers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    edit_id INTEGER NOT NULL REFERENCES edits(id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK(kind IN ('transition', 'vfx_treatment')),
    timestamp_ms INTEGER NOT NULL,
    in_point_ms INTEGER NOT NULL,
    out_point_ms INTEGER NOT NULL,
    frame_a_path TEXT,
    frame_b_path TEXT,
    prompt TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    model TEXT,
    ledger_asset_id INTEGER,
    clip_path TEXT,
    sfx_asset_id INTEGER,
    sfx_path TEXT,
    note TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS edit_exports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    edit_id INTEGER NOT NULL REFERENCES edits(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    status TEXT NOT NULL,
    detail TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_edit_markers_edit ON edit_markers(edit_id, timestamp_ms);
CREATE INDEX IF NOT EXISTS idx_edit_cuts_edit ON edit_cuts(edit_id, timestamp_ms);
"""


def _rows(db: Any) -> None:
    """Read rows by name; ``init_db`` leaves the default tuple factory."""
    import aiosqlite

    db.row_factory = aiosqlite.Row


async def init_edit_schema(db: Any) -> None:
    """Create the edit tables (idempotent); archives alien namesakes first."""
    from .database import ensure_table_shape

    _rows(db)
    await ensure_table_shape(db, "edits", {"owner_id", "source_path", "duration_ms"})
    await ensure_table_shape(db, "edit_markers", {"edit_id", "kind", "in_point_ms"})
    await db.executescript(_SCHEMA)
    await db.commit()


# ---------------------------------------------------------------------------
# Planning (pure)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Cut:
    index: int
    timestamp_ms: int
    cut_gap_ms: int | None = None


@dataclass(frozen=True)
class PlanParams:
    """User-tunable planning knobs (milliseconds)."""

    density_window_ms: int = 10_000
    min_candidate_spacing_ms: int = 8_000
    max_density_ms: int = 20_000
    buffer_before_ms: int = 1_500
    buffer_after_ms: int = 1_500
    min_cut_gap_ms: int = 3_000
    max_markers: int = 12

    @classmethod
    def of(cls, raw: dict[str, Any] | None) -> PlanParams:
        raw = raw or {}
        known = {f.name for f in dataclasses.fields(cls)}
        bad = sorted(set(raw) - known)
        if bad:
            raise EditError(f"Unknown plan params: {', '.join(bad)}. Known: {sorted(known)}")
        return cls(**{k: int(v) for k, v in raw.items()})


@dataclass(frozen=True)
class Candidate:
    """A cut proposed for a generated transition."""

    cut_index: int
    timestamp_ms: int
    cut_gap_ms: int
    density: str
    buffer_before_ms: int
    buffer_after_ms: int
    planned_duration_s: float

    @property
    def in_point_ms(self) -> int:
        return self.timestamp_ms - self.buffer_before_ms

    @property
    def out_point_ms(self) -> int:
        return self.timestamp_ms + self.buffer_after_ms

    def describe(self) -> dict[str, Any]:
        return {
            "cut_index": self.cut_index, "timestamp_ms": self.timestamp_ms,
            "cut_gap_ms": self.cut_gap_ms, "density": self.density,
            "in_point_ms": self.in_point_ms, "out_point_ms": self.out_point_ms,
            "planned_duration_s": self.planned_duration_s,
        }


def cuts_from_boundaries(boundaries_s: list[float], duration_ms: int) -> list[Cut]:
    """ffmpeg scene boundaries (seconds) → indexed cuts with gaps to the next."""
    stamps = sorted({round(b * 1000) for b in boundaries_s if 0 < b * 1000 < duration_ms})
    cuts: list[Cut] = []
    for i, ts in enumerate(stamps):
        nxt = stamps[i + 1] if i + 1 < len(stamps) else duration_ms
        cuts.append(Cut(index=i, timestamp_ms=ts, cut_gap_ms=max(0, nxt - ts)))
    return cuts


def density_of(cuts: list[Cut], window_ms: int) -> dict[int, tuple[str, int]]:
    """Per cut: (tier, neighbours within the window). high >= 4, medium 2-3, low <= 1."""
    half = window_ms / 2
    out: dict[int, tuple[str, int]] = {}
    for c in cuts:
        lo, hi = c.timestamp_ms - half, c.timestamp_ms + half
        n = sum(1 for o in cuts if o.index != c.index and lo <= o.timestamp_ms <= hi)
        tier = "high" if n >= 4 else "medium" if n >= 2 else "low"
        out[c.index] = (tier, n)
    return out


def plan_transitions(
    cuts: list[Cut], params: PlanParams, *, duration_ms: int | None = None
) -> list[Candidate]:
    """Choose which cuts get a generated transition.

    1. Drop high-density cuts and cuts whose gap is under ``min_cut_gap_ms``.
    2. Largest gaps first; a cut is kept only when every kept cut is at least
       ``max_density_ms`` away (so a chain of replacements can never evict a
       cut that had room), then ``min_candidate_spacing_ms`` on top.
    3. Clamp buffers into the gap; shrink a lead-in that would overlap the
       previous region; cap the count.
    """
    tiers = density_of(cuts, params.density_window_ms)
    eligible = [
        c for c in cuts
        if tiers[c.index][0] != "high"
        and c.cut_gap_ms is not None and c.cut_gap_ms >= params.min_cut_gap_ms
        and c.timestamp_ms - params.buffer_before_ms >= 0
    ]
    eligible.sort(key=lambda c: (-(c.cut_gap_ms or 0), c.timestamp_ms))
    spacing = max(params.min_candidate_spacing_ms, params.max_density_ms)
    accepted: list[Cut] = []
    for c in eligible:
        if all(abs(c.timestamp_ms - o.timestamp_ms) >= spacing for o in accepted):
            accepted.append(c)
    accepted.sort(key=lambda c: c.timestamp_ms)

    candidates: list[Candidate] = []
    last_end = -1
    for c in accepted:
        before, after = params.buffer_before_ms, params.buffer_after_ms
        gap = c.cut_gap_ms or 0
        if before + after > gap and gap > 0:  # clamp proportionally into the gap
            ratio = gap / (before + after)
            before = int(before * ratio)
            after = gap - before
        elif gap <= 0:
            before = after = 0
        if duration_ms is not None:
            after = min(after, max(0, duration_ms - c.timestamp_ms))
        start = c.timestamp_ms - before
        if start < last_end:  # overlaps the previous region: shrink the lead-in
            before = max(0, c.timestamp_ms - last_end)
            start = c.timestamp_ms - before
        if before + after <= 0:
            continue
        cand = Candidate(
            cut_index=c.index, timestamp_ms=c.timestamp_ms, cut_gap_ms=gap,
            density=tiers[c.index][0], buffer_before_ms=before, buffer_after_ms=after,
            planned_duration_s=round((before + after) / 1000, 2),
        )
        candidates.append(cand)
        last_end = cand.out_point_ms
        if len(candidates) >= params.max_markers:
            break
    return candidates


# ---------------------------------------------------------------------------
# Source registration and cuts
# ---------------------------------------------------------------------------


async def probe_media(path: Path) -> dict[str, Any]:
    """duration_ms, fps, width, height via ffprobe."""
    code, out, err = await _run([
        _tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate:format=duration",
        "-of", "json", str(Path(path).resolve()),
    ])
    if code != 0:
        raise EditError(f"Cannot read {path.name} as video: {err[-300:]}")
    try:
        data = json.loads(out)
        stream = (data.get("streams") or [{}])[0]
        fps_raw = str(stream.get("r_frame_rate") or "0/1")
        num, _, den = fps_raw.partition("/")
        fps = float(num) / float(den or 1) if float(den or 1) else 0.0
        return {
            "duration_ms": int(float(data["format"]["duration"]) * 1000),
            "fps": round(fps, 3), "width": stream.get("width"), "height": stream.get("height"),
        }
    except (KeyError, ValueError, TypeError) as exc:
        raise EditError(f"{path.name} reports no readable stream: {exc}") from exc


async def _fetch_source(url: str, dest_dir: Path) -> Path:
    """Bring an https source onto disk through the SSRF-guarded fetcher."""
    from .netsafety import fetch_bytes_guarded

    max_mb = int(os.environ.get("SETWALL_MAX_VIDEO_MB", "512"))
    data, _ctype = await fetch_bytes_guarded(
        url, max_bytes=max_mb * 1024 * 1024, timeout=300.0,
        expect_prefixes=("video/", "application/octet-stream", "binary/"),
    )
    dest_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(url.split("?")[0]).suffix.lower() or ".mp4"
    if ext not in VIDEO_EXTENSIONS:
        ext = ".mp4"
    target = dest_dir / f"source{ext}"
    target.write_bytes(data)
    return target


async def register_edit(
    db: Any, source: str, *, owner_id: str, name: str | None = None,
    board_url: str | None = None,
) -> dict[str, Any]:
    """Register a local file or https URL as an edit's source."""
    await init_edit_schema(db)
    stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    work = _data_root() / f"{stamp}_{abs(hash((owner_id, source))) % 10_000:04d}"
    if source.startswith(("http://", "https://")):
        path = await _fetch_source(source, work)
    else:
        path = Path(source).expanduser()
        if not path.is_file():
            raise EditError(f"Video file not found: {source}")
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            raise EditError(
                f"Unsupported extension {path.suffix!r}; allowed: {sorted(VIDEO_EXTENSIONS)}"
            )
        work.mkdir(parents=True, exist_ok=True)
    meta = await probe_media(path)
    cur = await db.execute(
        "INSERT INTO edits (owner_id, name, source_path, duration_ms, fps, width, height, "
        "board_url) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (owner_id, name or path.stem, str(path.resolve()), meta["duration_ms"], meta["fps"],
         meta["width"], meta["height"], board_url),
    )
    await db.commit()
    return await get_edit(db, int(cur.lastrowid or 0), owner_id=owner_id, is_owner=True)


async def _scoped_edit_row(db: Any, edit_id: int, *, owner_id: str, is_owner: bool) -> Any:
    _rows(db)
    cur = await db.execute("SELECT * FROM edits WHERE id = ?", (edit_id,))
    row = await cur.fetchone()
    if row is None or (not is_owner and row["owner_id"] != owner_id):
        raise EditError(f"Edit {edit_id} not found on this account.")
    return row


async def get_edit(db: Any, edit_id: int, *, owner_id: str, is_owner: bool) -> dict[str, Any]:
    row = await _scoped_edit_row(db, edit_id, owner_id=owner_id, is_owner=is_owner)
    cur = await db.execute(
        "SELECT * FROM edit_cuts WHERE edit_id = ? ORDER BY timestamp_ms", (edit_id,)
    )
    cuts = [dict(r) for r in await cur.fetchall()]
    cur = await db.execute(
        "SELECT * FROM edit_markers WHERE edit_id = ? ORDER BY timestamp_ms", (edit_id,)
    )
    markers = [dict(r) for r in await cur.fetchall()]
    cur = await db.execute(
        "SELECT * FROM edit_exports WHERE edit_id = ? ORDER BY id DESC LIMIT 5", (edit_id,)
    )
    exports = [dict(r) for r in await cur.fetchall()]
    return {**dict(row), "cuts": cuts, "markers": markers, "exports": exports}


async def list_edits(
    db: Any, *, owner_id: str, is_owner: bool, limit: int = 50
) -> list[dict[str, Any]]:
    await init_edit_schema(db)
    _rows(db)
    if is_owner:
        cur = await db.execute("SELECT * FROM edits ORDER BY id DESC LIMIT ?", (limit,))
    else:
        cur = await db.execute(
            "SELECT * FROM edits WHERE owner_id = ? ORDER BY id DESC LIMIT ?", (owner_id, limit)
        )
    return [dict(r) for r in await cur.fetchall()]


async def extract_frame(source: Path, timestamp_ms: int, out: Path) -> Path:
    """One JPEG at ``timestamp_ms`` (clamped to ≥ 0)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    t = max(0, timestamp_ms) / 1000
    code, _o, err = await _run([
        _tool("ffmpeg"), "-y", "-ss", f"{t:.3f}", "-i", str(source), "-frames:v", "1",
        "-q:v", "3", str(out),
    ])
    if code != 0 or not out.exists():
        raise EditError(f"Frame extraction at {timestamp_ms} ms failed: {err[-200:]}")
    return out


async def detect_cuts(
    db: Any, edit_id: int, *, owner_id: str, is_owner: bool, threshold: float = 0.30,
    force: bool = False, frame_pad_ms: int = 80,
) -> list[dict[str, Any]]:
    """Detect shot cuts, capture the frame on each side, persist them."""
    row = await _scoped_edit_row(db, edit_id, owner_id=owner_id, is_owner=is_owner)
    cur = await db.execute("SELECT COUNT(*) AS n FROM edit_cuts WHERE edit_id = ?", (edit_id,))
    existing = int((await cur.fetchone())["n"])
    if existing and not force:
        cur = await db.execute(
            "SELECT * FROM edit_cuts WHERE edit_id = ? ORDER BY timestamp_ms", (edit_id,)
        )
        return [dict(r) for r in await cur.fetchall()]
    source = Path(row["source_path"])
    boundaries = await detect_shots(source, threshold=threshold)
    cuts = cuts_from_boundaries(boundaries, int(row["duration_ms"]))
    frames_dir = source.parent / "frames"
    await db.execute("DELETE FROM edit_cuts WHERE edit_id = ?", (edit_id,))
    for c in cuts:
        before = frames_dir / f"cut_{c.index:03d}_before.jpg"
        after = frames_dir / f"cut_{c.index:03d}_after.jpg"
        b: str | None
        a: str | None
        try:
            await extract_frame(source, c.timestamp_ms - frame_pad_ms, before)
            await extract_frame(source, c.timestamp_ms + frame_pad_ms, after)
            b, a = str(before), str(after)
        except EditError as exc:
            logger.warning("cut %d frames skipped: %s", c.index, exc)
            b = a = None
        await db.execute(
            "INSERT INTO edit_cuts (edit_id, cut_index, timestamp_ms, cut_gap_ms, "
            "frame_before_path, frame_after_path) VALUES (?, ?, ?, ?, ?, ?)",
            (edit_id, c.index, c.timestamp_ms, c.cut_gap_ms, b, a),
        )
    await db.commit()
    cur = await db.execute(
        "SELECT * FROM edit_cuts WHERE edit_id = ? ORDER BY timestamp_ms", (edit_id,)
    )
    return [dict(r) for r in await cur.fetchall()]


# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------


async def _frames_for(db: Any, edit: Any, in_ms: int, out_ms: int) -> tuple[str | None, str | None]:
    """Boundary frames for a region: reuse cut frames when they line up, else extract."""
    source = Path(edit["source_path"])
    frames_dir = source.parent / "frames"
    a = frames_dir / f"m_{in_ms:08d}.jpg"
    b = frames_dir / f"m_{out_ms:08d}.jpg"
    try:
        await extract_frame(source, in_ms, a)
        await extract_frame(source, out_ms, b)
        return str(a), str(b)
    except (EditError, SetwallError) as exc:
        logger.warning("marker frames unavailable: %s", exc)
        return None, None


async def add_marker(
    db: Any, edit_id: int, *, owner_id: str, is_owner: bool, timestamp_ms: int,
    kind: str = "transition", in_point_ms: int | None = None, out_point_ms: int | None = None,
    prompt: str | None = None, note: str | None = None, capture_frames: bool = True,
) -> dict[str, Any]:
    edit = await _scoped_edit_row(db, edit_id, owner_id=owner_id, is_owner=is_owner)
    if kind not in MARKER_KINDS:
        raise EditError(f"kind must be one of {MARKER_KINDS}")
    duration = int(edit["duration_ms"])
    if not 0 <= timestamp_ms <= duration:
        raise EditError(f"timestamp_ms {timestamp_ms} is outside 0..{duration}")
    default_pad = 1_500 if kind == "transition" else 2_500
    in_ms = max(0, in_point_ms if in_point_ms is not None else timestamp_ms - default_pad)
    out_ms = min(duration, out_point_ms if out_point_ms is not None else timestamp_ms + default_pad)
    if out_ms <= in_ms:
        raise EditError("out_point_ms must be after in_point_ms")
    cur = await db.execute(
        "SELECT id, in_point_ms, out_point_ms FROM edit_markers WHERE edit_id = ? "
        "AND in_point_ms < ? AND out_point_ms > ?", (edit_id, out_ms, in_ms),
    )
    clash = await cur.fetchone()
    if clash is not None:
        raise EditError(
            f"Region {in_ms}-{out_ms} overlaps marker {clash['id']} "
            f"({clash['in_point_ms']}-{clash['out_point_ms']}); move or remove it first."
        )
    fa, fb = (await _frames_for(db, edit, in_ms, out_ms)) if capture_frames else (None, None)
    cur = await db.execute(
        "INSERT INTO edit_markers (edit_id, kind, timestamp_ms, in_point_ms, out_point_ms, "
        "frame_a_path, frame_b_path, prompt, note) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (edit_id, kind, timestamp_ms, in_ms, out_ms, fa, fb, prompt, note),
    )
    await db.commit()
    return await get_marker(db, edit_id, int(cur.lastrowid or 0))


async def get_marker(db: Any, edit_id: int, marker_id: int) -> dict[str, Any]:
    _rows(db)
    cur = await db.execute(
        "SELECT * FROM edit_markers WHERE id = ? AND edit_id = ?", (marker_id, edit_id)
    )
    row = await cur.fetchone()
    if row is None:
        raise EditError(f"Marker {marker_id} not found on edit {edit_id}.")
    return dict(row)


async def update_marker(
    db: Any, edit_id: int, marker_id: int, *, owner_id: str, is_owner: bool, **fields: Any
) -> dict[str, Any]:
    edit = await _scoped_edit_row(db, edit_id, owner_id=owner_id, is_owner=is_owner)
    current = await get_marker(db, edit_id, marker_id)
    allowed = {"timestamp_ms", "in_point_ms", "out_point_ms", "prompt", "note", "kind"}
    changes = {k: v for k, v in fields.items() if v is not None and k in allowed}
    if not changes:
        return current
    merged = {**current, **changes}
    if merged["kind"] not in MARKER_KINDS:
        raise EditError(f"kind must be one of {MARKER_KINDS}")
    if "timestamp_ms" in changes and not {"in_point_ms", "out_point_ms"} & set(changes):
        shift = int(changes["timestamp_ms"]) - int(current["timestamp_ms"])
        merged["in_point_ms"] = int(current["in_point_ms"]) + shift
        merged["out_point_ms"] = int(current["out_point_ms"]) + shift
    in_ms, out_ms = int(merged["in_point_ms"]), int(merged["out_point_ms"])
    if not (0 <= in_ms < out_ms <= int(edit["duration_ms"])):
        raise EditError("Region must satisfy 0 <= in_point_ms < out_point_ms <= duration")
    cur = await db.execute(
        "SELECT id FROM edit_markers WHERE edit_id = ? AND id != ? AND in_point_ms < ? "
        "AND out_point_ms > ?", (edit_id, marker_id, out_ms, in_ms),
    )
    if await cur.fetchone() is not None:
        raise EditError("The new region overlaps another marker.")
    region_moved = (in_ms, out_ms) != (int(current["in_point_ms"]), int(current["out_point_ms"]))
    fa, fb = current["frame_a_path"], current["frame_b_path"]
    if region_moved:
        fa, fb = await _frames_for(db, edit, in_ms, out_ms)
    status = "pending" if region_moved else current["status"]
    await db.execute(
        "UPDATE edit_markers SET kind = ?, timestamp_ms = ?, in_point_ms = ?, out_point_ms = ?, "
        "prompt = ?, note = ?, frame_a_path = ?, frame_b_path = ?, status = ?, "
        "clip_path = CASE WHEN ? THEN NULL ELSE clip_path END, updated_at = ? WHERE id = ?",
        (merged["kind"], int(merged["timestamp_ms"]), in_ms, out_ms, merged.get("prompt"),
         merged.get("note"), fa, fb, status, region_moved, _now(), marker_id),
    )
    await db.commit()
    return await get_marker(db, edit_id, marker_id)


async def remove_marker(
    db: Any, edit_id: int, marker_id: int, *, owner_id: str, is_owner: bool
) -> None:
    await _scoped_edit_row(db, edit_id, owner_id=owner_id, is_owner=is_owner)
    await get_marker(db, edit_id, marker_id)
    await db.execute("DELETE FROM edit_markers WHERE id = ?", (marker_id,))
    await db.commit()


async def apply_plan(
    db: Any, edit_id: int, candidates: list[Candidate], *, owner_id: str, is_owner: bool
) -> list[dict[str, Any]]:
    """Create one transition marker per candidate that does not collide."""
    created: list[dict[str, Any]] = []
    for cand in candidates:
        try:
            created.append(await add_marker(
                db, edit_id, owner_id=owner_id, is_owner=is_owner,
                timestamp_ms=cand.timestamp_ms, kind="transition",
                in_point_ms=cand.in_point_ms, out_point_ms=cand.out_point_ms,
                note=f"planned: gap {cand.cut_gap_ms} ms, density {cand.density}",
            ))
        except EditError as exc:
            logger.info("candidate at %d skipped: %s", cand.timestamp_ms, exc)
    return created


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def default_scene(marker: dict[str, Any], *, brief: str = "") -> str:
    """A serviceable prompt when the caller gives none: one motivated move,
    no cut, the outgoing frame carried into the incoming one."""
    kind = marker.get("kind", "transition")
    base = (
        "Seamless transition carrying the first frame into the second: one motivated "
        "camera move, continuous motion, no cut, no title card, matched lighting and palette."
        if kind == "transition"
        else "Continuous treatment of this shot: keep subject, framing and lighting; add the "
        "stylistic pass described, one motion only, no cut."
    )
    return f"{brief.strip()} {base}".strip() if brief else base


async def render_marker(
    db: Any, account: Any, edit_id: int, marker_id: int, *, scene: str | None = None,
    model: str = DEFAULT_MODEL, duration_s: float | None = None, aspect: str | None = None,
    seed: int | None = None, dry_run: bool = False,
) -> dict[str, Any]:
    """Generate the marker's clip from its boundary frames on the caller's key."""
    from .generation import Capability, ImageRef, get_registry
    from .generation.asset_store import persist_video_url
    from .pipeline import generate_from_refs

    await _scoped_edit_row(db, edit_id, owner_id=account.id, is_owner=account.is_owner)
    marker = await get_marker(db, edit_id, marker_id)
    profile = get_registry().get(model)
    if not profile.supports(Capability.IMAGE_TO_VIDEO):
        raise EditError(f"{model} does not generate video from a still (image_to_video).")
    if not account.is_owner and profile.provider not in account.provider_keys:
        raise EditError(
            f"No {profile.provider} key on this account. Renders always run on your own "
            f"key — store one with store_provider_key('{profile.provider}', ...)."
        )
    refs = [
        ImageRef(local_path=p, mime="image/jpeg", origin=f"edit:{edit_id}:marker:{marker_id}")
        for p in (marker.get("frame_a_path"), marker.get("frame_b_path"))
        if p and Path(p).is_file()
    ]
    if not refs:
        raise EditError("Marker has no boundary frames; run detect_cuts / move the marker first.")
    region_s = (int(marker["out_point_ms"]) - int(marker["in_point_ms"])) / 1000
    prompt = scene or marker.get("prompt") or default_scene(marker)
    result = await generate_from_refs(
        db, account, profile, refs, prompt,
        duration_s=duration_s if duration_s is not None else region_s, aspect=aspect, seed=seed,
        dry_run=dry_run,
        flight_key=(account.id, "edit", edit_id, marker_id, model),
        ledger_extra={"edit_id": edit_id, "marker_id": marker_id},
    )
    if dry_run or result.get("error"):
        return result
    job = result["job"]
    if job.get("state") != "succeeded" or not job.get("output_url"):
        await db.execute(
            "UPDATE edit_markers SET status = 'failed', note = ?, updated_at = ? WHERE id = ?",
            (str(job.get("error") or job.get("state")), _now(), marker_id),
        )
        await db.commit()
        raise EditError(f"Render did not succeed: {job.get('error') or job.get('state')}")
    clip_path, _sha, size = await persist_video_url(job["output_url"], "edit_clip")
    await db.execute(
        "UPDATE edit_markers SET status = 'rendered', model = ?, prompt = ?, ledger_asset_id = ?, "
        "clip_path = ?, updated_at = ? WHERE id = ?",
        (result["sent"]["model"], prompt, result["ledger_asset_id"], clip_path, _now(), marker_id),
    )
    await db.commit()
    return {
        **result, "clip_path": clip_path, "bytes": size,
        "marker": await get_marker(db, edit_id, marker_id),
    }


async def attach_sound(
    db: Any, edit_id: int, marker_id: int, *, owner_id: str, is_owner: bool,
    asset_id: int | None = None, path: str | None = None,
) -> dict[str, Any]:
    """Point a marker at a sound-effect asset (from generate_sound_effect) or a file."""
    await _scoped_edit_row(db, edit_id, owner_id=owner_id, is_owner=is_owner)
    await get_marker(db, edit_id, marker_id)
    if asset_id is not None:
        cur = await db.execute("SELECT local_path FROM assets WHERE id = ?", (asset_id,))
        row = await cur.fetchone()
        if row is None or not row["local_path"]:
            raise EditError(f"Asset {asset_id} has no file on disk.")
        path = row["local_path"]
    if not path or not Path(path).is_file():
        raise EditError("Give an asset_id from generate_sound_effect or a readable file path.")
    await db.execute(
        "UPDATE edit_markers SET sfx_asset_id = ?, sfx_path = ?, updated_at = ? WHERE id = ?",
        (asset_id, str(path), _now(), marker_id),
    )
    await db.commit()
    return await get_marker(db, edit_id, marker_id)


# ---------------------------------------------------------------------------
# Export (command builders are pure so they can be tested without ffmpeg)
# ---------------------------------------------------------------------------

_ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]


@dataclass(frozen=True)
class Segment:
    kind: str  # source | clip
    start_ms: int
    end_ms: int
    clip_path: str | None = None
    marker_id: int | None = None

    @property
    def length_ms(self) -> int:
        return self.end_ms - self.start_ms


def build_segments(duration_ms: int, markers: list[dict[str, Any]]) -> list[Segment]:
    """Source runs between rendered markers; each rendered region becomes its clip.

    Pending markers (no clip) are left as source, so an export is always
    complete — it simply shows the original where nothing was rendered yet.
    """
    rendered = sorted(
        (m for m in markers if m.get("clip_path")), key=lambda m: int(m["in_point_ms"])
    )
    segments: list[Segment] = []
    cursor = 0
    for m in rendered:
        in_ms, out_ms = int(m["in_point_ms"]), int(m["out_point_ms"])
        if in_ms > cursor:
            segments.append(Segment("source", cursor, in_ms))
        segments.append(Segment("clip", in_ms, out_ms, str(m["clip_path"]), int(m["id"])))
        cursor = max(cursor, out_ms)
    if cursor < duration_ms:
        segments.append(Segment("source", cursor, duration_ms))
    return segments


def segment_commands(
    ffmpeg: str, source: Path, segments: list[Segment], work: Path
) -> list[tuple[list[str], Path]]:
    """One ffmpeg command per segment, each producing a video-only piece of
    exactly the segment's length (clips are padded or trimmed to fit)."""
    cmds: list[tuple[list[str], Path]] = []
    for i, seg in enumerate(segments):
        out = work / f"seg_{i:03d}.mp4"
        secs = seg.length_ms / 1000
        if seg.kind == "source":
            cmd = [ffmpeg, "-y", "-ss", f"{seg.start_ms / 1000:.3f}", "-t", f"{secs:.3f}",
                   "-i", str(source), "-an", *_ENC, str(out)]
        else:
            cmd = [ffmpeg, "-y", "-i", str(seg.clip_path), "-an",
                   "-vf", f"tpad=stop_mode=clone:stop_duration={secs:.3f}",
                   "-t", f"{secs:.3f}", *_ENC, str(out)]
        cmds.append((cmd, out))
    return cmds


def concat_command(ffmpeg: str, list_file: Path, out: Path) -> list[str]:
    return [
        ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(out),
    ]


def mux_command(
    ffmpeg: str, video: Path, source: Path, sfx: list[tuple[str, int]], out: Path,
    *, has_source_audio: bool = True,
) -> list[str]:
    """Video from the concat + the ORIGINAL audio (music stays in sync because
    every clip was fitted to its region) + sound effects delayed to their markers."""
    cmd = [ffmpeg, "-y", "-i", str(video), "-i", str(source)]
    for path, _ in sfx:
        cmd += ["-i", path]
    filters: list[str] = []
    labels: list[str] = []
    if has_source_audio:
        labels.append("[1:a]")
    for i, (_path, at_ms) in enumerate(sfx):
        idx = 2 + i
        filters.append(f"[{idx}:a]adelay={at_ms}|{at_ms}[s{i}]")
        labels.append(f"[s{i}]")
    if labels:
        if len(labels) == 1:
            filters.append(f"{labels[0]}anull[a]")
        else:
            filters.append(f"{''.join(labels)}amix=inputs={len(labels)}:normalize=0[a]")
        cmd += ["-filter_complex", ";".join(filters), "-map", "0:v", "-map", "[a]",
                "-c:v", "copy", "-c:a", "aac", "-shortest", str(out)]
    else:
        cmd += ["-map", "0:v", "-c:v", "copy", "-an", str(out)]
    return cmd


async def _has_audio(source: Path) -> bool:
    code, out, _err = await _run([
        _tool("ffprobe"), "-v", "error", "-select_streams", "a", "-show_entries",
        "stream=codec_type", "-of", "json", str(source),
    ])
    if code != 0:
        return False
    try:
        return bool(json.loads(out).get("streams"))
    except ValueError:
        return False


async def _sfx_durations(markers: list[dict[str, Any]]) -> dict[int, float]:
    """Seconds per attached sound effect, for the OTIO audio track; a probe
    that fails just leaves that marker off the audio track."""
    from .video import probe_duration

    out: dict[int, float] = {}
    for m in markers:
        path = m.get("sfx_path")
        if not path or not Path(str(path)).is_file():
            continue
        try:
            out[int(m["id"])] = float(await probe_duration(Path(str(path))))
        except Exception:  # a bad probe must not block the export
            continue
    return out


async def export_edit(
    db: Any, edit_id: int, *, owner_id: str, is_owner: bool, out_path: str | None = None,
    timeline: bool = True, include_cuts: bool = False,
) -> dict[str, Any]:
    """Assemble the export: fitted clips over the source, original audio, SFX
    mixed in — and, with ``timeline`` (default), the same edit as ``.otio``
    and ``.edl`` sidecars beside the MP4 for Resolve / Premiere (timeline.py)."""
    edit = await _scoped_edit_row(db, edit_id, owner_id=owner_id, is_owner=is_owner)
    detail = await get_edit(db, edit_id, owner_id=owner_id, is_owner=is_owner)
    source = Path(edit["source_path"])
    work = source.parent / "export"
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    ffmpeg = _tool("ffmpeg")
    segments = build_segments(int(edit["duration_ms"]), detail["markers"])
    pieces: list[Path] = []
    for cmd, out in segment_commands(ffmpeg, source, segments, work):
        code, _o, err = await _run(cmd)
        if code != 0:
            raise EditError(f"Segment render failed ({out.name}): {err[-300:]}")
        pieces.append(out)
    list_file = work / "concat.txt"
    list_file.write_text("".join(f"file '{p.resolve()}'\n" for p in pieces))
    assembled = work / "assembled.mp4"
    code, _o, err = await _run(concat_command(ffmpeg, list_file, assembled))
    if code != 0:
        raise EditError(f"Concat failed: {err[-300:]}")
    sfx = [
        (str(m["sfx_path"]), int(m["timestamp_ms"]))
        for m in detail["markers"] if m.get("sfx_path") and Path(m["sfx_path"]).is_file()
    ]
    final = Path(out_path) if out_path else source.parent / f"{source.stem}_setwall.mp4"
    code, _o, err = await _run(mux_command(
        ffmpeg, assembled, source, sfx, final, has_source_audio=await _has_audio(source)
    ))
    if code != 0:
        raise EditError(f"Audio mux failed: {err[-300:]}")

    edit_row = dict(edit)
    sidecars: dict[str, Any] | None = None
    if timeline:
        from . import timeline as tl

        doc = tl.build_otio(
            edit_row, segments, detail["markers"], detail["cuts"], include_cuts=include_cuts,
            export_path=final, sfx_durations=await _sfx_durations(detail["markers"]),
        )
        otio_path = tl.write_otio(final.with_suffix(".otio"), doc)
        edl_path = tl.write_edl(
            final.with_suffix(".edl"), tl.build_edl(edit_row, segments, detail["markers"])
        )
        sidecars = {
            "otio": str(otio_path), "edl": str(edl_path), "fps": edit_row.get("fps"),
            "non_drop_frame": True, "markers": len(detail["markers"]),
            "cuts_as_markers": bool(include_cuts),
        }

    from .database import insert_asset

    assets: list[dict[str, Any]] = []
    outputs: list[tuple[str, Path]] = [("mp4", final)]
    if sidecars:
        outputs += [("otio", Path(sidecars["otio"])), ("edl", Path(sidecars["edl"]))]
    for fmt, path in outputs:
        mime = {"mp4": "video/mp4", "otio": "application/json", "edl": "text/plain"}[fmt]
        asset_id = await insert_asset(
            db, kind="edit_export", local_path=str(path), mime_type=mime,
            duration_seconds=(
                int(edit_row.get("duration_ms") or 0) / 1000 if fmt == "mp4" else None
            ),
            owner_id=owner_id,
            metadata_json=json.dumps({"edit_id": edit_id, "format": fmt}),
        )
        assets.append({"id": asset_id, "format": fmt, "path": str(path)})

    await db.execute(
        "INSERT INTO edit_exports (edit_id, path, status, detail) VALUES (?, ?, 'done', ?)",
        (edit_id, str(final), json.dumps({
            "segments": len(segments), "clips": sum(1 for s in segments if s.kind == "clip"),
            "sound_effects": len(sfx), "timeline": sidecars,
            "assets": [a["id"] for a in assets],
        })),
    )
    await db.commit()
    return {
        "edit_id": edit_id, "path": str(final),
        "segments": [dataclasses.asdict(s) for s in segments], "sound_effects": len(sfx),
        "timeline": sidecars, "assets": assets,
    }


# ---------------------------------------------------------------------------
# MCP tools
# ---------------------------------------------------------------------------

from mcp.server.fastmcp import Context  # noqa: E402, TC002

from .server import _error_response, _get_lifespan_context, mcp, resolve_cached  # noqa: E402


def _scope(account: Any) -> dict[str, Any]:
    return {"owner_id": account.id, "is_owner": account.is_owner}


@mcp.tool()
async def create_edit(
    source: str,
    name: str | None = None,
    board_url: str | None = None,
    detect: bool = True,
    cut_threshold: float = 0.30,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Start an edit from a video (local path, or an https URL for hosted use):
    probe it, and detect its cuts with a frame captured on each side.

    Nothing here spends a provider key. Cut detection is ffmpeg's scene score
    (0-1; 0.30 is the usual threshold, lower finds more)."""
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        account = await resolve_cached(ctx)
        edit = await register_edit(db, source, owner_id=account.id, name=name, board_url=board_url)
        cuts = (
            await detect_cuts(db, edit["id"], threshold=cut_threshold, **_scope(account))
            if detect else []
        )
        return {
            "edit_id": edit["id"], "name": edit["name"], "duration_ms": edit["duration_ms"],
            "fps": edit["fps"], "size": [edit["width"], edit["height"]],
            "cuts": [{k: c[k] for k in ("cut_index", "timestamp_ms", "cut_gap_ms")} for c in cuts],
            "note": "Next: plan_edit to propose transitions, or add_edit_marker by hand.",
        }
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def edit_status(edit_id: int, ctx: Context = None) -> dict[str, Any]:  # type: ignore[assignment,type-arg]
    """Cuts, markers (with render status and attached sound), and exports of an edit."""
    lc = _get_lifespan_context(ctx)
    try:
        account = await resolve_cached(ctx)
        return await get_edit(lc["db"], edit_id, **_scope(account))
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def list_edits_tool(ctx: Context = None) -> dict[str, Any]:  # type: ignore[assignment,type-arg]
    """Your edits, newest first."""
    lc = _get_lifespan_context(ctx)
    try:
        account = await resolve_cached(ctx)
        return {"edits": await list_edits(lc["db"], **_scope(account))}
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def plan_edit(
    edit_id: int,
    params: dict[str, Any] | None = None,
    apply: bool = False,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Propose where generated transitions belong: cut density, largest gaps
    first, minimum spacing, buffers clamped into the gap, no overlaps.

    ``params`` keys: density_window_ms, min_candidate_spacing_ms, max_density_ms,
    buffer_before_ms, buffer_after_ms, min_cut_gap_ms, max_markers. With
    ``apply=true`` the proposals become transition markers."""
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        account = await resolve_cached(ctx)
        detail = await get_edit(db, edit_id, **_scope(account))
        plan = PlanParams.of(params)
        cuts = [
            Cut(int(c["cut_index"]), int(c["timestamp_ms"]), c["cut_gap_ms"])
            for c in detail["cuts"]
        ]
        candidates = plan_transitions(cuts, plan, duration_ms=int(detail["duration_ms"]))
        out: dict[str, Any] = {
            "edit_id": edit_id, "cuts": len(cuts), "params": dataclasses.asdict(plan),
            "candidates": [c.describe() for c in candidates],
        }
        if apply:
            created = await apply_plan(db, edit_id, candidates, **_scope(account))
            keys = ("id", "timestamp_ms", "in_point_ms", "out_point_ms")
            out["markers"] = [{k: m[k] for k in keys} for m in created]
        return out
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def add_edit_marker(
    edit_id: int,
    timestamp_ms: int,
    kind: str = "transition",
    in_point_ms: int | None = None,
    out_point_ms: int | None = None,
    prompt: str | None = None,
    note: str | None = None,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Place a marker: ``transition`` (a generated clip bridges the cut; region
    defaults to ±1.5 s) or ``vfx_treatment`` (a region is regenerated; ±2.5 s).
    Regions may not overlap."""
    lc = _get_lifespan_context(ctx)
    try:
        account = await resolve_cached(ctx)
        return await add_marker(
            lc["db"], edit_id, timestamp_ms=timestamp_ms, kind=kind, in_point_ms=in_point_ms,
            out_point_ms=out_point_ms, prompt=prompt, note=note, **_scope(account),
        )
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def move_edit_marker(
    edit_id: int,
    marker_id: int,
    timestamp_ms: int | None = None,
    in_point_ms: int | None = None,
    out_point_ms: int | None = None,
    prompt: str | None = None,
    note: str | None = None,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Move or resize a marker (a moved region drops its rendered clip)."""
    lc = _get_lifespan_context(ctx)
    try:
        account = await resolve_cached(ctx)
        return await update_marker(
            lc["db"], edit_id, marker_id, timestamp_ms=timestamp_ms, in_point_ms=in_point_ms,
            out_point_ms=out_point_ms, prompt=prompt, note=note, **_scope(account),
        )
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def remove_edit_marker(
    edit_id: int, marker_id: int, ctx: Context = None  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Delete a marker."""
    lc = _get_lifespan_context(ctx)
    try:
        account = await resolve_cached(ctx)
        await remove_marker(lc["db"], edit_id, marker_id, **_scope(account))
        return {"removed": marker_id}
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def render_edit_marker(
    edit_id: int,
    marker_id: int,
    scene: str | None = None,
    model: str = DEFAULT_MODEL,
    duration_s: float | None = None,
    aspect: str | None = None,
    seed: int | None = None,
    dry_run: bool = False,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Render a marker's clip from its boundary frames, on YOUR provider key,
    through the same routing and ledger as generate_video. The clip is fitted
    to the marker's region at export. ``dry_run`` reports what would be sent."""
    lc = _get_lifespan_context(ctx)
    try:
        account = await resolve_cached(ctx)
        return await render_marker(
            lc["db"], account, edit_id, marker_id, scene=scene, model=model,
            duration_s=duration_s, aspect=aspect, seed=seed, dry_run=dry_run,
        )
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def attach_edit_sound(
    edit_id: int,
    marker_id: int,
    asset_id: int | None = None,
    path: str | None = None,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Attach a sound effect (an asset_id from generate_sound_effect, or a file)
    to a marker; the export mixes it in at the marker's timestamp."""
    lc = _get_lifespan_context(ctx)
    try:
        account = await resolve_cached(ctx)
        return await attach_sound(
            lc["db"], edit_id, marker_id, asset_id=asset_id, path=path, **_scope(account)
        )
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def export_edit_tool(
    edit_id: int,
    out_path: str | None = None,
    timeline: bool = True,
    include_cuts: bool = False,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Assemble the edit with ffmpeg: rendered clips fitted over their regions,
    the original audio kept in sync, sound effects mixed at their markers.
    Unrendered markers show the original footage. ``timeline`` (default) also
    writes ``.otio`` and ``.edl`` sidecars beside the MP4 — open either in
    Resolve or Premiere to get the cuts, the inserted clips and a marker per
    transition; ``include_cuts`` adds every detected cut as a marker too."""
    lc = _get_lifespan_context(ctx)
    try:
        account = await resolve_cached(ctx)
        if out_path and not account.is_owner:
            out_path = None  # hosted exports stay under the server's data root
        return await export_edit(
            lc["db"], edit_id, out_path=out_path, timeline=timeline,
            include_cuts=include_cuts, **_scope(account),
        )
    except SetwallError as exc:
        return _error_response(exc)
