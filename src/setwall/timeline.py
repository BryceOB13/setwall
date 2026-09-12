"""Timeline emission: the edit as OpenTimelineIO and CMX3600 EDL.

``export_edit`` flattens an edit to one MP4 and, until now, threw the
structure away. Resolve (18.5+) and Premiere both import OpenTimelineIO
natively, and every NLE reads a CMX3600 EDL, so an ``.otio`` and an ``.edl``
beside the MP4 land the whole edit — source runs, inserted clips, a marker
per transition or treatment — in the editor with zero plugin code. That is
the cheapest editor door there is (docs/EDITOR_DOOR.md).

The OTIO document is written by hand as ``otio_json`` (plain JSON, eight
schema objects): OpenTimelineIO 0.18 ships no wheels for the Python the
container image runs, so the library is a dev/optional extra that the tests use
to round-trip what this module writes, never a server dependency.

Time is **non-drop-frame** everywhere: ``HH:MM:SS:FF`` with ``round(fps)``
frames per second. 29.97/59.94 material therefore drifts 0.1% against wall
clock over an hour; ``FCM: DROP FRAME`` and ``;`` separators are out of scope
until someone needs them (``edits.fps`` is ffprobe's ``r_frame_rate``, a
fraction for those rates anyway).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_FPS = 24.0
RECORD_START_MS = 3_600_000  # EDL record timecodes start at 01:00:00:00
MARKER_COLORS = {"transition": "CYAN", "vfx_treatment": "MAGENTA"}
CUT_COLOR = "WHITE"
DEFAULT_MARKER_COLOR = "YELLOW"


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------


def nominal_fps(fps: float | None) -> int:
    """Frames per timecode second: 23.976 → 24, 29.97 → 30 (non-drop)."""
    return max(1, round(float(fps or DEFAULT_FPS)))


def frames(ms: int, fps: float | None) -> int:
    """Milliseconds → frame count at ``fps`` (rounded to the nearest frame)."""
    return max(0, round(int(ms) * float(fps or DEFAULT_FPS) / 1000.0))


def timecode(ms: int, fps: float | None) -> str:
    """``HH:MM:SS:FF``, non-drop-frame."""
    n = nominal_fps(fps)
    total, ff = divmod(frames(ms, fps), n)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}:{ff:02d}"


def file_url(path: str | Path) -> str:
    return Path(path).expanduser().resolve().as_uri()


# ---------------------------------------------------------------------------
# OTIO (otio_json, schema objects written by hand)
# ---------------------------------------------------------------------------


def _rt(value: int, rate: float) -> dict[str, Any]:
    return {"OTIO_SCHEMA": "RationalTime.1", "value": int(value), "rate": float(rate)}


def _range(start: int, duration: int, rate: float) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "TimeRange.1",
        "start_time": _rt(start, rate),
        "duration": _rt(duration, rate),
    }


def _seg(seg: Any, field: str) -> Any:
    return seg.get(field) if isinstance(seg, dict) else getattr(seg, field)


def _clip(
    name: str, *, start: int, duration: int, rate: float, target: str,
    available: dict[str, Any] | None, metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "Clip.2",
        "name": name,
        "source_range": _range(start, duration, rate),
        "effects": [],
        "markers": [],
        "enabled": True,
        "metadata": {"setwall": metadata},
        "media_references": {
            "DEFAULT_MEDIA": {
                "OTIO_SCHEMA": "ExternalReference.1",
                "name": Path(target).name if target.startswith("file:") else "",
                "available_range": available,
                "available_image_bounds": None,
                "metadata": {},
                "target_url": target,
            }
        },
        "active_media_reference_key": "DEFAULT_MEDIA",
    }


def _gap(duration: int, rate: float) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "Gap.1",
        "name": "",
        "source_range": _range(0, duration, rate),
        "effects": [],
        "markers": [],
        "enabled": True,
        "metadata": {},
    }


def _marker(
    name: str, *, start: int, duration: int, rate: float, color: str, comment: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "Marker.2",
        "name": name,
        "marked_range": _range(start, max(1, duration), rate),  # zero-length upsets importers
        "color": color,
        "comment": comment,
        "metadata": {"setwall": metadata},
    }


def _track(name: str, kind: str, children: list[dict[str, Any]],
           markers: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "Track.1",
        "name": name,
        "source_range": None,
        "effects": [],
        "markers": markers,
        "enabled": True,
        "metadata": {},
        "children": children,
        "kind": kind,
    }


def marker_color(kind: str | None) -> str:
    return MARKER_COLORS.get(str(kind or ""), DEFAULT_MARKER_COLOR)


def build_otio(
    edit: dict[str, Any],
    segments: list[Any],
    markers: list[dict[str, Any]],
    cuts: list[dict[str, Any]] | None = None,
    *,
    include_cuts: bool = False,
    export_path: str | Path | None = None,
    sfx_durations: dict[int, float] | None = None,
) -> dict[str, Any]:
    """The edit as an OpenTimelineIO ``Timeline`` document.

    One video track: a ``Clip`` per segment from ``edit.build_segments`` —
    source runs reference the source file from ``start_ms``; inserted clips
    reference their rendered file from frame 0 for the region's length,
    exactly as ``segment_commands`` pads or trims them, so the OTIO and the
    MP4 agree frame for frame. Markers (one per ``edit_markers`` row) sit on
    the track in timeline time; cuts become one-frame white markers when
    ``include_cuts``. An audio track carries each marker's sound effect
    whose duration is known (``sfx_durations`` by marker id).
    """
    rate = float(edit.get("fps") or DEFAULT_FPS)
    source = str(edit.get("source_path") or "")
    duration_ms = int(edit.get("duration_ms") or 0)
    source_url = file_url(source) if source else ""

    children: list[dict[str, Any]] = []
    for i, seg in enumerate(segments):
        kind = str(_seg(seg, "kind"))
        start_ms, end_ms = int(_seg(seg, "start_ms")), int(_seg(seg, "end_ms"))
        length = frames(end_ms - start_ms, rate)
        if length <= 0:
            continue
        if kind == "source":
            children.append(_clip(
                f"source {i + 1:03d}", start=frames(start_ms, rate), duration=length, rate=rate,
                target=source_url, available=_range(0, frames(duration_ms, rate), rate),
                metadata={"kind": "source", "start_ms": start_ms, "end_ms": end_ms},
            ))
        else:
            clip_path = str(_seg(seg, "clip_path") or "")
            marker_id = _seg(seg, "marker_id")
            row = next((m for m in markers if marker_id is not None
                        and int(m.get("id", -1)) == int(marker_id)), {})
            children.append(_clip(
                f"setwall {row.get('kind') or 'clip'} {marker_id}", start=0, duration=length,
                rate=rate, target=file_url(clip_path) if clip_path else "", available=None,
                metadata={
                    "kind": "clip", "marker_id": marker_id, "start_ms": start_ms,
                    "end_ms": end_ms, "prompt": row.get("prompt"), "model": row.get("model"),
                    "ledger_asset_id": row.get("ledger_asset_id"), "status": row.get("status"),
                },
            ))

    track_markers: list[dict[str, Any]] = []
    for m in markers:
        in_ms, out_ms = int(m.get("in_point_ms") or 0), int(m.get("out_point_ms") or 0)
        track_markers.append(_marker(
            str(m.get("kind") or "marker"), start=frames(in_ms, rate),
            duration=frames(out_ms - in_ms, rate), rate=rate, color=marker_color(m.get("kind")),
            comment=str(m.get("prompt") or m.get("note") or ""),
            metadata={
                "marker_id": m.get("id"), "status": m.get("status"),
                "timestamp_ms": m.get("timestamp_ms"), "model": m.get("model"),
                "clip_path": m.get("clip_path"), "sfx_path": m.get("sfx_path"),
                "ledger_asset_id": m.get("ledger_asset_id"), "sfx_asset_id": m.get("sfx_asset_id"),
            },
        ))
    if include_cuts:
        for c in cuts or []:
            track_markers.append(_marker(
                f"cut {int(c.get('cut_index') or 0):03d}",
                start=frames(int(c.get("timestamp_ms") or 0), rate), duration=1, rate=rate,
                color=CUT_COLOR, comment="", metadata={"cut_gap_ms": c.get("cut_gap_ms")},
            ))

    tracks = [_track("V1", "Video", children, track_markers)]

    audio: list[dict[str, Any]] = []
    cursor = 0
    for m in sorted(markers, key=lambda r: int(r.get("timestamp_ms") or 0)):
        secs = (sfx_durations or {}).get(int(m.get("id", -1)))
        if not secs or not m.get("sfx_path"):
            continue
        at = frames(int(m.get("timestamp_ms") or 0), rate)
        length = frames(int(secs * 1000), rate)
        if at < cursor or length <= 0:
            continue  # overlapping effects cannot share one track
        if at > cursor:
            audio.append(_gap(at - cursor, rate))
        audio.append(_clip(
            f"sfx {m.get('id')}", start=0, duration=length, rate=rate,
            target=file_url(str(m["sfx_path"])), available=None,
            metadata={"kind": "sfx", "marker_id": m.get("id"),
                      "sfx_asset_id": m.get("sfx_asset_id")},
        ))
        cursor = at + length
    if audio:
        tracks.append(_track("SFX", "Audio", audio, []))

    return {
        "OTIO_SCHEMA": "Timeline.1",
        "name": str(edit.get("name") or Path(source).stem or "setwall edit"),
        "global_start_time": _rt(0, rate),
        "metadata": {"setwall": {
            "edit_id": edit.get("id"), "source_path": source, "duration_ms": duration_ms,
            "fps": rate, "width": edit.get("width"), "height": edit.get("height"),
            "board_url": edit.get("board_url"),
            "export_path": str(export_path) if export_path else None,
            "exported_at": datetime.now(UTC).isoformat(), "non_drop_frame": True,
        }},
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "source_range": None,
            "effects": [],
            "markers": [],
            "enabled": True,
            "metadata": {},
            "children": tracks,
        },
    }


def write_otio(path: str | Path, doc: dict[str, Any]) -> Path:
    import json

    out = Path(path)
    out.write_text(json.dumps(doc, indent=4))
    return out


# ---------------------------------------------------------------------------
# CMX3600 EDL
# ---------------------------------------------------------------------------


def build_edl(
    edit: dict[str, Any], segments: list[Any], markers: list[dict[str, Any]], *,
    title: str | None = None,
) -> str:
    """A CMX3600 EDL of the same segments: source events from reel ``SRC``,
    inserted clips from ``SWnnnn`` reels, ``* LOC:`` locator lines for the
    markers (what Resolve turns into timeline markers)."""
    fps = float(edit.get("fps") or DEFAULT_FPS)
    source = str(edit.get("source_path") or "")
    lines = [f"TITLE: {title or edit.get('name') or Path(source).stem or 'setwall edit'}",
             "FCM: NON-DROP FRAME", ""]
    n = 0
    rec_ms = RECORD_START_MS
    for seg in segments:
        kind = str(_seg(seg, "kind"))
        start_ms, end_ms = int(_seg(seg, "start_ms")), int(_seg(seg, "end_ms"))
        length_ms = end_ms - start_ms
        if frames(length_ms, fps) <= 0:
            continue
        n += 1
        if kind == "source":
            reel, src_in, src_out, clip_name, extra = (
                "SRC", start_ms, end_ms, Path(source).name, None,
            )
        else:
            marker_id = int(_seg(seg, "marker_id") or 0)
            row = next((m for m in markers if int(m.get("id", -1)) == marker_id), {})
            reel = f"SW{marker_id:04d}"
            src_in, src_out = 0, length_ms
            clip_name = Path(str(_seg(seg, "clip_path") or "")).name
            extra = f"* SETWALL MARKER {marker_id} {row.get('kind') or 'clip'}: " \
                    f"{str(row.get('prompt') or '').strip()}"
        lines.append(
            f"{n:03d}  {reel:<8} V     C        "
            f"{timecode(src_in, fps)} {timecode(src_out, fps)} "
            f"{timecode(rec_ms, fps)} {timecode(rec_ms + length_ms, fps)}"
        )
        lines.append(f"* FROM CLIP NAME: {clip_name}")
        if extra:
            lines.append(extra)
        rec_ms += length_ms
    for m in sorted(markers, key=lambda r: int(r.get("in_point_ms") or 0)):
        at = RECORD_START_MS + int(m.get("in_point_ms") or 0)
        lines.append(
            f"* LOC: {timecode(at, fps)} {marker_color(m.get('kind'))} "
            f"{m.get('kind') or 'marker'} {m.get('id')}"
        )
    return "\n".join(lines) + "\n"


def write_edl(path: str | Path, text: str) -> Path:
    out = Path(path)
    out.write_text(text)
    return out
