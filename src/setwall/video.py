"""Putting video into the same vector space as the images, via keyframes.

The store holds 1536-dimensional vectors. A video is not a vector, and the
temptation is to invent a new index for it. Do not: **a video is N more rows in
the same matrix**, tagged with a parent id. The same brute-force scan, the same
content-hash dedup, the same MMR — nothing downstream learns that video exists.

Three decisions carry the design.

**Never pool a video into one vector.** A thirty-second clip contains several
distinct looks, and averaging them lands between the shots where nothing lives.
That is precisely the failure measured on multi-facet prompts, where one
averaged query vector scored 0.386 while its best facet scored 0.556. Averaging
kills retrieval in both directions — across a prompt's demands and across a
clip's shots — and the fix is the same both times: keep them separate and take
the max.

**Sample by shot, not by clock.** Uniform sampling over-covers a long static
take and under-covers a fast-cut sequence, so a montage gets one frame while a
locked-off interview gets thirty. Cuts are where the *look* changes, which is
the only thing retrieval cares about.

**One video is one candidate, not N.** A clip contributing twenty keyframes to a
board of twenty images would take half the top-K on its own. Rank on a video's
best keyframe, then let the video occupy a single slot. Otherwise the first
video ingested floods every selection.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .exceptions import SetwallError

logger = logging.getLogger(__name__)

# ffmpeg's scene score is a 0-1 frame-difference measure. 0.3 is the widely used
# starting point: low enough to catch a soft dissolve, high enough that camera
# motion inside one take does not register as a cut.
SCENE_THRESHOLD = 0.30

# Even a single unbroken take changes light and framing over time, so a long
# shot earns extra samples. One frame every few seconds is enough to notice a
# sunset; more is paying Cohere to embed the same wall repeatedly.
LONG_SHOT_INTERVAL_S = 4.0

# Ceiling per video. At roughly $0.0008 an embedding this is pennies, but the
# real cost is dilution: a 200-keyframe video would dominate any board it sits in.
MAX_KEYFRAMES = 24


@dataclass(frozen=True, slots=True)
class Keyframe:
    """One sampled frame, and where it came from."""

    path: Path
    timestamp_s: float
    shot_index: int
    is_shot_start: bool

    def describe(self) -> dict[str, object]:
        return {
            "timestamp_s": round(self.timestamp_s, 3),
            "shot": self.shot_index,
            "shot_start": self.is_shot_start,
            "path": str(self.path),
        }


@dataclass(slots=True)
class VideoAnalysis:
    """What one video yielded."""

    source: Path
    duration_s: float
    shot_boundaries: list[float] = field(default_factory=list)
    keyframes: list[Keyframe] = field(default_factory=list)

    @property
    def shot_count(self) -> int:
        return len(self.shot_boundaries) + 1

    def describe(self) -> dict[str, object]:
        return {
            "source": self.source.name,
            "duration_s": round(self.duration_s, 2),
            "shots": self.shot_count,
            "keyframes": len(self.keyframes),
            "embed_cost_usd": round(len(self.keyframes) * 0.00081, 4),
        }


def _tool(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise SetwallError(
            f"{name} not found. Install ffmpeg: brew install ffmpeg (macOS) / "
            f"apt-get install ffmpeg (Debian/Ubuntu containers)."
        )
    return found


async def _run(args: list[str]) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    out, err = await proc.communicate()
    return proc.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace")


async def probe_duration(path: Path) -> float:
    """Seconds of video.

    Raises:
        SetwallError: If the file cannot be read as video.
    """
    if not path.is_file():
        raise SetwallError(f"Cannot read video: {path}")
    code, out, err = await _run([
        _tool("ffprobe"), "-v", "error", "-show_entries", "format=duration",
        # resolve() makes the path absolute so a name starting with '-' can
        # never be parsed as an ffprobe option (args are exec'd as a list, so
        # this is flag injection, not shell injection — but still injection).
        "-of", "json", str(Path(path).resolve()),
    ])
    if code != 0:
        raise SetwallError(f"Cannot read {path.name} as video: {err[-300:]}")
    try:
        return float(json.loads(out)["format"]["duration"])
    except (KeyError, ValueError) as exc:
        raise SetwallError(f"{path.name} reports no duration") from exc


async def detect_shots(path: Path, *, threshold: float = SCENE_THRESHOLD) -> list[float]:
    """Timestamps where the picture changes enough to be a cut.

    Returns:
        Boundary times in seconds, ascending. An unbroken take returns ``[]``,
        which is a shot count of one rather than zero.
    """
    code, _, err = await _run([
        _tool("ffmpeg"), "-i", str(path),
        "-filter_complex", f"select='gt(scene,{threshold})',metadata=print",
        "-an", "-f", "null", "-",
    ])
    if code != 0:
        raise SetwallError(f"Shot detection failed on {path.name}: {err[-300:]}")

    times: list[float] = []
    for line in err.splitlines():
        marker = "pts_time:"
        if marker in line:
            try:
                times.append(float(line.split(marker, 1)[1].split()[0]))
            except (IndexError, ValueError):
                continue
    return sorted(set(times))


def plan_samples(
    duration_s: float,
    boundaries: list[float],
    *,
    interval_s: float = LONG_SHOT_INTERVAL_S,
    max_frames: int = MAX_KEYFRAMES,
) -> list[tuple[float, int, bool]]:
    """Decide which timestamps to sample, given where the cuts are.

    Every shot contributes its opening frame — that is where the look changes.
    Shots longer than ``interval_s`` contribute extra samples, because a single
    take still drifts through light and framing. When the plan exceeds
    ``max_frames`` the extras are dropped before any shot start, since losing a
    whole shot is worse than losing a second look at one.

    Returns:
        ``(timestamp, shot_index, is_shot_start)``, ascending.
    """
    if duration_s <= 0:
        return []

    starts = [0.0, *boundaries]
    ends = [*boundaries, duration_s]
    plan: list[tuple[float, int, bool]] = []

    for index, (start, end) in enumerate(zip(starts, ends, strict=True)):
        # Nudge past the cut: the exact boundary frame is often a dissolve.
        plan.append((min(start + 0.05, max(end - 0.01, start)), index, True))
        span = end - start
        if span > interval_s:
            extra = int(span // interval_s)
            for step in range(1, extra + 1):
                offset = start + step * interval_s
                if offset < end - 0.05:
                    plan.append((offset, index, False))

    if len(plan) > max_frames:
        shot_starts = [p for p in plan if p[2]][:max_frames]
        room = max_frames - len(shot_starts)
        extras = [p for p in plan if not p[2]][:room]
        plan = shot_starts + extras
        logger.info(
            "Trimmed keyframe plan to %d (kept every shot start it could)", len(plan)
        )
    return sorted(plan)


async def extract_keyframes(
    path: str | Path,
    out_dir: str | Path,
    *,
    threshold: float = SCENE_THRESHOLD,
    max_frames: int = MAX_KEYFRAMES,
) -> VideoAnalysis:
    """Analyse a video and write its keyframes as images.

    The frames land as ordinary JPEGs, which is the point: from here they are
    indistinguishable from board pins to every downstream stage — the same
    downloader, the same content hash, the same embedder, the same ranker.

    Raises:
        SetwallError: If the file is missing or not readable as video.
    """
    src = Path(path)
    if not src.is_file():
        raise SetwallError(f"No video at {src}")
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    duration = await probe_duration(src)
    boundaries = await detect_shots(src, threshold=threshold)
    plan = plan_samples(duration, boundaries, max_frames=max_frames)

    analysis = VideoAnalysis(source=src, duration_s=duration, shot_boundaries=boundaries)
    for timestamp, shot, is_start in plan:
        frame_path = dest / f"{src.stem}_t{timestamp:08.3f}.jpg"
        code, _, err = await _run([
            _tool("ffmpeg"), "-y", "-ss", f"{timestamp:.3f}", "-i", str(src),
            "-frames:v", "1", "-q:v", "3", str(frame_path),
        ])
        if code != 0 or not frame_path.is_file():
            logger.warning("Could not sample %s at %.2fs: %s", src.name, timestamp, err[-160:])
            continue
        analysis.keyframes.append(
            Keyframe(path=frame_path, timestamp_s=timestamp, shot_index=shot,
                     is_shot_start=is_start)
        )

    logger.info(
        "%s: %.1fs, %d shot(s), %d keyframe(s)",
        src.name, duration, analysis.shot_count, len(analysis.keyframes),
    )
    return analysis


async def pick_edit_frame(
    path: str | Path, out_dir: str | Path, *, prefer_shot: int | None = None
) -> Keyframe:
    """The frame to hand an image model when editing this clip's world.

    Vendor guidance for keyframe-driven video editing is to choose the frame
    that shows the most of whatever is being changed — the widest shot for a
    background swap — rather than the first frame. The opening frame is a poor
    default twice over: it is often the least representative part of a clip, and
    at least one model auto-adjusts exposure across the first half-second, so it
    is also the worst-graded frame available.

    Without pixel analysis the best available proxy is the **longest shot**: the
    take the edit will be visible in for the greatest share of the runtime.

    Args:
        prefer_shot: Override the choice with a specific shot index.

    Raises:
        SetwallError: If no frame could be sampled.
    """
    analysis = await extract_keyframes(path, out_dir)
    if not analysis.keyframes:
        raise SetwallError(f"No keyframe could be sampled from {path}")

    if prefer_shot is not None:
        for frame in analysis.keyframes:
            if frame.shot_index == prefer_shot and frame.is_shot_start:
                return frame

    starts = [0.0, *analysis.shot_boundaries]
    ends = [*analysis.shot_boundaries, analysis.duration_s]
    spans = [end - start for start, end in zip(starts, ends, strict=True)]
    longest = spans.index(max(spans)) if spans else 0

    for frame in analysis.keyframes:
        if frame.shot_index == longest and frame.is_shot_start:
            return frame
    return analysis.keyframes[0]


# ── Plate validation ──────────────────────────────────────────────────────
#
# Every video-editing model publishes hard input limits, and every workflow in
# the field discovers them by submitting and failing. Runway's Edit Studio is
# the most explicit: 2-30s, 480p-1080p, 24-30fps, conventional aspect, and
# **10 cuts maximum — an eleventh returns an error**. SwitchX takes 240 frames,
# about 8s at 30fps. The ComfyUI graphs batch at 81.
#
# All of it is checkable locally, in under a second, before a cent is spent.
# The cut limit is the interesting one: nothing else in the ecosystem counts a
# plate's shot changes ahead of submission, and `detect_shots` already does.


@dataclass(frozen=True, slots=True)
class PlateVerdict:
    """Whether a source video can be sent to a model, and what to do if not."""

    ok: bool
    duration_s: float
    cuts: int
    problems: tuple[str, ...] = ()
    remedies: tuple[str, ...] = ()

    def describe(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "duration_s": round(self.duration_s, 2),
            "cuts": self.cuts,
            "problems": list(self.problems),
            "remedies": list(self.remedies),
        }


async def validate_plate(
    path: str | Path,
    *,
    max_seconds: float | None = None,
    min_seconds: float = 2.0,
    max_cuts: int | None = None,
    threshold: float = SCENE_THRESHOLD,
) -> PlateVerdict:
    """Check footage against a model's input limits before submitting it.

    Args:
        path: The source video.
        max_seconds: Provider ceiling, from the model profile.
        min_seconds: Provider floor. Two seconds is the common one.
        max_cuts: Shot-change ceiling. Runway errors above ten.
        threshold: Scene-detection sensitivity.

    Returns:
        A verdict naming every problem at once, with a concrete remedy for
        each. Reporting one problem at a time turns a single check into three
        round trips through a paid API.

    Raises:
        SetwallError: If the file cannot be read as video at all.
    """
    src = Path(path)
    duration = await probe_duration(src)
    boundaries = await detect_shots(src, threshold=threshold)
    cuts = len(boundaries)

    problems: list[str] = []
    remedies: list[str] = []

    if duration < min_seconds:
        problems.append(f"{duration:.1f}s is under the {min_seconds:g}s minimum")
        remedies.append("Use a longer take, or slow the clip in post before submitting.")
    if max_seconds is not None and duration > max_seconds:
        problems.append(f"{duration:.1f}s exceeds the {max_seconds:g}s ceiling")
        remedies.append(
            f"Trim to {max_seconds:g}s — scripts/comparison_reel.py prep does this, "
            f"and cutting on a shot boundary keeps the edit clean."
        )
    if max_cuts is not None and cuts > max_cuts:
        problems.append(f"{cuts} cuts exceeds the {max_cuts} the model accepts")
        remedies.append(
            "Split the plate at its shot boundaries and edit each shot separately; "
            "the boundaries are already detected, so the split is free."
        )

    verdict = PlateVerdict(
        ok=not problems, duration_s=duration, cuts=cuts,
        problems=tuple(problems), remedies=tuple(remedies),
    )
    if problems:
        logger.warning("%s is not submittable: %s", src.name, "; ".join(problems))
    return verdict
