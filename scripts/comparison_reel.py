#!/usr/bin/env python3
"""Build the before/after reel that shows a board changing a shot.

Two jobs, neither of which the MCP server should own, because both are ffmpeg
and neither touches a provider.

``prep`` takes a camera original and cuts a plate small enough to send inline.
Runway accepts an https URL or a data URI capped at 5MB, and raw footage is
routinely a hundred times that — this is the step that is otherwise a surprise
at submit time.

``stack`` composites the result above the original, which is the format that
actually proves the claim: identical motion, different world. A viewer reads it
in two seconds without narration.

    python scripts/comparison_reel.py prep  plate.mov --seconds 6
    # ... generate_video(..., source_video="plate.prepped.mp4") ...
    python scripts/comparison_reel.py stack plate.prepped.mp4 restyled.mp4

One plate against several boards (same seed, same motion) isolates the board
as the only variable. Pass several results to ``stack`` to build that.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

# Runway's inline ceiling. Aim under it rather than at it — base64 inflates
# bytes by about a third, so a 5MB file is ~6.7MB on the wire.
INLINE_CEILING_BYTES = 5 * 1024 * 1024
TARGET_BYTES = int(INLINE_CEILING_BYTES * 0.62)


def _ffmpeg() -> str:
    """Locate ffmpeg, or explain how to get it."""
    found = shutil.which("ffmpeg")
    if not found:
        sys.exit("ffmpeg not found. Install it with: brew install ffmpeg")
    return found


def _run(args: list[str]) -> None:
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"ffmpeg failed:\n{result.stderr[-1500:]}")


def prep(source: Path, seconds: float, start: float, height: int) -> Path:
    """Cut and downscale a plate to fit inline, then report what it cost.

    Bitrate is derived from the duration rather than fixed, so a 4-second clip
    keeps more quality than a 10-second one instead of both landing at the same
    size by luck.
    """
    out = source.with_suffix(".prepped.mp4")
    # Leave ~128kbps for audio headroom even though we drop it; the muxer and
    # keyframes take more than the arithmetic suggests.
    bitrate_k = max(400, int((TARGET_BYTES * 8) / seconds / 1000) - 128)
    _run([
        _ffmpeg(), "-y",
        "-ss", str(start), "-i", str(source), "-t", str(seconds),
        "-vf", f"scale=-2:{height}",
        "-c:v", "libx264", "-b:v", f"{bitrate_k}k", "-maxrate", f"{bitrate_k}k",
        "-bufsize", f"{bitrate_k * 2}k", "-preset", "slow", "-pix_fmt", "yuv420p",
        "-an", str(out),
    ])
    size = out.stat().st_size
    verdict = "fits inline" if size < INLINE_CEILING_BYTES else "STILL TOO BIG — host it or cut shorter"
    print(f"{out}  {size / 1_048_576:.2f}MB  ({verdict})")
    return out


def stack(original: Path, results: list[Path], out: Path, width: int) -> Path:
    """Composite results above the original in one column.

    The original sits at the bottom because that is the reference the eye
    returns to, and the generated frames read as what changed.
    """
    inputs: list[str] = []
    for path in [*results, original]:
        inputs += ["-i", str(path)]

    n = len(results) + 1
    scales = "".join(f"[{i}:v]scale={width}:-2,setsar=1[v{i}];" for i in range(n))
    chain = "".join(f"[v{i}]" for i in range(n))
    _run([
        _ffmpeg(), "-y", *inputs,
        "-filter_complex", f"{scales}{chain}vstack=inputs={n}[out]",
        "-map", "[out]", "-c:v", "libx264", "-crf", "18", "-preset", "slow",
        "-pix_fmt", "yuv420p", str(out),
    ])
    print(f"{out}  {out.stat().st_size / 1_048_576:.2f}MB  ({n} panels)")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prep", help="cut a plate small enough to send inline")
    p.add_argument("source", type=Path)
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--start", type=float, default=0.0, help="seek before cutting")
    p.add_argument("--height", type=int, default=720)

    s = sub.add_parser("stack", help="composite results above the original")
    s.add_argument("original", type=Path)
    s.add_argument("results", type=Path, nargs="+", help="one panel each, top to bottom")
    s.add_argument("--out", type=Path, default=Path("comparison.mp4"))
    s.add_argument("--width", type=int, default=1080)

    args = parser.parse_args()
    for path in [args.source] if args.command == "prep" else [args.original, *args.results]:
        if not path.is_file():
            sys.exit(f"No file at {path}")

    if args.command == "prep":
        prep(args.source, args.seconds, args.start, args.height)
    else:
        stack(args.original, args.results, args.out, args.width)


if __name__ == "__main__":
    main()
