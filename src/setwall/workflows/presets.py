"""Built-in workflow presets.

Each preset is an async function ``(ctx, *, board_url, **inputs) -> dict``.
They read board DNA from the DB, compose Nano Banana prompts, generate
images, optionally hand off to Runway/Kling for animation, and persist
every artifact through ``ctx.assets``.
"""

from __future__ import annotations

import json
import logging
import os
from typing import TYPE_CHECKING, Any

from ..database import (
    get_board_analysis as db_get_board_analysis,
)
from ..database import (
    get_board_by_url,
    get_pins_by_board,
)
from ..exceptions import WorkflowError
from ..formatters import FORMATTERS
from ..models import AssetKind, BoardAnalysis
from ..storage import resolve_cached_image

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

logger = logging.getLogger(__name__)


# ─── Helpers ───


async def _require_board_analysis(ctx: Any, board_url: str) -> BoardAnalysis:
    if not board_url:
        raise WorkflowError("This preset requires board_url.")
    board = await get_board_by_url(ctx.db, board_url)
    if board is None:
        raise WorkflowError(
            f"Board not found in DB: {board_url}. Run analyze_board first."
        )
    row = await db_get_board_analysis(ctx.db, board["id"])
    if row is None:
        raise WorkflowError(
            f"Board has not been analyzed: {board_url}. Run analyze_board first."
        )
    return BoardAnalysis.model_validate_json(row["analysis_json"])


def _nano_prompt(
    analysis: BoardAnalysis,
    subject: str | None,
    extra_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    formatter = FORMATTERS["nano_banana"]
    options: dict[str, Any] = {"subject": subject} if subject else {}
    if extra_options:
        options.update(extra_options)
    return formatter.format(analysis, options)


# ─── Preset: environment_from_board ───


async def environment_from_board(
    ctx: Any,
    *,
    board_url: str,
    setting: str,
    aspect_ratio: str = "16:9",
    seed: int | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Pinterest board → empty environment plate (no people)."""
    analysis = await _require_board_analysis(ctx, board_url)

    async with ctx.step("build_prompt") as step:
        bundle = _nano_prompt(
            analysis,
            subject=f"{setting}, empty scene, establishing shot, no people",
            extra_options={"aspect_ratio": aspect_ratio, "seed": seed},
        )
        step.output = {"prompt": bundle["prompt"][:400]}

    async with ctx.step("nano_banana_generate") as step:
        result = await ctx.nano_banana.generate(
            prompt=bundle["prompt"],
            negative_prompt=bundle.get("negative_prompt"),
            aspect_ratio=aspect_ratio,
            seed=seed,
        )
        step.output = {"bytes": len(result.image_bytes)}

    async with ctx.step("persist_environment_asset") as step:
        asset_id = await ctx.assets.save_image(
            result.image_bytes,
            kind=AssetKind.ENVIRONMENT.value,
            mime_type=result.mime_type,
            source_model=result.model,
            prompt=result.prompt,
            board_id=ctx.board_id,
            workflow_run_id=ctx.workflow_run_id,
            metadata_json=json.dumps({"setting": setting, "aspect_ratio": aspect_ratio}),
        )
        ctx.record_asset(asset_id)
        step.output = {"asset_id": asset_id}

    return {"environment_asset_id": ctx.asset_ids[-1]}


# ─── Preset: shot_from_board ───


async def shot_from_board(
    ctx: Any,
    *,
    board_url: str,
    setting: str,
    action: str,
    video_model: str = "runway",
    aspect_ratio: str = "16:9",
    duration: int = 5,
    seed: int | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Board → composed still (Nano Banana) → animated shot (Runway or Kling)."""
    analysis = await _require_board_analysis(ctx, board_url)

    composed_subject = f"{setting}. {action}."

    async with ctx.step("compose_still") as step:
        bundle = _nano_prompt(
            analysis, composed_subject,
            extra_options={"aspect_ratio": aspect_ratio, "seed": seed},
        )
        result = await ctx.nano_banana.generate(
            prompt=bundle["prompt"],
            negative_prompt=bundle.get("negative_prompt"),
            aspect_ratio=aspect_ratio,
            seed=seed,
        )
        still_asset_id = await ctx.assets.save_image(
            result.image_bytes,
            kind=AssetKind.SHOT_STILL.value,
            mime_type=result.mime_type,
            source_model=result.model,
            prompt=result.prompt,
            board_id=ctx.board_id,
            workflow_run_id=ctx.workflow_run_id,
            metadata_json=json.dumps({"setting": setting, "action": action}),
        )
        ctx.record_asset(still_asset_id)
        step.output = {"still_asset_id": still_asset_id}

    motion_prompt = (
        f"{action}. Cinematic camera move. Mood: {analysis.primary_mood}. "
        f"Style: {analysis.primary_style}."
    )

    async with ctx.step(f"animate::{video_model}") as step:
        from ..database import get_asset

        still = await get_asset(ctx.db, still_asset_id)
        still_path = still["local_path"] if still else None
        if not still_path:
            raise WorkflowError("Still asset missing from DB.")

        if video_model == "runway":
            ratio = "1280:720" if aspect_ratio in ("16:9", "1920:1080") else aspect_ratio
            job = await ctx.runway.image_to_video(
                prompt_image=still_path,
                prompt_text=motion_prompt,
                ratio=ratio,
                duration=duration,
                seed=seed,
            )
            source_model = f"runway/{job.model}"
        elif video_model == "kling":
            job = await ctx.kling.image_to_video(
                prompt=motion_prompt,
                image=still_path,
                duration=duration,
            )
            source_model = f"kling/{job.model}"
        else:
            raise WorkflowError(
                f"Unsupported video_model: {video_model}. Use 'runway' or 'kling'."
            )

        if not job.video_url:
            raise WorkflowError(f"{video_model} returned no video URL.")

        video_asset_id = await ctx.assets.save_video(
            job.video_url,
            kind=AssetKind.SHOT_VIDEO.value,
            duration_seconds=job.duration_seconds or float(duration),
            source_model=source_model,
            prompt=motion_prompt,
            board_id=ctx.board_id,
            parent_asset_id=still_asset_id,
            workflow_run_id=ctx.workflow_run_id,
            metadata_json=json.dumps({
                "task_id": job.task_id,
                "aspect_ratio": aspect_ratio,
                "video_model": video_model,
            }),
        )
        ctx.record_asset(video_asset_id)
        step.output = {
            "video_asset_id": video_asset_id,
            "task_id": job.task_id,
            "video_url": job.video_url,
        }

    return {
        "still_asset_id": ctx.asset_ids[-2],
        "video_asset_id": ctx.asset_ids[-1],
        "video_url": job.video_url,
    }


# ─── Preset: scene_pack ───


async def scene_pack(
    ctx: Any,
    *,
    board_url: str,
    shots: list[dict[str, Any]],
    video_model: str = "runway",
    aspect_ratio: str = "16:9",
    duration: int = 5,
    **_: Any,
) -> dict[str, Any]:
    """Generate N shots that share one board's palette and mood.

    Each entry in ``shots`` is ``{"setting": str, "action": str, "seed": int?}``.
    """
    if not shots:
        raise WorkflowError("scene_pack requires at least one shot definition.")
    max_shots = int(os.environ.get("SETWALL_MAX_SHOTS_PER_PACK", "12"))
    if len(shots) > max_shots:
        raise WorkflowError(
            f"scene_pack caps at {max_shots} shots per run ({len(shots)} requested) "
            f"— every shot is a paid still plus a paid render, so the ceiling is a "
            f"spend guard, not a technical limit. Split the list across runs."
        )

    results: list[dict[str, Any]] = []
    for i, shot in enumerate(shots):
        async with ctx.step(f"shot::{i}::{shot.get('setting', 'untitled')[:40]}"):
            sub_result = await shot_from_board(
                ctx,
                board_url=board_url,
                setting=shot["setting"],
                action=shot["action"],
                video_model=video_model,
                aspect_ratio=aspect_ratio,
                duration=duration,
                seed=shot.get("seed"),
            )
            results.append({"index": i, **sub_result})

    return {"shots": results, "count": len(results)}


# ─── Registry ───


# ─── Preset: board_to_visual_direct (no text middle step) ───


_DEFAULT_FUSION_INSTRUCTION = (
    "Synthesize a single new image that visually fuses the qualities of these "
    "reference images: their palette, lighting, mood, textures, composition, "
    "and atmosphere. Do not copy any one reference — create a new scene that "
    "feels like it belongs to the same world."
)


async def board_to_visual_direct(
    ctx: Any,
    *,
    board_url: str,
    instruction: str | None = None,
    query: str | None = None,
    aspect_ratio: str = "16:9",
    num_pins: int = 6,
    seed: int | None = None,
    animate: bool = False,
    video_model: str = "runway",
    duration: int = 5,
    **_: Any,
) -> dict[str, Any]:
    """Pinterest board → image, with the pins themselves as the only visual input.

    No text-level description of the board is generated; pin images go straight
    into Nano Banana as references. Optionally filter pins by ``query`` and
    optionally animate the result.
    """
    if not board_url:
        raise WorkflowError("board_to_visual_direct requires board_url.")
    board = await get_board_by_url(ctx.db, board_url)
    if board is None:
        raise WorkflowError(f"Board not found: {board_url}. Run scrape_board first.")
    pins = await get_pins_by_board(ctx.db, board["id"])
    pins_with_images = [p for p in pins if p.get("local_image_path")]
    if not pins_with_images:
        raise WorkflowError(f"Board has no cached pin images: {board_url}")

    if query:
        from ..database import search_pin_analyses
        from ..matching import rank_pins_by_query

        analysis_rows = await search_pin_analyses(ctx.db, "", board_url=None)
        by_url = {r["pin_url"]: r for r in analysis_rows}
        enriched = [
            {**p, "analysis_json": by_url[p["pin_url"]]["analysis_json"]}
            for p in pins_with_images if p["pin_url"] in by_url
        ]
        selected = (
            rank_pins_by_query(enriched, query, limit=num_pins) or pins_with_images[:num_pins]
        )
    else:
        selected = pins_with_images[: max(1, min(num_pins, 16))]
    reference_paths = [resolve_cached_image(p["local_image_path"]) for p in selected]
    directive = instruction or _DEFAULT_FUSION_INSTRUCTION

    async with ctx.step("nano_banana_fuse") as step:
        result = await ctx.nano_banana.generate(
            prompt=directive,
            reference_images=reference_paths,
            aspect_ratio=aspect_ratio,
            seed=seed,
        )
        step.output = {
            "model": result.model,
            "bytes": len(result.image_bytes),
            "reference_pin_count": len(reference_paths),
        }

    async with ctx.step("persist_visual") as step:
        asset_id = await ctx.assets.save_image(
            result.image_bytes,
            kind=AssetKind.SHOT_STILL.value,
            mime_type=result.mime_type,
            source_model=result.model,
            prompt=directive,
            board_id=ctx.board_id,
            workflow_run_id=ctx.workflow_run_id,
            metadata_json=json.dumps({
                "mode": "image_only_fusion",
                "reference_pin_urls": [p["pin_url"] for p in selected],
                "aspect_ratio": aspect_ratio,
            }),
        )
        ctx.record_asset(asset_id)
        step.output = {"asset_id": asset_id}

    out: dict[str, Any] = {
        "still_asset_id": asset_id,
        "reference_pin_count": len(reference_paths),
        "reference_pin_urls": [p["pin_url"] for p in selected],
        "instruction": directive,
    }

    if animate:
        async with ctx.step(f"animate::{video_model}") as step:
            from ..database import get_asset

            still = await get_asset(ctx.db, asset_id)
            still_path = still["local_path"] if still else None
            motion = directive
            if video_model == "runway":
                ratio = "1280:720" if aspect_ratio in ("16:9", "1920:1080") else aspect_ratio
                job = await ctx.runway.image_to_video(
                    prompt_image=still_path, prompt_text=motion,
                    ratio=ratio, duration=duration, seed=seed,
                )
                source_model = f"runway/{job.model}"
            elif video_model == "kling":
                job = await ctx.kling.image_to_video(
                    prompt=motion, image=still_path, duration=duration,
                )
                source_model = f"kling/{job.model}"
            else:
                raise WorkflowError(f"Unsupported video_model: {video_model}")
            if not job.video_url:
                raise WorkflowError(f"{video_model} returned no video URL.")
            video_asset_id = await ctx.assets.save_video(
                job.video_url,
                kind=AssetKind.SHOT_VIDEO.value,
                duration_seconds=job.duration_seconds or float(duration),
                source_model=source_model,
                prompt=motion,
                board_id=ctx.board_id,
                parent_asset_id=asset_id,
                workflow_run_id=ctx.workflow_run_id,
                metadata_json=json.dumps({"task_id": job.task_id, "mode": "image_only_fusion"}),
            )
            ctx.record_asset(video_asset_id)
            out["video_asset_id"] = video_asset_id
            out["video_url"] = job.video_url
            step.output = {"video_asset_id": video_asset_id, "task_id": job.task_id}

    return out


PRESETS: dict[str, Callable[..., Awaitable[dict[str, Any]]]] = {
    "environment_from_board": environment_from_board,
    "shot_from_board": shot_from_board,
    "scene_pack": scene_pack,
    "board_to_visual_direct": board_to_visual_direct,
}


def available_presets() -> list[dict[str, Any]]:
    """Describe all registered presets with required arguments."""
    return [
        {
            "name": "environment_from_board",
            "description": "Pinterest board → empty environment plate (no people).",
            "required": ["board_url", "setting"],
            "optional": ["aspect_ratio", "seed"],
        },
        {
            "name": "shot_from_board",
            "description": "Board → composed still → animated video shot (Runway or Kling).",
            "required": ["board_url", "setting", "action"],
            "optional": ["video_model", "aspect_ratio", "duration", "seed"],
        },
        {
            "name": "scene_pack",
            "description": "Batch: N shots sharing one board's palette and mood.",
            "required": ["board_url", "shots"],
            "optional": ["video_model", "aspect_ratio", "duration"],
        },
        {
            "name": "board_to_visual_direct",
            "description": (
                "Board → image with NO text middle step. Pin images go straight "
                "into Nano Banana as references; only a minimal fusion directive "
                "is included. Optionally filter pins via 'query' and animate."
            ),
            "required": ["board_url"],
            "optional": [
                "instruction", "query", "aspect_ratio", "num_pins", "seed",
                "animate", "video_model", "duration",
            ],
        },
    ]
