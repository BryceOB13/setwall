"""Workflow runner: executes a named preset step-by-step and records results.

Each preset is an async callable ``(ctx, **inputs) -> dict``. The orchestrator
wraps it with database bookkeeping (``workflow_runs`` row, step timing, asset
ID collection) so every run is reproducible and queryable after the fact.
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from ..database import (
    create_workflow_run,
    get_board_by_url,
    update_workflow_run,
)
from ..exceptions import WorkflowError
from ..generation import AssetStore, KlingClient, NanoBananaClient, RunwayClient
from ..models import WorkflowStatus, WorkflowStep

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import aiosqlite

logger = logging.getLogger(__name__)


@dataclass
class WorkflowContext:
    """Shared resources available to every preset during a run."""

    db: aiosqlite.Connection
    anthropic_client: Any
    nano_banana: NanoBananaClient
    runway: RunwayClient
    kling: KlingClient
    assets: AssetStore
    workflow_run_id: int
    board_id: int | None
    steps: list[WorkflowStep] = field(default_factory=list)
    asset_ids: list[int] = field(default_factory=list)

    @asynccontextmanager
    async def step(self, name: str) -> AsyncIterator[WorkflowStep]:
        """Async context manager that records a single workflow step."""
        step = WorkflowStep(
            name=name,
            status=WorkflowStatus.RUNNING,
            started_at=datetime.now(UTC),
        )
        self.steps.append(step)
        logger.info("workflow step start: %s", name)
        try:
            yield step
            step.status = WorkflowStatus.SUCCESS
        except Exception as exc:
            step.status = WorkflowStatus.FAILED
            step.error = f"{type(exc).__name__}: {exc}"
            logger.exception("workflow step failed: %s", name)
            raise
        finally:
            step.finished_at = datetime.now(UTC)
            await self._persist()
            logger.info("workflow step end: %s status=%s", name, step.status.value)

    async def _persist(self) -> None:
        await update_workflow_run(
            self.db,
            self.workflow_run_id,
            steps_json=json.dumps([s.model_dump(mode="json") for s in self.steps]),
            asset_ids_json=json.dumps(self.asset_ids),
        )

    def record_asset(self, asset_id: int) -> None:
        self.asset_ids.append(asset_id)


async def run_preset(
    preset_name: str,
    *,
    db: aiosqlite.Connection,
    anthropic_client: Any,
    board_url: str | None,
    inputs: dict[str, Any],
) -> dict[str, Any]:
    """Run a named workflow preset start-to-finish.

    Returns:
        Dict with ``workflow_run_id``, ``status``, ``asset_ids``, and
        per-preset ``result`` fields. On partial failure, ``error`` is set
        but already-completed steps remain in the DB.
    """
    from .presets import PRESETS

    if preset_name not in PRESETS:
        raise WorkflowError(
            f"Unknown preset: {preset_name}. Available: {sorted(PRESETS)}"
        )
    preset_fn = PRESETS[preset_name]

    board_id: int | None = None
    if board_url:
        board = await get_board_by_url(db, board_url)
        if board:
            board_id = board["id"]

    started_at = datetime.now(UTC)
    workflow_run_id = await create_workflow_run(
        db,
        preset=preset_name,
        inputs_json=json.dumps(inputs, default=str),
        board_id=board_id,
        started_at=started_at.isoformat(),
    )

    ctx = WorkflowContext(
        db=db,
        anthropic_client=anthropic_client,
        nano_banana=NanoBananaClient(),
        runway=RunwayClient(),
        kling=KlingClient(),
        assets=AssetStore(db),
        workflow_run_id=workflow_run_id,
        board_id=board_id,
    )

    result: dict[str, Any] = {}
    final_status = WorkflowStatus.SUCCESS
    error: str | None = None
    try:
        result = await preset_fn(ctx, board_url=board_url, **inputs)
    except WorkflowError as exc:
        final_status = WorkflowStatus.FAILED
        error = f"WorkflowError: {exc}"
    except Exception as exc:
        final_status = WorkflowStatus.FAILED if not ctx.asset_ids else WorkflowStatus.PARTIAL
        error = f"{type(exc).__name__}: {exc}"
        logger.exception("workflow preset %s crashed", preset_name)

    finished_at = datetime.now(UTC)
    await update_workflow_run(
        db,
        workflow_run_id,
        status=final_status.value,
        steps_json=json.dumps([s.model_dump(mode="json") for s in ctx.steps]),
        asset_ids_json=json.dumps(ctx.asset_ids),
        error=error,
        finished_at=finished_at.isoformat(),
    )

    return {
        "workflow_run_id": workflow_run_id,
        "preset": preset_name,
        "status": final_status.value,
        "asset_ids": ctx.asset_ids,
        "steps": [s.model_dump(mode="json") for s in ctx.steps],
        "error": error,
        "result": result,
    }
