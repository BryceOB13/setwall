"""Workflow presets that chain analysis + generation into one-shot pipelines."""

from __future__ import annotations

from .orchestrator import WorkflowContext, run_preset
from .presets import PRESETS, available_presets

__all__ = ["PRESETS", "WorkflowContext", "available_presets", "run_preset"]
