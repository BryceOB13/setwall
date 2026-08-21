"""Generative model clients and asset persistence.

Each submodule wraps one external generative API behind a thin async client.
Clients raise ``GenerationError`` for any failure (missing key, HTTP error,
malformed response) so callers can react uniformly.
"""

from __future__ import annotations

from .adapters import FalAdapter
from .asset_store import AssetStore, persist_image_bytes, persist_video_url
from .capabilities import AspectRatio, Capability, GenParams
from .fitting import FitReport, fit_for_profile, fit_image
from .job import GenerationJob, JobState
from .kling_client import KlingClient
from .nano_banana import NanoBananaClient, NanoBananaResult
from .narrowing import (
    NarrowingReport,
    generate_with_narrowing,
    generate_with_routing,
    narrowing_ladder,
)
from .negotiate import ResolvedParams, resolve_params
from .packing import OverflowPolicy, PackResult, pack_for_model
from .registry import ModelProfile, ModelRegistry, WireForm, get_registry
from .runway_client import RunwayClient
from .transport import ImageRef, ObjectStoreUploader, TransportResolver, WireImage

__all__ = [
    "AspectRatio",
    "AssetStore",
    "Capability",
    "FalAdapter",
    "FitReport",
    "GenParams",
    "GenerationJob",
    "ImageRef",
    "JobState",
    "KlingClient",
    "ModelProfile",
    "ModelRegistry",
    "NanoBananaClient",
    "NanoBananaResult",
    "NarrowingReport",
    "ObjectStoreUploader",
    "OverflowPolicy",
    "PackResult",
    "ResolvedParams",
    "RunwayClient",
    "TransportResolver",
    "WireForm",
    "WireImage",
    "fit_for_profile",
    "fit_image",
    "generate_with_narrowing",
    "generate_with_routing",
    "get_registry",
    "narrowing_ladder",
    "pack_for_model",
    "persist_image_bytes",
    "persist_video_url",
    "resolve_params",
]
