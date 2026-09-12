"""The Setwall nodes. Only this module imports torch / ComfyUI; the HTTP and
tensor logic lives in ``setwall_client.py`` and ``tensors.py``.

Select References: an ordered IMAGE batch (rank 1 first) + the ``@ImageN``
cheatsheet + the raw selection JSON. Order is the payload: reference-conditioned
models address their inputs positionally and weight the early slots hardest,
so the batch comes out in Setwall's order and the cheatsheet says why. Index
Board caches a board. Generate renders on YOUR stored fal/Runway key through
the server's routing. Keep folds a render back onto the board so it ranks
next time.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .setwall_client import (
    SetwallAPIError,
    SetwallClient,
    SetwallConfig,
    SetwallConfigError,
    cheatsheet,
    reference_hashes,
)
from .tensors import MODES, bytes_to_array, fit_batch, from_torch, to_torch

CATEGORY = "Setwall"
_INI = Path(__file__).with_name("config.ini")
# Registry keys from the server's providers.toml (the first is the default).
# Typed, not a dropdown: the registry gains and loses models faster than a
# node pack ships, and a wrong key comes back as a named server error.
_MODELS = ("fal/seedance_2_5_ref2v", "runway/seedance2_5", "fal/vidu_q2_ref2v",
           "fal/kling_v25_turbo", "fal/veo3_i2v", "fal/hailuo_minimax",
           "runway/gen4_turbo", "runway/aleph2", "higgsfield/veo3_1_ref2v")
_ORDERS = ("relevance", "anchor_first", "diverse_first", "as_selected")


def _client() -> SetwallClient:
    try:
        return SetwallClient(SetwallConfig.load(ini_path=_INI))
    except SetwallConfigError as exc:
        raise RuntimeError(str(exc)) from exc


def _output_dir() -> Path:
    try:
        import folder_paths

        base = Path(folder_paths.get_output_directory())
    except Exception:  # outside ComfyUI
        base = Path(tempfile.gettempdir())
    out = base / "setwall"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _video_from_file(path: Path) -> Any:
    """ComfyUI's VIDEO object for a file, when the API is available."""
    for mod in ("comfy_api.latest._input_impl", "comfy_api.input_impl",
                "comfy_api.latest.input_impl"):
        try:
            module = __import__(mod, fromlist=["VideoFromFile"])
            return module.VideoFromFile(str(path))
        except Exception:
            continue
    return None


def _output_url(job: dict[str, Any]) -> str | None:
    for key in ("output_url", "video_url", "url"):
        v = job.get(key)
        if isinstance(v, str) and v.startswith("http"):
            return v
    result = job.get("result") or job.get("job") or {}
    if isinstance(result, dict):
        return _output_url(result)
    return None


class SetwallSelectReferences:
    CATEGORY = CATEGORY
    FUNCTION = "select"
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("images", "cheatsheet", "selection_json")
    DESCRIPTION = ("Rank and order the images of your board for a scene; the batch is in "
                   "selection order (rank 1 first). Spends nothing.")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 (ComfyUI's name)
        return {
            "required": {
                "board_url": ("STRING", {"default": "", "tooltip": "An indexed board URL"}),
                "scene": ("STRING", {"multiline": True, "default": "",
                                     "tooltip": "What you want to make; ranks the images"}),
                "k": ("INT", {"default": 0, "min": 0, "max": 64,
                              "tooltip": "0 = the model's capacity"}),
            },
            "optional": {
                "target_model": ("STRING", {"default": _MODELS[0],
                                            "tooltip": "Registry key; its capacity caps k"}),
                "order": (list(_ORDERS),),
                "diversity": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05}),
                "resize": (list(MODES), {"default": "fit",
                                         "tooltip": "fit: letterbox onto black. cover: "
                                                    "centre-crop. pad: mid-grey to the "
                                                    "largest. none: refuse a mixed set"}),
                "max_edge": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 8,
                                     "tooltip": "Longest edge of the batch; frames only "
                                                "ever shrink (not applied under none)"}),
                "curate": ("BOOLEAN", {"default": False,
                                       "tooltip": "3 vision judges, 1 credit"}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs: Any) -> float:  # noqa: N802
        return float("nan")  # a board changes under the same inputs

    def select(self, board_url: str, scene: str, k: int = 0, target_model: str = _MODELS[0],
               order: str = "relevance", diversity: float = 0.7, resize: str = "fit",
               max_edge: int = 1024, curate: bool = False) -> tuple[Any, str, str]:
        client = _client()
        try:
            result = client.select(board_url, scene, k=int(k) or None,
                                   target_model=target_model, order=order,
                                   diversity=diversity, curate=curate)
            hashes = reference_hashes(result)
            images = sorted(result.get("images", []), key=lambda i: int(i.get("position", 0)))
            arrays = []
            for img in images:
                position = int(img.get("position", -1))
                data = client.fetch_reference(img, hashes.get(position))
                arrays.append(bytes_to_array(data, label=f"Slot {position + 1}"))
        except (SetwallAPIError, ValueError) as exc:
            raise RuntimeError(str(exc)) from exc
        if not arrays:
            raise RuntimeError("Setwall selected no images. Is the board indexed? Try a "
                               "broader scene, or index more images into it.")
        try:
            batch = fit_batch(arrays, resize, int(max_edge))
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        return to_torch(batch), cheatsheet(result), json.dumps(result)


class SetwallIndexBoard:
    CATEGORY = CATEGORY
    FUNCTION = "index"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status_json",)
    OUTPUT_NODE = True
    DESCRIPTION = "Fetch and embed a board (Pinterest, Are.na…) so it can be selected from."

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802
        return {"required": {
            "board_url": ("STRING", {"default": ""}),
            "max_pins": ("INT", {"default": 50, "min": 1, "max": 2000}),
        }}

    @classmethod
    def IS_CHANGED(cls, **kwargs: Any) -> float:  # noqa: N802
        return float("nan")

    def index(self, board_url: str, max_pins: int) -> tuple[str]:
        try:
            return (json.dumps(_client().index(board_url, max_pins=int(max_pins))),)
        except SetwallAPIError as exc:
            raise RuntimeError(str(exc)) from exc


class SetwallGenerate:
    CATEGORY = CATEGORY
    FUNCTION = "generate"
    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("video", "job_json")
    DESCRIPTION = ("Select from the board and render on YOUR stored provider key (store one "
                   "with the Setwall: Provider Key node). dry_run reports what would be sent.")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802
        return {
            "required": {
                "board_url": ("STRING", {"default": ""}),
                "scene": ("STRING", {"multiline": True, "default": ""}),
                "model": ("STRING", {"default": _MODELS[0]}),
            },
            "optional": {
                "source_video": ("STRING", {"default": "",
                                            "tooltip": "https URL to restyle (video-to-video)"}),
                "duration_s": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 60.0, "step": 0.5,
                                         "tooltip": "0 = the model's default"}),
                "aspect": ("STRING", {"default": ""}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2**31 - 1}),
                "diversity": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05}),
                "order": (list(_ORDERS),),
                "dry_run": ("BOOLEAN", {"default": False}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs: Any) -> float:  # noqa: N802
        return float("nan")

    def generate(self, board_url: str, scene: str, model: str, source_video: str = "",
                 duration_s: float = 0.0, aspect: str = "", seed: int = -1,
                 diversity: float = 0.7, order: str = "relevance",
                 dry_run: bool = False) -> tuple[Any, str]:
        client = _client()
        try:
            job = client.generate(
                board_url, scene, model=model, source_video=source_video or None,
                duration_s=duration_s or None, aspect=aspect or None,
                seed=None if seed < 0 else int(seed), diversity=diversity, order=order,
                dry_run=dry_run,
            )
            url = _output_url(job)
            if dry_run or not url:
                return None, json.dumps(job)
            data = client.download(url, timeout=600.0)
        except SetwallAPIError as exc:
            raise RuntimeError(str(exc)) from exc
        name = str(job.get("request_id") or hashlib.sha256(data).hexdigest()[:16])
        path = _output_dir() / f"{name}.mp4"
        path.write_bytes(data)
        job["local_path"] = str(path)
        return _video_from_file(path), json.dumps(job)


class SetwallKeep:
    CATEGORY = CATEGORY
    FUNCTION = "keep"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("keep_json",)
    OUTPUT_NODE = True
    DESCRIPTION = ("Send a render back to the board as rankable keyframes, so the next "
                   "selection can be steered by the last generation.")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802
        return {
            "required": {
                "board_url": ("STRING", {"default": ""}),
            },
            "optional": {
                "video": ("VIDEO",),
                "images": ("IMAGE",),
                "video_path": ("STRING", {"default": "", "tooltip": "A file ComfyUI wrote"}),
                "title": ("STRING", {"default": ""}),
                "max_frames": ("INT", {"default": 8, "min": 1, "max": 64}),
                "keep_video": ("BOOLEAN", {"default": True}),
                "frame_rate": ("INT", {"default": 8, "min": 1, "max": 60,
                                       "tooltip": "When encoding an IMAGE batch"}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs: Any) -> float:  # noqa: N802
        return float("nan")

    def _bytes(self, video: Any, images: Any, video_path: str,
               frame_rate: int) -> tuple[bytes, str]:
        if video_path:
            p = Path(video_path).expanduser()
            if not p.is_file():
                raise RuntimeError(f"No file at {video_path}")
            return p.read_bytes(), p.name
        if video is not None:
            tmp = _output_dir() / f"keep_{os.getpid()}.mp4"
            video.save_to(str(tmp))
            data = tmp.read_bytes()
            tmp.unlink(missing_ok=True)
            return data, "render.mp4"
        if images is not None:
            return self._encode(images, frame_rate), "frames.mp4"
        raise RuntimeError("Connect a VIDEO, an IMAGE batch, or give a video_path.")

    @staticmethod
    def _encode(images: Any, frame_rate: int) -> bytes:
        from fractions import Fraction

        try:
            from comfy_api.latest._input_impl import VideoFromComponents
            from comfy_api.latest._util import VideoComponents
        except Exception:
            try:
                from comfy_api.input_impl import VideoFromComponents
                from comfy_api.util import VideoComponents
            except Exception as exc:  # pragma: no cover (depends on the ComfyUI build)
                raise RuntimeError(
                    "This ComfyUI cannot encode an IMAGE batch to video; connect a VIDEO "
                    "(e.g. from Create Video) or give a video_path."
                ) from exc
        tmp = _output_dir() / f"keep_frames_{os.getpid()}.mp4"
        VideoFromComponents(VideoComponents(images=images, frame_rate=Fraction(int(frame_rate)))
                            ).save_to(str(tmp))
        data = tmp.read_bytes()
        tmp.unlink(missing_ok=True)
        return data

    def keep(self, board_url: str, video: Any = None, images: Any = None, video_path: str = "",
             title: str = "", max_frames: int = 8, keep_video: bool = True,
             frame_rate: int = 8) -> tuple[str]:
        client = _client()
        data, name = self._bytes(video, images, video_path, frame_rate)
        try:
            up = client.upload(data, name, "video/mp4")
            kept = client.keep(str(up["path"]), board_url, title=title or None,
                               max_frames=int(max_frames), keep_video=bool(keep_video))
        except SetwallAPIError as exc:
            raise RuntimeError(str(exc)) from exc
        kept["upload"] = up
        return (json.dumps(kept),)


class SetwallProviderKey:
    CATEGORY = CATEGORY
    FUNCTION = "store"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status_json",)
    OUTPUT_NODE = True
    DESCRIPTION = ("Store YOUR fal / Runway / ElevenLabs / LLM key on your Setwall account "
                   "(encrypted at rest, never echoed). Remove the node from the workflow "
                   "before sharing it: the key would ride in the JSON.")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802
        return {"required": {
            "provider": ("STRING", {"default": "fal"}),
            "api_key": ("STRING", {"default": ""}),
        }, "optional": {
            "model": ("STRING", {"default": ""}),
            "base_url": ("STRING", {"default": ""}),
        }}

    @classmethod
    def IS_CHANGED(cls, **kwargs: Any) -> float:  # noqa: N802
        return float("nan")

    def store(self, provider: str, api_key: str, model: str = "",
              base_url: str = "") -> tuple[str]:
        if not api_key.strip():
            raise RuntimeError("Paste the provider's API key.")
        try:
            out = _client().store_provider_key(provider, api_key.strip(), model=model or None,
                                               base_url=base_url or None)
        except SetwallAPIError as exc:
            raise RuntimeError(str(exc)) from exc
        return (json.dumps(out),)


class SetwallImagesToArray:
    """Debug helper: how many frames a batch has (proves the pipe without a server)."""

    CATEGORY = CATEGORY
    FUNCTION = "describe"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("shape",)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802
        return {"required": {"images": ("IMAGE",)}}

    def describe(self, images: Any) -> tuple[str]:
        return (json.dumps(list(from_torch(images).shape)),)


NODE_CLASS_MAPPINGS = {
    "SetwallSelectReferences": SetwallSelectReferences,
    "SetwallIndexBoard": SetwallIndexBoard,
    "SetwallGenerate": SetwallGenerate,
    "SetwallKeep": SetwallKeep,
    "SetwallProviderKey": SetwallProviderKey,
    "SetwallImagesToArray": SetwallImagesToArray,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SetwallSelectReferences": "Setwall: Select References",
    "SetwallIndexBoard": "Setwall: Index Board",
    "SetwallGenerate": "Setwall: Generate",
    "SetwallKeep": "Setwall: Keep",
    "SetwallProviderKey": "Setwall: Provider Key",
    "SetwallImagesToArray": "Setwall: Batch Shape",
}
