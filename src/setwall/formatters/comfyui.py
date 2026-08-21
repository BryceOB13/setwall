"""ComfyUI API-format workflow JSON builder.

Transforms a ``BoardAnalysis`` into a flat-dict ComfyUI API workflow
that can be queued directly against a running ComfyUI instance via
``/prompt``.
"""

from __future__ import annotations

import logging
from typing import Any

from ..models import BoardAnalysis, ComfyUIOutput
from . import register_formatter

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT = "sd_xl_base_1.0.safetensors"
DEFAULT_SEED = 42
DEFAULT_STEPS = 20
DEFAULT_CFG = 7.0
DEFAULT_SAMPLER = "euler"
DEFAULT_SCHEDULER = "normal"
DEFAULT_DENOISE = 1.0
DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024
DEFAULT_BATCH_SIZE = 1
DEFAULT_FILENAME_PREFIX = "setwall"
DEFAULT_LORA_STRENGTH = 1.0


def _synthesize_positive_prompt(analysis: BoardAnalysis) -> str:
    """Compose a positive prompt from board analysis visual DNA.

    Combines subjects, style, mood, atmosphere, colors, textures,
    lighting, and era into a comma-separated prompt string suitable
    for CLIP text encoding.

    Args:
        analysis: Aggregate board analysis.

    Returns:
        A positive prompt string.
    """
    parts: list[str] = []

    if analysis.common_subjects:
        parts.append(", ".join(analysis.common_subjects[:6]))

    parts.append(analysis.primary_style)
    parts.append(f"{analysis.primary_mood} mood")

    if analysis.composition_patterns:
        parts.append(analysis.composition_patterns[0])

    if analysis.texture_palette:
        parts.append(", ".join(analysis.texture_palette[:3]))

    if analysis.dominant_colors:
        color_str = " and ".join(analysis.dominant_colors[:4]) + " color palette"
        parts.append(color_str)

    parts.append(f"{analysis.overall_color_temperature.value} tones")
    parts.append(f"{analysis.overall_saturation.value} saturation")

    if analysis.era_aesthetics:
        parts.append(f"{analysis.era_aesthetics[0]} aesthetic")

    return ", ".join(parts)


def _synthesize_negative_prompt(analysis: BoardAnalysis) -> str:
    """Build a negative prompt from aggregate negative descriptors.

    Args:
        analysis: Aggregate board analysis.

    Returns:
        Comma-separated negative prompt string.
    """
    if not analysis.aggregate_negative_descriptors:
        return ""
    return ", ".join(analysis.aggregate_negative_descriptors)


def _build_base_workflow(
    positive_prompt: str,
    negative_prompt: str,
    checkpoint: str,
    seed: int,
) -> dict[str, Any]:
    """Build the 7-node base text-to-image workflow.

    Node layout:
        1: CheckpointLoaderSimple → MODEL(0), CLIP(1), VAE(2)
        2: CLIPTextEncode (positive) ← CLIP from 1
        3: CLIPTextEncode (negative) ← CLIP from 1
        4: EmptyLatentImage
        5: KSampler ← MODEL from 1, positive from 2, negative from 3, latent from 4
        6: VAEDecode ← samples from 5, VAE from 1
        7: SaveImage ← images from 6

    Args:
        positive_prompt: Synthesized positive prompt text.
        negative_prompt: Synthesized negative prompt text.
        checkpoint: Checkpoint filename.
        seed: Random seed for KSampler.

    Returns:
        Flat dict keyed by string node IDs.
    """
    return {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {
                "ckpt_name": checkpoint,
            },
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": positive_prompt,
                "clip": ["1", 1],
            },
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": negative_prompt,
                "clip": ["1", 1],
            },
        },
        "4": {
            "class_type": "EmptyLatentImage",
            "inputs": {
                "width": DEFAULT_WIDTH,
                "height": DEFAULT_HEIGHT,
                "batch_size": DEFAULT_BATCH_SIZE,
            },
        },
        "5": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0],
                "seed": seed,
                "steps": DEFAULT_STEPS,
                "cfg": DEFAULT_CFG,
                "sampler_name": DEFAULT_SAMPLER,
                "scheduler": DEFAULT_SCHEDULER,
                "denoise": DEFAULT_DENOISE,
            },
        },
        "6": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["5", 0],
                "vae": ["1", 2],
            },
        },
        "7": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["6", 0],
                "filename_prefix": DEFAULT_FILENAME_PREFIX,
            },
        },
    }


def _insert_lora_node(
    workflow: dict[str, Any],
    lora_name: str,
    strength_model: float,
    strength_clip: float,
) -> dict[str, Any]:
    """Insert a LoraLoader node between checkpoint and downstream nodes.

    Adds node "8" (LoraLoader) that takes model/clip from "1" and
    rewires nodes 2, 3, 5 to reference "8" instead of "1".

    Args:
        workflow: Existing base workflow dict (mutated in place).
        lora_name: LoRA filename.
        strength_model: LoRA model strength (default 1.0).
        strength_clip: LoRA CLIP strength (default 1.0).

    Returns:
        The modified workflow dict.
    """
    workflow["8"] = {
        "class_type": "LoraLoader",
        "inputs": {
            "model": ["1", 0],
            "clip": ["1", 1],
            "lora_name": lora_name,
            "strength_model": strength_model,
            "strength_clip": strength_clip,
        },
    }

    # Rewire CLIP connections on positive/negative encoders
    workflow["2"]["inputs"]["clip"] = ["8", 1]
    workflow["3"]["inputs"]["clip"] = ["8", 1]

    # Rewire MODEL connection on KSampler
    workflow["5"]["inputs"]["model"] = ["8", 0]

    return workflow


@register_formatter("comfyui")
class ComfyUIFormatter:
    """Formats board analysis as a ComfyUI API-format workflow JSON."""

    def format(self, analysis: BoardAnalysis, options: dict[str, Any]) -> dict[str, Any]:
        """Produce a ComfyUI API workflow dict with prompt strings.

        Args:
            analysis: Aggregate board analysis.
            options: Optional overrides — supported keys:
                ``checkpoint`` (str) checkpoint filename,
                ``seed`` (int) random seed for KSampler,
                ``lora_name`` (str) LoRA filename to insert,
                ``strength_model`` (float) LoRA model strength,
                ``strength_clip`` (float) LoRA CLIP strength.

        Returns:
            Dict matching ``ComfyUIOutput`` schema with keys:
            ``workflow``, ``positive_prompt``, ``negative_prompt``,
            ``checkpoint``.
        """
        checkpoint = options.get("checkpoint", DEFAULT_CHECKPOINT)
        seed = int(options.get("seed", DEFAULT_SEED))

        positive_prompt = _synthesize_positive_prompt(analysis)
        negative_prompt = _synthesize_negative_prompt(analysis)

        logger.debug(
            "Synthesized prompts: positive=%d chars, negative=%d chars",
            len(positive_prompt),
            len(negative_prompt),
        )

        workflow = _build_base_workflow(positive_prompt, negative_prompt, checkpoint, seed)

        # Insert LoRA node if requested
        lora_name = options.get("lora_name")
        if lora_name:
            strength_model = float(options.get("strength_model", DEFAULT_LORA_STRENGTH))
            strength_clip = float(options.get("strength_clip", DEFAULT_LORA_STRENGTH))
            workflow = _insert_lora_node(workflow, lora_name, strength_model, strength_clip)
            logger.info(
                "Inserted LoraLoader node: %s (model=%.2f, clip=%.2f)",
                lora_name, strength_model, strength_clip,
            )

        output = ComfyUIOutput(
            workflow=workflow,
            positive_prompt=positive_prompt,
            negative_prompt=negative_prompt,
            checkpoint=checkpoint,
        )

        logger.info(
            "ComfyUI output: checkpoint=%s seed=%d nodes=%d",
            checkpoint, seed, len(workflow),
        )
        return output.model_dump()
