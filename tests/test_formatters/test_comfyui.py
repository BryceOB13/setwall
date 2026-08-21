"""Unit tests for the ComfyUI API-format workflow formatter.

Validates: workflow structure (7 required nodes), node connections
using tuple format, prompt string types, and optional LoRA insertion.
"""

from datetime import UTC, datetime

from setwall.formatters.comfyui import (
    ComfyUIFormatter,
    _synthesize_negative_prompt,
    _synthesize_positive_prompt,
)
from setwall.models import BoardAnalysis, ColorTemperature, SaturationLevel

# ─── Fixture ───

REQUIRED_CLASS_TYPES = {
    "CheckpointLoaderSimple",
    "CLIPTextEncode",
    "EmptyLatentImage",
    "KSampler",
    "VAEDecode",
    "SaveImage",
}


def _make_board_analysis(**overrides: object) -> BoardAnalysis:
    defaults: dict[str, object] = {
        "board_url": "https://www.pinterest.com/user/board/",
        "total_pins": 10,
        "analyzed_pins": 8,
        "failed_pins": 2,
        "dominant_colors": ["#FF5733", "#C70039", "#900C3F"],
        "primary_mood": "dramatic",
        "mood_distribution": {"dramatic": 5, "serene": 3},
        "primary_style": "editorial fashion",
        "style_descriptors": ["editorial fashion", "minimalist"],
        "common_subjects": ["portrait", "shadow"],
        "composition_patterns": ["rule of thirds"],
        "texture_palette": ["silk", "concrete"],
        "overall_color_temperature": ColorTemperature.WARM,
        "overall_saturation": SaturationLevel.VIBRANT,
        "era_aesthetics": ["contemporary minimal"],
        "aggregate_negative_descriptors": ["not cluttered", "not blurry"],
        "computed_at": datetime.now(tz=UTC),
    }
    return BoardAnalysis(**(defaults | overrides))  # type: ignore[arg-type]


# ─── Workflow Structure Tests ───


class TestWorkflowRequiredNodes:
    """Verify the workflow contains all 7 required nodes."""

    def test_base_workflow_has_7_nodes(self) -> None:
        formatter = ComfyUIFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert len(result["workflow"]) == 7

    def test_all_required_class_types_present(self) -> None:
        formatter = ComfyUIFormatter()
        result = formatter.format(_make_board_analysis(), {})
        class_types = {
            node["class_type"] for node in result["workflow"].values()
        }
        for ct in REQUIRED_CLASS_TYPES:
            assert ct in class_types, f"Missing required node: {ct}"

    def test_two_clip_text_encode_nodes(self) -> None:
        formatter = ComfyUIFormatter()
        result = formatter.format(_make_board_analysis(), {})
        clip_nodes = [
            n for n in result["workflow"].values()
            if n["class_type"] == "CLIPTextEncode"
        ]
        assert len(clip_nodes) == 2


# ─── Node Connection Tests ───


class TestNodeConnections:
    """Verify node connections use the [node_id, slot_index] tuple format."""

    def test_clip_encode_positive_references_checkpoint_clip(self) -> None:
        formatter = ComfyUIFormatter()
        wf = formatter.format(_make_board_analysis(), {})["workflow"]
        # Node 2 (positive) should reference checkpoint node 1, CLIP slot 1
        assert wf["2"]["inputs"]["clip"] == ["1", 1]

    def test_clip_encode_negative_references_checkpoint_clip(self) -> None:
        formatter = ComfyUIFormatter()
        wf = formatter.format(_make_board_analysis(), {})["workflow"]
        assert wf["3"]["inputs"]["clip"] == ["1", 1]

    def test_ksampler_model_references_checkpoint(self) -> None:
        formatter = ComfyUIFormatter()
        wf = formatter.format(_make_board_analysis(), {})["workflow"]
        assert wf["5"]["inputs"]["model"] == ["1", 0]

    def test_ksampler_positive_references_clip_positive(self) -> None:
        formatter = ComfyUIFormatter()
        wf = formatter.format(_make_board_analysis(), {})["workflow"]
        assert wf["5"]["inputs"]["positive"] == ["2", 0]

    def test_ksampler_negative_references_clip_negative(self) -> None:
        formatter = ComfyUIFormatter()
        wf = formatter.format(_make_board_analysis(), {})["workflow"]
        assert wf["5"]["inputs"]["negative"] == ["3", 0]

    def test_ksampler_latent_references_empty_latent(self) -> None:
        formatter = ComfyUIFormatter()
        wf = formatter.format(_make_board_analysis(), {})["workflow"]
        assert wf["5"]["inputs"]["latent_image"] == ["4", 0]

    def test_vae_decode_references_ksampler_and_checkpoint_vae(self) -> None:
        formatter = ComfyUIFormatter()
        wf = formatter.format(_make_board_analysis(), {})["workflow"]
        assert wf["6"]["inputs"]["samples"] == ["5", 0]
        assert wf["6"]["inputs"]["vae"] == ["1", 2]

    def test_save_image_references_vae_decode(self) -> None:
        formatter = ComfyUIFormatter()
        wf = formatter.format(_make_board_analysis(), {})["workflow"]
        assert wf["7"]["inputs"]["images"] == ["6", 0]

    def test_all_connection_tuples_reference_existing_nodes(self) -> None:
        """Every [node_id, slot] tuple must point to a node that exists."""
        formatter = ComfyUIFormatter()
        wf = formatter.format(_make_board_analysis(), {})["workflow"]
        node_ids = set(wf.keys())
        for node_id, node in wf.items():
            for key, val in node["inputs"].items():
                if isinstance(val, list) and len(val) == 2:
                    ref_id, slot = val
                    assert ref_id in node_ids, (
                        f"Node {node_id}.{key} references non-existent node {ref_id}"
                    )
                    assert isinstance(slot, int), (
                        f"Node {node_id}.{key} slot must be int, got {type(slot)}"
                    )


# ─── Prompt String Tests ───


class TestPromptStrings:
    """Verify positive and negative prompts are strings in the output."""

    def test_positive_prompt_is_string(self) -> None:
        formatter = ComfyUIFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert isinstance(result["positive_prompt"], str)
        assert len(result["positive_prompt"]) > 0

    def test_negative_prompt_is_string(self) -> None:
        formatter = ComfyUIFormatter()
        result = formatter.format(_make_board_analysis(), {})
        assert isinstance(result["negative_prompt"], str)

    def test_positive_prompt_contains_style(self) -> None:
        analysis = _make_board_analysis(primary_style="brutalist architecture")
        prompt = _synthesize_positive_prompt(analysis)
        assert "brutalist architecture" in prompt

    def test_negative_prompt_from_descriptors(self) -> None:
        analysis = _make_board_analysis(
            aggregate_negative_descriptors=["not blurry", "not dark"]
        )
        prompt = _synthesize_negative_prompt(analysis)
        assert "not blurry" in prompt
        assert "not dark" in prompt

    def test_empty_negative_descriptors_gives_empty_string(self) -> None:
        analysis = _make_board_analysis(aggregate_negative_descriptors=[])
        prompt = _synthesize_negative_prompt(analysis)
        assert prompt == ""


# ─── LoRA Insertion Tests ───


class TestLoRAInsertion:
    """Verify optional LoRA node insertion rewires connections correctly."""

    def test_lora_adds_eighth_node(self) -> None:
        formatter = ComfyUIFormatter()
        result = formatter.format(
            _make_board_analysis(), {"lora_name": "my_lora.safetensors"}
        )
        assert len(result["workflow"]) == 8
        assert "8" in result["workflow"]

    def test_lora_node_class_type(self) -> None:
        formatter = ComfyUIFormatter()
        wf = formatter.format(
            _make_board_analysis(), {"lora_name": "my_lora.safetensors"}
        )["workflow"]
        assert wf["8"]["class_type"] == "LoraLoader"

    def test_lora_rewires_clip_to_lora_output(self) -> None:
        formatter = ComfyUIFormatter()
        wf = formatter.format(
            _make_board_analysis(), {"lora_name": "my_lora.safetensors"}
        )["workflow"]
        # Positive and negative CLIP encoders should now reference LoRA node
        assert wf["2"]["inputs"]["clip"] == ["8", 1]
        assert wf["3"]["inputs"]["clip"] == ["8", 1]

    def test_lora_rewires_model_to_lora_output(self) -> None:
        formatter = ComfyUIFormatter()
        wf = formatter.format(
            _make_board_analysis(), {"lora_name": "my_lora.safetensors"}
        )["workflow"]
        assert wf["5"]["inputs"]["model"] == ["8", 0]

    def test_lora_default_strengths(self) -> None:
        formatter = ComfyUIFormatter()
        wf = formatter.format(
            _make_board_analysis(), {"lora_name": "my_lora.safetensors"}
        )["workflow"]
        assert wf["8"]["inputs"]["strength_model"] == 1.0
        assert wf["8"]["inputs"]["strength_clip"] == 1.0

    def test_lora_custom_strengths(self) -> None:
        formatter = ComfyUIFormatter()
        wf = formatter.format(
            _make_board_analysis(),
            {"lora_name": "my_lora.safetensors", "strength_model": 0.8, "strength_clip": 0.6},
        )["workflow"]
        assert wf["8"]["inputs"]["strength_model"] == 0.8
        assert wf["8"]["inputs"]["strength_clip"] == 0.6

    def test_lora_connections_still_reference_existing_nodes(self) -> None:
        formatter = ComfyUIFormatter()
        wf = formatter.format(
            _make_board_analysis(), {"lora_name": "my_lora.safetensors"}
        )["workflow"]
        node_ids = set(wf.keys())
        for _node_id, node in wf.items():
            for _key, val in node["inputs"].items():
                if isinstance(val, list) and len(val) == 2:
                    ref_id, _ = val
                    assert ref_id in node_ids
