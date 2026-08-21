"""Property-based tests for the ComfyUI API-format workflow formatter.

Feature: setwall-mcp, Property 7: ComfyUI workflow node connectivity

**Validates: Requirements 8.1, 8.2, 8.3**
"""

from datetime import UTC, datetime

from hypothesis import given, settings
from hypothesis import strategies as st

from setwall.formatters.comfyui import ComfyUIFormatter
from setwall.models import (
    BoardAnalysis,
    ColorTemperature,
    SaturationLevel,
)

# ─── Strategies ───

_descriptive_text_st = st.text(
    alphabet=st.characters(whitelist_categories=("L", "N", "P", "Z")),
    min_size=1,
    max_size=200,
).filter(lambda s: s.strip())

_descriptive_list_st = st.lists(_descriptive_text_st, min_size=1, max_size=30)

_hex_color_st = st.from_regex(r"\A#[0-9A-Fa-f]{6}\Z", fullmatch=True)

_mood_distribution_st = st.dictionaries(
    keys=_descriptive_text_st,
    values=st.integers(min_value=1, max_value=100),
    min_size=1,
    max_size=10,
)

board_analysis_st = st.builds(
    BoardAnalysis,
    board_url=st.just("https://www.pinterest.com/user/board/"),
    board_title=st.one_of(st.none(), _descriptive_text_st),
    total_pins=st.integers(min_value=1, max_value=500),
    analyzed_pins=st.integers(min_value=0, max_value=500),
    failed_pins=st.integers(min_value=0, max_value=100),
    dominant_colors=st.lists(_hex_color_st, min_size=1, max_size=10),
    primary_mood=_descriptive_text_st,
    mood_distribution=_mood_distribution_st,
    primary_style=_descriptive_text_st,
    style_descriptors=_descriptive_list_st,
    common_subjects=_descriptive_list_st,
    composition_patterns=_descriptive_list_st,
    texture_palette=_descriptive_list_st,
    overall_color_temperature=st.sampled_from(list(ColorTemperature)),
    overall_saturation=st.sampled_from(list(SaturationLevel)),
    era_aesthetics=_descriptive_list_st,
    aggregate_negative_descriptors=_descriptive_list_st,
    computed_at=st.just(datetime.now(tz=UTC)),
)

# Options strategy: with or without LoRA
_options_st = st.one_of(
    st.just({}),
    st.fixed_dictionaries({
        "lora_name": st.text(
            alphabet=st.characters(whitelist_categories=("L", "N")),
            min_size=1,
            max_size=50,
        ).map(lambda s: f"{s.strip() or 'lora'}.safetensors"),
        "strength_model": st.floats(min_value=0.0, max_value=2.0),
        "strength_clip": st.floats(min_value=0.0, max_value=2.0),
    }),
)

# Required node class_types per Requirement 8.2
REQUIRED_CLASS_TYPES = {
    "CheckpointLoaderSimple",
    "CLIPTextEncode",
    "EmptyLatentImage",
    "KSampler",
    "VAEDecode",
    "SaveImage",
}


# ─── Property Tests ───


class TestComfyUIWorkflowNodeConnectivity:
    """Property 7: ComfyUI workflow node connectivity.

    **Validates: Requirements 8.1, 8.2, 8.3**

    For any BoardAnalysis input, the ComfyUI formatter should produce a
    workflow JSON where every node connection reference (tuple format)
    points to a node ID that exists in the workflow, and all required
    nodes (CheckpointLoaderSimple, CLIPTextEncode x2, EmptyLatentImage,
    KSampler, VAEDecode, SaveImage) are present.
    """

    @given(analysis=board_analysis_st, options=_options_st)
    @settings(max_examples=200)
    def test_all_connection_references_point_to_existing_nodes(
        self, analysis: BoardAnalysis, options: dict[str, object]
    ) -> None:
        """Every [node_id, slot] tuple references a node that exists."""
        formatter = ComfyUIFormatter()
        result = formatter.format(analysis, options)
        workflow = result["workflow"]
        node_ids = set(workflow.keys())

        for node_id, node in workflow.items():
            for input_key, val in node["inputs"].items():
                if isinstance(val, list) and len(val) == 2:
                    ref_id, slot = val
                    assert ref_id in node_ids, (
                        f"Node {node_id}.{input_key} references "
                        f"non-existent node '{ref_id}'. "
                        f"Existing nodes: {sorted(node_ids)}"
                    )
                    assert isinstance(slot, int), (
                        f"Node {node_id}.{input_key} slot must be int, "
                        f"got {type(slot).__name__}"
                    )

    @given(analysis=board_analysis_st, options=_options_st)
    @settings(max_examples=200)
    def test_all_required_node_types_present(
        self, analysis: BoardAnalysis, options: dict[str, object]
    ) -> None:
        """All required node class_types are present in the workflow."""
        formatter = ComfyUIFormatter()
        result = formatter.format(analysis, options)
        workflow = result["workflow"]
        class_types = {node["class_type"] for node in workflow.values()}

        for required in REQUIRED_CLASS_TYPES:
            assert required in class_types, (
                f"Required node type '{required}' missing from workflow. "
                f"Found: {sorted(class_types)}"
            )

    @given(analysis=board_analysis_st, options=_options_st)
    @settings(max_examples=200)
    def test_exactly_two_clip_text_encode_nodes(
        self, analysis: BoardAnalysis, options: dict[str, object]
    ) -> None:
        """Workflow always has exactly 2 CLIPTextEncode nodes (positive + negative)."""
        formatter = ComfyUIFormatter()
        result = formatter.format(analysis, options)
        workflow = result["workflow"]
        clip_count = sum(
            1 for n in workflow.values()
            if n["class_type"] == "CLIPTextEncode"
        )
        assert clip_count == 2, (
            f"Expected 2 CLIPTextEncode nodes, found {clip_count}"
        )

    @given(analysis=board_analysis_st, options=_options_st)
    @settings(max_examples=200)
    def test_workflow_is_flat_dict_keyed_by_string_ids(
        self, analysis: BoardAnalysis, options: dict[str, object]
    ) -> None:
        """Workflow is a flat dict with string node IDs (API format, not UI)."""
        formatter = ComfyUIFormatter()
        result = formatter.format(analysis, options)
        workflow = result["workflow"]

        assert isinstance(workflow, dict)
        for key, node in workflow.items():
            assert isinstance(key, str), f"Node ID must be str, got {type(key).__name__}"
            assert "class_type" in node, f"Node {key} missing 'class_type'"
            assert "inputs" in node, f"Node {key} missing 'inputs'"
