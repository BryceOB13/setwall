"""Unit tests for Pydantic data models: enums, core models, and formatter outputs."""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from setwall.models import (
    AnalysisStatus,
    BoardAnalysis,
    ChatGPTImageOutput,
    ColorTemperature,
    ComfyUIOutput,
    ImageAnalysis,
    KlingOutput,
    MidjourneyOutput,
    Mood,
    OpenAIImagesOutput,
    Pin,
    PinAnalysis,
    RunwayOutput,
    SaturationLevel,
    TargetModel,
)

# ─── Enum Tests ───


class TestAnalysisStatus:
    def test_values(self) -> None:
        assert AnalysisStatus.PENDING == "pending"
        assert AnalysisStatus.SUCCESS == "success"
        assert AnalysisStatus.FAILED == "failed"

    def test_all_members(self) -> None:
        assert set(AnalysisStatus) == {
            AnalysisStatus.PENDING,
            AnalysisStatus.SUCCESS,
            AnalysisStatus.FAILED,
        }


class TestTargetModel:
    def test_values(self) -> None:
        assert TargetModel.RUNWAY == "runway"
        assert TargetModel.MIDJOURNEY == "midjourney"
        assert TargetModel.COMFYUI == "comfyui"
        assert TargetModel.OPENAI == "openai"
        assert TargetModel.KLING == "kling"
        assert TargetModel.CHATGPT == "chatgpt"

    def test_all_seven_targets(self) -> None:
        assert len(TargetModel) == 7
        assert TargetModel.NANO_BANANA == "nano_banana"


class TestMood:
    def test_all_ten_moods(self) -> None:
        expected = {
            "serene", "energetic", "melancholic", "dramatic", "playful",
            "mysterious", "romantic", "industrial", "nostalgic", "futuristic",
        }
        assert {m.value for m in Mood} == expected


class TestColorTemperature:
    def test_values(self) -> None:
        assert {ct.value for ct in ColorTemperature} == {"warm", "cool", "neutral", "mixed"}


class TestSaturationLevel:
    def test_values(self) -> None:
        expected = {"desaturated", "natural", "vibrant", "hyper-saturated"}
        assert {s.value for s in SaturationLevel} == expected


# ─── Helper Factories ───


def _make_pin(**overrides: object) -> Pin:
    defaults: dict[str, object] = {
        "pin_url": "https://www.pinterest.com/pin/123/",
        "image_url": "https://i.pinimg.com/originals/abc.jpg",
    }
    return Pin(**(defaults | overrides))  # type: ignore[arg-type]


def _make_image_analysis(**overrides: object) -> ImageAnalysis:
    defaults: dict[str, object] = {
        "color_palette": ["#FF5733", "#C70039", "#900C3F", "#581845", "#FFC300"],
        "mood": "dramatic",
        "atmosphere": "moody low-key lighting",
        "composition": "rule of thirds",
        "subjects": ["portrait", "shadow"],
        "style": "editorial fashion",
        "textures": ["silk", "concrete"],
        "lighting": "dramatic rim light",
        "color_temperature": ColorTemperature.WARM,
        "saturation_level": SaturationLevel.VIBRANT,
        "era_aesthetic": "contemporary minimal",
        "negative_descriptors": ["not cluttered", "not bright"],
    }
    return ImageAnalysis(**(defaults | overrides))  # type: ignore[arg-type]


def _make_board_analysis(**overrides: object) -> BoardAnalysis:
    defaults: dict[str, object] = {
        "board_url": "https://www.pinterest.com/user/board/",
        "total_pins": 10,
        "analyzed_pins": 8,
        "failed_pins": 2,
        "dominant_colors": ["#FF5733", "#C70039"],
        "primary_mood": "dramatic",
        "mood_distribution": {"dramatic": 5, "serene": 3},
        "primary_style": "editorial fashion",
        "style_descriptors": ["editorial fashion", "minimalist"],
        "common_subjects": ["portrait"],
        "composition_patterns": ["rule of thirds"],
        "texture_palette": ["silk"],
        "overall_color_temperature": ColorTemperature.WARM,
        "overall_saturation": SaturationLevel.VIBRANT,
        "era_aesthetics": ["contemporary minimal"],
        "aggregate_negative_descriptors": ["not cluttered"],
        "computed_at": datetime.now(tz=UTC),
    }
    return BoardAnalysis(**(defaults | overrides))  # type: ignore[arg-type]


# ─── Core Model Tests ───


class TestPin:
    def test_creation_minimal(self) -> None:
        pin = _make_pin()
        assert pin.pin_url == "https://www.pinterest.com/pin/123/"
        assert pin.title is None
        assert pin.description is None
        assert pin.local_image_path is None
        assert pin.content_hash is None
        assert pin.image_width is None
        assert pin.image_height is None

    def test_creation_full(self) -> None:
        pin = _make_pin(
            title="My Pin",
            description="A cool pin",
            local_image_path="/tmp/img.jpg",
            content_hash="abc123",
            image_width=1920,
            image_height=1080,
        )
        assert pin.title == "My Pin"
        assert pin.image_width == 1920

    def test_serialization_roundtrip(self) -> None:
        pin = _make_pin(title="Test")
        data = pin.model_dump()
        restored = Pin(**data)
        assert restored == pin

    def test_json_roundtrip(self) -> None:
        pin = _make_pin(title="JSON test")
        json_str = pin.model_dump_json()
        restored = Pin.model_validate_json(json_str)
        assert restored == pin


class TestImageAnalysis:
    def test_creation(self) -> None:
        analysis = _make_image_analysis()
        assert len(analysis.color_palette) == 5
        assert analysis.mood == "dramatic"
        assert analysis.color_temperature == ColorTemperature.WARM
        assert analysis.saturation_level == SaturationLevel.VIBRANT

    def test_serialization_roundtrip(self) -> None:
        analysis = _make_image_analysis()
        data = analysis.model_dump()
        restored = ImageAnalysis(**data)
        assert restored == analysis

    def test_json_roundtrip(self) -> None:
        analysis = _make_image_analysis()
        json_str = analysis.model_dump_json()
        restored = ImageAnalysis.model_validate_json(json_str)
        assert restored == analysis

    def test_color_temperature_enum_validation(self) -> None:
        analysis = _make_image_analysis(color_temperature="cool")
        assert analysis.color_temperature == ColorTemperature.COOL

    def test_invalid_color_temperature_rejected(self) -> None:
        with pytest.raises(ValidationError):
            _make_image_analysis(color_temperature="hot")

    def test_invalid_saturation_rejected(self) -> None:
        with pytest.raises(ValidationError):
            _make_image_analysis(saturation_level="ultra")


class TestPinAnalysis:
    def test_defaults(self) -> None:
        pa = PinAnalysis(pin=_make_pin())
        assert pa.status == AnalysisStatus.PENDING
        assert pa.analysis is None
        assert pa.error_message is None
        assert pa.analyzed_at is None
        assert pa.model_used is None

    def test_with_analysis(self) -> None:
        now = datetime.now(tz=UTC)
        pa = PinAnalysis(
            pin=_make_pin(),
            analysis=_make_image_analysis(),
            status=AnalysisStatus.SUCCESS,
            analyzed_at=now,
            model_used="claude-sonnet-4-20250514",
        )
        assert pa.status == AnalysisStatus.SUCCESS
        assert pa.analysis is not None
        assert pa.model_used == "claude-sonnet-4-20250514"

    def test_serialization_roundtrip(self) -> None:
        pa = PinAnalysis(pin=_make_pin(), analysis=_make_image_analysis())
        data = pa.model_dump()
        restored = PinAnalysis(**data)
        assert restored == pa


class TestBoardAnalysis:
    def test_creation(self) -> None:
        ba = _make_board_analysis()
        assert ba.total_pins == 10
        assert ba.analyzed_pins == 8
        assert ba.failed_pins == 2
        assert ba.primary_mood == "dramatic"

    def test_serialization_roundtrip(self) -> None:
        ba = _make_board_analysis()
        data = ba.model_dump()
        restored = BoardAnalysis(**data)
        assert restored == ba

    def test_json_roundtrip(self) -> None:
        ba = _make_board_analysis()
        json_str = ba.model_dump_json()
        restored = BoardAnalysis.model_validate_json(json_str)
        assert restored == ba


# ─── Formatter Output Model Tests ───


class TestRunwayOutput:
    def test_defaults(self) -> None:
        out = RunwayOutput(promptText="A dramatic scene")
        assert out.model == "gen4_turbo"
        assert out.ratio == "1280:720"
        assert out.duration == 5
        assert out.seed is None
        assert out.promptImage is None

    def test_max_length_prompt_accepted(self) -> None:
        text = "a" * 1000
        out = RunwayOutput(promptText=text)
        assert len(out.promptText) == 1000

    def test_prompt_exceeds_max_length_rejected(self) -> None:
        with pytest.raises(ValidationError, match="String should have at most 1000 characters"):
            RunwayOutput(promptText="a" * 1001)

    def test_duration_bounds(self) -> None:
        assert RunwayOutput(promptText="test", duration=2).duration == 2
        assert RunwayOutput(promptText="test", duration=10).duration == 10

    def test_duration_below_min_rejected(self) -> None:
        with pytest.raises(ValidationError):
            RunwayOutput(promptText="test", duration=1)

    def test_duration_above_max_rejected(self) -> None:
        with pytest.raises(ValidationError):
            RunwayOutput(promptText="test", duration=11)

    def test_seed_bounds(self) -> None:
        assert RunwayOutput(promptText="test", seed=0).seed == 0
        assert RunwayOutput(promptText="test", seed=4294967295).seed == 4294967295

    def test_seed_negative_rejected(self) -> None:
        with pytest.raises(ValidationError):
            RunwayOutput(promptText="test", seed=-1)

    def test_seed_overflow_rejected(self) -> None:
        with pytest.raises(ValidationError):
            RunwayOutput(promptText="test", seed=4294967296)

    def test_serialization(self) -> None:
        out = RunwayOutput(promptText="scene", duration=7, ratio="1920:1080")
        data = out.model_dump()
        assert data["promptText"] == "scene"
        assert data["duration"] == 7
        restored = RunwayOutput(**data)
        assert restored == out


class TestMidjourneyOutput:
    def test_creation(self) -> None:
        out = MidjourneyOutput(
            prompt_string="A serene landscape --ar 16:9 --v 7",
            description="A serene landscape",
            parameters={"ar": "16:9", "v": "7", "s": 250},
        )
        assert "--v 7" in out.prompt_string
        assert out.style_reference_url is None

    def test_serialization(self) -> None:
        out = MidjourneyOutput(
            prompt_string="test --v 7",
            description="test",
            parameters={"v": "7"},
            style_reference_url="https://example.com/img.jpg",
        )
        data = out.model_dump()
        restored = MidjourneyOutput(**data)
        assert restored == out


class TestComfyUIOutput:
    def test_defaults(self) -> None:
        out = ComfyUIOutput(
            workflow={"1": {"class_type": "CheckpointLoaderSimple"}},
            positive_prompt="beautiful scene",
            negative_prompt="ugly, blurry",
        )
        assert out.checkpoint == "sd_xl_base_1.0.safetensors"

    def test_serialization(self) -> None:
        out = ComfyUIOutput(
            workflow={"1": {"class_type": "KSampler", "inputs": {}}},
            positive_prompt="pos",
            negative_prompt="neg",
            checkpoint="custom.safetensors",
        )
        data = out.model_dump()
        restored = ComfyUIOutput(**data)
        assert restored == out


class TestOpenAIImagesOutput:
    def test_defaults(self) -> None:
        out = OpenAIImagesOutput(prompt="A beautiful sunset")
        assert out.model == "gpt-image-1.5"
        assert out.size == "auto"
        assert out.quality == "high"
        assert out.n == 1
        assert out.background == "opaque"
        assert out.output_format == "png"

    def test_serialization(self) -> None:
        out = OpenAIImagesOutput(prompt="test", model="dall-e-3", quality="hd", size="1024x1024")
        data = out.model_dump()
        restored = OpenAIImagesOutput(**data)
        assert restored == out


class TestKlingOutput:
    def test_defaults(self) -> None:
        out = KlingOutput(prompt="A cinematic scene", negative_prompt="blurry")
        assert out.cfg_scale == 0.5
        assert out.duration == 5
        assert out.aspect_ratio == "16:9"
        assert out.mode == "pro"
        assert out.version == "3.0"
        assert out.camera_control is None
        assert out.image_url is None

    def test_max_length_prompt_accepted(self) -> None:
        out = KlingOutput(prompt="a" * 2500, negative_prompt="bad")
        assert len(out.prompt) == 2500

    def test_prompt_exceeds_max_length_rejected(self) -> None:
        with pytest.raises(ValidationError, match="String should have at most 2500 characters"):
            KlingOutput(prompt="a" * 2501, negative_prompt="bad")

    def test_cfg_scale_bounds(self) -> None:
        assert KlingOutput(prompt="t", negative_prompt="n", cfg_scale=0.0).cfg_scale == 0.0
        assert KlingOutput(prompt="t", negative_prompt="n", cfg_scale=1.0).cfg_scale == 1.0

    def test_cfg_scale_below_min_rejected(self) -> None:
        with pytest.raises(ValidationError):
            KlingOutput(prompt="t", negative_prompt="n", cfg_scale=-0.1)

    def test_cfg_scale_above_max_rejected(self) -> None:
        with pytest.raises(ValidationError):
            KlingOutput(prompt="t", negative_prompt="n", cfg_scale=1.1)

    def test_serialization(self) -> None:
        out = KlingOutput(
            prompt="scene",
            negative_prompt="bad",
            cfg_scale=0.7,
            duration=10,
            camera_control={"horizontal": 5, "vertical": -3},
        )
        data = out.model_dump()
        restored = KlingOutput(**data)
        assert restored == out


class TestChatGPTImageOutput:
    def test_creation(self) -> None:
        out = ChatGPTImageOutput(
            input_prompt="Create an image of a sunset",
            tools_config={"type": "image_generation", "quality": "high"},
            standalone_prompt="Paint a vivid sunset over the ocean",
        )
        assert out.model == "gpt-4.1"

    def test_serialization(self) -> None:
        out = ChatGPTImageOutput(
            input_prompt="test",
            tools_config={"type": "image_generation"},
            standalone_prompt="standalone",
        )
        data = out.model_dump()
        restored = ChatGPTImageOutput(**data)
        assert restored == out
