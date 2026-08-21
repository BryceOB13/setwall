"""Pydantic data models and enums for setwall-mcp."""

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class AnalysisStatus(str, Enum):
    """Status of a pin or board analysis."""

    PENDING = "pending"
    SUCCESS = "success"
    FAILED = "failed"


class TargetModel(str, Enum):
    """Supported generative AI model targets."""

    RUNWAY = "runway"
    MIDJOURNEY = "midjourney"
    COMFYUI = "comfyui"
    OPENAI = "openai"
    KLING = "kling"
    CHATGPT = "chatgpt"
    NANO_BANANA = "nano_banana"


class AssetKind(str, Enum):
    """Kind of generated asset."""

    ENVIRONMENT = "environment"
    SHOT_STILL = "shot_still"
    SHOT_VIDEO = "shot_video"
    REFERENCE = "reference"


class WorkflowStatus(str, Enum):
    """Lifecycle state of a workflow run."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"


class VideoModel(str, Enum):
    """Supported text-to-video / image-to-video providers."""

    RUNWAY = "runway"
    KLING = "kling"


class Mood(str, Enum):
    """Primary emotional tone extracted from image analysis."""

    SERENE = "serene"
    ENERGETIC = "energetic"
    MELANCHOLIC = "melancholic"
    DRAMATIC = "dramatic"
    PLAYFUL = "playful"
    MYSTERIOUS = "mysterious"
    ROMANTIC = "romantic"
    INDUSTRIAL = "industrial"
    NOSTALGIC = "nostalgic"
    FUTURISTIC = "futuristic"


class ColorTemperature(str, Enum):
    """Overall color temperature of an image."""

    WARM = "warm"
    COOL = "cool"
    NEUTRAL = "neutral"
    MIXED = "mixed"


class SaturationLevel(str, Enum):
    """Overall saturation level of an image."""

    DESATURATED = "desaturated"
    NATURAL = "natural"
    VIBRANT = "vibrant"
    HYPER_SATURATED = "hyper-saturated"


# ─── Core Models ───


class Pin(BaseModel):
    """A single pin extracted from a Pinterest board."""

    pin_url: str
    title: str | None = None
    description: str | None = None
    image_url: str
    local_image_path: str | None = None
    content_hash: str | None = None
    image_width: int | None = None
    image_height: int | None = None


class ImageAnalysis(BaseModel):
    """Structured output from Claude Vision analysis of a single image."""

    color_palette: list[str] = Field(
        description="5-8 dominant hex color codes ordered by visual weight"
    )
    mood: str = Field(description="Primary emotional tone")
    atmosphere: str = Field(
        description="Lighting and environmental quality description"
    )
    composition: str = Field(description="Compositional technique used")
    subjects: list[str] = Field(
        description="Primary visual subjects and objects"
    )
    style: str = Field(description="Artistic or photographic style")
    textures: list[str] = Field(
        description="Notable textures and materials visible"
    )
    lighting: str = Field(description="Lighting setup description")
    color_temperature: ColorTemperature
    saturation_level: SaturationLevel
    era_aesthetic: str = Field(
        description="Time period or design era evoked"
    )
    negative_descriptors: list[str] = Field(
        description="What this image is NOT — useful for negative prompts"
    )


class PinAnalysis(BaseModel):
    """Analysis result for a single pin, combining pin data with its image analysis."""

    pin: Pin
    analysis: ImageAnalysis | None = None
    status: AnalysisStatus = AnalysisStatus.PENDING
    error_message: str | None = None
    analyzed_at: datetime | None = None
    model_used: str | None = None


class BoardAnalysis(BaseModel):
    """Aggregate analysis across all pins in a board."""

    board_url: str
    board_title: str | None = None
    total_pins: int
    analyzed_pins: int
    failed_pins: int
    dominant_colors: list[str] = Field(
        description="Top 10 colors across all pins by frequency"
    )
    primary_mood: str
    mood_distribution: dict[str, int] = Field(
        description="Count of each mood across pins"
    )
    primary_style: str
    style_descriptors: list[str] = Field(
        description="All unique styles found"
    )
    common_subjects: list[str] = Field(
        description="Most frequently appearing subjects"
    )
    composition_patterns: list[str]
    texture_palette: list[str]
    overall_color_temperature: ColorTemperature
    overall_saturation: SaturationLevel
    era_aesthetics: list[str]
    aggregate_negative_descriptors: list[str]
    computed_at: datetime


# ─── Formatter Output Models ───


class RunwayOutput(BaseModel):
    """Runway Gen-4/4.5 API-ready output parameters."""

    model: str = "gen4_turbo"
    promptText: str = Field(max_length=1000)
    promptImage: str | None = None
    ratio: str = "1280:720"
    duration: int = Field(ge=2, le=10, default=5)
    seed: int | None = Field(default=None, ge=0, le=4294967295)


class MidjourneyOutput(BaseModel):
    """Midjourney prompt string and structured parameters."""

    prompt_string: str
    description: str
    parameters: dict[str, object]
    style_reference_url: str | None = None


class ComfyUIOutput(BaseModel):
    """ComfyUI API-format workflow JSON with prompt strings."""

    workflow: dict[str, object]
    positive_prompt: str
    negative_prompt: str
    checkpoint: str = "sd_xl_base_1.0.safetensors"


class OpenAIImagesOutput(BaseModel):
    """OpenAI Images API (gpt-image-1 / gpt-image-1.5 / DALL-E 3) output."""

    model: str = "gpt-image-1.5"
    prompt: str
    size: str = "auto"
    quality: str = "high"
    n: int = 1
    background: str = "opaque"
    output_format: str = "png"


class KlingOutput(BaseModel):
    """Kling AI video generation API output parameters."""

    prompt: str = Field(max_length=2500)
    negative_prompt: str
    cfg_scale: float = Field(ge=0.0, le=1.0, default=0.5)
    duration: int = Field(default=5)
    aspect_ratio: str = "16:9"
    mode: str = "pro"
    version: str = "3.0"
    camera_control: dict[str, object] | None = None
    image_url: str | None = None


class ChatGPTImageOutput(BaseModel):
    """ChatGPT Responses API image generation output."""

    model: str = "gpt-4.1"
    input_prompt: str
    tools_config: dict[str, object]
    standalone_prompt: str


class NanoBananaOutput(BaseModel):
    """Gemini 2.5 Flash Image (Nano Banana) parameter bundle."""

    model: str = "gemini-2.5-flash-image"
    prompt: str
    negative_prompt: str | None = None
    aspect_ratio: str = "16:9"
    reference_images: list[str] = Field(default_factory=list)
    seed: int | None = None
    candidate_count: int = 1
    safety_block_threshold: str = "BLOCK_ONLY_HIGH"


# ─── Suite Models (assets, workflows) ───


class Asset(BaseModel):
    """A generated artifact on disk (image or video) tracked in the DB."""

    id: int | None = None
    kind: AssetKind
    local_path: str
    mime_type: str | None = None
    width: int | None = None
    height: int | None = None
    duration_seconds: float | None = None
    source_model: str | None = None
    prompt: str | None = None
    board_url: str | None = None
    pin_url: str | None = None
    parent_asset_id: int | None = None
    workflow_run_id: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None


class WorkflowStep(BaseModel):
    """One recorded step inside a workflow run."""

    name: str
    status: WorkflowStatus = WorkflowStatus.PENDING
    started_at: datetime | None = None
    finished_at: datetime | None = None
    output: dict[str, Any] | None = None
    error: str | None = None


class WorkflowRun(BaseModel):
    """A complete run of a named workflow preset."""

    id: int | None = None
    preset: str
    board_url: str | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    status: WorkflowStatus = WorkflowStatus.PENDING
    steps: list[WorkflowStep] = Field(default_factory=list)
    asset_ids: list[int] = Field(default_factory=list)
    error: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
