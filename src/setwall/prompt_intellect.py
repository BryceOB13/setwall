"""Festival-grade prompt synthesizer.

Distils what AI film festivals (Runway AIFF, Project Odyssey, Toronto AI
Film Festival, 48-Hour AI Film Project) reward and what experienced
prompt-engineers actually write. The output is a structured cinematic
prompt that places camera, lighting, medium, mood and reference together
in the order that diffusion + video models respond to best.

Festival craft, in one place:

- **Narrative coherence**: the prompt is built around a single shot —
  one subject, one action, one environment, one camera move. No salad.
- **Tonal control**: palette / lighting / mood are explicit, never
  contradictory (we strip "harsh" + "soft" collisions).
- **Camera language**: focal length, lens character, framing, movement.
  This is the part most amateur prompts skip — and the part that reads
  as "made by a filmmaker" to a festival juror.
- **Texture / medium**: 35mm / Super 8 / IMAX / digital — gives an
  artifact-free feel and replaces "AI-looking" sheen.
- **Reference**: when given, "in the style of <DP / film>". Lighter
  touch than copying — sets the room, doesn't rebuild it.
- **Negative discipline**: explicit do-not list at the tail to stop the
  classic AI tells (warped hands, six fingers, smeared faces, plastic
  skin, text artefacts).

Use ``synthesize_cinematic_prompt`` from any tool that needs a
festival-grade prompt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

# ---------------------------------------------------------------------------
# Cinematographic vocabularies
# ---------------------------------------------------------------------------

SHOT_TYPES: dict[str, str] = {
    "ews": "extreme wide shot",
    "ws": "wide shot",
    "ms": "medium shot",
    "mcu": "medium close-up",
    "cu": "close-up",
    "ecu": "extreme close-up",
    "ots": "over-the-shoulder shot",
    "pov": "point-of-view shot",
    "two_shot": "two-shot",
    "insert": "insert shot",
    "establishing": "establishing shot",
}

FOCAL_LENGTHS: dict[str, str] = {
    "anamorphic": "shot on 50mm anamorphic, characteristic horizontal flares",
    "wide_24": "shot on 24mm wide, deep field, slight edge distortion",
    "wide_35": "shot on 35mm, natural perspective, modest depth",
    "portrait_50": "shot on 50mm, human-eye perspective",
    "portrait_85": "shot on 85mm, shallow depth of field, compressed background",
    "tele_135": "shot on 135mm telephoto, heavy background compression",
    "macro": "macro lens, ultra-shallow depth, surface detail",
}

LIGHTING_RECIPES: dict[str, str] = {
    "golden_hour": (
        "low golden-hour sun rim-lighting the subject from camera-right, warm soft fill from the "
        "sky"
    ),
    "blue_hour": (
        "fading blue-hour ambient, cool soft fill, single warm practical in the background"
    ),
    "rembrandt": (
        "key light camera-left at 45 degrees, triangle of light on the off-cheek, "
        "deep shadow side"
    ),
    "split": (
        "split lighting, one half of the face in shadow, hard edge down the bridge "
        "of the nose"
    ),
    "high_key": "high-key, soft white wraparound light, almost no shadow",
    "low_key": "low-key, single warm key, 90% of the frame in shadow",
    "practicals": "lit by practical sources — sodium street lamps, neon signs, headlights",
    "natural_window": "natural light from a single window, soft falloff across the room",
    "stage": "concert stage wash — colored backlights and a hard front key",
    "moonlight": "moonlit, cool soft key from above, hard rim, deep ambient",
}

MEDIUMS: dict[str, str] = {
    "35mm": "35mm film stock, organic grain, gentle halation in the highlights",
    "16mm": "16mm film stock, visible grain, slightly desaturated palette",
    "super_8": "Super 8 film, heavy grain, gate wobble, faded colour",
    "vhs": "VHS tape look, chromatic smear, scanlines, slightly desaturated",
    "digital_arri": "ARRI Alexa digital, neutral roll-off, clean highlights",
    "digital_red": "RED digital, saturated, sharp",
    "imax": "65mm IMAX, ultra-high resolution, organic detail",
    "polaroid": "Polaroid still, instant-film palette, vignetted edges",
    "music_video": "music video grading — crushed blacks, lifted shadows, saturated mids",
}

REFERENCE_DPS: dict[str, str] = {
    "deakins": (
        "in the cinematographic register of Roger Deakins — deliberate motivated key light, "
        "restrained palette"
    ),
    "lubezki": (
        "in the cinematographic register of Emmanuel Lubezki — natural light, long takes, motion "
        "through space"
    ),
    "doyle": (
        "in the cinematographic register of Christopher Doyle — handheld energy, neon, smeared "
        "motion"
    ),
    "khondji": (
        "in the cinematographic register of Darius Khondji: warm sodium, deep shadow, "
        "painterly"
    ),
    "kaminski": (
        "in the cinematographic register of Janusz Kaminski: backlit haze, "
        "blown highlights"
    ),
    "willis": (
        "in the cinematographic register of Gordon Willis: low-key, top-light, "
        "prince of darkness"
    ),
}


# ---------------------------------------------------------------------------
# The structured prompt
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CinematicPrompt:
    """Resolved cinematic prompt with both rendered text + structured parts."""

    text: str
    negative: str
    parts: dict[str, str]


@dataclass(slots=True)
class PromptBrief:
    """Minimal inputs a creator supplies. Everything else has a sensible default.

    Festival-grade output comes from the *defaults* in this module: a
    creator who only fills in subject + action + environment still gets a
    correctly-ordered cinematographic prompt with camera, lens, lighting,
    medium, palette and a clean negative.
    """

    subject: str
    action: str = ""
    environment: str = ""
    shot_type: str = "ms"           # key in SHOT_TYPES
    focal_length: str = "portrait_50"   # key in FOCAL_LENGTHS
    lighting: str = "golden_hour"   # key in LIGHTING_RECIPES
    medium: str = "35mm"            # key in MEDIUMS
    mood: str = ""
    palette: Sequence[str] = field(default_factory=tuple)
    reference: str = ""             # key in REFERENCE_DPS, or free text "in the style of …"
    motion: str = "locked off"      # camera move: "slow dolly in", "handheld", "locked off"
    extra: str = ""                 # final free-form tail
    aspect_ratio: str = "16:9"


_FORBIDDEN_NEGATIVE = (
    "extra fingers, six fingers, warped hands, deformed hands, mangled hands, "
    "double face, melted face, plastic skin, waxy skin, text artefacts, "
    "garbled text, watermark, signature, blurry low quality, washed-out"
)


def _resolve(d: dict[str, str], key: str, fallback: str) -> str:
    """Look up a vocabulary key; if not present, treat the raw value as
    free-form prose (so callers can pass either a key or a sentence)."""
    if not key:
        return fallback
    return d.get(key, key)


def _palette_clause(palette: Sequence[str]) -> str:
    if not palette:
        return ""
    return f"Palette: {', '.join(list(palette)[:5])}."


def _dedupe_collisions(text: str) -> str:
    """Drop obvious lighting/medium collisions ('harsh' + 'soft' on the same line)."""
    collisions = (
        ("harsh", "soft"),
        ("desaturated", "saturated"),
        ("high-contrast", "low-contrast"),
    )
    lower = text.lower()
    for a, b in collisions:
        if a in lower and b in lower:
            # Keep the later mention, drop the earlier.
            i_a = lower.find(a)
            i_b = lower.find(b)
            if i_a < i_b:
                text = text.replace(a, "", 1)
                lower = text.lower()
    return text


def synthesize_cinematic_prompt(brief: PromptBrief) -> CinematicPrompt:
    """Synthesize a festival-grade cinematic prompt from a minimal brief.

    Builds in canonical cinematographic order:

      1. Shot type (frames the eye)
      2. Subject
      3. Action
      4. Environment + time / weather
      5. Camera lens + motion
      6. Lighting
      7. Medium + grading
      8. Palette
      9. Reference DP / film
      10. Mood
      11. Extra

    Followed by a clean negative covering the common AI tells.
    """
    shot = _resolve(SHOT_TYPES, brief.shot_type, "medium shot")
    lens = _resolve(FOCAL_LENGTHS, brief.focal_length, "shot on 50mm")
    light = _resolve(LIGHTING_RECIPES, brief.lighting, "natural light")
    medium = _resolve(MEDIUMS, brief.medium, "35mm film stock")
    reference = _resolve(REFERENCE_DPS, brief.reference, brief.reference)

    parts: dict[str, str] = {}
    parts["shot"] = f"{shot.capitalize()}."

    parts["subject"] = brief.subject.strip()

    if brief.action.strip():
        parts["action"] = brief.action.strip()
    if brief.environment.strip():
        parts["environment"] = brief.environment.strip()

    parts["camera"] = f"{lens}, camera {brief.motion}"
    parts["light"] = light
    parts["medium"] = medium

    palette = _palette_clause(brief.palette)
    if palette:
        parts["palette"] = palette

    if reference:
        parts["reference"] = reference
    if brief.mood.strip():
        parts["mood"] = f"Mood: {brief.mood.strip()}."
    if brief.extra.strip():
        parts["extra"] = brief.extra.strip()

    head_order = ["shot", "subject", "action", "environment",
                  "camera", "light", "medium", "palette",
                  "reference", "mood", "extra"]
    text = " ".join(parts[k] for k in head_order if parts.get(k))
    text = _dedupe_collisions(text)

    if brief.aspect_ratio:
        text = f"{text} Aspect ratio: {brief.aspect_ratio}."

    return CinematicPrompt(
        text=text.strip(),
        negative=_FORBIDDEN_NEGATIVE,
        parts=parts,
    )


# ---------------------------------------------------------------------------
# Festival-grade shot recipes — quick presets for one-click creators.
# ---------------------------------------------------------------------------


def festival_recipe_portrait_intro(
    subject: str, environment: str, *, vibe: str = "indie",
) -> PromptBrief:
    """Opening portrait shot — the model's strongest format. Strong defaults."""
    return PromptBrief(
        subject=subject,
        action="holds the camera's gaze, still",
        environment=environment,
        shot_type="mcu",
        focal_length="portrait_85",
        lighting="rembrandt",
        medium="35mm",
        mood="contemplative, quiet",
        motion="slow dolly in",
        reference="deakins" if vibe == "cinematic" else "lubezki",
    )


def festival_recipe_establishing(environment: str, *, vibe: str = "indie") -> PromptBrief:
    """Establishing shot for the opening of a scene. Camera-only motion."""
    return PromptBrief(
        subject=environment,
        action="",
        environment="",
        shot_type="establishing",
        focal_length="wide_35",
        lighting="blue_hour" if vibe == "cinematic" else "golden_hour",
        medium="35mm",
        mood="atmospheric, considered",
        motion="locked off, holding",
        reference="lubezki",
    )


def festival_recipe_performance_close(
    subject: str, *, lighting: str = "stage",
) -> PromptBrief:
    """Performer close-up — the dominant shot in a music video."""
    return PromptBrief(
        subject=subject,
        action="performs to camera, mouth shaping the lyric",
        environment="stage, soft haze in the air",
        shot_type="cu",
        focal_length="anamorphic",
        lighting=lighting,
        medium="music_video",
        mood="charged, present",
        motion="slow handheld float",
    )
