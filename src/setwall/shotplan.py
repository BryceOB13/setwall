"""Turning a location, a kit and a board into a shot list someone can shoot.

The framing solver answers "where does the camera stand". This answers the rest
of what a crew needs before call time: which move is gettable on the support you
own, whether the slider is long enough, whether the gimbal will hold at that
focal length, and what the light has to do.

**Equipment is a constraint, not a credit.** A gimbal cannot hold a true
locked-off frame — it drifts, and a director who asked for one gets a slow
wander instead. A 1m slider cannot deliver a 3m dolly. A lightweight gimbal
loses its stabilisation authority somewhere above 85mm because the angular error
it must correct scales with focal length. Each of those turns a shot from
"planned" into "not gettable", and the whole point of planning is to discover
that at a desk rather than on the day.

**Lighting is measured, never inferred.** The temptation is to look at the board
and describe what the light is doing. Do not: role classification on these exact
images measured 0/6 correct, and lighting is a harder judgement than role. What
this reports instead are *statistics* over the selected references — how bright,
how contrasty, how warm — which are facts about pixels rather than opinions
about them. The references themselves travel alongside as pictures, so the
creative director looks at the actual images and the numbers only orient them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from .framing import Framing, Sensor, ShotSize, solve, widest_lens_for


class Support(StrEnum):
    """How the camera is held."""

    TRIPOD = "tripod"
    GIMBAL = "gimbal"
    SLIDER = "slider"
    HANDHELD = "handheld"
    JIB = "jib"
    DRONE = "drone"
    STEADICAM = "steadicam"


class Move(StrEnum):
    """What the camera does during the take."""

    STATIC = "static"
    PAN = "pan"
    TILT = "tilt"
    ZOOM = "zoom"
    PUSH_IN = "push_in"
    PULL_BACK = "pull_back"
    TRACK = "track"
    ORBIT = "orbit"
    CRANE = "crane"
    HANDHELD_DRIFT = "handheld_drift"
    REVEAL = "reveal"


# What each support can actually deliver. The absences matter more than the
# presences: a gimbal is missing STATIC because it drifts, and a tripod is
# missing TRACK because it does not move.
SUPPORTS_MOVE: dict[Support, frozenset[Move]] = {
    Support.TRIPOD: frozenset({Move.STATIC, Move.PAN, Move.TILT, Move.ZOOM, Move.REVEAL}),
    Support.GIMBAL: frozenset({
        Move.PUSH_IN, Move.PULL_BACK, Move.TRACK, Move.ORBIT, Move.REVEAL, Move.PAN,
    }),
    Support.SLIDER: frozenset({Move.PUSH_IN, Move.PULL_BACK, Move.TRACK, Move.REVEAL}),
    Support.HANDHELD: frozenset({
        Move.HANDHELD_DRIFT, Move.TRACK, Move.PAN, Move.TILT, Move.PUSH_IN,
    }),
    Support.JIB: frozenset({Move.CRANE, Move.REVEAL, Move.PUSH_IN, Move.PULL_BACK}),
    Support.DRONE: frozenset({Move.CRANE, Move.TRACK, Move.ORBIT, Move.REVEAL, Move.PULL_BACK}),
    Support.STEADICAM: frozenset({
        Move.TRACK, Move.ORBIT, Move.PUSH_IN, Move.PULL_BACK, Move.REVEAL,
    }),
}

# Beyond this focal length a lightweight gimbal's residual angular error becomes
# visible, because the error is magnified in proportion to focal length. Above
# it, plan a tripod or accept the wobble as texture.
GIMBAL_STABLE_MAX_MM = 85.0
HANDHELD_STABLE_MAX_MM = 50.0


@dataclass(frozen=True, slots=True)
class Kit:
    """What is actually in the van."""

    sensor: Sensor = Sensor.FULL_FRAME
    lenses_mm: tuple[float, ...] = (24.0, 35.0, 50.0, 85.0)
    supports: tuple[Support, ...] = (Support.TRIPOD,)
    slider_length_m: float | None = None
    has_zoom: bool = False
    audio: tuple[str, ...] = ()
    """Recorded for the plan's audio line — a boom changes blocking, a lav does
    not, and a shot list that ignores that gets re-blocked on the day."""

    def can(self, move: Move) -> bool:
        return any(move in SUPPORTS_MOVE[s] for s in self.supports)

    def supports_for(self, move: Move) -> list[Support]:
        return [s for s in self.supports if move in SUPPORTS_MOVE[s]]


@dataclass(frozen=True, slots=True)
class Location:
    """The space, in the two numbers that decide what is gettable."""

    name: str
    depth_m: float
    width_m: float | None = None
    ceiling_m: float | None = None
    window_side: str | None = None
    """Which way the daylight comes from. Drives shooting order more than the
    shot list does, because you chase it or you lose it."""


@dataclass(frozen=True, slots=True)
class LightingNote:
    """Measured statistics over the references chosen for this shot.

    Never an interpretation. "Low-key, warm, high contrast" is arithmetic over
    pixels; "moody" is an opinion, and an opinion about an image is the thing
    this product does not produce.
    """

    key: str
    contrast: str
    temperature: str
    brightness: float
    contrast_value: float
    warmth: float
    practical_hint: str = ""

    def describe(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "contrast": self.contrast,
            "temperature": self.temperature,
            "measured": {
                "brightness": round(self.brightness, 3),
                "contrast": round(self.contrast_value, 3),
                "warmth": round(self.warmth, 3),
            },
            "hint": self.practical_hint,
        }


@dataclass(slots=True)
class PlannedShot:
    """One line of the shot list, with everything needed to get it."""

    number: int
    beat: str
    framing: Framing
    move: Move
    support: Support | None
    references: list[str] = field(default_factory=list)
    lighting: LightingNote | None = None
    problems: list[str] = field(default_factory=list)

    @property
    def gettable(self) -> bool:
        return self.framing.feasible and not self.problems

    def describe(self) -> dict[str, Any]:
        return {
            "shot": self.number,
            "beat": self.beat,
            "size": self.framing.shot_size.value,
            "lens_mm": self.framing.focal_mm,
            "move": self.move.value,
            "support": self.support.value if self.support else None,
            "stand_at_m": round(self.framing.distance_m, 2),
            "frame_width_m": round(self.framing.frame_width_m, 2),
            "references": self.references,
            "lighting": self.lighting.describe() if self.lighting else None,
            "gettable": self.gettable,
            "problems": list(self.problems),
        }


def lighting_from_references(appearance_vectors: list[Any]) -> LightingNote | None:
    """Describe the light in the chosen references, from pixel statistics only.

    Args:
        appearance_vectors: Rows from ``[brightness*2, saturation*2, contrast*2,
            hue histogram...]`` — the same descriptor used to test MMR.

    Returns:
        Bands plus the raw numbers behind them, so a disagreement is checkable.
    """
    import numpy as np

    if not appearance_vectors:
        return None
    stack = np.vstack(appearance_vectors)
    brightness = float(stack[:, 0].mean() / 2)
    contrast = float(stack[:, 2].mean() / 2)
    hue = stack[:, 3:]
    # Warm hues occupy the low and high ends of the circular hue axis; cool sits
    # in the middle. Summing the ends against the middle gives a signed bias.
    warm = float(hue[:, :3].sum(axis=1).mean() + hue[:, -2:].sum(axis=1).mean())
    cool = float(hue[:, 4:9].sum(axis=1).mean())
    warmth = warm - cool

    key = "low-key" if brightness < 0.38 else "high-key" if brightness > 0.62 else "mid-key"
    contrast_band = (
        "high contrast" if contrast > 0.26
        else "flat" if contrast < 0.15
        else "moderate contrast"
    )
    temperature = "warm" if warmth > 0.08 else "cool" if warmth < -0.08 else "neutral"

    hints = {
        ("low-key", "high contrast"): "One hard key, heavy negative fill, let the shadows go.",
        ("low-key", "flat"): "Soft ambient at low level; lift with bounce, not a second head.",
        ("high-key", "flat"): "Large soft source close in, fill to near key, minimal shadow.",
        ("high-key", "high contrast"): "Bright key plus practicals; protect highlights.",
    }
    return LightingNote(
        key=key, contrast=contrast_band, temperature=temperature,
        brightness=brightness, contrast_value=contrast, warmth=warmth,
        practical_hint=hints.get(
            (key, contrast_band), "Match the references on set with a monitor beside them."
        ),
    )


def choose_move(kit: Kit, wanted: Move, focal_mm: float) -> tuple[Move, Support | None, list[str]]:
    """Pick a support for the wanted move, or say why it is not gettable.

    Returns:
        The move as it will actually be executed, the support to use, and any
        problems. A substituted move is reported rather than silently swapped —
        a director who asked for an orbit and got a pan needs to know before the
        edit.
    """
    problems: list[str] = []
    options = kit.supports_for(wanted)

    if not options:
        # Offer the closest thing the kit can do rather than failing outright.
        fallback = next(
            (m for m in (Move.PUSH_IN, Move.PAN, Move.STATIC) if kit.can(m)), None
        )
        if fallback is None:
            return wanted, None, [f"No support in the kit delivers a {wanted.value}."]
        problems.append(
            f"{wanted.value} needs a support this kit lacks; planned as {fallback.value}."
        )
        return fallback, kit.supports_for(fallback)[0], problems

    support = options[0]
    if support is Support.GIMBAL and focal_mm > GIMBAL_STABLE_MAX_MM:
        problems.append(
            f"{focal_mm:.0f}mm on a gimbal is past ~{GIMBAL_STABLE_MAX_MM:.0f}mm where "
            f"residual error becomes visible — expect a wobble or plan a tripod."
        )
    if support is Support.HANDHELD and focal_mm > HANDHELD_STABLE_MAX_MM:
        problems.append(f"{focal_mm:.0f}mm handheld will read as unsteady.")
    if support is Support.TRIPOD and wanted is Move.ZOOM and not kit.has_zoom:
        problems.append("Zoom planned but the kit lists primes only.")
    return wanted, support, problems


def plan_shot(
    number: int,
    beat: str,
    size: ShotSize,
    move: Move,
    kit: Kit,
    location: Location,
    *,
    references: list[str] | None = None,
    lighting: LightingNote | None = None,
    travel_m: float = 0.0,
) -> PlannedShot:
    """Solve one shot against the kit and the room.

    Args:
        travel_m: How far the camera must move during the take. Checked against
            the slider, which is the constraint people forget until the day.
    """
    candidates = [solve(size, f, kit.sensor, room_depth_m=location.depth_m)
                  for f in sorted(kit.lenses_mm)]
    fits = [c for c in candidates if c.feasible]
    framing = max(fits, key=lambda c: c.focal_mm) if fits else candidates[0]

    executed, support, problems = choose_move(kit, move, framing.focal_mm)

    if not framing.feasible:
        widest = widest_lens_for(size, location.depth_m, kit.sensor)
        problems.append(
            f"{location.name} gives {location.depth_m:.1f}m; this size needs "
            f"{framing.distance_m:.1f}m. Longest lens that fits: {widest:.0f}mm."
        )
    if (
        support is Support.SLIDER
        and kit.slider_length_m is not None
        and travel_m > kit.slider_length_m
    ):
        problems.append(
            f"Move needs {travel_m:.1f}m of travel; slider is "
            f"{kit.slider_length_m:.1f}m. Re-block, or hand this to the gimbal."
        )
    if location.width_m is not None and framing.frame_width_m > location.width_m:
        problems.append(
            f"Frame is {framing.frame_width_m:.1f}m wide at that distance and the "
            f"room is {location.width_m:.1f}m — the walls will be in shot."
        )

    return PlannedShot(
        number=number, beat=beat, framing=framing, move=executed, support=support,
        references=references or [], lighting=lighting, problems=problems,
    )


def render(shots: list[PlannedShot], location: Location, kit: Kit) -> str:
    """A shot list a creative director can read without the software."""
    lines = [
        f"SHOT LIST — {location.name}",
        f"  {location.depth_m:.1f}m deep"
        + (f" x {location.width_m:.1f}m wide" if location.width_m else "")
        + (f", light from {location.window_side}" if location.window_side else ""),
        f"  {kit.sensor.value}, lenses {'/'.join(f'{f:.0f}' for f in sorted(kit.lenses_mm))}mm,"
        f" {', '.join(s.value for s in kit.supports)}"
        + (f", {kit.slider_length_m:.1f}m slider" if kit.slider_length_m else ""),
        "",
    ]
    for shot in shots:
        d = shot.describe()
        flag = "" if d["gettable"] else "   ⚠ NOT AS PLANNED"
        lines.append(f"{d['shot']}. {d['beat']}{flag}")
        lines.append(
            f"     {d['size'].replace('_',' ')} · {d['lens_mm']:.0f}mm · "
            f"{d['move'].replace('_',' ')}"
            + (f" on {d['support']}" if d["support"] else "")
        )
        lines.append(
            f"     stand {d['stand_at_m']}m back · frame {d['frame_width_m']}m across"
        )
        if d["lighting"]:
            light = d["lighting"]
            lines.append(
                f"     light: {light['key']}, {light['contrast']}, {light['temperature']}"
                f" — {light['hint']}"
            )
        if d["references"]:
            lines.append(f"     refs: {', '.join(d['references'][:4])}")
        for problem in d["problems"]:
            lines.append(f"     ⚠ {problem}")
        lines.append("")
    return "\n".join(lines)


def appearance_vector(path: str) -> Any:
    """Lighting/palette signature for one image, for the lighting notes.

    The same descriptor the MMR and curation experiments used: mean brightness,
    saturation and contrast plus a saturation-weighted hue histogram. Pixel
    statistics only — an opinion about an image is the thing this product does
    not produce.
    """
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        rgb = im.convert("RGB").resize((64, 64), Image.Resampling.LANCZOS)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32) / 255.0
    hist, _ = np.histogram(hsv[:, :, 0], bins=12, range=(0, 1), weights=hsv[:, :, 1])
    hist = hist / (hist.sum() + 1e-6)
    return np.concatenate(
        [[arr.mean() * 2, hsv[:, :, 1].mean() * 2, arr.std() * 2], hist]
    )
