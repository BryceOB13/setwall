"""Where the camera actually has to stand, given the lens you actually own.

A shot list that says "use a wide lens" is a wish. A shot list that says "35mm
from the far corner, 3.1m of throw for a full body, and the room is only 4m deep
so this is your last usable framing" is an instruction — and the difference is
arithmetic, not judgement.

This is the same discipline as validating a plate before submitting it: check
the constraint locally, for free, before it costs something. There the cost was
a billed generation. Here it is standing on a set at 7am discovering the 85mm
cannot get a full body in the room you booked.

The optics are exact. A subject of height *H* at distance *d* projects onto the
sensor at *f·H/d*, so for that subject to occupy fraction *k* of the frame
height *h*:

    d = f · H / (k · h)

Everything below is that identity, plus the framing conventions that say what
*H* is for a given shot size, plus a feasibility check against the room.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum


class Sensor(StrEnum):
    """Capture formats, by the name a crew would use."""

    FULL_FRAME = "full_frame"
    SUPER_35 = "super_35"
    APS_C = "aps_c"
    MFT = "mft"
    LARGE_FORMAT = "large_format"
    PHONE = "phone"


# Width and height in millimetres. Super 35 is quoted at its common 16:9 open-gate
# crop rather than the 4-perf academy dimensions, because that is what a modern
# cinema camera actually records.
SENSOR_MM: dict[Sensor, tuple[float, float]] = {
    Sensor.FULL_FRAME: (36.0, 24.0),
    Sensor.SUPER_35: (24.89, 14.0),
    Sensor.APS_C: (23.6, 15.7),
    Sensor.MFT: (17.3, 13.0),
    Sensor.LARGE_FORMAT: (54.12, 25.58),
    Sensor.PHONE: (9.8, 7.3),
}


class ShotSize(StrEnum):
    """Standard coverage, ordered wide to tight."""

    ESTABLISHING = "establishing"
    WIDE = "wide"
    FULL = "full"
    COWBOY = "cowboy"
    MEDIUM = "medium"
    MEDIUM_CLOSE = "medium_close"
    CLOSE_UP = "close_up"
    EXTREME_CLOSE = "extreme_close"


# Vertical extent of the subject that must sit inside the frame, in metres, for
# a person of average height. These are the conventions a first AC works from.
SUBJECT_EXTENT_M: dict[ShotSize, float] = {
    ShotSize.ESTABLISHING: 6.0,     # figure small in the environment
    ShotSize.WIDE: 2.6,             # full body with air above and below
    ShotSize.FULL: 1.85,            # head to feet, tight
    ShotSize.COWBOY: 1.30,          # mid-thigh
    ShotSize.MEDIUM: 0.95,          # waist
    ShotSize.MEDIUM_CLOSE: 0.65,    # chest
    ShotSize.CLOSE_UP: 0.45,        # head and shoulders
    ShotSize.EXTREME_CLOSE: 0.22,   # eyes and mouth
}

# Subjects are not framed edge to edge; headroom and lookroom leave the subject
# occupying most but not all of the frame height.
DEFAULT_FILL = 0.85

AVERAGE_SUBJECT_HEIGHT_M = 1.75


@dataclass(frozen=True, slots=True)
class Framing:
    """One camera position, solved."""

    shot_size: ShotSize
    focal_mm: float
    sensor: Sensor
    distance_m: float
    horizontal_fov_deg: float
    vertical_fov_deg: float
    frame_width_m: float
    """How much of the world sits across the frame at that distance — the number
    that tells you whether a second actor or a doorway will fit."""

    feasible: bool = True
    note: str = ""

    def describe(self) -> dict[str, object]:
        return {
            "shot": self.shot_size.value,
            "lens_mm": self.focal_mm,
            "distance_m": round(self.distance_m, 2),
            "hfov_deg": round(self.horizontal_fov_deg, 1),
            "frame_width_m": round(self.frame_width_m, 2),
            "feasible": self.feasible,
            "note": self.note,
        }


def field_of_view(focal_mm: float, sensor: Sensor) -> tuple[float, float]:
    """Horizontal and vertical angle of view, in degrees.

    Raises:
        ValueError: On a non-positive focal length.
    """
    if focal_mm <= 0:
        raise ValueError(f"Focal length must be positive, got {focal_mm}")
    width, height = SENSOR_MM[sensor]
    h = 2 * math.degrees(math.atan(width / (2 * focal_mm)))
    v = 2 * math.degrees(math.atan(height / (2 * focal_mm)))
    return h, v


def subject_distance(
    shot_size: ShotSize, focal_mm: float, sensor: Sensor, *, fill: float = DEFAULT_FILL
) -> float:
    """Metres from sensor to subject for this framing.

    From ``d = f·H / (k·h)`` — the projection identity, with *H* the subject
    extent the shot size demands and *k* the fraction of frame height it fills.
    """
    extent = SUBJECT_EXTENT_M[shot_size]
    _, sensor_height_mm = SENSOR_MM[sensor]
    return (focal_mm * extent) / (sensor_height_mm * fill)


def frame_width_at(distance_m: float, focal_mm: float, sensor: Sensor) -> float:
    """How wide a slice of the world the frame covers at a given distance."""
    width_mm, _ = SENSOR_MM[sensor]
    return distance_m * width_mm / focal_mm


def solve(
    shot_size: ShotSize,
    focal_mm: float,
    sensor: Sensor = Sensor.FULL_FRAME,
    *,
    room_depth_m: float | None = None,
    fill: float = DEFAULT_FILL,
) -> Framing:
    """Solve one shot, and say plainly whether the room allows it.

    Args:
        shot_size: The coverage wanted.
        focal_mm: A lens actually in the kit — not an ideal one.
        sensor: Capture format.
        room_depth_m: Usable throw. When given, the result reports whether the
            shot is physically gettable, which is the only reason to compute
            any of this before the shoot rather than during it.
        fill: Fraction of frame height the subject occupies.

    Returns:
        The camera position, with ``feasible`` false and a note naming the
        shortfall when the room is too small.
    """
    distance = subject_distance(shot_size, focal_mm, sensor, fill=fill)
    h_fov, v_fov = field_of_view(focal_mm, sensor)
    width = frame_width_at(distance, focal_mm, sensor)

    feasible, note = True, ""
    if room_depth_m is not None and distance > room_depth_m:
        feasible = False
        shortfall = distance - room_depth_m
        widest = widest_lens_for(shot_size, room_depth_m, sensor, fill=fill)
        note = (
            f"Needs {distance:.1f}m of throw, room gives {room_depth_m:.1f}m — "
            f"{shortfall:.1f}m short. Longest lens that fits: {widest:.0f}mm."
        )
    return Framing(
        shot_size=shot_size, focal_mm=focal_mm, sensor=sensor, distance_m=distance,
        horizontal_fov_deg=h_fov, vertical_fov_deg=v_fov, frame_width_m=width,
        feasible=feasible, note=note,
    )


def widest_lens_for(
    shot_size: ShotSize, room_depth_m: float, sensor: Sensor = Sensor.FULL_FRAME,
    *, fill: float = DEFAULT_FILL,
) -> float:
    """The longest focal length that still gets this shot in this room.

    The inverse of :func:`subject_distance`, and the answer a crew actually
    wants: not "your lens is wrong" but "here is the one that works."
    """
    extent = SUBJECT_EXTENT_M[shot_size]
    _, sensor_height_mm = SENSOR_MM[sensor]
    return (room_depth_m * sensor_height_mm * fill) / extent


def coverage_plan(
    lenses: list[float],
    sensor: Sensor = Sensor.FULL_FRAME,
    *,
    room_depth_m: float | None = None,
    shots: list[ShotSize] | None = None,
) -> list[Framing]:
    """Solve a whole coverage set against one kit and one room.

    For each shot size, pick the lens whose required distance best fits the
    room — the longest that still fits, since longer flatters the subject and
    compresses the background, which is what a shot list would recommend anyway.

    Returns:
        One entry per requested shot size, feasible or not. Infeasible shots are
        kept rather than dropped: knowing a shot is impossible in this location
        is the output, not an error.
    """
    wanted = shots or [
        ShotSize.WIDE, ShotSize.FULL, ShotSize.MEDIUM,
        ShotSize.MEDIUM_CLOSE, ShotSize.CLOSE_UP,
    ]
    plan: list[Framing] = []
    for shot in wanted:
        solved = [solve(shot, f, sensor, room_depth_m=room_depth_m) for f in sorted(lenses)]
        fits = [s for s in solved if s.feasible]
        # Longest lens that fits; if none fits, report the widest attempt so the
        # note carries the shortfall and the remedy.
        plan.append(max(fits, key=lambda s: s.focal_mm) if fits else solved[0])
    return plan
