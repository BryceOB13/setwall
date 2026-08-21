"""Tests for the shot planner — the constraints, since those are the product."""

from __future__ import annotations

import numpy as np

from setwall.framing import Sensor, ShotSize
from setwall.shotplan import (
    GIMBAL_STABLE_MAX_MM,
    Kit,
    Location,
    Move,
    Support,
    choose_move,
    lighting_from_references,
    plan_shot,
)

LOFT = Location(name="loft", depth_m=6.0, width_m=5.0)


def kit(**kw):
    base = dict(sensor=Sensor.FULL_FRAME, lenses_mm=(24.0, 35.0, 50.0, 85.0),
                supports=(Support.GIMBAL, Support.TRIPOD, Support.SLIDER),
                slider_length_m=1.0)
    base.update(kw)
    return Kit(**base)


# ─── support/move truth table ───

def test_a_gimbal_cannot_hold_a_static_frame():
    """It drifts; a director who asked for locked-off gets a wander."""
    move, support, problems = choose_move(kit(supports=(Support.GIMBAL,)), Move.STATIC, 35)
    assert move is not Move.STATIC or support is not Support.GIMBAL
    assert problems


def test_a_tripod_cannot_track():
    move, _, problems = choose_move(kit(supports=(Support.TRIPOD,)), Move.TRACK, 35)
    assert problems and move is not Move.TRACK


def test_static_goes_to_the_tripod_when_both_exist():
    _, support, problems = choose_move(kit(), Move.STATIC, 50)
    assert support is Support.TRIPOD and not problems


def test_long_lens_on_a_gimbal_warns():
    """Angular error scales with focal length; past ~85mm it reads as wobble."""
    _, _, problems = choose_move(kit(supports=(Support.GIMBAL,)), Move.TRACK,
                                 GIMBAL_STABLE_MAX_MM + 15)
    assert any("gimbal" in p for p in problems)


def test_zoom_on_a_prime_kit_is_flagged():
    _, _, problems = choose_move(kit(supports=(Support.TRIPOD,), has_zoom=False),
                                 Move.ZOOM, 35)
    assert any("primes" in p for p in problems)


def test_an_empty_capability_is_reported_not_invented():
    bare = kit(supports=(Support.SLIDER,))
    _move, _support, problems = choose_move(bare, Move.CRANE, 35)
    assert problems


# ─── whole-shot constraints ───

def test_a_move_longer_than_the_slider_is_caught():
    shot = plan_shot(1, "push down the table", ShotSize.MEDIUM, Move.TRACK,
                     kit(supports=(Support.SLIDER,), slider_length_m=1.0),
                     LOFT, travel_m=3.0)
    assert not shot.gettable
    assert any("slider" in p for p in shot.problems)


def test_a_room_narrower_than_the_frame_is_caught():
    """The walls will be in shot — visible on a photo only after you shoot it."""
    narrow = Location(name="corridor", depth_m=8.0, width_m=2.0)
    shot = plan_shot(1, "wide", ShotSize.WIDE, Move.STATIC,
                     kit(supports=(Support.TRIPOD,)), narrow)
    assert any("walls" in p for p in shot.problems)


def test_an_infeasible_size_names_the_lens_that_would_work():
    tight = Location(name="booth", depth_m=2.0)
    shot = plan_shot(1, "wide", ShotSize.WIDE, Move.STATIC,
                     kit(supports=(Support.TRIPOD,), lenses_mm=(50.0, 85.0)), tight)
    assert not shot.gettable
    assert any("Longest lens that fits" in p for p in shot.problems)


def test_a_gettable_shot_reports_clean():
    shot = plan_shot(1, "close", ShotSize.CLOSE_UP, Move.STATIC, kit(), LOFT)
    assert shot.gettable and shot.framing.focal_mm == 85.0


# ─── lighting: statistics, not opinions ───

def _vec(bright, sat, contrast, warm=True):
    hue = np.zeros(12)
    if warm:
        hue[0] = 0.8
    else:
        hue[6] = 0.8
    return np.concatenate([[bright * 2, sat * 2, contrast * 2], hue])


def test_dark_references_read_low_key_and_bright_read_high_key():
    dark = lighting_from_references([_vec(0.2, 0.5, 0.2)])
    bright = lighting_from_references([_vec(0.8, 0.5, 0.2)])
    assert dark is not None and dark.key == "low-key"
    assert bright is not None and bright.key == "high-key"


def test_warmth_comes_from_the_hue_ends_not_the_middle():
    warm = lighting_from_references([_vec(0.5, 0.5, 0.2, warm=True)])
    cool = lighting_from_references([_vec(0.5, 0.5, 0.2, warm=False)])
    assert warm is not None and warm.temperature == "warm"
    assert cool is not None and cool.temperature == "cool"


def test_the_raw_numbers_ride_along_so_a_disagreement_is_checkable():
    note = lighting_from_references([_vec(0.3, 0.5, 0.3)])
    assert note is not None
    described = note.describe()
    assert "measured" in described
    assert 0 <= described["measured"]["brightness"] <= 1


def test_no_references_yields_no_note_rather_than_a_guess():
    assert lighting_from_references([]) is None
