"""Tests for the framing solver.

These pin the optics against values a working DP would recognise, because the
whole value of this module is that its answers are checkable on set with a tape
measure.
"""

from __future__ import annotations

import pytest

from setwall.framing import (
    Sensor,
    ShotSize,
    coverage_plan,
    field_of_view,
    frame_width_at,
    solve,
    subject_distance,
    widest_lens_for,
)


@pytest.mark.parametrize(
    "focal,expected_hfov",
    [(24, 73.7), (35, 54.4), (50, 39.6), (85, 23.9)],
)
def test_field_of_view_matches_published_full_frame_values(focal, expected_hfov):
    h, _ = field_of_view(focal, Sensor.FULL_FRAME)
    assert h == pytest.approx(expected_hfov, abs=0.2)


def test_a_longer_lens_needs_more_room_proportionally():
    """Distance is linear in focal length — doubling the lens doubles the throw."""
    short = subject_distance(ShotSize.FULL, 35, Sensor.FULL_FRAME)
    long = subject_distance(ShotSize.FULL, 70, Sensor.FULL_FRAME)
    assert long == pytest.approx(short * 2, rel=1e-6)


def test_tighter_shots_stand_closer():
    order = [ShotSize.WIDE, ShotSize.FULL, ShotSize.MEDIUM, ShotSize.CLOSE_UP]
    distances = [subject_distance(s, 50, Sensor.FULL_FRAME) for s in order]
    assert distances == sorted(distances, reverse=True)


def test_a_smaller_sensor_pushes_the_camera_back():
    """The crop-factor consequence crews actually feel in a tight room."""
    ff = subject_distance(ShotSize.FULL, 35, Sensor.FULL_FRAME)
    mft = subject_distance(ShotSize.FULL, 35, Sensor.MFT)
    assert mft > ff


def test_frame_width_grows_with_distance():
    near = frame_width_at(2.0, 35, Sensor.FULL_FRAME)
    far = frame_width_at(4.0, 35, Sensor.FULL_FRAME)
    assert far == pytest.approx(near * 2, rel=1e-6)


def test_a_room_too_small_reports_the_shortfall_and_the_remedy():
    """Not 'your lens is wrong' but 'here is the one that works'."""
    result = solve(ShotSize.FULL, 85, Sensor.FULL_FRAME, room_depth_m=4.0)
    assert not result.feasible
    assert "short" in result.note
    assert "mm" in result.note


def test_widest_lens_for_inverts_subject_distance():
    room = 5.0
    mm = widest_lens_for(ShotSize.FULL, room, Sensor.FULL_FRAME)
    assert subject_distance(ShotSize.FULL, mm, Sensor.FULL_FRAME) == pytest.approx(room, rel=1e-6)


def test_coverage_picks_the_longest_lens_that_fits():
    """Longer flatters the subject and compresses the background."""
    plan = {f.shot_size: f for f in coverage_plan([24, 35, 50, 85], room_depth_m=12.0)}
    assert plan[ShotSize.CLOSE_UP].focal_mm == 85


def test_a_tight_room_forces_a_wider_lens_on_the_wide_shot():
    plan = {f.shot_size: f for f in coverage_plan([24, 35, 50, 85], room_depth_m=4.0)}
    assert plan[ShotSize.WIDE].focal_mm < plan[ShotSize.CLOSE_UP].focal_mm


def test_an_impossible_shot_is_reported_not_dropped():
    """Knowing a shot cannot be got in this location IS the output."""
    plan = coverage_plan([85], room_depth_m=2.0, shots=[ShotSize.WIDE])
    assert len(plan) == 1 and not plan[0].feasible


def test_a_nonsense_focal_length_raises():
    with pytest.raises(ValueError, match="must be positive"):
        field_of_view(0, Sensor.FULL_FRAME)
