"""Tests for keyframe sampling — the part that decides what a video costs."""

from __future__ import annotations

from pathlib import Path

import pytest

from setwall.exceptions import SetwallError
from setwall.video import MAX_KEYFRAMES, VideoAnalysis, plan_samples, probe_duration


def test_an_unbroken_take_is_one_shot_not_zero():
    plan = plan_samples(3.0, [])
    assert len(plan) == 1
    assert plan[0][1] == 0 and plan[0][2] is True


def test_every_shot_contributes_its_opening_frame():
    """Cuts are where the look changes; missing one loses a whole look."""
    plan = plan_samples(30.0, [8.0, 20.0])
    starts = [p for p in plan if p[2]]
    assert len(starts) == 3
    assert [p[1] for p in starts] == [0, 1, 2]


def test_a_long_take_earns_extra_samples():
    """One take still drifts through light and framing."""
    short = plan_samples(2.0, [])
    long = plan_samples(20.0, [])
    assert len(short) == 1
    assert len(long) > 1
    assert sum(1 for p in long if p[2]) == 1  # still one shot


def test_sampling_lands_inside_its_shot_not_on_the_cut():
    """The boundary frame is often a dissolve."""
    plan = plan_samples(30.0, [8.0, 20.0])
    for timestamp, shot, is_start in plan:
        if is_start and shot == 1:
            assert 8.0 < timestamp < 20.0


def test_the_cap_drops_extras_before_it_drops_a_shot():
    """Losing a whole shot is worse than losing a second look at one."""
    boundaries = [float(i) for i in range(1, MAX_KEYFRAMES + 6)]
    plan = plan_samples(float(MAX_KEYFRAMES + 20), boundaries)
    assert len(plan) <= MAX_KEYFRAMES
    assert all(p[2] for p in plan), "extras should go before any shot start does"


def test_a_zero_length_video_yields_nothing_rather_than_erroring():
    assert plan_samples(0.0, []) == []


def test_plan_is_ordered_so_frames_map_to_timeline_position():
    plan = plan_samples(40.0, [5.0, 25.0])
    assert [p[0] for p in plan] == sorted(p[0] for p in plan)


def test_cost_is_reported_because_keyframes_are_billed():
    analysis = VideoAnalysis(source=Path("x.mp4"), duration_s=10.0)
    assert analysis.describe()["embed_cost_usd"] == 0.0
    assert analysis.shot_count == 1


@pytest.mark.asyncio
async def test_a_missing_file_fails_clearly():
    with pytest.raises(SetwallError, match=r"Cannot read|No video"):
        await probe_duration(Path("/nonexistent/clip.mp4"))
