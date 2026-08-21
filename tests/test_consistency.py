"""Tests for the cast-consistency preflight, pinned to the measured failure."""

from __future__ import annotations

import pytest

from setwall.generation.consistency import (
    Severity,
    blockers,
    check_cast,
    prompt_implies_people,
)

SCENE = "four friends in sweatsuits walk away from camera through a 1980s mall"


def test_the_measured_failure_is_blocked_before_spend():
    """Five plates, eleven world refs, zero character refs, ~348 credits lost.

    Rule 1 catches it for free: prompt implies people + zero character slots."""
    findings = check_cast(SCENE, character_ref_count=0, plate_count=5)
    rules = {f.rule for f in blockers(findings)}
    assert "cast-refs-required" in rules
    assert "independent-plates" in rules


def test_a_cast_conditioned_sequence_passes():
    """The verified fix: crops of the approved plate as leading references."""
    findings = check_cast(
        SCENE, character_ref_count=4, plate_count=5,
        character_block=(
            "position 1: short dark hair, black sweatsuit, broad build, dark skin; "
            "position 4: braids, brown sweatsuit, slender build, dark skin"
        ),
        reference_order_roles=["character"] * 4 + ["world"] * 5,
    )
    assert not blockers(findings)
    assert not findings


def test_a_scene_without_people_needs_no_cast():
    findings = check_cast(
        "an empty brutalist courtyard at dusk, rain on concrete",
        character_ref_count=0, plate_count=3,
    )
    assert not findings


@pytest.mark.parametrize("prompt,expected", [
    ("two friends running through confetti", True),
    ("she turns toward the window", True),
    ("a dancer mid-spin", True),
    ("an empty room with personal effects", False),
    ("architectural detail of a staircase", False),
])
def test_person_detection_uses_word_boundaries(prompt, expected):
    assert prompt_implies_people(prompt) is expected


def test_a_lock_block_without_hair_warns():
    """Hair is the #1 drift vector; the measured block omitted it and hair moved twice."""
    findings = check_cast(
        SCENE, character_ref_count=4,
        character_block="black, grey, bone and brown sweatsuits",
    )
    assert any(f.rule == "lock-block-hair" for f in findings)
    assert not blockers(findings)


def test_identity_behind_world_refs_warns_because_truncation_eats_the_tail():
    findings = check_cast(
        SCENE, character_ref_count=2,
        reference_order_roles=["world", "character", "world", "character"],
    )
    assert any(f.rule == "identity-before-world" for f in findings)


def test_identity_first_ordering_is_clean():
    findings = check_cast(
        SCENE, character_ref_count=2,
        reference_order_roles=["character", "character", "world", "world"],
    )
    assert not any(f.rule == "identity-before-world" for f in findings)


def test_a_closeup_on_wide_shot_crops_warns():
    findings = check_cast(
        SCENE, character_ref_count=4, has_closeup=True, closeup_face_ref=False,
    )
    assert any(f.rule == "closeup-needs-face-ref" for f in findings)


def test_blockers_sort_first():
    findings = check_cast(
        SCENE, character_ref_count=0, plate_count=2,
        character_block="sweatsuits only",
    )
    assert findings[0].severity is Severity.BLOCK



def test_identity_behind_world_escalates_to_block_when_a_ladder_is_active():
    """Verified live: the 5-human/9-object cap tripped, the
    ladder truncated from the tail, and cast-last would have silently dropped
    identity behind a full-looking pack — worse than zero refs, because nothing
    looks wrong."""
    findings = check_cast(
        SCENE, character_ref_count=2,
        reference_order_roles=["world", "world", "character", "character"],
        narrowing_enabled=True,
    )
    hit = next(f for f in findings if f.rule == "identity-before-world")
    assert hit.severity is Severity.BLOCK
    # and without a ladder it stays advisory
    findings = check_cast(
        SCENE, character_ref_count=2,
        reference_order_roles=["world", "world", "character", "character"],
        narrowing_enabled=False,
    )
    hit = next(f for f in findings if f.rule == "identity-before-world")
    assert hit.severity is Severity.WARN
