"""Tests for the generative capability table — provenance is the contract."""

from __future__ import annotations

from setwall.coverage import (
    CAPABILITIES,
    LIVE_CHEAP_GENERATIVE_HARD,
    OVER_ORDER,
    ShotRating,
    measured_only,
    rate,
    warnings_for,
)


def test_provenance_tiers_never_blur():
    """Three tiers: our measurement, the corpus's, and pure inference.
    Free evidence someone else paid for upgrades confidence but never counts
    as our n — encoding either lower tier as measurement is the failure."""
    for cap in CAPABILITIES:
        if cap.measured:
            assert cap.n > 0
            assert "measured" in cap.describe()["evidence"]
        elif cap.corpus:
            assert cap.n == 0
            evidence = cap.describe()["evidence"]
            assert "CORPUS" in evidence and "not our measurement" in evidence
        else:
            assert cap.n == 0
            assert "INFERRED" in cap.describe()["evidence"]


def test_corpus_rows_cover_the_classes_the_live_session_never_touched():
    from setwall.coverage import rate
    for kind in ("mirror_or_reflective_surface", "text_on_moving_surface",
                 "fast_motion_any_subject", "continuous_dialogue_take_over_10s"):
        row = rate(kind)
        assert row is not None and row.corpus and not row.measured


def test_every_decompose_row_states_the_decomposition():
    """'Don't shoot this' without 'shoot this instead' is not a plan."""
    for cap in CAPABILITIES:
        if cap.rating is ShotRating.DECOMPOSE:
            assert cap.decomposition, cap.kind


def test_every_conditional_row_states_the_condition():
    for cap in CAPABILITIES:
        if cap.rating is ShotRating.CONDITIONAL:
            assert cap.condition, cap.kind


def test_measured_only_excludes_every_inferred_row():
    assert all(c.measured for c in measured_only())
    assert len(measured_only()) < len(CAPABILITIES)


def test_the_most_reliable_row_is_the_one_a_dp_shoots_last():
    """The inversion in one assertion: inserts/empty wides lead the table."""
    assert rate("static_wide_no_people").rating is ShotRating.SAFE
    assert any("insert" in k for k, _ in OVER_ORDER)


def test_camera_move_safety_is_model_dependent():
    row = rate("single_camera_move_named_endpoint")
    assert row is not None and row.condition is not None
    assert "kling_v25_turbo" in row.condition  # measured NOT executing moves


def test_warnings_surface_risky_conditional_decompose_and_unrated():
    warnings = warnings_for([
        "static_wide_no_people",                 # safe: silent
        "insert_object_manipulation_hands",      # decompose: surfaced
        "crowd_scene_conditioned_on_references", # conditional: surfaced
        "underwater_split_diopter",              # unrated: caution, not silence
    ])
    kinds = {w["kind"] for w in warnings}
    assert kinds == {
        "insert_object_manipulation_hands",
        "crowd_scene_conditioned_on_references",
        "underwater_split_diopter",
    }
    unrated = next(w for w in warnings if w["kind"] == "underwater_split_diopter")
    assert unrated["rating"] == "unrated"


def test_both_inversions_are_present():
    assert len(OVER_ORDER) >= 4
    assert any("two-hander" in s for s in LIVE_CHEAP_GENERATIVE_HARD)
