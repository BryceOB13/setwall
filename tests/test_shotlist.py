"""Tests for the shot-list doctrine layer — numbering, the lined-script rule."""

from __future__ import annotations

import pytest

from setwall.exceptions import SetwallError
from setwall.shotlist import (
    Coverage,
    Line,
    Shot,
    ShotSize,
    decompose_interaction,
    format_shot_id,
    functions,
    parse_shot_id,
    setup_letter,
    treatments_for,
    validate_plan,
)

# ── numbering ──

def test_setup_letters_skip_i_and_o():
    """They read as 1 and 0 on a slate."""
    letters = [setup_letter(i) for i in range(23)]
    assert "I" not in letters and "O" not in letters
    assert letters[0] == "A" and letters[8] == "J"


def test_letters_roll_to_double_after_exhaustion():
    assert setup_letter(23) == "AA"
    assert setup_letter(24) == "AB"


@pytest.mark.parametrize("shot_id,expected", [
    ("17A", {"reshoot": False, "inserted_scene_prefix": None, "scene": 17, "setup_letter": "A"}),
    ("A6", {"reshoot": False, "inserted_scene_prefix": "A", "scene": 6, "setup_letter": None}),
    ("R17B", {"reshoot": True, "inserted_scene_prefix": None, "scene": 17, "setup_letter": "B"}),
    ("6", {"reshoot": False, "inserted_scene_prefix": None, "scene": 6, "setup_letter": None}),
])
def test_leading_letter_means_inserted_scene_trailing_means_setup(shot_id, expected):
    """A6 comes BEFORE scene 6; 6A is a setup OF scene 6 — opposite meanings."""
    assert parse_shot_id(shot_id) == expected


def test_garbage_shot_ids_are_rejected():
    with pytest.raises(SetwallError, match="not a shot id"):
        parse_shot_id("banana")


def test_format_round_trips():
    parsed = parse_shot_id(format_shot_id(12, 1, reshoot=True))
    assert parsed == {"reshoot": True, "inserted_scene_prefix": None,
                      "scene": 12, "setup_letter": "B"}


# ── the lined-script rule ──

LINES = [
    Line("L1", "ACTION", "she steps into the room"),
    Line("L2", "DIALOGUE", "'you came back'"),
    Line("L3", "ACTION", "he lifts the apple and bites it", action_class="bite"),
]


def _master():
    return Shot(scene=5, setup_index=0, description="master wide",
                size=ShotSize.WS,
                covers=[("L1", Coverage.ON_SCREEN), ("L2", Coverage.ON_SCREEN),
                        ("L3", Coverage.ON_SCREEN)])


def test_a_shot_with_no_covers_cannot_exist():
    """Rejected at construction: it answers no beat."""
    with pytest.raises(SetwallError, match="declares no covers"):
        Shot(scene=1, setup_index=0, description="pretty wide",
             size=ShotSize.WS, covers=[])


def test_an_uncovered_action_line_rejects_the_plan_by_name():
    """The five-shots-for-five-scenes failure, prevented: silence is illegal."""
    shots = [Shot(scene=5, setup_index=0, description="wide", size=ShotSize.WS,
                  covers=[("L1", Coverage.ON_SCREEN)]),
             Shot(scene=5, setup_index=1, description="insert", size=ShotSize.ECU,
                  covers=[("L1", Coverage.ON_SCREEN)])]
    verdict = validate_plan(LINES, shots)
    assert not verdict.ok
    assert "L2" in verdict.uncovered_lines and "L3" in verdict.uncovered_lines


def test_off_screen_is_a_signed_decision_never_a_default():
    lines = [Line("L1", "ACTION", "she steps in"),
             Line("L9", "ACTION", "the phone rings", off_screen_signed=True)]
    shots = [Shot(scene=5, setup_index=0, description="wide", size=ShotSize.WS,
                  covers=[("L1", Coverage.ON_SCREEN)]),
             Shot(scene=5, setup_index=1, description="insert of the phone",
                  size=ShotSize.ECU, covers=[("L1", Coverage.ON_SCREEN)])]
    verdict = validate_plan(lines, shots)
    assert verdict.ok
    assert verdict.off_screen_decisions == ["L9"]


def test_a_fail_class_action_needs_a_decomposition_group():
    """A single shot claiming the bite would LOOK planned and fail at the model."""
    single = [_master(),
              Shot(scene=5, setup_index=1, description="insert", size=ShotSize.ECU,
                   covers=[("L1", Coverage.ON_SCREEN)])]
    verdict = validate_plan(LINES, single)
    assert not verdict.ok and "L3" in verdict.unsafe_fail_class

    decomposed = single + decompose_interaction(5, 2, LINES[2], "BROWN", "the room")
    verdict2 = validate_plan(LINES, decomposed)
    assert "L3" not in verdict2.unsafe_fail_class


def test_decomposition_never_frames_the_contact():
    shots = decompose_interaction(7, 0, LINES[2], "BROWN", "GREY")
    assert len(shots) == 3
    assert all(s.decomposition_group == shots[0].decomposition_group for s in shots)
    insert = shots[1]
    assert insert.size is ShotSize.ECU and not insert.cast
    assert "no hands" in insert.description


def test_thin_dialogue_coverage_warns_but_does_not_reject():
    shots = [_master(),
             Shot(scene=5, setup_index=1, description="apple insert (bitten)",
                  size=ShotSize.ECU, covers=[("L3", Coverage.ON_SCREEN)],
                  decomposition_group="g"),
             Shot(scene=5, setup_index=2, description="reaction", size=ShotSize.CU,
                  covers=[("L3", Coverage.ON_SCREEN)], cast=["GREY"],
                  decomposition_group="g")]
    verdict = validate_plan(LINES, shots)
    assert "L2" in verdict.thin_coverage


def test_wrap_check_demands_a_wide_and_an_insert():
    """The gap only surfaces in the edit, when regeneration may be impossible."""
    no_insert = [_master()]
    verdict = validate_plan(LINES[:1], no_insert)
    assert not verdict.ok and any("insert" in m for m in verdict.missing_wrap)


# ── film references ──

def test_the_reference_table_answers_the_standoff_like_leone():
    rows = treatments_for("standoff")
    assert rows and rows[0].director == "Sergio Leone"
    assert "zero camera movement" in rows[0].signature


def test_every_treatment_carries_its_generative_translation():
    for fn in functions():
        for t in treatments_for(fn):
            assert t.generative, t.film


def test_the_fight_row_encodes_the_inversion():
    fight = treatments_for("fight")[0]
    assert "fail class" in fight.generative
    assert "Bourne" in fight.generative
