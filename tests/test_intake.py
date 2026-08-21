"""Tests for the intake gate — no shot list without the facts that make it honest."""

from __future__ import annotations

import pytest

from setwall.exceptions import SetwallError
from setwall.intake import INTAKE_FIELDS, require_intake, validate_intake

FULL = {
    "beats": [{"beat": "she enters"}],
    "location": {"rooms": [{"name": "loft", "depth_m": 6.0}], "int_ext": "INT", "day_night": "DAY"},
    "cameras": [{"body": "FX3", "sensor_format": "full_frame", "count": 1}],
    "lenses": [24, 35, 50, 85],
    "equipment": [{"type": "gimbal"}, {"type": "tripod"}],
    "staff": {"crew_size": 2, "roles": ["director", "operator"]},
    "cast_and_extras": {"cast": [{"name": "BROWN", "role": "lead"}], "extras_count": 0},
    "time_budget": {"shoot_hours": 8, "fixed_anchors": [{"event": "sunset", "time": "19:40"}]},
    "deliverables": {"aspect_ratios": ["16:9", "9:16"], "platforms": ["youtube"]},
    "reference_board": "https://at.pinterest.com/director/night-exteriors/",
}


def test_a_complete_intake_passes():
    verdict = validate_intake(FULL)
    assert verdict.ok and not verdict.missing


def test_every_owner_named_field_is_required():
    owner_named = {f.name for f in INTAKE_FIELDS if f.owner_named}
    assert owner_named == {"location", "cameras", "lenses", "equipment", "staff", "cast_and_extras"}
    assert all(f.required for f in INTAKE_FIELDS if f.owner_named)


def test_missing_fields_are_named_all_at_once_with_why():
    """One ask to the user, not a field-by-field retry loop."""
    verdict = validate_intake({"beats": [{"beat": "x"}], "lenses": [35]})
    assert not verdict.ok
    missing = {m["field"] for m in verdict.missing}
    assert {"location", "cameras", "equipment", "staff", "cast_and_extras",
            "time_budget", "deliverables", "reference_board"} == missing
    assert all(m["why"] for m in verdict.missing)


def test_empty_values_count_as_absent():
    """A form full of empty boxes is not an intake."""
    hollow = dict(FULL, lenses=[], location={}, staff=None)
    verdict = validate_intake(hollow)
    assert {m["field"] for m in verdict.missing} == {"lenses", "location", "staff"}


def test_optional_fields_default_rather_than_block():
    verdict = validate_intake(FULL)
    assert set(verdict.defaulted) == {"audio_intent", "attempt_budget", "must_have_shots"}


def test_require_intake_raises_one_complete_message():
    with pytest.raises(SetwallError) as err:
        require_intake({"beats": [{"beat": "x"}]})
    message = str(err.value)
    assert "time_budget" in message and "reference_board" in message
    assert message.count("- ") >= 8  # every gap in one message


def test_require_intake_is_silent_on_a_full_intake():
    require_intake(FULL)  # no raise
