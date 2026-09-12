"""Tests for the contact sheet — the surface that shows the picked pixels.

The payload under test is hand-built to the exact shape
``pipeline.select_references`` returns (pipeline.py, the dict at the end of
the tool): ``scene``, ``model``, ``capacity``, ``event_id``, ``curation``,
``selection`` (Selection.describe) and ``images`` with 0-based ``position``,
``url``, ``local_path``, ``why``.
"""

from __future__ import annotations

import pytest

from setwall.apps.contact_sheet import (
    DROPPED_CLASS,
    LEAD_CLASS,
    default_filename,
    render_contact_sheet,
    slate_line,
)
from setwall.exceptions import SetwallError

MODEL = "fal/seedance_2_5_ref2v"
DATE = "2026-08-31"
LOCAL_ROOT = "/Users/owner/.setwall/references"


def _payload() -> dict:
    """A four-reference serve, one of them without a public URL."""
    hashes = [f"{i}" * 64 for i in range(4)]
    whys = [
        "leads on the strongest match to the scene (relevance 0.412)",
        "adds a distinct angle (relevance 0.388, novelty 0.81)",
        "reinforces the look (relevance 0.371, novelty 0.44)",
        "reinforces the look (relevance 0.355, novelty 0.39)",
    ]
    return {
        "scene": "a lone figure crossing a wet street at dusk, sodium light",
        "model": MODEL,
        "capacity": 9,
        "event_id": 4417,
        "curation": None,
        "selection": {
            "images": [
                {
                    "content_hash": hashes[i],
                    "position": i,
                    "relevance": 0.412 - i * 0.02,
                    "novelty": 0.5,
                    "score": 0.4 - i * 0.02,
                    "why": whys[i],
                }
                for i in range(4)
            ],
            "order": "relevance",
            "diversity": 0.3,
            "considered": 412,
            "preference_steering": False,
        },
        "images": [
            {
                "position": i,
                # Slot 3 (position 2) was never published: the sheet must not
                # reach for its local_path.
                "url": None if i == 2 else f"https://i.pinimg.com/originals/{i}.jpg",
                "local_path": f"{LOCAL_ROOT}/{hashes[i]}.jpg",
                "why": whys[i],
            }
            for i in range(4)
        ],
    }


def _render(payload: dict | None = None) -> str:
    return render_contact_sheet(payload or _payload(), model=MODEL, date=DATE)


def _frames(html: str) -> list[str]:
    """The rendered figures only — the stylesheet names every class too."""
    grid = html[html.index('<div class="grid">') : html.index("<footer")]
    return [f"<figure{chunk}" for chunk in grid.split("<figure")[1:]]


def test_every_slot_number_is_stamped_in_order():
    html = _render()
    for slot in ("01", "02", "03", "04"):
        assert f'data-slot="{slot}"' in html
    positions = [html.index(f'data-slot="{s}"') for s in ("01", "02", "03", "04")]
    assert positions == sorted(positions), "frames must appear in slot order"


def test_frames_are_sorted_by_position_not_arrival():
    payload = _payload()
    payload["images"].reverse()
    html = _render(payload)
    positions = [html.index(f'data-slot="{s}"') for s in ("01", "02", "03", "04")]
    assert positions == sorted(positions)
    # Slot 1's caption is the leading reference's own sentence, not slot 4's.
    assert "leads on the strongest match" in _frames(html)[0]


def test_slot_one_carries_the_emphasis_class_and_nothing_else_does():
    frames = _frames(_render())
    assert LEAD_CLASS in frames[0]
    assert 'data-slot="01"' in frames[0]
    assert not any(LEAD_CLASS in frame for frame in frames[1:])


def test_slot_one_is_circled_in_grease_pencil_with_no_image_file():
    html = _render()
    assert html.count('class="mark"') == 1, "exactly one frame is circled"
    assert "<svg" in html and "stroke=" in html
    assert "circle.jpg" not in html and ".png" not in html
    assert "rotate(-3.2deg)" in html
    assert "--mark: #D8402B" in html


def test_missing_url_renders_a_placeholder_and_never_an_empty_img():
    html = _render()
    assert 'src=""' not in html
    assert "src=\"None\"" not in html
    assert html.count('class="shot"') == 3, "three of four have a public URL"
    assert "[NO PUBLIC URL]" in html
    assert 'class="ph"' in html


def test_local_paths_never_reach_the_document():
    html = _render()
    assert LOCAL_ROOT not in html


@pytest.mark.parametrize(
    "url",
    [
        "file:///Users/owner/.setwall/references/a.jpg",
        "javascript:alert(1)",
        "  ",
        "data:image/png;base64,AA",
    ],
)
def test_non_http_schemes_fall_back_to_the_placeholder(url):
    payload = _payload()
    payload["images"][0]["url"] = url
    html = _render(payload)
    assert 'class="ph"' in _frames(html)[0]
    if url.strip():
        assert url.strip() not in html


def test_slate_line_matches_the_required_format():
    html = _render()
    expected = f"4 REFS · {MODEL} · {DATE} · MADE WITH SETWALL"
    assert slate_line(4, MODEL, DATE) == expected
    assert expected in html
    # Board names stay off public surfaces, so the slate never carries one.
    assert "BOARD " not in html


def test_the_banned_phrase_never_appears():
    html = _render().lower()
    assert "call sheet" not in html
    assert "call-sheet" not in html


def test_both_palettes_are_defined():
    html = _render()
    for light in ("#F6F3F3", "#25211F", "#D8402B", "#D7D4D3"):
        assert light in html
    for dark in ("#1A1817", "#F16D58", "#3A3432"):
        assert dark in html
    assert "@media (prefers-color-scheme: dark)" in html
    assert ':root:not([data-theme="light"])' in html
    assert ':root[data-theme="dark"]' in html


def test_header_states_the_count_and_the_model():
    html = _render()
    assert "<b>4</b> REFS OF 9" in html
    assert html.count(MODEL) >= 2, "model appears in the header and the slate"
    assert "SETWALL · SELECTS" in html


def test_every_reason_is_carried_as_a_caption():
    html = _render()
    for img in _payload()["images"]:
        assert img["why"] in html
    assert 'class="why"' in html


def test_the_document_is_a_complete_page():
    html = _render()
    assert html.startswith("<!doctype html>")
    assert "<title>" in html and "</html>" in html.strip()[-10:]
    assert "Courier+Prime" in html and "Public+Sans" in html


def test_caller_text_is_escaped_not_executed():
    payload = _payload()
    payload["scene"] = '<script>alert("x")</script>'
    payload["images"][0]["why"] = "leads <b>hard</b> & fast"
    payload["images"][1]["url"] = 'https://example.com/a.jpg" onerror="alert(1)'
    html = _render(payload)
    assert "<script>alert" not in html
    assert "&lt;script&gt;" in html
    assert "leads &lt;b&gt;hard&lt;/b&gt; &amp; fast" in html
    assert 'onerror="alert(1)"' not in html


def test_a_long_scene_is_truncated_rather_than_breaking_the_sheet():
    payload = _payload()
    payload["scene"] = "wet street " * 200
    html = _render(payload)
    assert "…" in html
    assert len(html) < 60_000


def test_curation_drops_are_marked_advisory_on_the_right_slot():
    payload = _payload()
    payload["curation"] = {
        "keeps": [f"{i}" * 64 for i in (0, 1, 2)],
        "drops": ["3" * 64],
        "advisory_conflicts": [],
        "judges_counted": 3,
        "unanimous_drops": [],
        "model": "claude-haiku",
        "note": "Majority vote of independent vision judges.",
    }
    html = _render(payload)
    marked = [f for f in _frames(html) if DROPPED_CLASS in f]
    assert len(marked) == 1
    assert 'data-slot="04"' in marked[0]
    assert "JUDGES: DROP" in marked[0]
    assert "3 JUDGES · 1 DROP ADVISED · NOTHING REMOVED" in html


def test_an_empty_selection_still_produces_a_sheet():
    payload = _payload()
    payload["images"] = []
    payload["selection"]["images"] = []
    html = _render(payload)
    assert f"0 REFS · {MODEL} · {DATE} · MADE WITH SETWALL" in html
    assert "NO REFERENCES SELECTED" in html
    assert _frames(html) == []


def test_an_error_response_is_refused_loudly():
    err = {
        "error": True,
        "error_type": "SetwallError",
        "message": "No embeddings for board. Run index_board first.",
    }
    with pytest.raises(SetwallError, match="index_board"):
        render_contact_sheet(err, model=MODEL, date=DATE)


def test_model_falls_back_to_the_payloads_own_key():
    html = render_contact_sheet(_payload(), model="", date=DATE)
    assert f"4 REFS · {MODEL} · {DATE} · MADE WITH SETWALL" in html


def test_filename_is_stable_on_the_event_and_digests_without_one():
    payload = _payload()
    assert default_filename(payload) == "contact-sheet-4417.html"
    payload.pop("event_id")
    once = default_filename(payload)
    assert once == default_filename(payload), "same payload, same name"
    assert once.startswith("contact-sheet-") and once.endswith(".html")
    payload["images"][0]["url"] = "https://i.pinimg.com/originals/changed.jpg"
    assert default_filename(payload) != once
