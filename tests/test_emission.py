"""Emission previews: what the destination actually receives, and in what order.

The order is the instruction, so these tests pin the two things that would
corrupt it in silence — the 1-based handle against the 0-based payload
position, and a cap that truncates without saying so.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from setwall.knowledge.registry import Emission, EmissionKind, get_knowledge
from setwall.selection.emission import (
    RECIPE_KEY,
    UnknownDestinationError,
    build_preview,
    explain_order,
    preview_emission,
)

ALL_DESTINATIONS = [
    "runway_api",
    "runway_app",
    "kling_web",
    "midjourney",
    "krea",
    "comfyui_local",
    "export_bundle",
]


def _payload(n: int = 3, *, start: int = 0, roles: list[str] | None = None) -> dict:
    """A select_references-shaped payload with ``n`` served images."""
    return {
        "scene": "a rain-slicked street at dusk",
        "model": "fal/seedance_2_5_ref2v",
        "capacity": 9,
        "images": [
            {
                "position": start + i,
                "url": f"https://refs.example.com/img{i}.jpg",
                "local_path": f"/data/images/img{i}.jpg",
                "why": (
                    "leads on the strongest match to the scene (relevance 0.412)"
                    if i == 0
                    else f"reinforces the look (relevance 0.3{i}, novelty 0.5{i})"
                ),
                **({"role": roles[i]} if roles else {}),
            }
            for i in range(n)
        ],
    }


# ─── every destination the recipe emits to must render ──────────────────────


def test_recipe_still_declares_the_seven_destinations():
    """If a row is added or dropped, this file's coverage claim must be revisited."""
    recipe = get_knowledge(reload=True).recipes[RECIPE_KEY]
    assert sorted(em.destination for em in recipe.emissions) == sorted(ALL_DESTINATIONS)


@pytest.mark.parametrize("destination", ALL_DESTINATIONS)
def test_every_destination_previews(destination):
    recipe = get_knowledge().recipes[RECIPE_KEY]
    emission = next(em for em in recipe.emissions if em.destination == destination)

    preview = preview_emission(_payload(3), destination)

    assert preview["destination"] == destination
    assert preview["kind"] == emission.kind.value
    assert preview["shape"] == emission.shape
    assert preview["rendered"].strip(), "an emission must render to something"
    assert preview["dropped"] == 0
    assert len(preview["slots"]) == 3
    # Ordinals are contiguous and 1-based; labels are distinct, or the model
    # cannot tell two slots apart.
    assert [s["ordinal"] for s in preview["slots"]] == [1, 2, 3]
    labels = [s["ordinal_label"] for s in preview["slots"]]
    assert len(set(labels)) == 3
    for slot in preview["slots"]:
        assert slot["why"]


def _appearance(rendered: str, slot: dict) -> int:
    """Where this slot shows up in the rendered output.

    Which token identifies a slot depends on the kind — a URL for the API
    shapes, a filename for the bundle and multipart shapes — so try both.
    """
    for token in (slot["url"], slot["ordinal_label"]):
        if token and token in rendered:
            return rendered.index(token)
    raise AssertionError(f"slot {slot['ordinal']} appears nowhere in the rendering")


@pytest.mark.parametrize("destination", ALL_DESTINATIONS)
def test_every_destination_keeps_wire_order(destination):
    """A shuffled payload must still emit in position order."""
    payload = _payload(3)
    payload["images"] = list(reversed(payload["images"]))

    preview = preview_emission(payload, destination)

    assert [s["position"] for s in preview["slots"]] == [0, 1, 2]
    assert preview["slots"][0]["url"].endswith("img0.jpg")
    # Order survives into the rendering itself, which is the only place the
    # destination ever sees it.
    where = [_appearance(preview["rendered"], s) for s in preview["slots"]]
    assert where == sorted(where) and len(set(where)) == 3


# ─── the off-by-one this repo has already paid for once ─────────────────────


def test_at_image_one_is_the_zeroth_position():
    """@Image1 is the FIRST reference: 1-based handle, 0-based payload slot."""
    preview = preview_emission(_payload(4), "kling_web")

    first = preview["slots"][0]
    assert first["position"] == 0, "the payload numbers slots from zero"
    assert first["ordinal"] == 1, "the destination numbers handles from one"
    assert first["ordinal_label"] == "@Image1"
    assert [s["ordinal_label"] for s in preview["slots"]] == [
        "@Image1",
        "@Image2",
        "@Image3",
        "@Image4",
    ]
    assert [s["position"] for s in preview["slots"]] == [0, 1, 2, 3]
    # No slot is ever addressed as @Image0.
    assert "@Image0" not in preview["rendered"]
    assert preview["rendered"].startswith(
        "@Image1 = https://refs.example.com/img0.jpg"
    )


def test_ordinal_is_not_derived_from_position_when_the_payload_has_gaps():
    """select_references skips images with no stored ref, leaving gaps.

    The handle must number what is actually emitted, not what was selected.
    """
    payload = _payload(3)
    payload["images"][1]["position"] = 4  # positions 0, 4, 2 -> sorted 0, 2, 4

    preview = preview_emission(payload, "kling_web")

    assert [s["position"] for s in preview["slots"]] == [0, 2, 4]
    assert [s["ordinal"] for s in preview["slots"]] == [1, 2, 3]
    assert [s["ordinal_label"] for s in preview["slots"]] == [
        "@Image1",
        "@Image2",
        "@Image3",
    ]
    assert any("not position + 1" in note for note in preview["notes"])


# ─── caps truncate loudly, never silently ───────────────────────────────────


def test_kling_web_cap_drops_two_of_six_and_says_so():
    preview = preview_emission(_payload(6), "kling_web")

    assert preview["applied_cap"] == 4
    assert preview["dropped"] == 2
    assert len(preview["slots"]) == 4
    assert [s["position"] for s in preview["slots"]] == [0, 1, 2, 3]
    note = " ".join(preview["notes"])
    assert "2 of 6 references dropped" in note
    # The cut is from the END of the order, and the note names what fell off.
    assert "4, 5" in note
    assert "img4.jpg" not in preview["rendered"]
    assert "img5.jpg" not in preview["rendered"]


def test_runway_api_cap_is_three():
    preview = preview_emission(_payload(5), "runway_api")

    assert preview["applied_cap"] == 3
    assert preview["dropped"] == 2
    assert len(preview["slots"]) == 3


def test_uncapped_destination_reports_no_cap():
    preview = preview_emission(_payload(6), "midjourney")

    assert preview["applied_cap"] is None
    assert preview["dropped"] == 0
    assert len(preview["slots"]) == 6


def test_cap_note_is_absent_when_nothing_is_dropped():
    preview = preview_emission(_payload(4), "kling_web")

    assert preview["dropped"] == 0
    assert not any("dropped" in note for note in preview["notes"])


# ─── unknown destination ────────────────────────────────────────────────────


def test_unknown_destination_names_the_valid_ones():
    with pytest.raises(UnknownDestinationError) as exc:
        preview_emission(_payload(), "veo3_web")

    message = str(exc.value)
    assert "veo3_web" in message
    for destination in ALL_DESTINATIONS:
        assert destination in message


def test_unknown_destination_is_a_value_error():
    """Callers catching ValueError must not need to know our subclass."""
    with pytest.raises(ValueError):
        preview_emission(_payload(), "not_a_destination")


def test_a_real_destination_row_is_not_automatically_an_emission():
    """freepik exists in destinations.toml but ordered_refs does not emit to it."""
    assert "freepik" in get_knowledge().destinations
    with pytest.raises(UnknownDestinationError):
        preview_emission(_payload(), "freepik")


# ─── per-kind renderings ────────────────────────────────────────────────────


def test_midjourney_renders_a_sref_string_with_weights_decaying_by_rank():
    preview = preview_emission(_payload(3), "midjourney")

    assert preview["kind"] == EmissionKind.URL_WEIGHT_STRING.value
    assert preview["rendered"].startswith("--sref ")
    weights = [int(label.rsplit("::", 1)[1]) for label in
               [s["ordinal_label"] for s in preview["slots"]]]
    assert weights == sorted(weights, reverse=True)
    assert weights[0] > weights[-1], "rank 1 must be the loudest"
    for slot in preview["slots"]:
        assert slot["ordinal_label"].startswith(slot["url"] + "::")
        assert slot["ordinal_label"] in preview["rendered"]


def test_krea_renders_strength_pairs_that_sum_to_about_one():
    preview = preview_emission(_payload(4), "krea")

    body = json.loads(preview["rendered"])
    pairs = body["image_style_references"]
    assert [p["url"] for p in pairs] == [s["url"] for s in preview["slots"]]
    strengths = [p["strength"] for p in pairs]
    assert strengths == sorted(strengths, reverse=True)
    assert abs(sum(strengths) - 1.0) <= 0.01, "the shape says the pairs sum to ~1.0"


def test_runway_api_renders_the_uri_array_the_adapter_sends():
    preview = preview_emission(_payload(3), "runway_api")

    body = json.loads(preview["rendered"])
    assert body == [
        {"uri": "https://refs.example.com/img0.jpg"},
        {"uri": "https://refs.example.com/img1.jpg"},
        {"uri": "https://refs.example.com/img2.jpg"},
    ]
    # promptText addresses them by these handles, per the emission shape.
    assert [s["ordinal_label"] for s in preview["slots"]] == [
        "image_1",
        "image_2",
        "image_3",
    ]


def test_export_bundle_names_files_by_rank():
    preview = preview_emission(_payload(3), "export_bundle")

    assert [s["ordinal_label"] for s in preview["slots"]] == [
        "01_hero.jpg",
        "02_ref.jpg",
        "03_ref.jpg",
    ]
    assert "contact_sheet.png" in preview["rendered"]
    assert "cheatsheet.txt" in preview["rendered"]


def test_bundle_uses_a_caller_supplied_role_when_there_is_one():
    """Roles are ranked, never auto-assigned — but a caller who has one is obeyed."""
    preview = preview_emission(
        _payload(3, roles=["character", "Lighting Study", "palette"]),
        "export_bundle",
    )

    assert [s["ordinal_label"] for s in preview["slots"]] == [
        "01_character.jpg",
        "02_lighting-study.jpg",
        "03_palette.jpg",
    ]


def test_bundle_takes_the_extension_from_the_stored_file():
    payload = _payload(1)
    payload["images"][0]["local_path"] = "/data/images/abc.png"
    payload["images"][0]["url"] = "https://refs.example.com/abc.png"

    preview = preview_emission(payload, "export_bundle")

    assert preview["slots"][0]["ordinal_label"] == "01_hero.png"


def test_runway_app_is_a_bundle_capped_at_three_with_a_cheatsheet():
    preview = preview_emission(_payload(5), "runway_app")

    assert preview["kind"] == EmissionKind.RANKED_FILE_BUNDLE.value
    assert preview["applied_cap"] == 3
    assert preview["dropped"] == 2
    assert "cheatsheet.txt" in preview["rendered"]
    # runway_app's own shape says nothing about a contact sheet; only
    # export_bundle's does, and the rendering reads the row rather than
    # assuming every bundle carries the same extras.
    assert "contact_sheet.png" not in preview["rendered"]


def test_comfyui_posts_rank_prefixed_files_to_the_probed_endpoint():
    preview = preview_emission(_payload(2), "comfyui_local")

    lines = preview["rendered"].split("\n")
    assert len(lines) == 2
    assert lines[0].startswith("POST http://{host}/upload/image")
    assert "image=@01_hero.jpg" in lines[0]
    assert "image=@02_ref.jpg" in lines[1]
    # Field names come from the destination row's naming_convention.
    assert "subfolder=setwall/<board-slug>" in lines[0]
    assert "type=input" in lines[0]


def test_url_destinations_refuse_a_slot_with_no_url():
    payload = _payload(2)
    payload["images"][1]["url"] = ""

    with pytest.raises(ValueError, match="slot"):
        preview_emission(payload, "runway_api")


def test_bundle_destinations_tolerate_a_missing_url():
    """A folder drop needs bytes on disk, not a hosted URL."""
    payload = _payload(2)
    payload["images"][1]["url"] = ""

    preview = preview_emission(payload, "export_bundle")

    assert "/data/images/img1.jpg" in preview["rendered"]


# ─── kinds no ordered_refs row uses yet ─────────────────────────────────────


@pytest.mark.parametrize(
    ("kind", "expected_label"),
    [
        (EmissionKind.CLIPBOARD_SEQUENCE, "paste 1 of 2"),
        (EmissionKind.MCP_PUSH, "call 1 of 2"),
        (EmissionKind.TIMELINE_OTIO, "ref 01"),
    ],
)
def test_forward_compatible_kinds_render(kind, expected_label):
    """A new emission row must be a data change, not a code change."""
    emission = Emission(
        destination="clipboard_dealer",
        kind=kind,
        shape="ranked refs dealt one at a time",
    )

    preview = build_preview(
        _payload(2),
        emission,
        get_knowledge().destinations["clipboard_dealer"],
    )

    assert preview["slots"][0]["ordinal_label"] == expected_label
    assert "https://refs.example.com/img0.jpg" in preview["rendered"]


def test_timeline_kind_names_the_sidecar_pair_the_nle_imports():
    """The NLE hand-off is a sidecar pair beside the MP4, references in rank order."""
    emission = Emission(
        destination="davinci_resolve",
        kind=EmissionKind.TIMELINE_OTIO,
        shape=".otio with .edl fallback",
    )

    preview = build_preview(
        _payload(2), emission, get_knowledge().destinations["davinci_resolve"]
    )

    rendered = preview["rendered"]
    assert rendered.splitlines()[0].startswith("<stem>_setwall.otio")
    assert "<stem>_setwall.edl" in rendered
    assert "non-drop-frame" in rendered
    assert [s["ordinal_label"] for s in preview["slots"]] == ["ref 01", "ref 02"]
    assert rendered.index("img0.jpg") < rendered.index("img1.jpg")
    assert "File > Import > Timeline" in rendered  # the destination's convention


def test_a_tightened_destination_cap_beats_a_stale_recipe_cap():
    """Caps re-probe downward; the smaller of the two must win."""
    emission = Emission(
        destination="kling_web",
        kind=EmissionKind.ORDINAL_SLOTS,
        shape="slot position becomes the @Image1 ordinal",
        max_refs=4,
    )
    shipped = get_knowledge().destinations["kling_web"]
    assert shipped.max_refs == 4
    tightened = replace(shipped, max_refs=2)

    preview = build_preview(_payload(4), emission, tightened)

    assert preview["applied_cap"] == 2
    assert preview["dropped"] == 2


# ─── explain_order ──────────────────────────────────────────────────────────


def test_explain_order_leads_with_the_principle():
    lines = explain_order(_payload(3))

    assert "early slots weigh hardest" in lines[0].lower()
    assert len(lines) == 4, "the principle, then one line per slot"


def test_explain_order_gives_one_line_per_slot_in_wire_order():
    lines = explain_order(_payload(3))[1:]

    assert lines[0].startswith("Slot 1 of 3")
    assert "leads on the strongest match" in lines[0]
    assert lines[1].startswith("Slot 2 of 3")
    assert lines[2].startswith("Slot 3 of 3")


def test_explain_order_shows_the_payload_position_when_it_differs():
    payload = _payload(2)
    payload["images"][1]["position"] = 5

    lines = explain_order(payload)

    assert "Slot 2 of 2" in lines[2]
    assert "selection position 5" in lines[2]


def test_explain_order_on_an_empty_selection_still_states_the_principle():
    lines = explain_order({"images": []})

    assert "early slots weigh hardest" in lines[0].lower()
    assert "No references" in lines[1]


# ─── payload validation ─────────────────────────────────────────────────────


def test_an_error_response_is_not_mistaken_for_a_selection():
    error = {
        "error": True,
        "error_type": "SetwallError",
        "message": "No embeddings for that board. Run index_board first.",
    }

    with pytest.raises(ValueError, match="ERROR response"):
        preview_emission(error, "kling_web")


def test_a_payload_without_images_is_rejected():
    with pytest.raises(ValueError, match="no 'images'"):
        preview_emission({"scene": "x"}, "kling_web")


def test_the_nested_selection_block_is_accepted_as_a_fallback():
    """Selection.describe() images carry position and why but no url."""
    payload = {
        "selection": {
            "images": [
                {"content_hash": "a" * 64, "position": 0, "why": "leads"},
                {"content_hash": "b" * 64, "position": 1, "why": "reinforces"},
            ]
        }
    }

    preview = preview_emission(payload, "kling_web")

    assert [s["ordinal_label"] for s in preview["slots"]] == ["@Image1", "@Image2"]


def test_a_missing_or_bogus_position_is_rejected_rather_than_guessed():
    for bad in ({"url": "https://x/y.jpg"}, {"position": "1"}, {"position": -1},
                {"position": True}):
        with pytest.raises(ValueError, match="position"):
            preview_emission({"images": [bad]}, "kling_web")


def test_duplicate_positions_are_rejected():
    payload = _payload(2)
    payload["images"][1]["position"] = 0

    with pytest.raises(ValueError, match="duplicate positions"):
        preview_emission(payload, "kling_web")


# ─── the advisory soft cap gets its first consumer too ──────────────────────


def test_sending_more_than_the_advisory_k_is_noted_but_not_enforced():
    advisory = get_knowledge().advisory
    preview = preview_emission(_payload(advisory.effective_k_default + 2), "midjourney")

    assert len(preview["slots"]) == advisory.effective_k_default + 2
    assert any("advisory" in note for note in preview["notes"])
