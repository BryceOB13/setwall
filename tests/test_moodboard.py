"""Tests for the moodboard substrate: fixed pattern, zero randomness."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from setwall.exceptions import SetwallError
from setwall.selection.moodboard import (
    MoodboardGroup,
    _parse_identity,
    deterministic_groups,
    moodboard_digest,
    render_contact_sheet,
)


def _synthetic():
    """Three well-separated directions, five images each, plus hashes."""
    rng = np.random.default_rng(7)  # test fixture only — the code under test has no RNG
    centers = np.eye(3)
    vecs, hashes = [], []
    for c in range(3):
        for i in range(5):
            v = centers[c] + rng.normal(0, 0.05, 3)
            vecs.append(v)
            hashes.append(f"{c}{i}" + "ab" * 31)
    return np.array(vecs, dtype=np.float32), hashes


def test_groups_recover_obvious_structure():
    matrix, hashes = _synthetic()
    groups = deterministic_groups(matrix, hashes, 3)
    assert len(groups) == 3
    # Every group should be pure: all members share the leading center digit.
    for g in groups:
        assert len({h[0] for h in g.hashes}) == 1
    assert sum(len(g.hashes) for g in groups) == 15


def test_same_inputs_produce_byte_identical_groups():
    """The constraint: a pattern that would be fixed."""
    matrix, hashes = _synthetic()
    a = deterministic_groups(matrix, hashes, 3)
    b = deterministic_groups(matrix, hashes, 3)
    assert [(g.medoid_hash, g.hashes) for g in a] == [(g.medoid_hash, g.hashes) for g in b]


def test_input_order_does_not_matter():
    """Hash-canonical ordering means the caller's shuffle is invisible."""
    matrix, hashes = _synthetic()
    perm = list(reversed(range(len(hashes))))
    shuffled = deterministic_groups(matrix[perm], [hashes[i] for i in perm], 3)
    original = deterministic_groups(matrix, hashes, 3)
    assert [(g.medoid_hash, g.hashes) for g in shuffled] == [
        (g.medoid_hash, g.hashes) for g in original
    ]


def test_more_groups_than_images_refuses():
    matrix, hashes = _synthetic()
    with pytest.raises(SetwallError, match="Cannot form"):
        deterministic_groups(matrix[:3], hashes[:3], 5)


def test_identity_parse_tolerates_fences_and_prose():
    reply = (
        'Sure! ```json\n{"name": "misty gazebo", "caption": "x", '
        '"misfits": [1, 99], "maps_to": ["clip 4"]}\n```'
    )
    parsed = _parse_identity(reply, 3)
    assert parsed is not None
    assert parsed["name"] == "misty gazebo"
    assert parsed["misfits"] == [1]  # 99 is out of range and discarded
    assert parsed["maps_to"] == ["clip 4"]


def test_identity_parse_rejects_garbage():
    assert _parse_identity("no json here", 3) is None
    assert _parse_identity('{"caption": "nameless"}', 3) is None


def test_contact_sheet_renders(tmp_path):
    imgs = {}
    for i in range(4):
        p = tmp_path / f"i{i}.jpg"
        Image.new("RGB", (300, 200), (i * 40, 80, 120)).save(p)
        imgs[f"h{i}"] = str(p)
    groups = [
        MoodboardGroup(medoid_hash="h0", hashes=["h0", "h1"], name="warm tones"),
        MoodboardGroup(medoid_hash="h2", hashes=["h2", "h3"], maps_to=["clip 1"]),
    ]
    out = render_contact_sheet(groups, imgs, tmp_path / "sheet.png")
    assert out.is_file()
    with Image.open(out) as sheet:
        assert sheet.size[0] > 0 and sheet.size[1] > 0


def test_digest_is_input_order_invariant():
    assert moodboard_digest(["b", "a"], 5) == moodboard_digest(["a", "b"], 5)
    assert moodboard_digest(["a", "b"], 5) != moodboard_digest(["a", "b"], 4)
