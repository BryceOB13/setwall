"""Tests for the source protocol and its adapters.

These guard the drops. Every source interleaves things that are not reference
images — link blocks, catalogue records with no picture, rights-restricted
objects — and counting one of those as an image is how a library silently gains
members it does not have, each of which is then downloaded and billed to embed.
"""

from __future__ import annotations

import pytest

from setwall.exceptions import SetwallError
from setwall.sources import Ownership, SourceImage, get_source
from setwall.sources.arena import _arena_image, channel_slug
from setwall.sources.museums import _met_image, _si_image

# ─── ownership decides whether an embedding may be shared ───

def test_only_non_user_libraries_pool_across_tenants():
    """A user's own upload must never share a vector with another account."""
    assert not Ownership.USER.poolable
    assert Ownership.PUBLIC_DOMAIN.poolable
    assert Ownership.PUBLIC_WEB.poolable


def test_embed_url_prefers_the_cheap_variant():
    """Retrieval does not need generation's resolution; the variant is a cost dial."""
    image = SourceImage(
        source_id="x", image_url="https://big/orig.jpg",
        variants={"474x": "https://small/474.jpg"},
    )
    assert image.embed_url("474x").endswith("474.jpg")
    assert image.embed_url("nonexistent") == "https://big/orig.jpg"


# ─── Are.na ───

@pytest.mark.parametrize(
    "ref,slug",
    [
        ("https://www.are.na/are-na-team/arena-influences", "arena-influences"),
        ("https://www.are.na/arena-influences/", "arena-influences"),
        ("arena:cinematography-y8cp9xwq41o", "cinematography-y8cp9xwq41o"),
        ("cinematography-y8cp9xwq41o", "cinematography-y8cp9xwq41o"),
    ],
)
def test_channel_slug_accepts_every_form_a_user_would_paste(ref, slug):
    assert channel_slug(ref) == slug


def test_a_non_channel_is_rejected_rather_than_guessed():
    with pytest.raises(SetwallError, match=r"not an Are\.na channel"):
        channel_slug("https://example.com/some/deep/path?x=1")


def test_only_image_blocks_survive():
    """A channel interleaves text, links and nested channels."""
    assert _arena_image({"class": "Text", "id": 1}) is None
    assert _arena_image({"class": "Link", "id": 2}) is None
    assert _arena_image({"class": "Channel", "id": 3}) is None
    assert _arena_image({"class": "Image", "id": 4, "image": {}}) is None


def test_image_block_keeps_the_original_and_every_variant():
    parsed = _arena_image({
        "class": "Image", "id": 42, "title": "A frame",
        "image": {
            "content_type": "image/png", "filename": "f.png",
            "original": {"url": "https://cdn/original.png", "file_size": 257274},
            "thumb": {"url": "https://cdn/thumb.png"},
            "display": {"url": "https://cdn/display.png"},
        },
    })
    assert parsed is not None
    assert parsed.image_url == "https://cdn/original.png"
    assert parsed.source_id == "arena:42"
    assert set(parsed.variants) == {"thumb", "display"}
    assert parsed.metadata["file_size"] == 257274
    # v2 exposes no pixel dimensions; they come from the downloaded file.
    assert parsed.width is None and parsed.height is None


# ─── Met ───

def test_rights_restricted_objects_are_dropped_not_flagged():
    """The Met source returns public-domain objects or nothing."""
    assert _met_image({
        "objectID": 1, "primaryImage": "https://images.metmuseum.org/a.jpg",
        "isPublicDomain": False,
    }) is None


def test_objects_without_a_picture_are_dropped():
    assert _met_image({"objectID": 2, "primaryImage": "", "isPublicDomain": True}) is None


def test_met_object_keeps_the_metadata_that_makes_the_corpus_aimable():
    """Half a million objects are usable only because they are catalogued."""
    parsed = _met_image({
        "objectID": 436105, "primaryImage": "https://images.metmuseum.org/x.jpg",
        "primaryImageSmall": "https://images.metmuseum.org/x-small.jpg",
        "isPublicDomain": True, "title": "The Death of Socrates",
        "objectDate": "1787", "objectBeginDate": 1787, "objectEndDate": 1787,
        "classification": "Paintings", "department": "European Paintings",
        "artistDisplayName": "Jacques Louis David", "additionalImages": ["a", "b"],
    })
    assert parsed is not None
    assert parsed.source_id == "met:436105"
    assert parsed.metadata["date_begin"] == 1787
    assert parsed.metadata["classification"] == "Paintings"
    assert parsed.metadata["license"] == "CC0"
    assert parsed.metadata["additional_images"] == 2
    assert parsed.variants["small"].endswith("x-small.jpg")


@pytest.mark.asyncio
async def test_met_rejects_a_filter_it_does_not_support():
    """Silently ignoring an unknown filter would return a haystack, not an error."""
    from setwall.sources import MetMuseumSource

    with pytest.raises(SetwallError, match="does not filter on"):
        await MetMuseumSource().search("chair", filters={"vibe": "moody"})


@pytest.mark.asyncio
async def test_met_refuses_to_enumerate_the_collection():
    from setwall.sources import MetMuseumSource

    with pytest.raises(SetwallError, match="not enumerable"):
        await MetMuseumSource().fetch("met:")


# ─── Smithsonian ───

def test_si_record_without_an_image_is_dropped():
    assert _si_image({"id": "x", "content": {"descriptiveNonRepeating": {}}}) is None


def test_si_record_with_an_image_is_kept():
    parsed = _si_image({
        "id": "edanmdm-1", "title": "A chair", "unitCode": "CHNDM",
        "content": {"descriptiveNonRepeating": {
            "record_link": "https://si.edu/object/1",
            "online_media": {"media": [
                {"type": "Images", "content": "https://ids.si.edu/full.jpg",
                 "thumbnail": "https://ids.si.edu/thumb.jpg",
                 "usage": {"access": "CC0"}},
            ]},
        }},
    })
    assert parsed is not None
    assert parsed.image_url == "https://ids.si.edu/full.jpg"
    assert parsed.metadata["license"] == "CC0"


# ─── dispatch ───

@pytest.mark.parametrize(
    "ref,name",
    [
        ("https://www.are.na/x/y", "arena"),
        ("arena:some-slug", "arena"),
        ("met:436105", "met"),
        ("si:chair", "smithsonian"),
        ("upload:12", "archive"),
        ("file:///tmp/export.zip", "archive"),
        ("/Users/me/Downloads/cosmos-export.zip", "archive"),
        ("archive:/srv/selects", "archive"),
    ],
)
def test_refs_dispatch_to_the_right_source(ref, name):
    assert get_source(ref).name == name


def test_an_unknown_ref_lists_what_is_wired():
    with pytest.raises(SetwallError, match="arena"):
        get_source("ftp://nope/whatever")
