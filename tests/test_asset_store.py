"""Regression: persist_video_url must unpack fetch_bytes_guarded's tuple.

The first live Runway render (2026-08-31) succeeded, was billed, downloaded —
and was lost because the (bytes, content_type) tuple went into sha256 whole.
"""

from __future__ import annotations

from setwall.generation import asset_store


async def test_persist_video_url_unpacks_guarded_tuple(tmp_path, monkeypatch):
    payload = b"\x00\x00\x00\x18ftypmp42fakevideobytes"

    async def fake_guarded(url, **kwargs):
        return payload, "video/mp4"

    monkeypatch.setattr(
        "setwall.netsafety.fetch_bytes_guarded", fake_guarded
    )
    monkeypatch.setenv("GENERATED_ASSETS_DIR", str(tmp_path))
    path, _sha, size = await asset_store.persist_video_url(
        "https://example.com/v.mp4", kind="shot_video"
    )
    assert size == len(payload)
    from pathlib import Path

    p = Path(path)
    assert p.exists() and p.read_bytes() == payload
