"""Tests for the disk budget: cache eviction, caps, and the report."""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING

from setwall import storage

if TYPE_CHECKING:
    from pathlib import Path


def _fill(dir_: Path, names_sizes: list[tuple[str, int]]) -> None:
    dir_.mkdir(parents=True, exist_ok=True)
    for i, (name, size) in enumerate(names_sizes):
        f = dir_ / name
        f.write_bytes(b"x" * size)
        # Deterministic ages: earlier in the list = older.
        stamp = time.time() - (len(names_sizes) - i) * 3600
        os.utime(f, (stamp, stamp))


def test_eviction_removes_oldest_first_until_under_cap(tmp_path):
    cache = tmp_path / "images"
    _fill(cache, [("old.jpg", 400), ("mid.jpg", 400), ("new.jpg", 400)])
    evicted = storage.enforce_image_cache_cap(cache, cap_bytes=900)
    assert evicted == 400
    assert not (cache / "old.jpg").exists()
    assert (cache / "mid.jpg").exists() and (cache / "new.jpg").exists()


def test_under_budget_evicts_nothing(tmp_path):
    cache = tmp_path / "images"
    _fill(cache, [("a.jpg", 100)])
    assert storage.enforce_image_cache_cap(cache, cap_bytes=1000) == 0
    assert (cache / "a.jpg").exists()


def test_zero_cap_disables_eviction_entirely(tmp_path):
    """0 means 'never evict', not 'evict everything' — the dangerous reading."""
    cache = tmp_path / "images"
    _fill(cache, [("a.jpg", 100), ("b.jpg", 100)])
    assert storage.enforce_image_cache_cap(cache, cap_bytes=0) == 0
    assert (cache / "a.jpg").exists() and (cache / "b.jpg").exists()


def test_missing_directory_is_not_an_error(tmp_path):
    assert storage.enforce_image_cache_cap(tmp_path / "nope", cap_bytes=100) == 0


def test_cap_env_var_garbage_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("SETWALL_IMAGE_CACHE_MB", "many")
    assert storage.image_cache_cap_bytes() == storage.DEFAULT_IMAGE_CACHE_MB * 1024 * 1024
    monkeypatch.setenv("SETWALL_IMAGE_CACHE_MB", "64")
    assert storage.image_cache_cap_bytes() == 64 * 1024 * 1024
    monkeypatch.setenv("SETWALL_IMAGE_CACHE_MB", "0")
    assert storage.image_cache_cap_bytes() == 0


def test_data_dir_honours_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SETWALL_DATA_DIR", str(tmp_path / "elsewhere"))
    assert storage.data_dir() == tmp_path / "elsewhere"
    assert storage.image_cache_dir() == tmp_path / "elsewhere" / "images"


def test_snapshot_separates_cache_from_artifacts(monkeypatch, tmp_path):
    """The report's job is the distinction: cache is disposable, artifacts are
    the only copy. Blurring them is how someone deletes a render."""
    monkeypatch.setenv("SETWALL_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("GENERATED_ASSETS_DIR", str(tmp_path / "g"))
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "d" / "wk.sqlite"))
    _fill(tmp_path / "d" / "images", [("a.jpg", 1024)])
    _fill(tmp_path / "g" / "kickbacks", [("v.mp4", 2048)])
    (tmp_path / "d" / "wk.sqlite").write_bytes(b"x" * 512)

    snap = storage.storage_snapshot()
    assert snap["image_cache"]["files"] == 1
    assert snap["generated_artifacts"]["files"] == 1
    assert "re-fetchable" in snap["image_cache"]["evictable"]
    assert "never automatic" in snap["generated_artifacts"]["evictable"]


def test_resolve_cached_image_reanchors_relative_path_in_live_cache(monkeypatch, tmp_path):
    # A pin indexed with the relative default carries "data/images/<hash>.jpg";
    # the MCP host runs the server from another cwd, so that path misses.
    cache = tmp_path / "store" / "images"
    _fill(cache, [("abc123.jpg", 10)])
    monkeypatch.setenv("SETWALL_DATA_DIR", str(tmp_path / "store"))
    monkeypatch.chdir(tmp_path / "elsewhere") if (tmp_path / "elsewhere").mkdir() is None else None
    resolved = storage.resolve_cached_image("data/images/abc123.jpg")
    assert resolved == str((cache / "abc123.jpg").resolve())


def test_resolve_cached_image_keeps_absolute_and_unknown_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("SETWALL_DATA_DIR", str(tmp_path / "store"))
    existing = tmp_path / "pic.jpg"
    existing.write_bytes(b"x")
    assert storage.resolve_cached_image(str(existing)) == str(existing)
    assert storage.resolve_cached_image("data/images/missing.jpg") == "data/images/missing.jpg"
    assert storage.resolve_cached_image(None) is None
