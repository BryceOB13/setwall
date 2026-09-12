"""The export-archive source: a user's own zip or folder as a board.

What these guard: only image entries come out, zip-slip entries and
symlinks never land, oversize archives are refused before extraction,
extraction is idempotent, ``file://`` reads are gated on ``local_ok``, and a
token account reaches an archive only through its own upload.
"""

from __future__ import annotations

import io
import os
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from setwall import pipeline
from setwall.database import get_board_by_url, init_db, insert_asset
from setwall.exceptions import SetwallError
from setwall.identity import Account
from setwall.projects import ProjectStore
from setwall.scraper import download_image
from setwall.sources import get_source
from setwall.sources.archive import (
    ArchiveSource,
    describe,
    extract_archive,
    list_images,
    local_path_of,
)
from setwall.sources.base import Ownership


def _png(color=(10, 200, 30), size=(6, 4)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def _folder(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "a.png").write_bytes(_png((1, 2, 3)))
    (root / "B.JPG").write_bytes(_png((4, 5, 6)))
    (root / "notes.txt").write_text("not an image")
    (root / ".hidden.png").write_bytes(_png((7, 8, 9)))
    (root / "__MACOSX").mkdir()
    (root / "__MACOSX" / "._a.png").write_bytes(b"junk")
    (root / "sub").mkdir()
    (root / "sub" / "c.webp").write_bytes(_png((9, 9, 9)))
    os.symlink(root / "a.png", root / "link.png")
    return root


def _zip(path: Path, *, extra: dict[str, bytes] | None = None) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("export/one.png", _png((1, 1, 1)))
        zf.writestr("export/two.jpeg", _png((2, 2, 2)))
        zf.writestr("export/readme.md", "hi")
        zf.writestr("__MACOSX/export/._one.png", b"resource fork")
        zf.writestr("export/.DS_Store", b"x")
        zf.writestr("export/dir/", b"")
        for name, data in (extra or {}).items():
            zf.writestr(name, data)
    return path


def test_folder_listing_keeps_only_real_image_files(tmp_path):
    root = _folder(tmp_path / "selects")
    files, truncated = list_images(root, limit=10)
    assert [f.relative_to(root).as_posix() for f in files] == ["B.JPG", "a.png", "sub/c.webp"]
    assert not truncated
    files, truncated = list_images(root, limit=2)
    assert len(files) == 2 and truncated


def test_zip_extraction_is_idempotent_and_refuses_zip_slip(tmp_path, monkeypatch):
    monkeypatch.setenv("SETWALL_DATA_DIR", str(tmp_path / "data"))
    zp = _zip(tmp_path / "cosmos.zip", extra={"../escape.png": _png(), "abs/../../x.png": _png()})
    target = extract_archive(zp)
    assert target.parent == tmp_path / "data" / "archives"
    got = sorted(p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file())
    assert got == [".setwall-extracted", "export/one.png", "export/two.jpeg"]
    assert not (tmp_path / "data" / "escape.png").exists()
    assert not (tmp_path / "x.png").exists()
    marker = target / ".setwall-extracted"
    stamp = marker.read_text()
    assert extract_archive(zp) == target and marker.read_text() == stamp  # no re-extraction


def test_oversize_archives_are_refused_before_extraction(tmp_path, monkeypatch):
    monkeypatch.setenv("SETWALL_DATA_DIR", str(tmp_path / "data"))
    zp = _zip(tmp_path / "big.zip")
    monkeypatch.setenv("SETWALL_MAX_ARCHIVE_MB", "0")
    with pytest.raises(SetwallError, match="SETWALL_MAX_ARCHIVE_MB"):
        extract_archive(zp)
    monkeypatch.delenv("SETWALL_MAX_ARCHIVE_MB")
    monkeypatch.setenv("SETWALL_MAX_ARCHIVE_FILES", "1")
    with pytest.raises(SetwallError, match="SETWALL_MAX_ARCHIVE_FILES"):
        extract_archive(zp)
    assert not (tmp_path / "data" / "archives").exists()
    (tmp_path / "not.zip").write_bytes(b"PK\x03\x04 nope")
    with pytest.raises(SetwallError, match="not a zip"):
        extract_archive(tmp_path / "not.zip")
    with pytest.raises(SetwallError, match="No archive"):
        extract_archive(tmp_path / "absent.zip")


def test_refs_resolve_and_handles(tmp_path):
    src = ArchiveSource()
    assert src.ownership is Ownership.USER and not src.ownership.poolable
    assert src.local_paths and src.retention == "user-export"
    folder = _folder(tmp_path / "f")
    assert src.handles(str(folder)) and src.handles("upload:3") and src.handles("x/y.ZIP")
    assert src.handles((tmp_path / "e.zip").as_uri()) and src.handles("archive:/srv/x")
    assert not src.handles("https://www.are.na/x/y") and not src.handles("met:1")
    assert not src.handles("relative/dir")
    assert local_path_of((tmp_path / "e.zip").as_uri()) == tmp_path / "e.zip"
    assert local_path_of(f"archive:{folder}") == folder
    with pytest.raises(SetwallError, match="index_source resolves it"):
        local_path_of("upload:3")
    assert describe("upload:3")["error"]
    assert describe(str(folder))["kind"] == "folder"
    assert get_source("upload:3").name == "archive"


async def test_fetch_zip_and_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("SETWALL_DATA_DIR", str(tmp_path / "data"))
    src = ArchiveSource()
    result = await src.fetch(str(_zip(tmp_path / "milanote.zip")))
    assert [i.title for i in result.images] == ["one", "two"]
    assert all(i.image_url.startswith("file://") for i in result.images)
    assert result.images[0].metadata["relpath"] == "export/one.png"
    assert result.images[0].metadata["archive"] == "milanote.zip"
    assert result.images[0].source_id.startswith("archive:") and result.pages == 1
    again = await src.fetch(str(tmp_path / "milanote.zip"))
    assert [i.source_id for i in again.images] == [i.source_id for i in result.images]
    folder = await src.fetch(str(_folder(tmp_path / "selects")), limit=2)
    assert len(folder.images) == 2 and folder.truncated
    with pytest.raises(SetwallError, match="neither a zip"):
        await src.fetch(str(tmp_path / "selects" / "notes.txt"))
    with pytest.raises(SetwallError, match="index_source"):
        await src.fetch("upload:1")


async def test_download_image_reads_local_files_only_when_allowed(tmp_path, monkeypatch):
    p = tmp_path / "img.png"
    p.write_bytes(_png())
    with pytest.raises(SetwallError, match="file://"):
        await download_image(p.as_uri(), str(tmp_path / "data"))
    local, chash, w, h, size, mime = await download_image(p.as_uri(), str(tmp_path / "data"),
                                                          local_ok=True)
    assert Path(local).read_bytes() == p.read_bytes() and (w, h) == (6, 4)
    assert size == len(p.read_bytes())
    assert mime == "image/png" and Path(local).name == f"{chash}.png"
    with pytest.raises(SetwallError, match="No image file"):
        await download_image((tmp_path / "gone.png").as_uri(), str(tmp_path / "data"),
                             local_ok=True)
    monkeypatch.setattr("setwall.scraper._max_image_bytes", lambda: 1)
    with pytest.raises(SetwallError, match="cap"):
        await download_image(p.as_uri(), str(tmp_path / "data"), local_ok=True)


class FakeEmbedder:
    model_key = "fake/embed"
    dimensions = 4


def _ctx(db) -> SimpleNamespace:
    return SimpleNamespace(
        request_context=SimpleNamespace(lifespan_context={"db": db}, request=None)
    )


async def test_index_source_archive_paths_and_upload_scoping(tmp_path, monkeypatch):
    monkeypatch.setenv("SETWALL_DATA_DIR", str(tmp_path / "data"))
    db = await init_db(str(tmp_path / "t.sqlite"))
    try:
        embeds: list[str] = []

        async def fake_embed(lc, account, store, missing, refs, *, kind, extra_reserve=0):
            embeds.append(kind)
            if missing:
                await store.put_many(missing, np.ones((len(missing), 4), dtype=np.float32))
            return len(missing)

        monkeypatch.setattr(pipeline, "_embedder", lambda: FakeEmbedder())
        monkeypatch.setattr(pipeline, "_embed_metered", fake_embed)
        # the owner: a bare folder path works
        folder = _folder(tmp_path / "selects")
        out = await pipeline.index_source(str(folder), project="lookbook", ctx=_ctx(db))
        assert not out.get("error"), out
        assert out["images"] == 3 and out["ownership"] == "user" and out["newly_embedded"] == 3
        assert out["project"] == "lookbook" and out["source"] == "archive"
        board = await get_board_by_url(db, str(folder))
        assert board["source_type"] == "archive" and board["retention"] == "user-export"

        # a token account: bare paths are refused, its own upload works,
        # another account's upload is invisible
        hosted = Account(id="acct-1", email="a@x.y", tier="studio")
        other = Account(id="acct-2", email="b@x.y", tier="studio")
        current = {"account": hosted}

        async def fake_resolve(ctx):
            return current["account"]

        monkeypatch.setattr(pipeline, "resolve_cached", fake_resolve)
        out = await pipeline.index_source(str(folder), ctx=_ctx(db))
        assert out["error"] and "different account" in out["message"]  # the owner's board
        theirs = _folder(tmp_path / "theirs")
        out = await pipeline.index_source(str(theirs), ctx=_ctx(db))
        assert out["error"] and "/api/v1/upload" in out["message"]
        assert await get_board_by_url(db, str(theirs)) is None  # refused before any write
        (tmp_path / "uploads").mkdir()
        zp = _zip(tmp_path / "uploads" / "cosmos.zip")
        asset_id = await insert_asset(db, kind="upload", local_path=str(zp),
                                      mime_type="application/zip", owner_id="acct-1")
        out = await pipeline.index_source(
            f"upload:{asset_id}", project="lookbook", ctx=_ctx(db)
        )
        assert not out.get("error"), out
        assert out["images"] == 2 and out["board_url"] == f"upload:{asset_id}"
        # "lookbook" on the token account is its own project, not the owner's
        assert out["project"] == "lookbook"
        mine = await ProjectStore(db, hosted).get("lookbook")
        assert mine.owner_id == "acct-1"
        assert [r for _, r in mine.sources] == [f"upload:{asset_id}"]
        as_owner = Account(id="local-owner", email="o@x.y", tier="auteur")
        owners = await ProjectStore(db, as_owner).get("lookbook")
        assert owners.owner_id == "local-owner" and owners.id != mine.id
        board = await get_board_by_url(db, f"upload:{asset_id}")
        assert board["owner_id"] == "acct-1" and board["source_type"] == "archive"
        current["account"] = other
        out = await pipeline.index_source(f"upload:{asset_id}", ctx=_ctx(db))
        assert out["error"] and "different account" in out["message"]
        out = await pipeline.index_source("upload:999", ctx=_ctx(db))
        assert out["error"] and "No upload" in out["message"]
        out = await pipeline.index_source("upload:x", ctx=_ctx(db))
        assert out["error"]
        # a non-zip upload is not an archive
        vid = tmp_path / "uploads" / "r.mp4"
        vid.write_bytes(b"\x00" * 10)
        vid_id = await insert_asset(db, kind="upload", local_path=str(vid), owner_id="acct-2")
        out = await pipeline.index_source(f"upload:{vid_id}", ctx=_ctx(db))
        assert out["error"] and "zip" in out["message"]
        assert embeds == ["refs:index_source", "refs:index_source"]
        assert board["scraped_at"] <= datetime.now(UTC).isoformat()
    finally:
        await db.close()
