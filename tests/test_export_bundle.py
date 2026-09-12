"""export_bundle.py: the ranked file bundle (bridge build 01) and its tool."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from PIL import Image

from setwall import export_bundle as eb
from setwall.database import init_db, upsert_board


def _pngs(tmp_path: Path, n: int = 3) -> list[Path]:
    out = []
    for i in range(n):
        p = tmp_path / f"img{i}.png"
        Image.new("RGB", (64 + 8 * i, 48), (10 * i, 120, 200)).save(p, "PNG")
        out.append(p)
    return out


def _result(paths: list[Path]) -> dict[str, Any]:
    return {
        "scene": "neon alley at night", "model": "fal/seedance_2_5_ref2v", "capacity": 4,
        "event_id": 11,
        "selection": {"images": [
            {"position": i, "content_hash": f"{i:064x}", "relevance": 0.9 - 0.1 * i}
            for i in range(len(paths))
        ]},
        "images": [
            {"position": i, "url": f"https://cdn.example/{i}.png", "local_path": str(p),
             "why": f"reason {i}"}
            for i, p in enumerate(paths)
        ],
    }


class TestPlan:
    def test_names_roles_and_caps(self, tmp_path: Path) -> None:
        paths = _pngs(tmp_path)
        items = eb.plan_bundle(_result(paths), roles=["Hero", None, "palette"])
        assert [i.name for i in items] == ["01_hero.png", "02_ref.png", "03_palette.png"]
        assert items[0].content_hash == f"{0:064x}" and items[2].relevance == pytest.approx(0.7)
        assert items[1].why == "reason 1" and items[1].url.endswith("/1.png")
        capped = eb.plan_bundle(_result(paths), max_refs=2)
        assert [i.rank for i in capped] == [1, 2]
        # out-of-order positions are re-ranked by position, never by list order
        shuffled = _result(paths)
        shuffled["images"].reverse()
        assert eb.plan_bundle(shuffled)[0].source_path == str(paths[0])

    def test_refusals(self, tmp_path: Path) -> None:
        paths = _pngs(tmp_path)
        with pytest.raises(eb.BundleError, match="file-safe"):
            eb.plan_bundle(_result(paths), roles=["../etc"])
        with pytest.raises(eb.BundleError, match="no local files"):
            eb.plan_bundle({"images": [{"position": 0, "local_path": ""}]})
        assert eb.normalize_roles(None, 2) == ["ref", "ref"]
        assert eb.slugify("Neon Alley — at night!!") == "neon-alley-at-night"
        assert eb.slugify("###") == "bundle"

    def test_digest_is_stable_and_order_sensitive(self, tmp_path: Path) -> None:
        items = eb.plan_bundle(_result(_pngs(tmp_path)))
        assert eb.bundle_digest(items, "s") == eb.bundle_digest(items, "s")
        assert eb.bundle_digest(items, "s") != eb.bundle_digest(list(reversed(items)), "s")
        assert eb.bundle_digest(items, "s") != eb.bundle_digest(items, "t")


class TestWrite:
    def test_bundle_on_disk(self, tmp_path: Path) -> None:
        paths = _pngs(tmp_path)
        items = eb.plan_bundle(_result(paths), roles=["hero"])
        report = eb.write_bundle(
            items, tmp_path / "out", scene="neon alley", model="fal/x", capacity=4,
            destination_title="Bundle", naming_convention="NN_role.ext",
            guards=("anchor the final framing",), selection={"k": 3},
        )
        out = tmp_path / "out"
        assert sorted(p.name for p in out.iterdir()) == [
            "01_hero.png", "02_ref.png", "03_ref.png", "bundle.zip", "cheatsheet.txt",
            "contact_sheet.png", "selection.json",
        ]
        assert [f["name"] for f in report["files"]] == ["01_hero.png", "02_ref.png", "03_ref.png"]
        assert report["files"][0]["mime_type"] == "image/png" and report["files"][0]["bytes"] > 0
        with Image.open(report["contact_sheet"]) as sheet:
            assert sheet.format == "PNG" and sheet.width == 3 * 220
        cheat = Path(report["cheatsheet"]).read_text()
        assert "scene: neon alley" in cheat and "model: fal/x (capacity 4)" in cheat
        assert "01_hero.png  (hero) — reason 0 — https://cdn.example/0.png" in cheat
        assert "@Image1 (hero):" in cheat and "@Image3 (ref):" in cheat
        assert "- anchor the final framing" in cheat and "naming: NN_role.ext" in cheat
        sel = json.loads(Path(report["selection_file"]).read_text())
        assert sel["selection"] == {"k": 3} and sel["items"][0]["rank"] == 1
        with zipfile.ZipFile(report["zip"]) as zf:
            assert sorted(zf.namelist()) == [
                "01_hero.png", "02_ref.png", "03_ref.png", "cheatsheet.txt",
                "contact_sheet.png", "selection.json",
            ]

    def test_sheet_survives_an_unreadable_file(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.png"
        bad.write_bytes(b"not an image")
        item = eb.BundleItem(1, "ref", "01_ref.png", str(bad), None, "", None, None)
        out = eb.render_ranked_sheet([item], tmp_path / "sheet.png")
        assert out.is_file()


class TestTool:
    @pytest.mark.asyncio
    async def test_export_selection_tool(self, tmp_path: Path,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
        from setwall import export_bundle, pipeline, server

        monkeypatch.setenv("SETWALL_TRANSPORT", "stdio")
        monkeypatch.setenv("GENERATED_ASSETS_DIR", str(tmp_path / "gen"))
        paths = _pngs(tmp_path)
        canned = _result(paths)
        calls: list[dict[str, Any]] = []

        async def fake_select(**kw: Any) -> dict[str, Any]:
            calls.append(kw)
            return canned

        monkeypatch.setattr(pipeline, "select_references", fake_select)
        db = await init_db(str(tmp_path / "b.sqlite"))
        try:
            await upsert_board(db, "https://pinterest.com/u/neon", "neon", 3, "2026-09-02")
            ctx = MagicMock()
            ctx.request_context.lifespan_context = {"db": db, "accounts": None, "browser": None}
            ctx.request_context.request = None
            out = await export_bundle.export_selection(
                "https://pinterest.com/u/neon", "neon alley at night", roles=["hero"],
                out_dir=str(tmp_path / "chosen"), ctx=ctx,
            )
            assert not out.get("error"), out
            assert calls[0]["k"] is None and calls[0]["curate"] is False
            assert out["dir"] == str(tmp_path / "chosen")  # the owner's out_dir is honoured
            assert [f["name"] for f in out["files"]] == ["01_hero.png", "02_ref.png", "03_ref.png"]
            assert out["files"][0]["asset_id"] and out["files"][0]["url"] is None  # stdio: no base
            assert out["zip"]["name"] == "bundle.zip" and out["naming_convention"]
            assert out["event_id"] == 11 and out["capacity"] == 4
            row = await db.execute("SELECT kind, owner_id, board_id, metadata_json FROM assets")
            kind, owner, board_id, meta = await row.fetchone()
            assert kind == "bundle_file" and owner == "local-owner" and board_id == 1
            assert json.loads(meta)["role"] == "hero"

            # a destination that is not the folder_drag tier is refused
            bad = await export_bundle.export_selection(
                "https://pinterest.com/u/neon", "x", destination="kling_web", ctx=ctx,
            )
            assert bad["error"] and "clipboard" in bad["message"]
            unknown = await export_bundle.export_selection(
                "https://pinterest.com/u/neon", "x", destination="nope", ctx=ctx,
            )
            assert unknown["error"] and "export_bundle" in unknown["message"]
            # a selection error passes straight through
            canned_err = {"error": True, "message": "Board not indexed yet"}

            async def failing(**kw: Any) -> dict[str, Any]:
                return canned_err

            monkeypatch.setattr(pipeline, "select_references", failing)
            assert (await export_bundle.export_selection("u", "x", ctx=ctx)) == canned_err
        finally:
            await db.close()
        assert any(t.name == "export_selection" for t in server.mcp._tool_manager.list_tools())
