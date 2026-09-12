"""The edit pipeline: planning (pure), the marker store, rendering through the
shared generation core, and export command building — ffmpeg mocked."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from setwall import edit
from setwall.database import init_db
from setwall.edit import (
    Candidate,
    Cut,
    EditError,
    PlanParams,
    Segment,
    build_segments,
    concat_command,
    cuts_from_boundaries,
    density_of,
    mux_command,
    plan_transitions,
    segment_commands,
)
from setwall.identity import _LOCAL_OWNER, Account

BOUNDARIES = [4.0, 12.0, 12.4, 12.8, 13.1, 21.0, 33.0, 47.0]


class TestPlanning:
    def test_cuts_from_boundaries_indexes_and_gaps(self) -> None:
        cuts = cuts_from_boundaries([*BOUNDARIES, 0.0, 61.0], 60_000)
        assert [c.timestamp_ms for c in cuts][:2] == [4000, 12000]
        assert cuts[0].cut_gap_ms == 8000 and cuts[-1].cut_gap_ms == 13_000
        assert len(cuts) == 8  # 0.0 and past-the-end dropped

    def test_density_tiers(self) -> None:
        cuts = cuts_from_boundaries(BOUNDARIES, 60_000)
        tiers = density_of(cuts, 10_000)
        assert tiers[2] == ("medium", 3) and tiers[0][0] == "low"
        assert tiers[5] == ("low", 0)
        assert density_of(cuts, 30_000)[2][0] == "high"

    def test_plan_prefers_large_gaps_with_spacing(self) -> None:
        cuts = cuts_from_boundaries(BOUNDARIES, 60_000)
        cands = plan_transitions(cuts, PlanParams(), duration_ms=60_000)
        assert [c.timestamp_ms for c in cands] == [4000, 33_000]
        assert all(isinstance(c, Candidate) for c in cands)
        first = cands[0]
        assert (first.in_point_ms, first.out_point_ms) == (2500, 5500)
        assert first.planned_duration_s == 3.0 and first.density == "low"
        # tighter windows admit more; the cap bounds it
        more = plan_transitions(cuts, PlanParams(max_density_ms=8000), duration_ms=60_000)
        assert [c.timestamp_ms for c in more] == [4000, 21_000, 33_000, 47_000]
        assert len(plan_transitions(cuts, PlanParams(max_density_ms=8000, max_markers=2))) == 2

    def test_buffers_clamp_into_small_gaps_and_never_overlap(self) -> None:
        cuts = [Cut(0, 5000, 2000), Cut(1, 7000, 30_000)]
        cands = plan_transitions(cuts, PlanParams(min_cut_gap_ms=1000, max_density_ms=1000,
                                                   min_candidate_spacing_ms=1000))
        assert [c.timestamp_ms for c in cands] == [5000, 7000]
        a, b = cands
        assert a.buffer_before_ms + a.buffer_after_ms == 2000  # clamped to the gap
        assert b.in_point_ms >= a.out_point_ms  # lead-in shrunk, no overlap

    def test_params_reject_unknown_keys(self) -> None:
        with pytest.raises(EditError, match="Unknown plan params"):
            PlanParams.of({"speed": 3})
        assert PlanParams.of({"max_markers": "4"}).max_markers == 4


class TestExportCommands:
    def test_segments_interleave_source_and_fitted_clips(self) -> None:
        markers = [
            {"id": 1, "in_point_ms": 2500, "out_point_ms": 5500, "clip_path": "/c1.mp4"},
            {"id": 2, "in_point_ms": 30_000, "out_point_ms": 34_000, "clip_path": None},
            {"id": 3, "in_point_ms": 40_000, "out_point_ms": 43_000, "clip_path": "/c3.mp4"},
        ]
        segs = build_segments(60_000, markers)
        assert [(s.kind, s.start_ms, s.end_ms) for s in segs] == [
            ("source", 0, 2500), ("clip", 2500, 5500), ("source", 5500, 40_000),
            ("clip", 40_000, 43_000), ("source", 43_000, 60_000),
        ]
        assert sum(s.length_ms for s in segs) == 60_000
        cmds = segment_commands("ffmpeg", Path("/src.mp4"), segs, Path("/w"))
        src_cmd, out = cmds[0]
        assert src_cmd[:8] == ["ffmpeg", "-y", "-ss", "0.000", "-t", "2.500", "-i", "/src.mp4"]
        assert out.name == "seg_000.mp4" and "-an" in src_cmd
        clip_cmd, _ = cmds[1]
        assert "/c1.mp4" in clip_cmd and "-t" in clip_cmd
        assert any(a.startswith("tpad=stop_mode=clone") for a in clip_cmd)

    def test_concat_and_mux(self) -> None:
        concat = concat_command("ffmpeg", Path("/l.txt"), Path("/o.mp4"))
        assert concat[-3:] == ["-c", "copy", "/o.mp4"]
        cmd = mux_command("ffmpeg", Path("/v.mp4"), Path("/src.mp4"),
                          [("/s1.mp3", 4000), ("/s2.mp3", 33_000)], Path("/final.mp4"))
        fc = cmd[cmd.index("-filter_complex") + 1]
        assert "[2:a]adelay=4000|4000[s0]" in fc and "[3:a]adelay=33000|33000[s1]" in fc
        assert "[1:a][s0][s1]amix=inputs=3:normalize=0[a]" in fc
        assert cmd[-1] == "/final.mp4" and "-shortest" in cmd
        silent = mux_command("ffmpeg", Path("/v.mp4"), Path("/src.mp4"), [], Path("/f.mp4"),
                             has_source_audio=False)
        assert "-an" in silent and "-filter_complex" not in silent
        one = mux_command("ffmpeg", Path("/v.mp4"), Path("/src.mp4"), [], Path("/f.mp4"))
        assert "[1:a]anull[a]" in one[one.index("-filter_complex") + 1]
        assert Segment("clip", 0, 10, "/c").length_ms == 10


@pytest.fixture
async def db(tmp_path: Path) -> Any:
    conn = await init_db(str(tmp_path / "edit.sqlite"))
    await edit.init_edit_schema(conn)
    yield conn
    await conn.close()


@pytest.fixture
def source(tmp_path: Path) -> Path:
    p = tmp_path / "clip.mp4"
    p.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32)
    return p


@pytest.fixture
def fake_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """No ffmpeg in the sandbox: probe/shots/frames are scripted, commands recorded."""
    calls: list[list[str]] = []

    async def probe(path: Path) -> dict[str, Any]:
        return {"duration_ms": 60_000, "fps": 24.0, "width": 1920, "height": 1080}

    async def shots(path: Path, *, threshold: float = 0.3) -> list[float]:
        return list(BOUNDARIES)

    async def run(args: list[str]) -> tuple[int, str, str]:
        calls.append(args)
        if args[0] == "ffmpeg" and "-frames:v" in args:
            Path(args[-1]).parent.mkdir(parents=True, exist_ok=True)
            Path(args[-1]).write_bytes(b"\xff\xd8\xff" + b"\x00" * 8)
        elif args[0] == "ffmpeg":
            Path(args[-1]).parent.mkdir(parents=True, exist_ok=True)
            Path(args[-1]).write_bytes(b"mp4")
        elif args[0] == "ffprobe":
            return 0, json.dumps({"streams": [{"codec_type": "audio"}]}), ""
        return 0, "", ""

    monkeypatch.setattr(edit, "probe_media", probe)
    monkeypatch.setattr(edit, "detect_shots", shots)
    monkeypatch.setattr(edit, "_run", run)
    monkeypatch.setattr(edit, "_tool", lambda name: name)
    monkeypatch.setenv("SETWALL_DATA_DIR", str(Path.cwd() / ".pytest-edit-data"))
    return calls


SCOPE = {"owner_id": "local-owner", "is_owner": True}


class TestStore:
    @pytest.mark.asyncio
    async def test_register_cuts_markers(
        self, db: Any, source: Path, fake_ffmpeg: list[list[str]], tmp_path: Path
    ) -> None:
        monkeypatch_dir = tmp_path / "data"
        edit._data_root = lambda: monkeypatch_dir  # type: ignore[assignment]
        e = await edit.register_edit(db, str(source), owner_id="local-owner", name="Clip")
        assert e["duration_ms"] == 60_000 and e["name"] == "Clip" and e["cuts"] == []
        cuts = await edit.detect_cuts(db, e["id"], **SCOPE)
        assert [c["timestamp_ms"] for c in cuts][:3] == [4000, 12_000, 12_400]
        assert Path(cuts[0]["frame_before_path"]).exists()
        again = await edit.detect_cuts(db, e["id"], **SCOPE)
        assert len(again) == len(cuts)  # reused, not re-detected

        m = await edit.add_marker(db, e["id"], timestamp_ms=33_000, **SCOPE)
        assert (m["in_point_ms"], m["out_point_ms"]) == (31_500, 34_500)
        assert m["frame_a_path"] and Path(m["frame_a_path"]).exists()
        v = await edit.add_marker(db, e["id"], timestamp_ms=50_000, kind="vfx_treatment", **SCOPE)
        assert (v["in_point_ms"], v["out_point_ms"]) == (47_500, 52_500)
        with pytest.raises(EditError, match="overlaps marker"):
            await edit.add_marker(db, e["id"], timestamp_ms=34_000, **SCOPE)
        with pytest.raises(EditError, match="outside"):
            await edit.add_marker(db, e["id"], timestamp_ms=70_000, **SCOPE)

        moved = await edit.update_marker(db, e["id"], m["id"], timestamp_ms=21_000, **SCOPE)
        assert (moved["in_point_ms"], moved["out_point_ms"]) == (19_500, 22_500)
        await edit.remove_marker(db, e["id"], v["id"], **SCOPE)
        detail = await edit.get_edit(db, e["id"], **SCOPE)
        assert [x["id"] for x in detail["markers"]] == [m["id"]]

        # token accounts see only their own edits
        with pytest.raises(EditError, match="not found on this account"):
            await edit.get_edit(db, e["id"], owner_id="someone-else", is_owner=False)
        assert await edit.list_edits(db, owner_id="x", is_owner=False) == []
        assert len(await edit.list_edits(db, **SCOPE)) == 1

    @pytest.mark.asyncio
    async def test_plan_apply_render_export(
        self, db: Any, source: Path, fake_ffmpeg: list[list[str]], tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        edit._data_root = lambda: tmp_path / "data"  # type: ignore[assignment]
        e = await edit.register_edit(db, str(source), owner_id="local-owner")
        await edit.detect_cuts(db, e["id"], **SCOPE)
        detail = await edit.get_edit(db, e["id"], **SCOPE)
        cuts = [Cut(c["cut_index"], c["timestamp_ms"], c["cut_gap_ms"]) for c in detail["cuts"]]
        cands = plan_transitions(cuts, PlanParams(), duration_ms=60_000)
        created = await edit.apply_plan(db, e["id"], cands, **SCOPE)
        assert [m["timestamp_ms"] for m in created] == [4000, 33_000]

        # render through a scripted generation core
        seen: dict[str, Any] = {}

        async def fake_generate(db_, account, profile, refs, scene, **kw: Any) -> dict[str, Any]:
            seen.update(profile=profile.key, refs=[r.local_path for r in refs], scene=scene, kw=kw)
            return {
                "job": {"state": "succeeded", "output_url": "https://cdn/x.mp4"},
                "ledger_asset_id": 77, "sent": {"model": profile.key}, "routing": None,
                "narrowing": None,
            }

        async def fake_persist(url: str, kind: str, mime_type: str = "video/mp4",
                               timeout: float = 120.0) -> tuple[str, str, int]:
            p = tmp_path / "clip_out.mp4"
            p.write_bytes(b"mp4")
            return str(p), "sha", 3

        monkeypatch.setattr("setwall.pipeline.generate_from_refs", fake_generate)
        monkeypatch.setattr("setwall.generation.asset_store.persist_video_url", fake_persist)
        marker = created[1]
        out = await edit.render_marker(db, _LOCAL_OWNER, e["id"], marker["id"])
        assert out["marker"]["status"] == "rendered" and out["marker"]["ledger_asset_id"] == 77
        assert seen["profile"] == edit.DEFAULT_MODEL and len(seen["refs"]) == 2
        assert seen["kw"]["duration_s"] == 3.0 and "no cut" in seen["scene"]
        assert seen["kw"]["flight_key"][1] == "edit"

        # a moved region drops the clip and goes back to pending
        moved = await edit.update_marker(db, e["id"], marker["id"], timestamp_ms=34_000, **SCOPE)
        assert moved["status"] == "pending" and moved["clip_path"] is None
        await edit.render_marker(db, _LOCAL_OWNER, e["id"], marker["id"], scene="whip to black")
        assert seen["scene"] == "whip to black"

        # sound attaches by file and rides the export mux
        sfx = tmp_path / "hit.mp3"
        sfx.write_bytes(b"id3")
        with_sfx = await edit.attach_sound(db, e["id"], marker["id"], path=str(sfx), **SCOPE)
        assert with_sfx["sfx_path"] == str(sfx)
        with pytest.raises(EditError, match="readable file"):
            await edit.attach_sound(db, e["id"], marker["id"], path="/nope.mp3", **SCOPE)

        fake_ffmpeg.clear()
        result = await edit.export_edit(db, e["id"], **SCOPE)
        kinds = [s["kind"] for s in result["segments"]]
        assert kinds == ["source", "clip", "source"] and result["sound_effects"] == 1
        assert Path(result["path"]).name == "clip_setwall.mp4"
        mux = fake_ffmpeg[-1]
        assert "amix=inputs=2:normalize=0[a]" in mux[mux.index("-filter_complex") + 1]
        exports = (await edit.get_edit(db, e["id"], **SCOPE))["exports"]
        assert exports[0]["status"] == "done"

    @pytest.mark.asyncio
    async def test_render_refuses_without_key_or_frames(
        self, db: Any, source: Path, fake_ffmpeg: list[list[str]], tmp_path: Path
    ) -> None:
        edit._data_root = lambda: tmp_path / "data"  # type: ignore[assignment]
        e = await edit.register_edit(db, str(source), owner_id="acct-9")
        m = await edit.add_marker(db, e["id"], timestamp_ms=10_000, owner_id="acct-9",
                                 is_owner=False, capture_frames=False)
        hosted = Account(id="acct-9", email="h@x.y", tier="studio")
        with pytest.raises(EditError, match="No fal key"):
            await edit.render_marker(db, hosted, e["id"], m["id"])
        hosted.provider_keys["fal"] = "fk"
        with pytest.raises(EditError, match="no boundary frames"):
            await edit.render_marker(db, hosted, e["id"], m["id"])
        with pytest.raises(EditError, match="image_to_video"):
            await edit.render_marker(db, hosted, e["id"], m["id"], model="runway/gen4_image")


class TestTools:
    @pytest.mark.asyncio
    async def test_tool_round_trip(
        self, db: Any, source: Path, fake_ffmpeg: list[list[str]], tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("SETWALL_TRANSPORT", "stdio")
        edit._data_root = lambda: tmp_path / "data"  # type: ignore[assignment]
        ctx = MagicMock()
        ctx.request_context.lifespan_context = {"db": db, "accounts": MagicMock(), "browser": None}
        ctx.request_context.request = None
        created = await edit.create_edit(str(source), name="T", ctx=ctx)
        assert created["duration_ms"] == 60_000 and len(created["cuts"]) == 8
        planned = await edit.plan_edit(created["edit_id"], params={"max_density_ms": 8000},
                                       apply=True, ctx=ctx)
        assert [c["timestamp_ms"] for c in planned["candidates"]] == [4000, 21_000, 33_000, 47_000]
        assert len(planned["markers"]) == 4
        status = await edit.edit_status(created["edit_id"], ctx=ctx)
        assert len(status["markers"]) == 4
        bad = await edit.plan_edit(created["edit_id"], params={"nope": 1}, ctx=ctx)
        assert bad["error"] and "Unknown plan params" in bad["message"]
        first_id = planned["markers"][0]["id"]
        gone = await edit.remove_edit_marker(created["edit_id"], first_id, ctx=ctx)
        assert gone == {"removed": first_id}
        listed = await edit.list_edits_tool(ctx=ctx)
        assert listed["edits"][0]["id"] == created["edit_id"]
