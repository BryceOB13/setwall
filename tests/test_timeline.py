"""timeline.py: non-drop timecode, the hand-written OTIO document, the EDL —
and, when the real library is installed, proof the JSON is genuine OTIO."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from setwall import timeline as tl
from setwall.edit import Segment, build_segments


@pytest.fixture
def edit(tmp_path: Path) -> dict[str, Any]:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"mp4")
    return {"id": 7, "name": "T", "source_path": str(src), "duration_ms": 60_000,
            "fps": 24.0, "width": 1920, "height": 1080, "board_url": None}


@pytest.fixture
def markers(tmp_path: Path) -> list[dict[str, Any]]:
    clip = tmp_path / "rendered.mp4"
    clip.write_bytes(b"mp4")
    sfx = tmp_path / "whoosh.mp3"
    sfx.write_bytes(b"mp3")
    return [
        {"id": 1, "kind": "transition", "timestamp_ms": 4_000, "in_point_ms": 2_500,
         "out_point_ms": 5_500, "prompt": "a slow push through smoke", "status": "rendered",
         "clip_path": str(clip), "model": "fal/x", "ledger_asset_id": 9,
         "sfx_path": str(sfx), "sfx_asset_id": 3},
        {"id": 2, "kind": "vfx_treatment", "timestamp_ms": 33_000, "in_point_ms": 30_500,
         "out_point_ms": 35_500, "prompt": None, "note": "regrade", "status": "pending",
         "clip_path": None},
    ]


class TestTime:
    def test_timecode_table(self) -> None:
        assert tl.timecode(0, 24) == "00:00:00:00"
        assert tl.timecode(4_000, 24) == "00:00:04:00"
        assert tl.timecode(4_500, 24) == "00:00:04:12"
        assert tl.timecode(3_661_000, 24) == "01:01:01:00"
        assert tl.timecode(1_000, 23.976) == "00:00:01:00"  # 23.976 frames → 24 nominal
        assert tl.timecode(1_000, 29.97) == "00:00:01:00"  # non-drop: no ';'
        assert tl.frames(1_000, 29.97) == 30 and tl.nominal_fps(59.94) == 60
        assert tl.frames(-5, 24) == 0 and tl.frames(41, 24) == 1
        assert tl.timecode(500, None) == "00:00:00:12"  # DEFAULT_FPS

    def test_file_url_is_absolute(self, tmp_path: Path) -> None:
        assert tl.file_url(tmp_path / "a b.mp4").startswith("file:///")


class TestOtio:
    def test_document_shape(self, edit: dict[str, Any], markers: list[dict[str, Any]]) -> None:
        segments = build_segments(60_000, markers)
        assert [s.kind for s in segments] == ["source", "clip", "source"]
        doc = tl.build_otio(edit, segments, markers, [{"cut_index": 0, "timestamp_ms": 4_000}],
                            include_cuts=True, export_path="/x/out.mp4",
                            sfx_durations={1: 1.5})
        assert doc["OTIO_SCHEMA"] == "Timeline.1" and doc["name"] == "T"
        video, audio = doc["tracks"]["children"]
        assert video["kind"] == "Video" and audio["kind"] == "Audio"
        clips = video["children"]
        assert [c["OTIO_SCHEMA"] for c in clips] == ["Clip.2"] * 3
        # source run 0-2.5 s: from frame 0 for 60 frames, referencing the source file
        assert clips[0]["source_range"]["start_time"]["value"] == 0
        assert clips[0]["source_range"]["duration"]["value"] == 60
        assert clips[0]["media_references"]["DEFAULT_MEDIA"]["target_url"].endswith("clip.mp4")
        available = clips[0]["media_references"]["DEFAULT_MEDIA"]["available_range"]
        assert available["duration"]["value"] == 1440
        # the inserted clip: from ITS frame 0 for the region's 72 frames (3 s @ 24)
        assert clips[1]["source_range"]["start_time"]["value"] == 0
        assert clips[1]["source_range"]["duration"]["value"] == 72
        assert clips[1]["media_references"]["DEFAULT_MEDIA"]["target_url"].endswith("rendered.mp4")
        assert clips[1]["metadata"]["setwall"]["marker_id"] == 1
        assert clips[1]["metadata"]["setwall"]["prompt"] == "a slow push through smoke"
        # trailing source run starts at 5.5 s = frame 132
        assert clips[2]["source_range"]["start_time"]["value"] == 132
        assert clips[2]["source_range"]["duration"]["value"] == 1308
        assert sum(c["source_range"]["duration"]["value"] for c in clips) == 1440
        # markers: two rows + one cut
        mk = video["markers"]
        assert [m["name"] for m in mk] == ["transition", "vfx_treatment", "cut 000"]
        assert [m["color"] for m in mk] == ["CYAN", "MAGENTA", "WHITE"]
        assert mk[0]["marked_range"]["start_time"]["value"] == 60
        assert mk[0]["marked_range"]["duration"]["value"] == 72
        assert mk[0]["comment"] == "a slow push through smoke" and mk[1]["comment"] == "regrade"
        assert mk[2]["marked_range"]["duration"]["value"] == 1  # never zero-length
        # the SFX track: a gap to 4 s then a 36-frame clip
        assert [c["OTIO_SCHEMA"] for c in audio["children"]] == ["Gap.1", "Clip.2"]
        assert audio["children"][0]["source_range"]["duration"]["value"] == 96
        assert audio["children"][1]["source_range"]["duration"]["value"] == 36
        assert doc["metadata"]["setwall"]["export_path"] == "/x/out.mp4"
        assert doc["metadata"]["setwall"]["non_drop_frame"] is True

    def test_no_cuts_no_sfx_no_audio_track(self, edit: dict[str, Any],
                                          markers: list[dict[str, Any]]) -> None:
        doc = tl.build_otio(edit, build_segments(60_000, markers), markers, [])
        assert len(doc["tracks"]["children"]) == 1
        assert len(doc["tracks"]["children"][0]["markers"]) == 2
        # dict segments work too, and empty ones are skipped
        doc2 = tl.build_otio(edit, [{"kind": "source", "start_ms": 0, "end_ms": 0},
                                    {"kind": "source", "start_ms": 0, "end_ms": 1000}], [], [])
        assert len(doc2["tracks"]["children"][0]["children"]) == 1

    def test_write_round_trips_json(self, tmp_path: Path, edit: dict[str, Any]) -> None:
        out = tl.write_otio(tmp_path / "t.otio", tl.build_otio(edit, [], [], []))
        assert json.loads(out.read_text())["OTIO_SCHEMA"] == "Timeline.1"

    def test_real_library_reads_it(self, edit: dict[str, Any],
                                   markers: list[dict[str, Any]]) -> None:
        """The proof the hand-written JSON is genuine OpenTimelineIO."""
        otio = pytest.importorskip("opentimelineio")
        doc = tl.build_otio(edit, build_segments(60_000, markers), markers,
                            [{"cut_index": 0, "timestamp_ms": 4_000}], include_cuts=True,
                            sfx_durations={1: 1.5})
        timeline = otio.adapters.read_from_string(json.dumps(doc), "otio_json")
        assert timeline.duration().value == 1440
        video = timeline.video_tracks()[0]
        assert [m.name for m in video.markers] == ["transition", "vfx_treatment", "cut 000"]
        assert [c.name for c in video] == ["source 001", "setwall transition 1", "source 003"]
        assert video[1].media_reference.target_url.endswith("rendered.mp4")
        assert video[1].source_range.duration.value == 72
        assert timeline.audio_tracks()[0].duration().value == 96 + 36
        # and it serialises back out through the library unchanged in shape
        assert "Timeline.1" in otio.adapters.write_to_string(timeline, "otio_json")


class TestEdl:
    def test_events_and_locators(self, edit: dict[str, Any], markers: list[dict[str, Any]]) -> None:
        text = tl.build_edl(edit, build_segments(60_000, markers), markers)
        lines = text.splitlines()
        assert lines[0] == "TITLE: T" and lines[1] == "FCM: NON-DROP FRAME"
        events = [ln for ln in lines if ln[:3].isdigit()]
        assert len(events) == 3
        assert events[0].startswith("001  SRC      V     C        00:00:00:00 00:00:02:12 "
                                    "01:00:00:00 01:00:02:12")
        assert events[1].startswith("002  SW0001   V     C        00:00:00:00 00:00:03:00 "
                                    "01:00:02:12 01:00:05:12")
        assert events[2].endswith("01:00:05:12 01:01:00:00")
        assert "* FROM CLIP NAME: clip.mp4" in lines and "* FROM CLIP NAME: rendered.mp4" in lines
        assert "* SETWALL MARKER 1 transition: a slow push through smoke" in lines
        assert "* LOC: 01:00:02:12 CYAN transition 1" in lines
        assert "* LOC: 01:00:30:12 MAGENTA vfx_treatment 2" in lines
        assert tl.build_edl(edit, [Segment("source", 0, 0)], [], title="x").count("\n") == 3
