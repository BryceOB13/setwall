"""The ComfyUI node pack's pure parts: config precedence, the client's URL
and header discipline, error mapping, and the tensor helpers."""

from __future__ import annotations

import io
import json
from typing import Any

import numpy as np
import pytest
import setwall_client as sc  # the node pack, on pythonpath via pyproject
import tensors
from PIL import Image


class FakeTransport:
    def __init__(self, responses: dict[tuple[str, str], tuple[int, bytes]] | None = None):
        self.responses = responses or {}
        self.calls: list[dict[str, Any]] = []

    def request(self, method, url, *, headers, json_body=None, data=None, timeout=120.0):
        self.calls.append({"method": method, "url": url, "headers": dict(headers),
                           "json": json_body, "data": data, "timeout": timeout})
        status, body = self.responses.get((method, url), (200, b"{}"))
        return status, {"content-type": "application/json"}, body


class TestConfig:
    def test_env_wins_over_ini(self, tmp_path):
        ini = tmp_path / "config.ini"
        ini.write_text("[setwall]\nurl = https://ini.example/\ntoken = sw_ini\n")
        cfg = sc.SetwallConfig.load(env={}, ini_path=ini)
        assert cfg.url == "https://ini.example" and cfg.token == "sw_ini"
        cfg = sc.SetwallConfig.load(env={"SETWALL_TOKEN": "sw_env"}, ini_path=ini)
        assert cfg.token == "sw_env" and cfg.url == "https://ini.example"  # url still from ini
        cfg = sc.SetwallConfig.load(env={"SETWALL_TOKEN": "sw_env", "SETWALL_URL": "http://l/"},
                                    ini_path=ini)
        assert cfg.url == "http://l"

    def test_missing_token_names_both_fixes(self, tmp_path):
        with pytest.raises(sc.SetwallConfigError, match=r"SETWALL_TOKEN.*config\.ini"):
            sc.SetwallConfig.load(env={}, ini_path=tmp_path / "absent.ini")
        with pytest.raises(sc.SetwallConfigError):
            sc.SetwallConfig.load(env={"SETWALL_URL": "http://x"}, ini_path=None)
        assert sc.SetwallConfig.load(env={"SETWALL_TOKEN": "t"}).url == sc.DEFAULT_URL

    def test_bad_ini_is_reported(self, tmp_path):
        ini = tmp_path / "config.ini"
        ini.write_text("[setwall\ntoken = x")
        with pytest.raises(sc.SetwallConfigError, match="Could not read"):
            sc.SetwallConfig.load(env={}, ini_path=ini)


class TestClient:
    def _client(self, responses=None):
        t = FakeTransport(responses)
        return sc.SetwallClient(sc.SetwallConfig("https://s.example", "sw_t"), transport=t), t

    def test_calls_carry_bearer_and_bodies(self):
        client, t = self._client()
        client.select("https://p/b", "neon", k=3, order="diverse_first")
        client.index("https://p/b", max_pins=10)
        client.keep("/srv/x.mp4", "https://p/b", title="t", keep_video=False)
        client.generate("https://p/b", "neon", model="m", dry_run=True, seed=7)
        client.export_selection("https://p/b", "neon", roles=["hero"])
        client.store_provider_key("fal", "k", model="x")
        client.upload(b"abc", "r.mp4", "video/mp4")
        client.list_edits()
        client.create_edit("https://v/x.mp4", name="n")
        client.edit(4)
        client.export_edit(4, include_cuts=True)
        client.account()
        urls = [c["url"].removeprefix("https://s.example") for c in t.calls]
        assert urls == ["/api/v1/select", "/api/v1/index", "/api/v1/keep", "/api/v1/generate",
                        "/api/v1/export", "/api/v1/provider_keys", "/api/v1/upload",
                        "/api/v1/edits", "/api/v1/edits", "/api/v1/edits/4",
                        "/api/v1/edits/4/export", "/api/v1/account"]
        assert all(c["headers"]["Authorization"] == "Bearer sw_t" for c in t.calls)
        assert t.calls[0]["json"]["order"] == "diverse_first" and t.calls[0]["json"]["k"] == 3
        assert t.calls[2]["json"] == {"video": "/srv/x.mp4", "board_url": "https://p/b",
                                      "title": "t", "max_frames": 8, "keep_video": False}
        assert t.calls[3]["json"]["dry_run"] is True and t.calls[3]["json"]["seed"] == 7
        assert t.calls[4]["json"]["roles"] == ["hero"]
        assert t.calls[5]["json"]["provider"] == "fal" and t.calls[5]["json"]["model"] == "x"
        up = t.calls[6]
        assert up["data"] == b"abc" and up["headers"]["X-Filename"] == "r.mp4"
        assert up["headers"]["Content-Type"] == "video/mp4" and up["json"] is None
        assert t.calls[7]["method"] == "GET" and t.calls[8]["method"] == "POST"
        assert t.calls[10]["json"] == {"timeline": True, "include_cuts": True}
        assert t.calls[3]["timeout"] == 1800.0  # generation waits

    def test_errors_map_to_api_error(self):
        err = json.dumps({"error": True, "message": "Board not indexed yet",
                          "remediation": "Run index_board first."}).encode()
        client, _ = self._client({("POST", "https://s.example/api/v1/select"): (400, err)})
        with pytest.raises(sc.SetwallAPIError) as exc:
            client.select("b", "s")
        assert exc.value.status == 400 and "index_board" in str(exc.value)
        assert exc.value.message == "Board not indexed yet"
        assert exc.value.kind == "not_indexed"  # the marker sits in the remediation
        # a non-JSON 500 still surfaces, with the snippet
        client, _ = self._client({("GET", "https://s.example/api/v1/account"): (500, b"boom")})
        with pytest.raises(sc.SetwallAPIError, match="boom"):
            client.account()
        # a 200 that says error: true is an error too (the tools' convention)
        client, _ = self._client({("GET", "https://s.example/api/v1/account"): (200, err)})
        with pytest.raises(sc.SetwallAPIError):
            client.account()
        # a JSON list answer is wrapped
        client, _ = self._client({("GET", "https://s.example/api/v1/edits"): (200, b"[1]")})
        assert client.list_edits() == {"result": [1]}

    def test_download_scopes_the_bearer_to_our_origin(self):
        client, t = self._client({
            ("GET", "https://s.example/api/v1/images/" + "ab" * 32): (200, b"PNG"),
            ("GET", "https://cdn.example/x.png"): (200, b"CDN"),
            ("GET", "https://s.example.evil/x"): (200, b"EVIL"),
        })
        assert client.download(client.image_url("ab" * 32)) == b"PNG"
        assert "Authorization" in t.calls[-1]["headers"]
        assert client.download("https://cdn.example/x.png") == b"CDN"
        assert "Authorization" not in t.calls[-1]["headers"]
        client.download("https://s.example.evil/x")  # prefix trick: not our origin
        assert "Authorization" not in t.calls[-1]["headers"]
        client, _ = self._client({("GET", "https://cdn.example/m"): (404, b"")})
        with pytest.raises(sc.SetwallAPIError, match="HTTP 404"):
            client.download("https://cdn.example/m")

    def test_fetch_reference_prefers_our_copy_then_falls_back(self):
        h = "cd" * 32
        client, t = self._client({
            ("GET", "https://s.example/api/v1/images/" + h): (404, b""),
            ("GET", "https://cdn.example/1.png"): (200, b"CDN"),
        })
        assert client.fetch_reference({"url": "https://cdn.example/1.png"}, h) == b"CDN"
        assert [c["url"] for c in t.calls] == ["https://s.example/api/v1/images/" + h,
                                               "https://cdn.example/1.png"]
        with pytest.raises(sc.SetwallAPIError, match=r"no readable image.*published no URL"):
            client.fetch_reference({}, None)

    def test_helpers(self):
        result = {"model": "m", "capacity": 4, "images": [
            {"position": 1, "why": "second"}, {"position": 0, "why": "first"}],
            "selection": {"images": [{"position": 0, "content_hash": "a"}, {"position": 1}]}}
        assert sc.reference_hashes(result) == {0: "a"}
        text = sc.cheatsheet(result, "2026-09-12")
        assert text.splitlines() == ["2 REFS · M · 2026-09-12 · MADE WITH SETWALL",
                                     "@Image1: first", "@Image2: second"]

    def test_default_transport_exists(self):
        assert hasattr(sc.default_transport(), "request")

    # -- the error kinds: the sentence on the red node leads with the fix ----

    def _select_error(self, payload, status=400):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        client, _ = self._client({("POST", "https://s.example/api/v1/select"): (status, body)})
        with pytest.raises(sc.SetwallAPIError) as exc:
            client.select("https://p/b", "s")
        return exc.value

    def test_rejected_token_is_an_auth_problem_with_the_fix_first(self):
        """The REST facade answers auth failures with HTTP 400, so the message
        is the only thing that separates a bad token from a bad board."""
        err = self._select_error({"error": True, "error_type": "SetwallError",
                                  "message": "Unknown API token.",
                                  "remediation": "Check the inputs."})
        assert err.kind == "auth" and err.status == 400
        text = str(err)
        assert text.startswith("Setwall: The server rejected the API token.")
        assert "SETWALL_TOKEN" in text and "config.ini" in text
        assert "Unknown API token." in text

    def test_a_proxy_401_is_also_an_auth_problem(self):
        err = self._select_error({"message": "Unauthorized"}, status=401)
        assert err.kind == "auth" and "SETWALL_TOKEN" in str(err)
        # even when the proxy answers in plain text
        err = self._select_error(b"Unauthorized", status=403)
        assert err.kind == "auth" and "HTTP 403" in str(err)

    def test_unindexed_board_points_at_index_board(self):
        err = self._select_error({"error": True, "error_type": "SetwallError",
                                  "message": "No embeddings for https://p/b. Run index_board "
                                             "first.", "remediation": "Check the inputs."})
        assert err.kind == "not_indexed"
        text = str(err)
        assert "not indexed" in text and "Setwall: Index Board" in text
        assert "No embeddings for https://p/b" in text

    def test_a_non_setwall_address_is_diagnosed_rather_than_parsed(self):
        err = self._select_error(b"<!doctype html><title>router</title>", status=200)
        assert err.kind == "not_setwall"
        text = str(err)
        assert "probably not a Setwall server" in text and "SETWALL_URL" in text
        assert "<!doctype html>" in text and "/api/v1/select" in text

    def test_an_ordinary_error_keeps_the_message_and_remediation(self):
        err = self._select_error({"error": True, "message": "Scene is empty.",
                                  "remediation": "Describe the shot."})
        assert err.kind == "other"
        assert str(err) == "Setwall: Scene is empty. (Describe the shot.)"

    # -- the bytes: empty answers and files on this disk ---------------------

    def test_a_zero_byte_download_is_named_not_swallowed(self):
        """At least one CDN answers a UA-less request with HTTP 202 and an
        empty body, which decodes as nothing rather than as an error."""
        h = "ef" * 32
        client, _ = self._client({
            ("GET", "https://s.example/api/v1/images/" + h): (202, b""),
            ("GET", "https://cdn.example/2.png"): (200, b""),
        })
        with pytest.raises(sc.SetwallAPIError, match="zero bytes") as exc:
            client.download("https://cdn.example/2.png", label="Slot 3")
        assert str(exc.value).startswith("Setwall: Slot 3: https://cdn.example/2.png")
        with pytest.raises(sc.SetwallAPIError) as exc:
            client.fetch_reference({"position": 2, "url": "https://cdn.example/2.png"}, h)
        text = str(exc.value)
        assert text.startswith("Setwall: Slot 3 has no readable image")
        assert text.count("zero bytes") == 2  # both routes tried, both named

    def test_a_missing_url_falls_back_to_the_servers_file(self, tmp_path):
        """public_url is nullable on a reference (a board indexed from local
        files never had one), so the local path is a real path, not a nicety:
        it is what makes ComfyUI-beside-Setwall work."""
        h = "ab" * 32
        local = tmp_path / "p0.png"
        local.write_bytes(_png_bytes(4, 4))
        client, t = self._client({
            ("GET", "https://s.example/api/v1/images/" + h): (404, b""),
        })
        image = {"position": 0, "url": None, "local_path": str(local)}
        assert client.fetch_reference(image, h) == local.read_bytes()
        assert [c["url"] for c in t.calls] == ["https://s.example/api/v1/images/" + h]
        # the file wins only after the URL failed too
        client, t = self._client({("GET", "https://cdn.example/0.png"): (200, b"CDN")})
        assert client.fetch_reference({**image, "url": "https://cdn.example/0.png"}) == b"CDN"

    def test_an_unreachable_reference_names_its_slot_and_the_path(self):
        client, _ = self._client({("GET", "https://cdn.example/1.png"): (404, b"")})
        with pytest.raises(sc.SetwallAPIError) as exc:
            client.fetch_reference({"position": 1, "url": "https://cdn.example/1.png",
                                    "local_path": "/nowhere/slot1.png"})
        text = str(exc.value)
        assert "Slot 2" in text and "HTTP 404" in text and "/nowhere/slot1.png" in text
        assert "same host" in text

    # -- the cheatsheet: slate, scores, never the board ----------------------

    def _selection(self, count=3):
        return {
            "scene": "a lantern-lit alley", "model": "fal/seedance_2_5_ref2v", "capacity": 4,
            "event_id": "evt_1", "curation": None,
            "board_freshness": {"source": "pinterest", "stale": True,
                                "note": "call sync_board('https://p/rain-alley/')"},
            "selection": {
                "images": [{"content_hash": f"hash{i}", "position": i,
                            "relevance": round(0.5 - i * 0.07, 4),
                            "novelty": round(1.0 - i * 0.2, 4), "why": f"reason {i}"}
                           for i in range(count)],
                "order": "relevance", "diversity": 0.7, "considered": 128,
                "notes": ["two references share a subject"],
            },
            "images": [{"position": i, "url": f"https://cdn/slot{i}.png",
                        "why": f"reason {i}"} for i in range(count)],
        }

    def test_cheatsheet_reads_in_slot_order_and_carries_the_slate(self):
        text = sc.cheatsheet(self._selection(3), "2026-08-31")
        lines = text.splitlines()
        assert lines[0] == "3 REFS · FAL/SEEDANCE_2_5_REF2V · 2026-08-31 · MADE WITH SETWALL"
        slots = [line for line in lines if line.startswith("@Image")]
        assert [line[6] for line in slots] == ["1", "2", "3"]
        assert slots[0] == "@Image1: reason 0 (rel 0.5 · nov 1.0)"
        assert slots[2].startswith("@Image3: reason 2 (rel 0.36 · nov 0.6)")
        assert "NOTE: two references share a subject" in lines
        assert "CURATION" not in text
        result = self._selection(2)
        result["curation"] = {"keeps": ["hash0"], "drops": ["hash1"], "judges_counted": 3}
        assert sc.cheatsheet(result, "2026-08-31").splitlines()[-1] == (
            "CURATION: 1 keep · 1 drop (@Image2) · 3 judges")

    def test_cheatsheet_never_names_the_board(self):
        text = sc.cheatsheet(self._selection(3), "2026-08-31")
        assert "rain-alley" not in text and "https://p/" not in text
        assert "pinterest" not in text

    def test_slate_line_is_singular_for_one_reference(self):
        assert sc.slate_line(1, "runway/gen4_turbo", "2026-08-31").startswith(
            "1 REF · RUNWAY/GEN4_TURBO")
        one = sc.cheatsheet(self._selection(1))  # today's date by default
        assert one.startswith("1 REF · ") and "MADE WITH SETWALL" in one.splitlines()[0]


def _png_bytes(w: int, h: int, color=(10, 200, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "PNG")
    return buf.getvalue()


class TestTensors:
    def test_bytes_to_array_shape_and_range(self):
        arr = tensors.bytes_to_array(_png_bytes(6, 4, (255, 0, 0)))
        assert arr.shape == (1, 4, 6, 3) and arr.dtype == np.float32
        assert arr[0, 0, 0].tolist() == [1.0, 0.0, 0.0]
        back = tensors.array_to_pil(arr)
        assert back.size == (6, 4) and back.getpixel((0, 0)) == (255, 0, 0)
        # 16-bit greyscale is scaled, not clipped
        buf = io.BytesIO()
        Image.new("I", (2, 2), 65535).save(buf, "PNG")
        arr16 = tensors.bytes_to_array(buf.getvalue())
        assert arr16.max() <= 1.0

    def test_undecodable_and_empty_bytes_get_a_sentence(self):
        with pytest.raises(ValueError, match="Slot 2: the reference downloaded as zero bytes"):
            tensors.bytes_to_array(b"", label="Slot 2")
        with pytest.raises(ValueError, match="could not be decoded as an image") as exc:
            tensors.bytes_to_array(b"\x89PNG\r\n\x1a\ntruncated", label="Slot 1")
        assert str(exc.value).startswith("Slot 1: ") and "Queue this node again" in str(exc.value)
        with pytest.raises(ValueError, match=r"^the reference could not be decoded"):
            tensors.bytes_to_array(b"not an image at all")

    def test_fit_batch_modes(self):
        a = tensors.bytes_to_array(_png_bytes(8, 4))
        b = tensors.bytes_to_array(_png_bytes(4, 8))
        assert tensors.MODES == ("fit", "cover", "pad", "none")
        same = tensors.fit_batch([a, a])
        assert same.shape == (2, 4, 8, 3)
        fitted = tensors.fit_batch([a, b], "fit")
        assert fitted.shape == (2, 4, 8, 3)
        assert fitted[1, 0, 0].tolist() == [0.0, 0.0, 0.0]  # letterboxed onto black
        assert np.allclose(fitted[1, 1, 4], b[0, 0, 0])  # the frame, centred
        padded = tensors.fit_batch([a, b], "pad")
        assert padded.shape == (2, 8, 8, 3)
        assert padded[1, 0, 0].tolist() == [0.5, 0.5, 0.5]  # mid-grey padding
        assert padded[0, 2, 4].tolist() == a[0, 0, 0].tolist()  # centred content
        with pytest.raises(ValueError, match="resize=none needs every reference") as exc:
            tensors.fit_batch([a, b], "none")
        assert "8x4" in str(exc.value) and "'fit'" in str(exc.value)
        assert tensors.fit_batch([a, a], "none").shape == (2, 4, 8, 3)
        with pytest.raises(ValueError, match="Unknown batch mode"):
            tensors.fit_batch([a], "stretch")
        with pytest.raises(ValueError, match="No images"):
            tensors.fit_batch([])

    def test_mixed_sizes_are_normalized_onto_the_leading_slots_canvas(self):
        """The canvas comes from slot 1 because that is the slot the model
        weights hardest; letterboxing keeps every frame whole."""
        c0, c1, c2 = (216, 64, 43), (37, 33, 31), (246, 243, 243)
        frames = [tensors.bytes_to_array(_png_bytes(200, 100, c0)),
                  tensors.bytes_to_array(_png_bytes(100, 200, c1)),
                  tensors.bytes_to_array(_png_bytes(150, 150, c2))]
        batch = tensors.fit_batch(frames, "fit")
        assert batch.shape == (3, 100, 200, 3) and batch.dtype == np.float32
        # slot 1 is 1:2 letterboxed into 2:1: the corners are pad, the centre
        # is the frame, and slot order is read straight off the pixels
        assert np.allclose(batch[1, 0, 0], 0.0)
        assert np.allclose(batch[1, 50, 100], np.array(c1, dtype=np.float32) / 255.0)
        assert np.allclose(batch[0], np.array(c0, dtype=np.float32) / 255.0)
        assert np.allclose(batch[2, 50, 100], np.array(c2, dtype=np.float32) / 255.0)
        assert np.allclose(batch[2, 50, 10], 0.0)  # 150 wide into 200: pillarboxed

    def test_cover_fills_the_canvas_instead_of_padding(self):
        c0, c1 = (216, 64, 43), (37, 33, 31)
        frames = [tensors.bytes_to_array(_png_bytes(200, 100, c0)),
                  tensors.bytes_to_array(_png_bytes(100, 200, c1))]
        batch = tensors.fit_batch(frames, "cover")
        assert batch.shape == (2, 100, 200, 3)
        assert np.allclose(batch[1, 0, 0], np.array(c1, dtype=np.float32) / 255.0)
        assert np.allclose(batch[1], np.array(c1, dtype=np.float32) / 255.0)

    def test_none_refuses_a_mixed_set_with_the_fix_in_the_message(self):
        frames = [tensors.bytes_to_array(_png_bytes(200, 100)),
                  tensors.bytes_to_array(_png_bytes(100, 200))]
        with pytest.raises(ValueError) as exc:
            tensors.fit_batch(frames, "none")
        text = str(exc.value)
        assert "200x100" in text and "100x200" in text
        assert "'fit'" in text and "'cover'" in text

    def test_canvas_only_ever_shrinks(self):
        assert tensors.canvas_for(400, 200, 1024) == (400, 200)
        assert tensors.canvas_for(4000, 2000, 1000) == (1000, 500)
        assert tensors.canvas_for(4000, 2000, 0) == (4000, 2000)  # 0 = no cap
        with pytest.raises(ValueError, match="zero dimension"):
            tensors.canvas_for(0, 10)
        big = tensors.bytes_to_array(_png_bytes(64, 32))
        small = tensors.bytes_to_array(_png_bytes(16, 16))
        assert tensors.fit_batch([big, small], "fit", max_edge=32).shape == (2, 16, 32, 3)
        assert tensors.fit_batch([big, small], "cover", max_edge=32).shape == (2, 16, 32, 3)
        # a frame inside the cap keeps its size; nothing is ever upscaled
        assert tensors.fit_batch([small, big], "fit", max_edge=1024).shape == (2, 16, 16, 3)
        # pad shrinks the largest canvas and every frame by the same factor
        padded = tensors.fit_batch([small, big], "pad", max_edge=32)
        assert padded.shape == (2, 16, 32, 3)
        assert np.allclose(padded[0, 8, 12], small[0, 0, 0])  # 8x8 centred
        assert padded[0, 0, 0].tolist() == [0.5, 0.5, 0.5]
        # none leaves the pixels alone
        assert tensors.fit_batch([big, big], "none", max_edge=32).shape == (2, 32, 64, 3)

    def test_stack_clips_and_accepts_wider_dtypes(self):
        """The whole tensor contract in one place: [N, H, W, 3], float32,
        0..1, in the order given."""
        frames = [np.full((8, 8, 3), 1.5, dtype=np.float64), np.full((1, 8, 8, 3), -0.2)]
        batch = tensors.stack(frames)
        assert batch.shape == (2, 8, 8, 3) and batch.dtype == np.float32
        assert batch[0].max() == 1.0 and batch[1].min() == 0.0
        ordered = tensors.stack([np.full((4, 4, 3), i / 4, dtype=np.float32) for i in range(3)])
        for i in range(3):
            assert np.allclose(ordered[i], i / 4)
        with pytest.raises(ValueError, match="disagree about shape"):
            tensors.stack([np.zeros((8, 8, 3), dtype=np.float32),
                           np.zeros((9, 8, 3), dtype=np.float32)])
        with pytest.raises(ValueError, match="height x width x 3"):
            tensors.stack([np.zeros((8, 8, 4), dtype=np.float32)])
        with pytest.raises(ValueError, match="No images"):
            tensors.stack([])

    def test_torch_round_trip(self):
        torch = pytest.importorskip("torch")
        arr = tensors.fit_batch([tensors.bytes_to_array(_png_bytes(3, 2))])
        t = tensors.to_torch(arr)
        assert isinstance(t, torch.Tensor) and tuple(t.shape) == (1, 2, 3, 3)
        assert np.array_equal(tensors.from_torch(t), arr)
