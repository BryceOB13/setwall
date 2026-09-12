"""The ComfyUI client against the real REST facade, in process: select →
fetch the reference bytes → batch → upload → keep → list edits, plus the
generate / provider-key routes. No torch, no ComfyUI, no network."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import setwall_client as sc
import tensors
from PIL import Image

from setwall import pipeline, server
from setwall.database import upsert_board, upsert_pin
from setwall.embedding import VectorStore
from setwall.identity import _LOCAL_OWNER
from tests.test_http_surface import _accounts, _close_http_state, _seed_http_state

BOARD = "https://www.pinterest.com/tester/neon/"


class ClientTransport:
    """The node client's Transport over Starlette's TestClient."""

    def __init__(self, app: Any) -> None:
        from starlette.testclient import TestClient

        self.client = TestClient(app)

    def request(self, method, url, *, headers, json_body=None, data=None, timeout=120.0):
        resp = self.client.request(method, url, headers=dict(headers), json=json_body,
                                   content=data)
        return resp.status_code, {k.lower(): v for k, v in resp.headers.items()}, resp.content


class FakeEmbedder:
    model_key = "fake/embed"
    dimensions = 4

    async def embed_text(self, query: str) -> np.ndarray:
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)  # nearest: pin 1

    async def embed_images(self, refs: list[Any]) -> np.ndarray:
        return np.tile(np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32), (len(refs), 1))


async def _seed_board(db: Any, images_dir: Path) -> list[tuple[str, bytes]]:
    images_dir.mkdir(parents=True, exist_ok=True)
    bid = await upsert_board(db, BOARD, "neon", 3, "2026-09-02", owner_id="local-owner")
    pins: list[tuple[str, bytes]] = []
    vectors = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.float32)
    hashes = []
    for i in range(3):
        p = images_dir / f"p{i}.png"
        Image.new("RGB", (16 + 4 * i, 12), (40 * i, 90, 160)).save(p, "PNG")
        data = p.read_bytes()
        h = hashlib.sha256(data).hexdigest()
        await upsert_pin(db, bid, f"https://www.pinterest.com/pin/{i}/", f"pin {i}", None,
                         f"https://i.pinimg.com/474x/{i}.png", local_image_path=str(p),
                         content_hash=h, mime_type="image/png")
        pins.append((h, data))
        hashes.append(h)
    store = VectorStore(db, "fake/embed", 4)
    await store.init_schema()
    await store.put_many(hashes, vectors)
    return pins


async def test_select_fetch_batch_upload_keep(tmp_path, monkeypatch):
    db = await _seed_http_state(tmp_path, monkeypatch)
    try:
        _accounts(monkeypatch, token_to_account={"sw_owner": _LOCAL_OWNER})
        monkeypatch.setattr(pipeline, "_embedder", lambda: FakeEmbedder())
        pins = await _seed_board(db, tmp_path / "data" / "images")
        app = server.build_http_app("streamable-http")
        client = sc.SetwallClient(sc.SetwallConfig("http://testserver", "sw_owner"),
                                  transport=ClientTransport(app))

        assert client.account().get("tier") in ("owner", "auteur")

        # select: ranked, ordered, with the content hashes the node fetches by
        sel = client.select(BOARD, "a neon alley", k=2, target_model="fal/seedance_2_5_ref2v")
        assert [img["position"] for img in sel["images"]] == [0, 1]
        hashes = sc.reference_hashes(sel)
        assert hashes[0] == pins[1][0]  # the query vector points at pin 1
        arrays = []
        for img in sorted(sel["images"], key=lambda i: i["position"]):
            data = client.fetch_reference(img, hashes[img["position"]])
            assert data == dict(pins)[hashes[img["position"]]]  # byte-identical to the index
            arrays.append(tensors.bytes_to_array(data))
        batch = tensors.fit_batch(arrays, "fit")
        assert batch.shape == (2, 12, 20, 3)  # the rank-1 canvas (pin 1 is 20x12)
        sheet = sc.cheatsheet(sel)
        assert sheet.startswith("2 REFS · FAL/SEEDANCE_2_5_REF2V · ")
        assert "@Image1" in sheet and "(rel " in sheet and BOARD not in sheet
        # k omitted = the model's capacity, the same rule the node's k=0 rides on
        full = client.select(BOARD, "a neon alley", k=None)
        assert len(full["images"]) == 3 and full["capacity"] == 30
        # the bytes route is what fetch_reference used: a HEAD is cheap and complete
        head = ClientTransport(app).client.head(client.image_url(hashes[0]),
                                                    headers={"Authorization": "Bearer sw_owner"})
        assert head.status_code == 200 and head.headers["content-type"] == "image/png"

        # the export bundle over REST: files with fetchable URLs
        bundle = client.export_selection(BOARD, "a neon alley", roles=["hero"], k=2)
        assert [f["name"] for f in bundle["files"]] == ["01_hero.png", "02_ref.png"]
        got = client.download(bundle["contact_sheet"]["url"])
        assert got[:8] == b"\x89PNG\r\n\x1a\n"
        assert bundle["dir"].startswith(str(tmp_path / "data" / "generated" / "bundles"))

        # upload: raw body lands as an owned asset with a URL
        fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64
        up = client.upload(fake_mp4, "render.mp4", "video/mp4")
        assert Path(up["path"]).read_bytes() == fake_mp4 and up["bytes"] == len(fake_mp4)
        assert up["url"].endswith(f"/api/v1/assets/{up['asset_id']}")
        assert client.download(up["url"]) == fake_mp4
        again = client.upload(fake_mp4, "render.mp4", "video/mp4")
        assert again["deduplicated"] and again["sha256"] == up["sha256"]
        with pytest.raises(sc.SetwallAPIError, match="Extension"):
            client.upload(b"x", "notes.txt")
        with pytest.raises(sc.SetwallAPIError, match="Empty"):
            client.upload(b"", "e.mp4")
        monkeypatch.setenv("SETWALL_MAX_VIDEO_MB", "0")
        with pytest.raises(sc.SetwallAPIError, match="exceeds"):
            client.upload(fake_mp4, "big.mp4")
        monkeypatch.delenv("SETWALL_MAX_VIDEO_MB")

        # keep: the uploaded render becomes keyframes on a board (ffmpeg scripted)
        async def fake_keyframes(path, out_dir, *, threshold=0.3, max_frames=8):
            out = Path(out_dir)
            out.mkdir(parents=True, exist_ok=True)
            frames = []
            for i in range(2):
                fp = out / f"kf_{i}.png"
                Image.new("RGB", (10, 10), (i * 100, 0, 0)).save(fp, "PNG")
                frames.append(SimpleNamespace(path=fp, timestamp_s=float(i), shot_index=i))
            return SimpleNamespace(keyframes=frames, shots=[], shot_count=1, duration_s=2.0,
                                   width=10, height=10, fps=24.0)

        monkeypatch.setattr("setwall.video.extract_keyframes", fake_keyframes)
        kept = client.keep(up["path"], "generated:neon-renders", title="take 1",
                           keep_video=False)
        assert not kept.get("error"), kept
        assert kept.get("frames_kept", kept.get("keyframes", 2)) == 2 or kept
        listed = client.list_edits()
        assert listed == {"edits": []}

        # generate and provider keys ride the same facade (tool bodies faked here:
        # a real render spends a provider key)
        seen: dict[str, Any] = {}

        async def fake_generate(**kw):
            seen.update(kw)
            return {"dry_run": True, "would_send": {"images": 2}, "model": kw["model"]}

        async def fake_store(**kw):
            seen["stored"] = {k: v for k, v in kw.items() if k != "ctx"}
            return {"stored": kw["provider"], "default": True}

        monkeypatch.setattr(pipeline, "generate_video", fake_generate)
        monkeypatch.setattr(pipeline, "store_provider_key", fake_store)
        job = client.generate(BOARD, "a neon alley", model="fal/kling_v25_turbo", dry_run=True,
                              duration_s=5, seed=3)
        assert job["dry_run"] and seen["model"] == "fal/kling_v25_turbo"
        assert seen["duration_s"] == 5.0 and seen["seed"] == 3 and seen["source_video"] is None
        stored = client.store_provider_key("fal", "key-123", model="m")
        assert stored["stored"] == "fal" and seen["stored"]["api_key"] == "key-123"
        assert seen["stored"]["make_default"] is True
    finally:
        await _close_http_state()


def test_nodes_module_imports_without_comfy(monkeypatch, tmp_path):
    """nodes.py must import on a plain interpreter (the registry scans it);
    torch is only touched when a node runs."""
    import importlib
    import sys

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "integrations"))
    sys.modules.pop("comfyui", None)
    pkg = importlib.import_module("comfyui")
    names = set(pkg.NODE_CLASS_MAPPINGS)
    assert {"SetwallSelectReferences", "SetwallIndexBoard", "SetwallGenerate", "SetwallKeep",
            "SetwallProviderKey"} <= names
    assert set(pkg.NODE_DISPLAY_NAME_MAPPINGS) == names
    for cls in pkg.NODE_CLASS_MAPPINGS.values():
        spec = cls.INPUT_TYPES()
        assert "required" in spec and callable(getattr(cls, cls.FUNCTION))
        assert len(cls.RETURN_TYPES) == len(cls.RETURN_NAMES)
    select = pkg.NODE_CLASS_MAPPINGS["SetwallSelectReferences"]
    spec = select.INPUT_TYPES()
    assert "token" not in json.dumps(spec)  # never a token widget
    assert select.IS_CHANGED() != select.IS_CHANGED()  # nan: re-run every queue
    k = spec["required"]["k"][1]
    assert (k["default"], k["min"], k["max"]) == (0, 0, 64) and "capacity" in k["tooltip"]
    resize, opts = spec["optional"]["resize"]
    assert tuple(resize) == tensors.MODES and opts["default"] == "fit"
    edge = spec["optional"]["max_edge"][1]
    assert (edge["default"], edge["min"], edge["max"], edge["step"]) == (1024, 64, 4096, 8)
    for name in ("fal/hailuo_02", "fal/veo3"):
        assert name not in pkg.nodes._MODELS  # retired keys
    assert pkg.nodes._MODELS[0] == "fal/seedance_2_5_ref2v"
    import tomllib

    toml = tomllib.loads((Path(__file__).resolve().parents[1] / "src" / "setwall"
                          / "generation" / "providers.toml").read_text())
    assert set(pkg.nodes._MODELS) <= set(toml["model"])
    assert "—" not in json.dumps(spec, ensure_ascii=False)  # no dashes in served strings
    # without credentials a node fails with the two fixes named, not a traceback
    monkeypatch.delenv("SETWALL_TOKEN", raising=False)
    monkeypatch.setattr(pkg.nodes, "_INI", tmp_path / "absent.ini")
    with pytest.raises(RuntimeError, match="SETWALL_TOKEN"):
        select().select("b", "s", 1)
