"""Agent runs: persistence on workflow_runs, approval gates, the auto_edit and
refine_prompt workflows on a scripted model, and the UI operator's fence,
snapshot and gate against the sandbox Chromium."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from setwall import agents, edit
from setwall.agents import AgentRunError, RunContext, decide, describe_run, execute_run
from setwall.database import init_db
from setwall.identity import _LOCAL_OWNER, Account
from setwall.llm import LLMClient, make_credential
from setwall.ui_operator import BrowserSession, OperatorError, format_snapshot, resolve_target

BOUNDARIES = [4.0, 12.0, 21.0, 33.0, 47.0]
_CHROMIUM = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE") or (
    "/opt/pw-browsers/chromium" if os.path.exists("/opt/pw-browsers/chromium") else ""
)


@pytest.fixture
async def db(tmp_path: Path) -> Any:
    conn = await init_db(str(tmp_path / "agents.sqlite"))
    await edit.init_edit_schema(conn)
    yield conn
    await conn.close()


@pytest.fixture
def fake_ffmpeg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    async def probe(path: Path) -> dict[str, Any]:
        return {"duration_ms": 60_000, "fps": 24.0, "width": 1920, "height": 1080}

    async def shots(path: Path, *, threshold: float = 0.3) -> list[float]:
        return list(BOUNDARIES)

    async def run(args: list[str]) -> tuple[int, str, str]:
        if args[0] == "ffmpeg":
            Path(args[-1]).parent.mkdir(parents=True, exist_ok=True)
            Path(args[-1]).write_bytes(b"\xff\xd8\xff" if "-frames:v" in args else b"mp4")
        return 0, json.dumps({"streams": []}), ""

    monkeypatch.setattr(edit, "probe_media", probe)
    monkeypatch.setattr(edit, "detect_shots", shots)
    monkeypatch.setattr(edit, "_run", run)
    monkeypatch.setattr(edit, "_tool", lambda name: name)
    monkeypatch.setattr(edit, "_data_root", lambda: tmp_path / "edits")
    monkeypatch.setenv("SETWALL_DATA_DIR", str(tmp_path / "data"))


@pytest.fixture
def source(tmp_path: Path) -> Path:
    p = tmp_path / "song.mp4"
    p.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32)
    return p


def scripted_client(turns: list[dict[str, Any]]) -> LLMClient:
    """An OpenAI-wire model that replays ``turns`` (tool calls or a final text)."""
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        turn = turns[min(len(calls) - 1, len(turns) - 1)]
        if "tools" in turn:
            tool_calls = [
                {"id": f"c{i}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args)}}
                for i, (name, args) in enumerate(turn["tools"])
            ]
            msg = {"content": None, "tool_calls": tool_calls}
            finish = "tool_calls"
        else:
            msg, finish = {"content": turn["text"]}, "stop"
        return httpx.Response(200, json={
            "choices": [{"message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        })

    client = LLMClient(make_credential("openai", "k"), transport=httpx.MockTransport(handler))
    client.calls = calls  # type: ignore[attr-defined]
    return client


class TestEngine:
    @pytest.mark.asyncio
    async def test_run_persists_steps_and_gate_round_trip(self, db: Any) -> None:
        async def flow(ctx: RunContext) -> dict[str, Any]:
            async with ctx.step("prep", n=1) as rec:
                rec["output"] = {"ok": True}
            await ctx.require_approval("spend 3 credits?")
            return {"done": True}

        agents.register(agents.WorkflowDef("t_gate", "test", flow, requires_llm=False))
        run_id = await agents.create_run(db, _LOCAL_OWNER, "t_gate", {"approval_timeout_s": 5},
                                         client=None)
        task = asyncio.create_task(execute_run(db, _LOCAL_OWNER, run_id, "t_gate",
                                               {"approval_timeout_s": 5}, client=None))
        for _ in range(50):
            await asyncio.sleep(0.05)
            info = await describe_run(db, run_id, _LOCAL_OWNER)
            if info["open_approval"] is not None:
                break
        assert info["open_approval"]["input"]["reason"] == "spend 3 credits?"
        assert info["steps"][0] == {**info["steps"][0], "name": "prep", "status": "succeeded"}
        out = await decide(db, run_id, _LOCAL_OWNER, approved=True, note="go")
        assert out["decision"] == "approved"
        result = await task
        assert result["status"] == "success" and result["output"] == {"done": True}
        final = await describe_run(db, run_id, _LOCAL_OWNER)
        assert final["status"] == "success" and final["result"] == {"done": True}
        assert [s["name"] for s in final["steps"]] == ["prep", "approval_required", "result"]
        with pytest.raises(AgentRunError, match="No open approval"):
            await decide(db, run_id, _LOCAL_OWNER, approved=True, note=None)

    @pytest.mark.asyncio
    async def test_denied_gate_fails_the_run_and_hosted_scope(self, db: Any) -> None:
        async def flow(ctx: RunContext) -> dict[str, Any]:
            await ctx.require_approval("ok?")
            return {}

        agents.register(agents.WorkflowDef("t_deny", "test", flow, requires_llm=False))
        hosted = Account(id="acct-7", email="h@x.y", tier="studio")
        run_id = await agents.create_run(db, hosted, "t_deny", {"approval_timeout_s": 5},
                                         client=None)
        task = asyncio.create_task(execute_run(db, hosted, run_id, "t_deny",
                                               {"approval_timeout_s": 5}, client=None))
        await asyncio.sleep(0.2)
        other = Account(id="acct-8", email="o@x.y", tier="free")
        with pytest.raises(AgentRunError, match="not found on this account"):
            await describe_run(db, run_id, other)
        await decide(db, run_id, hosted, approved=False, note="no")
        result = await task
        assert result["status"] == "failed" and "denied" in result["error"]

    @pytest.mark.asyncio
    async def test_llm_requirement_and_owner_only(self, db: Any) -> None:
        hosted = Account(id="acct-1", email="h@x.y", tier="studio")
        with pytest.raises(AgentRunError, match="needs a language model"):
            await agents.create_run(db, hosted, "refine_prompt", {}, client=None)
        with pytest.raises(AgentRunError, match="owner-only"):
            await agents.create_run(db, hosted, "distill_craft", {}, client=scripted_client([]))
        with pytest.raises(AgentRunError, match="Unknown workflow"):
            await agents.create_run(db, hosted, "nope", {}, client=None)

    @pytest.mark.asyncio
    async def test_platform_provider_meters_credits(self, db: Any, monkeypatch: Any) -> None:
        monkeypatch.setenv("SETWALL_PLATFORM_LLM_BASE_URL", "https://gw.example/v1")
        client = LLMClient(make_credential("platform", "pk"))
        ledger: list[tuple[str, int]] = []

        class Accounts:
            async def spend_credits(self, account_id: str, n: int, *, kind: str) -> dict:
                ledger.append((kind, n))
                return {}

            async def refund_credits(self, account_id: str, n: int, *, kind: str) -> dict:
                ledger.append((kind, -n))
                return {}

        async def boom(ctx: RunContext) -> dict[str, Any]:
            raise RuntimeError("model exploded")

        agents.register(agents.WorkflowDef("t_platform", "test", boom))
        hosted = Account(id="acct-2", email="p@x.y", tier="studio")
        run_id = await agents.create_run(db, hosted, "t_platform", {}, client=client)
        result = await execute_run(db, hosted, run_id, "t_platform", {}, client=client,
                                   accounts=Accounts())
        assert result["status"] == "failed"
        assert ledger == [("agent:t_platform", 1), ("refund:agent:t_platform", -1)]


class TestWorkflows:
    @pytest.mark.asyncio
    async def test_auto_edit_without_model_uses_the_scheduler(
        self, db: Any, source: Path, fake_ffmpeg: None
    ) -> None:
        params = {"source": str(source), "render": False, "sound": False, "export": False,
                  "max_markers": 3}
        run_id = await agents.create_run(db, _LOCAL_OWNER, "auto_edit", params, client=None)
        result = await execute_run(db, _LOCAL_OWNER, run_id, "auto_edit", params, client=None)
        assert result["status"] == "success", result
        out = result["output"]
        assert len(out["markers"]) == 2 and out["export"] is None
        info = await describe_run(db, run_id, _LOCAL_OWNER)
        names = [s["name"] for s in info["steps"]]
        assert names[:3] == ["register", "detect_cuts", "editorial_pass"]
        assert "density scheduler" in info["steps"][2]["output"]["rationale"]

    @pytest.mark.asyncio
    async def test_auto_edit_with_scripted_editor_and_gate(
        self, db: Any, source: Path, fake_ffmpeg: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = scripted_client([
            {"tools": [("edit_status", {})]},
            {"tools": [("add_marker", {"timestamp_ms": 33_000, "why": "chorus hit",
                                        "prompt": "slow push in, hard blue light"})]},
            {"text": '{"markers": [{"marker_id": 1, "why": "chorus"}], "rationale": "one hit"}'},
        ])
        rendered: list[int] = []

        async def fake_render(db_: Any, account: Any, edit_id: int, marker_id: int, **kw: Any):
            rendered.append(marker_id)
            return {"clip_path": "/c.mp4", "ledger_asset_id": 5, "job": {"state": "succeeded"}}

        monkeypatch.setattr(edit, "render_marker", fake_render)
        params = {"source": str(source), "sound": False, "export": False, "brief": "one hit",
                  "approval_timeout_s": 5}
        run_id = await agents.create_run(db, _LOCAL_OWNER, "auto_edit", params, client=client)
        task = asyncio.create_task(
            execute_run(db, _LOCAL_OWNER, run_id, "auto_edit", params, client=client)
        )
        for _ in range(80):
            await asyncio.sleep(0.05)
            info = await describe_run(db, run_id, _LOCAL_OWNER)
            if info["open_approval"] is not None:
                break
        assert "Render 1 clip(s)" in info["open_approval"]["input"]["reason"]
        await decide(db, run_id, _LOCAL_OWNER, approved=True, note=None)
        result = await task
        assert result["status"] == "success", result
        assert rendered == [1] and result["output"]["rendered"] == [1]
        editorial = next(s for s in info["steps"] if s["name"] == "editorial_pass")
        assert editorial["output"]["rationale"] == "one hit"
        marker = await edit.get_marker(db, result["output"]["edit_id"], 1)
        assert marker["prompt"] == "slow push in, hard blue light"
        assert marker["note"] == "chorus hit"
        # the editor saw the craft notes and the cuts in its prompt
        first_prompt = client.calls[0]["messages"][-1]["content"]  # type: ignore[attr-defined]
        assert "Craft notes:" in first_prompt and "cut 3 at 33000 ms" in first_prompt

    @pytest.mark.asyncio
    async def test_refine_prompt_stores_on_marker(
        self, db: Any, source: Path, fake_ffmpeg: None
    ) -> None:
        e = await edit.register_edit(db, str(source), owner_id="local-owner")
        m = await edit.add_marker(db, e["id"], timestamp_ms=10_000, owner_id="local-owner",
                                 is_owner=True, capture_frames=False)
        client = scripted_client([
            {"tools": [("craft_notes", {"provider": "director", "category": "camera"})]},
            {"text": '{"prompt_text": "Dancer mid-spin, one slow push-in, hard blue side light, '
                     'smoke, concrete", "notes_used": ["motivate the move"]}'},
        ])
        params = {"provider": "kling", "edit_id": e["id"], "marker_id": m["id"]}
        run_id = await agents.create_run(db, _LOCAL_OWNER, "refine_prompt", params, client=client)
        result = await execute_run(db, _LOCAL_OWNER, run_id, "refine_prompt", params,
                                   client=client)
        assert result["status"] == "success", result
        assert result["output"]["prompt_text"].startswith("Dancer mid-spin")
        assert (await edit.get_marker(db, e["id"], m["id"]))["prompt"].startswith("Dancer")
        tool_reply = client.calls[1]["messages"][-1]  # type: ignore[attr-defined]
        assert tool_reply["role"] == "tool" and "director" in tool_reply["content"]


class TestOperator:
    def test_targets_and_fence(self) -> None:
        t = resolve_target("runway_app", None)
        assert t.start_url == "https://app.runwayml.com" and "runwayml.com" in t.allowed_hosts
        assert t.approval_before_submit and t.posture in ("clean", "manual_only")
        with pytest.raises(OperatorError, match="never-operate"):
            resolve_target("freepik", None)
        with pytest.raises(OperatorError, match="Unknown destination"):
            resolve_target("nope", None)
        u = resolve_target(None, "https://example.com/x")
        assert u.key is None and u.allowed_hosts == ("example.com",)
        with pytest.raises(OperatorError, match="destination key or a start_url"):
            resolve_target(None, None)
        session = BrowserSession(Path("/p"), Path("/s"), allowed_hosts=["runwayml.com"])
        session.check_host("https://app.runwayml.com/x")
        with pytest.raises(OperatorError, match="outside the allowed hosts"):
            session.check_host("https://example.com/")

    def test_format_snapshot(self) -> None:
        text = format_snapshot({"url": "u", "title": "t", "text": "hello", "elements": [
            {"index": 0, "tag": "button", "text": "Go", "disabled": True},
            {"index": 1, "tag": "a", "text": "Docs", "href": "/d"},
        ]})
        assert "[0] <button disabled> Go" in text and "[1] <a> Docs -> /d" in text

    @pytest.mark.asyncio
    async def test_live_session_snapshot_click_type(self, tmp_path: Path) -> None:
        if not _CHROMIUM:
            pytest.skip("no sandbox chromium")
        page = (
            "data:text/html,<html><head><title>Op</title></head><body><h1 id='h'>Hi</h1>"
            "<input id='n' placeholder='Name'>"
            "<button onclick=\"document.getElementById('h').innerText='Hi '+"
            "document.getElementById('n').value\">Go</button></body></html>"
        )
        session = BrowserSession(tmp_path / "profile", tmp_path / "shots",
                                 executable_path=_CHROMIUM)
        await session.start()
        try:
            snap = await session.goto(page)
            idx = {e["tag"]: e["index"] for e in snap["elements"]}
            await session.type(idx["input"], "Ada")
            after = await session.click(idx["button"])
            assert "Hi Ada" in after["text"]
            assert [s.action for s in session.steps] == ["goto", "type", "click"]
            assert all(s.screenshot and Path(s.screenshot).exists() for s in session.steps)
            with pytest.raises(OperatorError, match="not found"):
                await session.click(99)
        finally:
            await session.stop()

    @pytest.mark.asyncio
    async def test_operator_workflow_with_scripted_model(
        self, db: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if not _CHROMIUM:
            pytest.skip("no sandbox chromium")
        monkeypatch.setenv("SETWALL_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setenv("SETWALL_BROWSER_EXECUTABLE", _CHROMIUM)
        page = (
            "data:text/html,<html><head><title>Gen</title></head><body>"
            "<input placeholder='Prompt'><button>Generate</button></body></html>"
        )
        client = scripted_client([
            {"tools": [("browser_type", {"index": 0, "text": "neon rain"})]},
            {"tools": [("request_approval", {"reason": "Submit the generation (spends credits)"})]},
            {"tools": [("browser_click", {"index": 1})]},
            {"text": '{"status": "done", "summary": "submitted", "artifacts": []}'},
        ])
        params = {"goal": "generate neon rain", "start_url": page, "approval_timeout_s": 10,
                  "max_steps": 6}
        run_id = await agents.create_run(db, _LOCAL_OWNER, "ui_operator", params, client=client)
        task = asyncio.create_task(
            execute_run(db, _LOCAL_OWNER, run_id, "ui_operator", params, client=client)
        )
        for _ in range(200):
            await asyncio.sleep(0.1)
            info = await describe_run(db, run_id, _LOCAL_OWNER)
            if info["open_approval"] is not None or info["status"] != "running":
                break
        assert info["open_approval"] is not None, info
        assert info["open_approval"]["input"]["screenshot"]
        await decide(db, run_id, _LOCAL_OWNER, approved=True, note=None)
        result = await task
        assert result["status"] == "success", result
        out = result["output"]
        assert out["status"] == "done" and out["actions"] == 4
        actions = [s["action"] for s in out["steps"]]
        assert actions == ["goto", "type", "approval_required", "click"]
        approval_reply = client.calls[2]["messages"][-1]  # type: ignore[attr-defined]
        assert json.loads(approval_reply["content"]) == {"decision": "approved"}


class TestTools:
    @pytest.mark.asyncio
    async def test_tools_list_and_start(self, db: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SETWALL_TRANSPORT", "stdio")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        ctx = MagicMock()
        ctx.request_context.lifespan_context = {"db": db, "accounts": MagicMock(), "browser": None,
                                                "anthropic_client": None}
        ctx.request_context.request = None
        listed = await agents.list_agent_workflows(ctx=ctx)
        names = {w["name"] for w in listed["workflows"]}
        assert {"auto_edit", "sound_design_pass", "refine_prompt", "distill_craft",
                "ui_operator"} <= names
        bad = await agents.run_agent_workflow("nope", ctx=ctx)
        assert bad["error"] and "Unknown workflow" in bad["message"]
        started = await agents.run_agent_workflow("auto_edit", params={}, ctx=ctx)
        assert started["status"] == "running"
        for _ in range(40):
            await asyncio.sleep(0.05)
            status = await agents.agent_run_status(started["run_id"], ctx=ctx)
            if status["status"] != "running":
                break
        assert status["status"] == "failed" and "edit_id" in status["error"]
        gone = await agents.approve_agent_run(started["run_id"], True, ctx=ctx)
        assert gone["error"]
