"""Bring-your-own-model: provider presets, credential resolution, the
Anthropic-shaped facade over Chat Completions, and the tool-use agent."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from setwall import llm
from setwall.llm import (
    Agent,
    AgentTool,
    LLMClient,
    LLMError,
    credential_from_account,
    credential_from_env,
    credential_from_headers,
    decode_stored_key,
    encode_stored_key,
    extract_json_object,
    make_credential,
    ping,
    resolve_credential,
)


def _chat_transport(handler: Any) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


class TestProviders:
    def test_every_preset_has_a_usable_default(self) -> None:
        rows = llm.describe_providers()
        ids = {r["id"] for r in rows}
        for expected in ("anthropic", "openai", "google", "deepseek", "qwen", "moonshot",
                         "zhipu", "minimax", "openrouter", "platform", "custom"):
            assert expected in ids
        assert {r["region"] for r in rows} == {"US", "CN", "any"}
        assert all("api_key" not in r for r in rows)

    def test_make_credential_defaults_and_refusals(self) -> None:
        cred = make_credential("deepseek", "k")
        assert cred.model == "deepseek-v4-flash" and cred.kind == "openai"
        assert cred.base_url.startswith("https://api.deepseek.com")
        assert cred.supports_vision is False
        with pytest.raises(LLMError, match="Unknown LLM provider"):
            make_credential("nope", "k")
        with pytest.raises(LLMError, match="No API key"):
            make_credential("openai", "")
        with pytest.raises(LLMError, match="base URL"):
            make_credential("custom", "k")
        assert make_credential("custom", "", base_url="http://localhost:11434/v1").model == ""

    def test_describe_never_leaks_the_key(self) -> None:
        cred = make_credential("qwen", "sk-secret")
        assert "sk-secret" not in json.dumps(cred.describe())


class TestResolution:
    def test_headers_win_then_account_then_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
        monkeypatch.delenv("SETWALL_LLM_PROVIDER", raising=False)
        headers = {"x-llm-provider": "qwen", "x-llm-api-key": "hk", "x-llm-model": "qwen-plus"}
        account = {"deepseek": encode_stored_key("dk"), "llm:default": "deepseek"}
        assert resolve_credential(headers=headers, provider_keys=account).label == "qwen:qwen-plus"
        assert resolve_credential(headers={}, provider_keys=account).source == "account"
        assert resolve_credential(headers={}, provider_keys={}).provider == "anthropic"
        assert resolve_credential(headers={}, provider_keys={}, allow_env=False) is None

    def test_header_parsing_errors(self) -> None:
        assert credential_from_headers({}) is None
        with pytest.raises(LLMError, match="X-LLM-Api-Key".lower()):
            credential_from_headers({"x-llm-provider": "openai"})
        with pytest.raises(LLMError, match="Unknown LLM provider"):
            credential_from_headers({"x-llm-provider": "nope", "x-llm-api-key": "k"})

    def test_account_rows_json_and_bare(self) -> None:
        assert decode_stored_key("bare") == {"api_key": "bare", "model": "", "base_url": ""}
        blob = encode_stored_key("k", model="m", base_url="https://x/v1")
        assert decode_stored_key(blob) == {"api_key": "k", "model": "m", "base_url": "https://x/v1"}
        # one LLM row → used without a default marker; two → needs the marker
        one = {"fal": "f", "openai": encode_stored_key("o")}
        assert credential_from_account(one).provider == "openai"
        two = {"openai": encode_stored_key("o"), "qwen": encode_stored_key("q")}
        assert credential_from_account(two) is None
        assert credential_from_account({**two, "llm:default": "qwen"}).provider == "qwen"
        assert credential_from_account({"fal": "f"}) is None

    def test_env_provider_switch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SETWALL_LLM_PROVIDER", "moonshot")
        monkeypatch.setenv("MOONSHOT_API_KEY", "mk")
        monkeypatch.setenv("SETWALL_LLM_MODEL", "kimi-k2-turbo")
        cred = credential_from_env()
        assert cred is not None and cred.label == "moonshot:kimi-k2-turbo"
        monkeypatch.delenv("MOONSHOT_API_KEY")
        assert credential_from_env() is None


class TestFacade:
    @pytest.mark.asyncio
    async def test_anthropic_shaped_request_becomes_chat_completion(self) -> None:
        seen: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["auth"] = request.headers["authorization"]
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, json={
                "model": "qwen-max", "choices": [{"message": {"content": "```json\n{\"a\":1}\n```"},
                                                  "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3},
            })

        client = LLMClient(make_credential("qwen", "sk-q"), transport=_chat_transport(handler))
        reply = await client.messages.create(
            model="claude-haiku-4-5-20251001", max_tokens=300, temperature=0.0,
            system="be terse",
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                              "data": "AAAA"}},
                {"type": "text", "text": "describe"},
            ]}],
        )
        assert seen["url"].endswith("/compatible-mode/v1/chat/completions")
        assert seen["auth"] == "Bearer sk-q"
        body = seen["body"]
        assert body["model"] == "qwen-max"  # the Claude id is not sent to Qwen
        assert body["temperature"] == 0.0 and body["max_tokens"] == 300
        assert body["messages"][0] == {"role": "system", "content": "be terse"}
        parts = body["messages"][1]["content"]
        assert parts[0]["type"] == "image_url"
        assert parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,AAAA")
        assert parts[1] == {"type": "text", "text": "describe"}
        assert reply.content[0].text.startswith("```json")
        assert reply.usage.input_tokens == 12 and reply.model == "qwen-max"

    @pytest.mark.asyncio
    async def test_errors_are_typed_and_redacted(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"error": {"message": "bad key sk-secret-123"}})

        client = LLMClient(make_credential("openai", "sk-x"), transport=_chat_transport(handler))
        with pytest.raises(LLMError, match="openai error \\(HTTP 401\\)") as info:
            await client.messages.create(messages=[{"role": "user", "content": "hi"}])
        assert isinstance(info.value, LLMError) and len(str(info.value)) < 400

    @pytest.mark.asyncio
    async def test_describe_refuses_blind_providers(self) -> None:
        client = LLMClient(make_credential("deepseek", "k"))
        with pytest.raises(LLMError, match="cannot see images"):
            await client.describe("what", b"\x89PNG\r\n\x1a\n" + b"\x00" * 8)

    @pytest.mark.asyncio
    async def test_ping_reports_never_raises(self) -> None:
        def ok(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": [{"message": {"content": "pong"},
                                                          "finish_reason": "stop"}]})

        def bad(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="boom")

        cred = make_credential("openai", "k")
        assert (await ping(cred, transport=_chat_transport(ok)))["ok"] is True
        res = await ping(cred, transport=_chat_transport(bad))
        assert res["ok"] is False and "500" in res["detail"]


class TestAgent:
    @pytest.mark.asyncio
    async def test_function_tool_loop(self) -> None:
        calls: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            calls.append(body)
            if len(calls) == 1:
                assert body["tools"][0]["function"]["name"] == "add"
                return httpx.Response(200, json={"choices": [{
                    "message": {"content": None, "tool_calls": [{
                        "id": "c1", "type": "function",
                        "function": {"name": "add", "arguments": "{\"a\": 2, \"b\": 3}"},
                    }, {
                        "id": "c2", "type": "function",
                        "function": {"name": "nope", "arguments": "{}"},
                    }]},
                    "finish_reason": "tool_calls"}]})
            tool_msgs = [m for m in body["messages"] if m["role"] == "tool"]
            assert [m["tool_call_id"] for m in tool_msgs] == ["c1", "c2"]
            assert tool_msgs[0]["content"] == "5" and tool_msgs[1]["content"].startswith("Error")
            return httpx.Response(200, json={"choices": [{
                "message": {"content": "done {\"sum\": 5}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 2}})

        async def add(inp: dict[str, Any]) -> str:
            return str(inp["a"] + inp["b"])

        client = LLMClient(make_credential("openai", "k"), transport=_chat_transport(handler))
        agent = Agent(client, system="calc", max_turns=3)
        result = await agent.run("add 2 and 3", [AgentTool("add", "adds", {"type": "object"}, add)])
        assert result.turns == 2 and result.json_object() == {"sum": 5}
        assert [c.name for c in result.tool_calls] == ["add", "nope"]
        assert result.tool_calls[1].is_error and result.input_tokens == 7

    @pytest.mark.asyncio
    async def test_max_turns_and_content_filter(self) -> None:
        def loops(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": [{
                "message": {"content": None, "tool_calls": [{
                    "id": "x", "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
                "finish_reason": "tool_calls"}]})

        async def t(inp: dict[str, Any]) -> str:
            return "ok"

        client = LLMClient(make_credential("openai", "k"), transport=_chat_transport(loops))
        with pytest.raises(LLMError, match="max_turns=2"):
            await Agent(client, max_turns=2).run("go", [AgentTool("t", "t", {}, t)])

        def filtered(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": [{"message": {"content": ""},
                                                          "finish_reason": "content_filter"}]})

        with pytest.raises(LLMError, match="content filter"):
            await Agent(LLMClient(make_credential("openai", "k"),
                                  transport=_chat_transport(filtered))).run("go")

    @pytest.mark.asyncio
    async def test_anthropic_loop_with_scripted_sdk(self) -> None:
        class Block:
            def __init__(self, **kw: Any) -> None:
                self.__dict__.update(kw)

        class Resp:
            def __init__(self, content: list[Any], stop: str) -> None:
                self.content, self.stop_reason = content, stop
                self.usage = Block(input_tokens=3, output_tokens=1)

        class FakeMessages:
            def __init__(self) -> None:
                self.n = 0

            async def create(self, **kwargs: Any) -> Resp:
                self.n += 1
                assert kwargs["thinking"] == {"type": "adaptive"}
                if self.n == 1:
                    assert kwargs["tools"][0]["name"] == "echo"
                    return Resp([Block(type="tool_use", id="t1", name="echo", input={"s": "hi"})],
                                "tool_use")
                last = dict(kwargs["messages"][-1]["content"][0])
                assert last.pop("cache_control") == {"type": "ephemeral"}
                assert last == {"type": "tool_result", "tool_use_id": "t1", "content": "hi"}
                return Resp([Block(type="text", text="said hi")], "end_turn")

        class FakeSDK:
            def __init__(self) -> None:
                self.messages = FakeMessages()

        async def echo(inp: dict[str, Any]) -> str:
            return str(inp["s"])

        client = LLMClient(make_credential("anthropic", "k"))
        client._sdk = FakeSDK()
        result = await Agent(client).run("say hi", [AgentTool("echo", "e", {}, echo)])
        assert result.text == "said hi" and result.turns == 2 and result.input_tokens == 6


def test_extract_json_object() -> None:
    assert extract_json_object('prose {"a": {"b": 1}} tail') == {"a": {"b": 1}}
    assert extract_json_object("```json\n{\"x\": 2}\n```") == {"x": 2}
    assert extract_json_object("nothing") is None


def test_cache_breakpoint_moves_to_the_last_user_block() -> None:
    from setwall.llm import _mark_cache_breakpoint

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "x"}]},
    ]
    _mark_cache_breakpoint(messages)
    assert messages[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    messages.append({"role": "assistant", "content": [{"type": "text", "text": "more"}]})
    messages.append({"role": "user", "content": "again"})
    _mark_cache_breakpoint(messages)
    assert "cache_control" not in messages[2]["content"][-1]
    assert messages[-1]["content"] == [
        {"type": "text", "text": "again", "cache_control": {"type": "ephemeral"}}
    ]
