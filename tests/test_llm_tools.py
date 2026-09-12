"""The key-entry surface: store_provider_key for LLM providers, llm_providers,
test_provider_key, and llm_client_for's resolution order and BYO gate."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from setwall import pipeline, server
from setwall.identity import _LOCAL_OWNER, Account, AccountStore, hash_token
from setwall.llm import LLM_DEFAULT_ROW, LLMClient, LLMError, decode_stored_key


class FakeStore(AccountStore):
    """In-memory stand-in for the Supabase account store."""

    def __init__(self) -> None:
        super().__init__()
        self.keys: dict[str, dict[str, str]] = {}
        self.accounts: dict[str, Account] = {}

    @property
    def configured(self) -> bool:
        return True

    async def set_provider_key(self, account_id: str, provider: str, plaintext: str) -> None:
        self.keys.setdefault(account_id, {})[provider] = plaintext

    async def resolve_token(self, token: str) -> Account | None:
        acct = self.accounts.get(hash_token(token))
        if acct is None:
            return None
        return Account(
            id=acct.id, email=acct.email, tier=acct.tier,
            provider_keys=dict(self.keys.get(acct.id, {})),
        )


def _ctx(
    store: FakeStore, *, token: str | None = None, headers: dict[str, str] | None = None
) -> Any:
    ctx = MagicMock()
    ctx.request_context.lifespan_context = {"db": MagicMock(), "accounts": store,
                                            "anthropic_client": None, "browser": None}
    if token is None and headers is None:
        ctx.request_context.request = None
    else:
        h = {"authorization": f"Bearer {token}"} if token else {}
        h.update(headers or {})
        ctx.request_context.request.headers = h
    return ctx


@pytest.fixture(autouse=True)
def _stdio(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SETWALL_TRANSPORT", "stdio")
    monkeypatch.delenv("SETWALL_LLM_PROVIDER", raising=False)
    server._ACCOUNT_CACHE.clear()


@pytest.fixture
def hosted(monkeypatch: pytest.MonkeyPatch) -> tuple[FakeStore, str]:
    store = FakeStore()
    token = "sw_test_token"
    store.accounts[hash_token(token)] = Account(id="acct-1", email="a@b.c", tier="studio")
    # resolve_cached builds its own AccountStore(); point it at the fake
    monkeypatch.setattr("setwall.identity.AccountStore", lambda: store)
    return store, token


class TestStoreProviderKey:
    @pytest.mark.asyncio
    async def test_llm_key_is_stored_as_json_and_becomes_default(
        self, hosted: tuple[FakeStore, str]
    ) -> None:
        store, token = hosted
        out = await pipeline.store_provider_key(
            "qwen", "sk-qwen", model="qwen-plus", ctx=_ctx(store, token=token)
        )
        assert out["stored"] == "qwen" and "qwen-plus" in out["note"]
        row = store.keys["acct-1"]
        assert decode_stored_key(row["qwen"]) == {
            "api_key": "sk-qwen", "model": "qwen-plus",
            "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        }
        assert row[LLM_DEFAULT_ROW] == "qwen"
        # a second provider without make_default keeps qwen as the default
        await pipeline.store_provider_key(
            "deepseek", "sk-ds", make_default=False, ctx=_ctx(store, token=token)
        )
        assert row[LLM_DEFAULT_ROW] == "qwen" and "deepseek" in row

    @pytest.mark.asyncio
    async def test_generation_and_media_keys_stay_bare(self, hosted: tuple[FakeStore, str]) -> None:
        store, token = hosted
        assert (await pipeline.store_provider_key("fal", "fk", ctx=_ctx(store, token=token)))[
            "stored"
        ] == "fal"
        assert (await pipeline.store_provider_key(
            "elevenlabs", "ek", ctx=_ctx(store, token=token)
        ))["stored"] == "elevenlabs"
        assert store.keys["acct-1"] == {"fal": "fk", "elevenlabs": "ek"}
        bad = await pipeline.store_provider_key("nope", "x", ctx=_ctx(store, token=token))
        assert bad["error"] and "Known providers" in bad["message"]

    @pytest.mark.asyncio
    async def test_owner_is_refused(self) -> None:
        out = await pipeline.store_provider_key("openai", "k", ctx=_ctx(FakeStore()))
        assert out["error"] and ".env" in out["message"]


class TestResolutionTools:
    @pytest.mark.asyncio
    async def test_llm_providers_reports_active_without_secrets(
        self, hosted: tuple[FakeStore, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store, token = hosted
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        out = await pipeline.llm_providers(ctx=_ctx(store, token=token))
        assert out["active"] is None and len(out["providers"]) >= 11
        await pipeline.store_provider_key("openai", "sk-o", ctx=_ctx(store, token=token))
        server._ACCOUNT_CACHE.clear()
        out = await pipeline.llm_providers(ctx=_ctx(store, token=token))
        assert out["active"]["provider"] == "openai" and out["active"]["source"] == "account"
        assert "sk-o" not in str(out)
        headers = {"x-llm-provider": "moonshot", "x-llm-api-key": "mk"}
        out = await pipeline.llm_providers(ctx=_ctx(store, token=token, headers=headers))
        assert out["active"]["provider"] == "moonshot" and out["active"]["source"] == "request"

    @pytest.mark.asyncio
    async def test_llm_client_for_gates_hosted_agent_runs(
        self, hosted: tuple[FakeStore, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store, token = hosted
        monkeypatch.setenv("ANTHROPIC_API_KEY", "server-key")
        # credit-metered features may use the server's model...
        client = await server.llm_client_for(_ctx(store, token=token))
        assert isinstance(client, LLMClient) and client.credential.source == "env"
        # ...but an uncharged agent run on a token account must bring a key
        with pytest.raises(LLMError, match="Bring your own key"):
            await server.llm_client_for(_ctx(store, token=token), own_key_required=True)
        await pipeline.store_provider_key("openai", "sk-o", ctx=_ctx(store, token=token))
        server._ACCOUNT_CACHE.clear()
        own = await server.llm_client_for(_ctx(store, token=token), own_key_required=True)
        assert own.credential.label == "openai:gpt-5"
        # the owner on stdio is never gated
        owner = await server.llm_client_for(_ctx(store), own_key_required=True)
        assert owner.credential.provider == "anthropic"
        monkeypatch.delenv("ANTHROPIC_API_KEY")
        with pytest.raises(LLMError, match="No language model is configured"):
            await server.llm_client_for(_ctx(FakeStore()))

    @pytest.mark.asyncio
    async def test_test_provider_key_uses_stored_llm_key(
        self, hosted: tuple[FakeStore, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store, token = hosted
        await pipeline.store_provider_key("openai", "sk-o", ctx=_ctx(store, token=token))
        server._ACCOUNT_CACHE.clear()
        seen: dict[str, Any] = {}

        async def fake_ping(cred: Any, **kw: Any) -> dict[str, Any]:
            seen["cred"] = cred
            return {"ok": True, "model": cred.model, "detail": "pong"}

        monkeypatch.setattr("setwall.llm.ping", fake_ping)
        out = await pipeline.test_provider_key("openai", ctx=_ctx(store, token=token))
        assert out == {"provider": "openai", "ok": True, "model": "gpt-5", "detail": "pong"}
        assert seen["cred"].api_key == "sk-o" and seen["cred"].source == "account"
        missing = await pipeline.test_provider_key("zhipu", ctx=_ctx(store, token=token))
        assert missing["error"] and "No stored key" in missing["message"]
        fal = await pipeline.test_provider_key("fal", ctx=_ctx(store, token=token))
        assert fal["stored"] is False and "first render" in fal["detail"]

    def test_local_owner_identity_unchanged(self) -> None:
        assert _LOCAL_OWNER.is_owner
        assert isinstance(httpx.MockTransport, type)
