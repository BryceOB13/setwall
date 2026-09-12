"""Bring-your-own-model: one LLM layer for every place Setwall calls a model.

Setwall used to construct ``anthropic.AsyncAnthropic()`` from the process
environment in three places (board vision, curation judges, moodboard
identity). Token accounts could bring their own *generation* keys but not
their own *language model*. This module closes that gap without rewriting
the call sites:

* ``PROVIDERS`` — presets for the frontier labs (Anthropic, OpenAI, Google,
  xAI), the Chinese labs (DeepSeek, Alibaba Qwen, Moonshot Kimi, Zhipu GLM,
  MiniMax), OpenRouter, a ``platform`` gateway metered in Setwall credits,
  and ``custom`` for any OpenAI-compatible endpoint (Ollama, vLLM, a proxy).
* ``LLMCredential`` — provider + key + model + base URL, resolved per call in
  this order: ``X-LLM-*`` request headers → the account's stored LLM key →
  the server environment (owner / stdio) → nothing (the tool says so).
* ``LLMClient`` — an Anthropic-shaped facade (``client.messages.create``)
  that speaks the Chat Completions wire for the ``openai`` kind, so the
  existing vision, curation and moodboard code runs unchanged on any vendor.
* ``Agent`` — a bounded tool-use loop (native tool_use on Claude, function
  tools elsewhere) for the agent workflows and the UI operator.

Keys never touch a log or a tool response; ``redact`` guards error bodies.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from .exceptions import SetwallError
from .redact import redact

logger = logging.getLogger(__name__)

ToolHandler = Callable[[dict[str, Any]], Awaitable[str]]

# Account-side storage keys (see identity.set_provider_key): an LLM key row
# carries a JSON blob rather than a bare key, and one extra row names the
# account's default provider.
LLM_DEFAULT_ROW = "llm:default"
HEADER_PROVIDER = "x-llm-provider"
HEADER_API_KEY = "x-llm-api-key"
HEADER_MODEL = "x-llm-model"
HEADER_BASE_URL = "x-llm-base-url"


class LLMError(SetwallError):
    """A model refused, an endpoint failed, or no credential could be resolved."""


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProviderPreset:
    """A known LLM vendor and how to reach it."""

    id: str
    label: str
    kind: str  # anthropic | openai
    base_url: str
    default_model: str
    env_var: str
    region: str = "US"  # US | CN | any
    docs_url: str = ""
    notes: str = ""
    supports_vision: bool = True
    base_url_editable: bool = False


PROVIDERS: dict[str, ProviderPreset] = {
    "anthropic": ProviderPreset(
        "anthropic", "Anthropic Claude", "anthropic", "https://api.anthropic.com",
        "claude-opus-5", "ANTHROPIC_API_KEY", "US", "https://docs.anthropic.com",
        "Default. Adaptive thinking, tool use, vision.",
    ),
    "openai": ProviderPreset(
        "openai", "OpenAI", "openai", "https://api.openai.com/v1", "gpt-5",
        "OPENAI_API_KEY", "US", "https://platform.openai.com/docs",
    ),
    "google": ProviderPreset(
        "google", "Google Gemini", "openai",
        "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-pro",
        "GEMINI_API_KEY", "US", "https://ai.google.dev/gemini-api/docs/openai",
        "Gemini's OpenAI-compatible endpoint.",
    ),
    "xai": ProviderPreset(
        "xai", "xAI Grok", "openai", "https://api.x.ai/v1", "grok-4.3", "XAI_API_KEY", "US",
        "https://docs.x.ai",
    ),
    "deepseek": ProviderPreset(
        "deepseek", "DeepSeek", "openai", "https://api.deepseek.com/v1", "deepseek-v4-flash",
        "DEEPSEEK_API_KEY", "CN", "https://api-docs.deepseek.com", supports_vision=False,
    ),
    "qwen": ProviderPreset(
        "qwen", "Alibaba Qwen (DashScope)", "openai",
        "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-max", "DASHSCOPE_API_KEY",
        "CN", "https://help.aliyun.com/zh/model-studio",
        "International endpoint: dashscope-intl.aliyuncs.com", base_url_editable=True,
    ),
    "moonshot": ProviderPreset(
        "moonshot", "Moonshot Kimi", "openai", "https://api.moonshot.cn/v1", "kimi-k2.6",
        "MOONSHOT_API_KEY", "CN", "https://platform.moonshot.cn/docs",
    ),
    "zhipu": ProviderPreset(
        "zhipu", "Zhipu GLM", "openai", "https://open.bigmodel.cn/api/paas/v4", "glm-4.5",
        "ZHIPU_API_KEY", "CN", "https://open.bigmodel.cn/dev/api",
    ),
    "minimax": ProviderPreset(
        "minimax", "MiniMax", "openai", "https://api.minimax.io/v1", "MiniMax-M2",
        "MINIMAX_API_KEY", "CN", "https://platform.minimax.io/docs", base_url_editable=True,
    ),
    "openrouter": ProviderPreset(
        "openrouter", "OpenRouter (any model)", "openai", "https://openrouter.ai/api/v1",
        "anthropic/claude-opus-5", "OPENROUTER_API_KEY", "any", "https://openrouter.ai/docs",
        "One key, hundreds of models incl. the Chinese labs.",
    ),
    "platform": ProviderPreset(
        "platform", "Setwall credits (no vendor account)", "openai", "", "auto",
        "SETWALL_PLATFORM_LLM_KEY", "any", "",
        "Metered in Setwall credits through our gateway (SETWALL_PLATFORM_LLM_BASE_URL).",
    ),
    "custom": ProviderPreset(
        "custom", "Custom OpenAI-compatible endpoint", "openai", "", "", "CUSTOM_LLM_API_KEY",
        "any", "", "Ollama, vLLM, LM Studio, a corporate proxy…", base_url_editable=True,
    ),
}

LLM_PROVIDERS = frozenset(PROVIDERS)


def preset_for(provider: str) -> ProviderPreset:
    try:
        return PROVIDERS[provider]
    except KeyError as exc:
        raise LLMError(
            f"Unknown LLM provider {provider!r}. Known: {', '.join(sorted(PROVIDERS))}."
        ) from exc


def default_base_url(provider: str) -> str:
    if provider == "platform":
        return os.environ.get("SETWALL_PLATFORM_LLM_BASE_URL", "").rstrip("/")
    return preset_for(provider).base_url


def default_model(provider: str) -> str:
    if provider == "anthropic":
        return os.environ.get("SETWALL_AGENT_MODEL", PROVIDERS["anthropic"].default_model)
    if provider == "platform":
        return os.environ.get("SETWALL_PLATFORM_LLM_MODEL", "auto")
    return preset_for(provider).default_model


def describe_providers() -> list[dict[str, Any]]:
    """The provider list a client shows in a key-entry UI (no secrets)."""
    return [
        {
            "id": p.id, "label": p.label, "kind": p.kind, "region": p.region,
            "default_model": default_model(p.id), "default_base_url": default_base_url(p.id),
            "base_url_editable": p.base_url_editable, "supports_vision": p.supports_vision,
            "docs_url": p.docs_url, "notes": p.notes,
        }
        for p in PROVIDERS.values()
    ]


# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------


@dataclass
class LLMCredential:
    """A resolved provider configuration for one call or run."""

    provider: str
    api_key: str
    model: str
    base_url: str
    kind: str
    source: str = "env"  # request | account | env

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"

    @property
    def supports_vision(self) -> bool:
        preset = PROVIDERS.get(self.provider)
        return True if preset is None else preset.supports_vision

    def describe(self) -> dict[str, Any]:
        """Safe to return from a tool: never the key."""
        return {
            "provider": self.provider, "model": self.model, "source": self.source,
            "base_url": self.base_url or None, "vision": self.supports_vision,
        }


def make_credential(
    provider: str, api_key: str, *, model: str = "", base_url: str = "", source: str = "env"
) -> LLMCredential:
    """Fill defaults for a provider; raise on the unusable combinations."""
    provider = provider.strip().lower()
    preset = preset_for(provider)
    api_key = api_key.strip()
    if not api_key and provider != "custom":
        raise LLMError(f"No API key for LLM provider {provider!r}.")
    url = base_url.strip().rstrip("/") or default_base_url(provider)
    if preset.kind == "openai" and not url:
        raise LLMError(
            f"LLM provider {provider!r} needs a base URL"
            + (" (SETWALL_PLATFORM_LLM_BASE_URL)." if provider == "platform" else ".")
        )
    return LLMCredential(
        provider=provider, api_key=api_key, model=model.strip() or default_model(provider),
        base_url=url, kind=preset.kind, source=source,
    )


def encode_stored_key(api_key: str, *, model: str = "", base_url: str = "") -> str:
    """The plaintext an LLM provider row stores (encrypted by identity.py)."""
    return json.dumps({"api_key": api_key, "model": model or "", "base_url": base_url or ""})


def decode_stored_key(plaintext: str) -> dict[str, str]:
    """Accept both the JSON blob and a bare key (older rows, generation providers)."""
    if plaintext.startswith("{"):
        with contextlib.suppress(json.JSONDecodeError, TypeError, AttributeError):
            data = json.loads(plaintext)
            if isinstance(data, dict):
                return {
                    "api_key": str(data.get("api_key") or ""),
                    "model": str(data.get("model") or ""),
                    "base_url": str(data.get("base_url") or ""),
                }
    return {"api_key": plaintext, "model": "", "base_url": ""}


def credential_from_headers(headers: Any) -> LLMCredential | None:
    """``X-LLM-Provider`` / ``X-LLM-Api-Key`` / ``X-LLM-Model`` / ``X-LLM-Base-Url``.

    A per-request override for MCP and REST clients: the key is used for this
    request only and is never stored. Absent headers → ``None``.
    """
    get = headers.get if hasattr(headers, "get") else (lambda k, d=None: d)
    provider = str(get(HEADER_PROVIDER) or "").strip().lower()
    api_key = str(get(HEADER_API_KEY) or "").strip()
    if not provider and not api_key:
        return None
    provider = provider or "custom"
    if not api_key and provider != "custom":
        raise LLMError(f"{HEADER_API_KEY} is required when {HEADER_PROVIDER} is set.")
    return make_credential(
        provider, api_key, model=str(get(HEADER_MODEL) or ""),
        base_url=str(get(HEADER_BASE_URL) or ""), source="request",
    )


def credential_from_account(provider_keys: dict[str, str]) -> LLMCredential | None:
    """The account's default LLM key, or its only LLM key, or ``None``."""
    llm_rows = {p: v for p, v in provider_keys.items() if p in LLM_PROVIDERS}
    if not llm_rows:
        return None
    chosen = provider_keys.get(LLM_DEFAULT_ROW, "").strip()
    if chosen not in llm_rows:
        if len(llm_rows) != 1:
            return None
        chosen = next(iter(llm_rows))
    parts = decode_stored_key(llm_rows[chosen])
    try:
        return make_credential(
            chosen, parts["api_key"], model=parts["model"], base_url=parts["base_url"],
            source="account",
        )
    except LLMError as exc:
        logger.warning("Stored LLM key for %s unusable: %s", chosen, exc)
        return None


def credential_from_env(provider: str | None = None) -> LLMCredential | None:
    """The server's own model: ``SETWALL_LLM_PROVIDER`` (default anthropic) + its env key."""
    chosen = (provider or os.environ.get("SETWALL_LLM_PROVIDER", "anthropic")).strip().lower()
    if chosen not in PROVIDERS:
        logger.warning("SETWALL_LLM_PROVIDER=%r is not a known provider", chosen)
        return None
    api_key = os.environ.get(PROVIDERS[chosen].env_var, "")
    if not api_key and chosen != "custom":
        return None
    try:
        return make_credential(
            chosen, api_key, model=os.environ.get("SETWALL_LLM_MODEL", ""),
            base_url=os.environ.get("SETWALL_LLM_BASE_URL", ""), source="env",
        )
    except LLMError as exc:
        logger.warning("Environment LLM credential unusable: %s", exc)
        return None


def resolve_credential(
    *, headers: Any = None, provider_keys: dict[str, str] | None = None,
    allow_env: bool = True,
) -> LLMCredential | None:
    """Request headers → account key → server env (owner only) → None."""
    cred = credential_from_headers(headers) if headers is not None else None
    if cred is None and provider_keys:
        cred = credential_from_account(provider_keys)
    if cred is None and allow_env:
        cred = credential_from_env()
    return cred


# ---------------------------------------------------------------------------
# Anthropic-shaped facade over both wires
# ---------------------------------------------------------------------------


def sniff_image_mime(data: bytes) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


@dataclass
class TextBlock:
    text: str
    type: str = "text"


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class Reply:
    """What ``LLMClient.messages.create`` returns: the subset of the Anthropic
    ``Message`` that Setwall reads (``content[].text``, ``model``, ``usage``)."""

    content: list[Any]
    model: str
    stop_reason: str = "end_turn"
    usage: Usage = field(default_factory=Usage)
    raw: Any = None


def _to_openai_content(content: Any) -> Any:
    """Anthropic content blocks → Chat Completions parts."""
    if isinstance(content, str):
        return content
    parts: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            parts.append({"type": "text", "text": str(block.get("text", ""))})
        elif kind == "image":
            src = block.get("source") or {}
            if src.get("type") == "base64":
                url = f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
            else:
                url = str(src.get("url", ""))
            parts.append({"type": "image_url", "image_url": {"url": url}})
    return parts


class _Messages:
    def __init__(self, client: LLMClient) -> None:
        self._client = client

    async def create(self, **kwargs: Any) -> Any:
        return await self._client.create_message(**kwargs)


class LLMClient:
    """``client.messages.create(...)`` for any provider.

    On the ``anthropic`` kind this delegates to the real SDK. On the
    ``openai`` kind it translates the request (system, text and base64 image
    blocks, temperature, max_tokens) to ``POST {base_url}/chat/completions``
    and returns a ``Reply`` shaped like an Anthropic message. The requested
    ``model`` is honoured on Anthropic; other vendors use the credential's
    model (a Claude id means nothing to Qwen).
    """

    def __init__(
        self,
        credential: LLMCredential,
        *,
        timeout_seconds: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.credential = credential
        self.model = credential.model
        self.messages = _Messages(self)
        self._timeout = timeout_seconds
        self._transport = transport
        self._sdk: Any = None

    def _anthropic(self) -> Any:
        if self._sdk is None:
            from anthropic import AsyncAnthropic

            kwargs: dict[str, Any] = {"api_key": self.credential.api_key, "timeout": self._timeout}
            if self.credential.base_url and (
                self.credential.base_url != PROVIDERS["anthropic"].base_url
            ):
                kwargs["base_url"] = self.credential.base_url
            self._sdk = AsyncAnthropic(**kwargs)
        return self._sdk

    async def post_chat(self, body: dict[str, Any]) -> dict[str, Any]:
        """One Chat Completions request; errors are redacted and typed."""
        url = f"{self.credential.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.credential.api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout, transport=self._transport
            ) as http:
                resp = await http.post(url, headers=headers, json=body)
        except httpx.TimeoutException as exc:
            raise LLMError(f"{self.credential.provider} request timed out") from exc
        except httpx.HTTPError as exc:
            raise LLMError(
                f"{self.credential.provider} request failed: {redact(str(exc))}"
            ) from exc
        if resp.status_code != 200:
            detail = resp.text[:300]
            with contextlib.suppress(Exception):
                detail = str(resp.json().get("error", {}).get("message", detail))
            raise LLMError(
                f"{self.credential.provider} error (HTTP {resp.status_code}): {redact(detail)}"
            )
        data = resp.json()
        if not isinstance(data, dict):
            raise LLMError(f"{self.credential.provider} returned a non-object response")
        return data

    async def create_message(
        self,
        *,
        model: str | None = None,
        max_tokens: int = 1024,
        messages: list[dict[str, Any]],
        system: Any = None,
        temperature: float | None = None,
        **_ignored: Any,
    ) -> Any:
        if self.credential.kind == "anthropic":
            kwargs: dict[str, Any] = {
                "model": model or self.model, "max_tokens": max_tokens, "messages": messages,
            }
            if system:
                kwargs["system"] = system
            if temperature is not None:
                kwargs["temperature"] = temperature
            try:
                return await self._anthropic().messages.create(**kwargs)
            except Exception as exc:  # SDK errors carry the vendor message
                raise LLMError(f"anthropic error: {redact(str(exc))[:300]}") from exc

        chat: list[dict[str, Any]] = []
        if system:
            sys_text = system if isinstance(system, str) else "\n".join(
                str(b.get("text", "")) for b in system if isinstance(b, dict)
            )
            chat.append({"role": "system", "content": sys_text})
        for m in messages:
            chat.append({"role": m["role"], "content": _to_openai_content(m.get("content", ""))})
        body: dict[str, Any] = {"model": self.model, "messages": chat, "max_tokens": max_tokens}
        if temperature is not None:
            body["temperature"] = temperature
        data = await self.post_chat(body)
        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"{self.credential.provider} returned no choices")
        message = choices[0].get("message") or {}
        finish = str(choices[0].get("finish_reason") or "stop")
        if finish == "content_filter":
            raise LLMError(f"{self.credential.provider} refused the request (content filter)")
        text = message.get("content") or ""
        if isinstance(text, list):
            text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
        usage = data.get("usage") or {}
        return Reply(
            content=[TextBlock(text=str(text))],
            model=str(data.get("model") or self.model),
            stop_reason="end_turn" if finish == "stop" else finish,
            usage=Usage(
                int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
            ),
            raw=data,
        )

    async def describe(self, prompt: str, image: bytes, *, max_tokens: int = 1024) -> str:
        """Ask about one image; the shape ``vision.analyze_image`` duck-types on."""
        if not self.credential.supports_vision:
            raise LLMError(
                f"LLM provider {self.credential.provider!r} cannot see images; "
                "store a vision-capable provider (anthropic, openai, google, qwen…)."
            )
        reply = await self.create_message(
            max_tokens=max_tokens,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64", "media_type": sniff_image_mime(image),
                            "data": base64.standard_b64encode(image).decode("ascii"),
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            }],
        )
        return "".join(
            getattr(b, "text", "") for b in reply.content if getattr(b, "type", "") == "text"
        ).strip()


# ---------------------------------------------------------------------------
# Tool-use agent
# ---------------------------------------------------------------------------


@dataclass
class AgentTool:
    """A server-side tool: JSON schema for the model plus an async handler."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: ToolHandler

    def anthropic_param(self) -> dict[str, Any]:
        return {
            "name": self.name, "description": self.description, "input_schema": self.input_schema,
        }

    def openai_param(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name, "description": self.description,
                "parameters": self.input_schema,
            },
        }


@dataclass
class ToolCallLog:
    name: str
    input: dict[str, Any]
    output: str
    is_error: bool = False


@dataclass
class AgentResult:
    text: str
    stop_reason: str
    turns: int
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: list[ToolCallLog] = field(default_factory=list)

    def json_object(self) -> dict[str, Any] | None:
        return extract_json_object(self.text)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """The first JSON object in free text (fenced or bare), else ``None``."""
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidates = [fenced.group(1)] if fenced else []
    start = text.find("{")
    if start >= 0:
        depth = 0
        for i in range(start, len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : i + 1])
                    break
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


class Agent:
    """Bounded tool-use loop on whichever vendor the credential names.

    Every tool call is logged; tool exceptions come back to the model as
    error results instead of ending the run; ``max_turns`` bounds spend.
    """

    def __init__(
        self,
        client: LLMClient,
        *,
        system: str = "",
        max_tokens: int = 8000,
        max_turns: int = 16,
        effort: str | None = None,
    ) -> None:
        self.client = client
        self.credential = client.credential
        self.model = client.model
        self.system = system
        self.max_tokens = max_tokens
        self.max_turns = max_turns
        self.effort = effort or os.environ.get("SETWALL_AGENT_EFFORT", "high")

    async def run(
        self,
        user_prompt: str,
        tools: list[AgentTool] | None = None,
        *,
        images: list[bytes] | None = None,
    ) -> AgentResult:
        tools = tools or []
        if self.credential.kind == "anthropic":
            return await self._run_anthropic(user_prompt, tools, images or [])
        return await self._run_openai(user_prompt, tools, images or [])

    # -- Claude: native tool_use ------------------------------------------

    async def _run_anthropic(
        self, user_prompt: str, tools: list[AgentTool], images: list[bytes]
    ) -> AgentResult:
        by_name = {t.name: t for t in tools}
        first: Any = user_prompt
        if images:
            first = [
                {
                    "type": "image",
                    "source": {
                        "type": "base64", "media_type": sniff_image_mime(img),
                        "data": base64.standard_b64encode(img).decode("ascii"),
                    },
                }
                for img in images
            ] + [{"type": "text", "text": user_prompt}]
        messages: list[dict[str, Any]] = [{"role": "user", "content": first}]
        calls: list[ToolCallLog] = []
        input_tokens = output_tokens = 0
        sdk = self.client._anthropic()

        for turn in range(1, self.max_turns + 1):
            kwargs: dict[str, Any] = {
                "model": self.model, "max_tokens": self.max_tokens, "messages": messages,
                "thinking": {"type": "adaptive"}, "output_config": {"effort": self.effort},
            }
            if self.system:
                kwargs["system"] = [
                    {"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}
                ]
            if tools:
                kwargs["tools"] = [t.anthropic_param() for t in tools]
            # Cache the growing conversation prefix: every turn resends the whole
            # history, and on a 20-action operator run the repeated part is ~80%
            # of input tokens. A breakpoint on the latest user block makes each
            # turn's prefix a cache read (10% of price) instead of a full charge.
            _mark_cache_breakpoint(messages)
            try:
                response = await sdk.messages.create(**kwargs)
            except Exception as exc:
                raise LLMError(f"anthropic error: {redact(str(exc))[:300]}") from exc
            usage = getattr(response, "usage", None)
            input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
            output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
            stop = getattr(response, "stop_reason", None) or "end_turn"
            if stop == "refusal":
                raise LLMError("model refused the request")
            if stop == "tool_use":
                messages.append({"role": "assistant", "content": response.content})
                blocks = [b for b in response.content if getattr(b, "type", None) == "tool_use"]
                results = await asyncio.gather(
                    *(self._execute_anthropic(by_name, b, calls) for b in blocks)
                )
                messages.append({"role": "user", "content": list(results)})
                continue
            if stop == "pause_turn":
                messages.append({"role": "assistant", "content": response.content})
                continue
            text = "\n".join(
                getattr(b, "text", "") for b in response.content
                if getattr(b, "type", None) == "text"
            ).strip()
            return AgentResult(text, stop, turn, input_tokens, output_tokens, calls)
        raise LLMError(f"agent exceeded max_turns={self.max_turns} without finishing")

    async def _execute_anthropic(
        self, by_name: dict[str, AgentTool], block: Any, calls: list[ToolCallLog]
    ) -> dict[str, Any]:
        raw = getattr(block, "input", None)
        tool_input: dict[str, Any] = dict(raw) if isinstance(raw, dict) else {}
        output, is_error = await _call_tool(by_name, block.name, tool_input)
        calls.append(ToolCallLog(block.name, tool_input, output, is_error))
        result: dict[str, Any] = {
            "type": "tool_result", "tool_use_id": block.id, "content": output,
        }
        if is_error:
            result["is_error"] = True
        return result

    # -- Chat Completions: function tools -------------------------------------

    async def _run_openai(
        self, user_prompt: str, tools: list[AgentTool], images: list[bytes]
    ) -> AgentResult:
        by_name = {t.name: t for t in tools}
        messages: list[dict[str, Any]] = []
        if self.system:
            messages.append({"role": "system", "content": self.system})
        if images:
            parts: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
            for img in images:
                b64 = base64.standard_b64encode(img).decode("ascii")
                parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{sniff_image_mime(img)};base64,{b64}"},
                })
            messages.append({"role": "user", "content": parts})
        else:
            messages.append({"role": "user", "content": user_prompt})
        calls: list[ToolCallLog] = []
        input_tokens = output_tokens = 0

        for turn in range(1, self.max_turns + 1):
            body: dict[str, Any] = {
                "model": self.model, "messages": messages, "max_tokens": self.max_tokens,
            }
            if tools:
                body["tools"] = [t.openai_param() for t in tools]
                body["tool_choice"] = "auto"
            data = await self.client.post_chat(body)
            usage = data.get("usage") or {}
            input_tokens += int(usage.get("prompt_tokens") or 0)
            output_tokens += int(usage.get("completion_tokens") or 0)
            choices = data.get("choices") or []
            if not choices:
                raise LLMError(f"{self.credential.provider} returned no choices")
            message = choices[0].get("message") or {}
            finish = str(choices[0].get("finish_reason") or "stop")
            if finish == "content_filter":
                raise LLMError(f"{self.credential.provider} refused the request (content filter)")
            tool_calls = message.get("tool_calls") or []
            if tool_calls:
                messages.append({
                    "role": "assistant", "content": message.get("content"),
                    "tool_calls": tool_calls,
                })
                results = await asyncio.gather(
                    *(self._execute_openai(by_name, tc, calls) for tc in tool_calls)
                )
                messages.extend(results)
                continue
            text = message.get("content") or ""
            if isinstance(text, list):
                text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
            return AgentResult(
                str(text).strip(), "end_turn" if finish == "stop" else finish, turn,
                input_tokens, output_tokens, calls,
            )
        raise LLMError(f"agent exceeded max_turns={self.max_turns} without finishing")

    async def _execute_openai(
        self, by_name: dict[str, AgentTool], call: dict[str, Any], calls: list[ToolCallLog]
    ) -> dict[str, Any]:
        fn = call.get("function") or {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments") or "{}"
        try:
            tool_input = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            if not isinstance(tool_input, dict):
                tool_input = {}
        except json.JSONDecodeError:
            tool_input = {}
        output, is_error = await _call_tool(by_name, name, tool_input)
        calls.append(ToolCallLog(name, tool_input, output, is_error))
        return {"role": "tool", "tool_call_id": call.get("id", ""), "content": output}


def _mark_cache_breakpoint(messages: list[dict[str, Any]]) -> None:
    """Move the ``cache_control`` breakpoint to the last user turn's final block."""
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    block.pop("cache_control", None)
    last = messages[-1]
    if last.get("role") != "user":
        return
    content = last.get("content")
    if isinstance(content, str):
        last["content"] = [
            {"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}
        ]
    elif isinstance(content, list) and content and isinstance(content[-1], dict):
        content[-1]["cache_control"] = {"type": "ephemeral"}


async def _call_tool(
    by_name: dict[str, AgentTool], name: str, tool_input: dict[str, Any]
) -> tuple[str, bool]:
    tool = by_name.get(name)
    if tool is None:
        return f"Error: unknown tool '{name}'", True
    try:
        return await tool.handler(tool_input), False
    except Exception as exc:  # tool bugs become model-visible errors, never crashes
        logger.warning("Tool %s failed: %s", name, redact(str(exc))[:200])
        return f"Error: {redact(str(exc))[:500]}", True


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


async def ping(
    credential: LLMCredential, *, transport: httpx.AsyncBaseTransport | None = None,
    timeout_seconds: float = 30.0,
) -> dict[str, Any]:
    """The cheapest live call that proves a key works; never raises."""
    client = LLMClient(credential, timeout_seconds=timeout_seconds, transport=transport)
    try:
        reply = await client.create_message(
            max_tokens=8, messages=[{"role": "user", "content": "Reply with the word: pong"}]
        )
        text = "".join(getattr(b, "text", "") for b in reply.content)
        return {"ok": True, "model": str(getattr(reply, "model", credential.model)),
                "detail": text[:40] or "ok"}
    except Exception as exc:
        return {"ok": False, "model": credential.model, "detail": redact(str(exc))[:300]}
