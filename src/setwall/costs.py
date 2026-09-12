"""Cost estimates for the operator and the caller, and the budget that stops a run.

Two kinds of spend flow through this server and they must never be confused:

* **The operator's** — Cohere embeddings on index, the vision, judge and
  identity calls that run on the server's model for credit-metered features,
  and the ``platform`` gateway when a token account picks it. These run on
  the operator's keys.
* **The caller's** — generation (fal / Runway), ElevenLabs, and any agent run
  on a key the account stored or sent in the ``X-LLM-*`` headers. These are
  estimated so a tool can say what it is about to spend, but they never
  enter the server's ledger.

Every figure is an estimate from list prices, not an invoice.

Every number here carries a ``verified`` date. Prices rot like provider
endpoints do: re-audit them when the date is older than a quarter.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any

from .exceptions import SetwallError

# ---------------------------------------------------------------------------
# Unit prices (USD). Per-token prices are per ONE MILLION tokens.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TokenPrice:
    input_usd: float
    output_usd: float
    cache_read_multiplier: float = 0.1  # cached input costs this fraction of input
    verified: str = "2026-09-02"
    source: str = ""


_ANTHROPIC = "platform.claude.com/docs/en/about-claude/pricing"
_OPENAI = "platform.openai.com/docs/pricing"
_GOOGLE = "ai.google.dev/gemini-api/docs/pricing"
_XAI = "docs.x.ai/docs/models"
_DEEPSEEK = "api-docs.deepseek.com/quick_start/pricing (peak rate; off-peak is 50% off)"
_QWEN = "alibabacloud.com/help/en/model-studio/model-pricing (international)"
_KIMI = "platform.kimi.ai/docs/pricing"
_ZHIPU = "docs.z.ai/guides/overview/pricing"
_MINIMAX = "platform.minimax.io/docs/guides/pricing-paygo"

# Keyed by the longest matching prefix of the model id (see ``token_price``).
# Read on the vendors' own pages 2026-09-02.
TOKEN_PRICES: dict[str, TokenPrice] = {
    "claude-haiku-4-5": TokenPrice(1.00, 5.00, 0.1, source=_ANTHROPIC),
    "claude-sonnet-4": TokenPrice(3.00, 15.00, 0.1, source=_ANTHROPIC),  # 4.5 / 4.6
    "claude-sonnet-5": TokenPrice(2.00, 10.00, 0.1, source=_ANTHROPIC),
    "claude-opus-4": TokenPrice(15.00, 75.00, 0.1, source=_ANTHROPIC),  # 4 / 4.1
    "claude-opus-4-6": TokenPrice(5.00, 25.00, 0.1, source=_ANTHROPIC),
    "claude-opus-5": TokenPrice(5.00, 25.00, 0.1, source=_ANTHROPIC),
    "claude-fable-5": TokenPrice(10.00, 50.00, 0.025, source=_ANTHROPIC),
    "gpt-5-nano": TokenPrice(0.05, 0.40, 0.1, source=_OPENAI),
    "gpt-5-mini": TokenPrice(0.25, 2.00, 0.1, source=_OPENAI),
    "gpt-5": TokenPrice(1.25, 10.00, 0.1, source=_OPENAI),
    "gemini-2.5-flash-lite": TokenPrice(0.10, 0.40, 0.1, source=_GOOGLE),
    "gemini-2.5-flash": TokenPrice(0.30, 2.50, 0.1, source=_GOOGLE),
    "gemini-2.5-pro": TokenPrice(1.25, 10.00, 0.1, source=_GOOGLE),  # <=200k context
    "grok-4": TokenPrice(1.25, 2.50, 0.16, source=_XAI),  # grok-4 redirects to grok-4.3
    "grok-4.6": TokenPrice(2.00, 6.00, 0.25, source=_XAI),
    "deepseek-chat": TokenPrice(0.44, 1.32, 0.032, source=_DEEPSEEK),  # delisted; v4-flash rate
    "deepseek-v4-flash": TokenPrice(0.44, 1.32, 0.032, source=_DEEPSEEK),
    "deepseek-reasoner": TokenPrice(1.32, 3.96, 0.033, source=_DEEPSEEK),  # delisted; v4-pro rate
    "deepseek-v4-pro": TokenPrice(1.32, 3.96, 0.033, source=_DEEPSEEK),
    "qwen-max": TokenPrice(1.60, 6.40, 1.0, source=_QWEN),  # no cache discount
    "qwen-plus": TokenPrice(0.40, 1.60, 0.2, source=_QWEN),  # qwen3.7-plus list; legacy tiered
    "qwen-flash": TokenPrice(0.05, 0.40, 1.0, source=_QWEN),
    "kimi-k2": TokenPrice(0.95, 4.00, 0.17, source=_KIMI),  # k2 retired 2026-05-25; billed as k2.6
    "kimi-k3": TokenPrice(3.00, 15.00, 0.1, source=_KIMI),
    "glm-4.5": TokenPrice(0.60, 2.20, 0.18, source=_ZHIPU),
    "MiniMax-M1": TokenPrice(0.40, 2.20, 0.25, source="openrouter.ai (not on MiniMax PAYG page)"),
    "MiniMax-M2": TokenPrice(0.30, 1.20, 0.1, source=_MINIMAX),
    "MiniMax-M3": TokenPrice(0.30, 1.20, 0.2, source=_MINIMAX),  # promo; list 0.60 / 2.40
}

# When the model id matches nothing above, a conservative per-provider guess
# (that vendor's flagship rate) so a budget still bites.
PROVIDER_FALLBACK: dict[str, TokenPrice] = {
    "anthropic": TokenPrice(5.00, 25.00),
    "openai": TokenPrice(1.25, 10.00),
    "google": TokenPrice(1.25, 10.00),
    "xai": TokenPrice(2.00, 6.00),
    "deepseek": TokenPrice(1.32, 3.96),
    "qwen": TokenPrice(1.60, 6.40),
    "moonshot": TokenPrice(3.00, 15.00),
    "zhipu": TokenPrice(1.40, 4.40),
    "minimax": TokenPrice(0.60, 2.40),
    "openrouter": TokenPrice(5.00, 25.00),
    "custom": TokenPrice(0.0, 0.0),  # a local model costs the caller nothing per token
}

# Cohere embed-v4: $0.12 per 1M text tokens, $0.47 per 1M image tokens where an
# image is (pixels / 784) * 4 tokens (AWS Bedrock embed-v4 parameters page).
COHERE_TEXT_USD_PER_MTOK = 0.12
COHERE_IMAGE_USD_PER_MTOK = 0.47
INDEX_IMAGE_EDGE = 474  # the Pinterest /474x/ variant the index embeds (embedders.toml)
# ElevenLabs sound effects on the API plan: $0.12 per minute of audio, i.e. $0.002/s.
# Subscription plans meter 200 credits per effect (40 credits/s when a duration
# is given), which is ~$0.036 on Creator ($22 / 121k credits).
ELEVENLABS_SFX_USD_PER_SECOND = 0.002
ELEVENLABS_SFX_TYPICAL_SECONDS = 5.0
ELEVENLABS_SFX_USD = round(ELEVENLABS_SFX_USD_PER_SECOND * ELEVENLABS_SFX_TYPICAL_SECONDS, 4)
CREDIT_USD = 0.15  # top-up price of one Setwall credit (billing.CATALOG)
STRIPE_FEE_PCT = 0.029
STRIPE_FEE_FIXED_USD = 0.30


def image_tokens(width: int, height: int) -> int:
    """Tokens one image costs on the Claude vision wire: ceil(w/28) * ceil(h/28)
    after the long edge is scaled to 1,568 px (platform.claude.com vision docs).
    OpenAI's patch rule (32-px patches) lands within ~30% of this."""
    long_edge = max(width, height)
    if long_edge > 1_568:
        scale = 1_568 / long_edge
        width, height = max(1, round(width * scale)), max(1, round(height * scale))
    return max(1, math.ceil(width / 28) * math.ceil(height / 28))


IMAGE_TOKENS_512 = image_tokens(512, 512)  # 361: a judge thumbnail
IMAGE_TOKENS_1024 = image_tokens(1024, 1024)  # 1,369: a full-size vision pass


def cohere_image_usd(width: int = INDEX_IMAGE_EDGE, height: int = INDEX_IMAGE_EDGE) -> float:
    """What Cohere charges to embed one image of this size."""
    tokens = (min(width * height, 2_458_624) / 784) * 4
    return round(tokens * COHERE_IMAGE_USD_PER_MTOK / 1_000_000, 6)


COHERE_IMAGE_USD = cohere_image_usd()  # a 474-px index image ≈ $0.00054


def token_price(model: str, provider: str | None = None) -> TokenPrice:
    """Longest-prefix match on the model id, else the provider fallback."""
    model_l = model.lower()
    best: tuple[int, TokenPrice] | None = None
    for prefix, price in TOKEN_PRICES.items():
        if model_l.startswith(prefix.lower()) and (best is None or len(prefix) > best[0]):
            best = (len(prefix), price)
    if best is not None:
        return best[1]
    if provider == "platform":
        rate = float(os.environ.get("SETWALL_PLATFORM_LLM_USD_PER_MTOK", "3.0"))
        return TokenPrice(rate, rate * 4)
    return PROVIDER_FALLBACK.get(provider or "", PROVIDER_FALLBACK["anthropic"])


def estimate_llm_usd(
    model: str, input_tokens: int, output_tokens: int, *, provider: str | None = None,
    cached_input_tokens: int = 0,
) -> float:
    """Dollar estimate of one or more model calls from their token counts."""
    p = token_price(model, provider)
    live = max(0, input_tokens - cached_input_tokens)
    usd = (
        live * p.input_usd + cached_input_tokens * p.input_usd * p.cache_read_multiplier
        + output_tokens * p.output_usd
    ) / 1_000_000
    return round(usd, 6)


# ---------------------------------------------------------------------------
# Credits: what each metered feature charges, and the operator's estimated cost
# ---------------------------------------------------------------------------

CREDIT_SCHEDULE: dict[str, int] = {
    "curation": 1,  # 3 vision judges, majority vote
    "moodboard_identity": 1,  # one identity call per group
    "plan_shots": 5,  # deterministic kit/optics planner
    "agent_run_platform": 1,  # an agent run on the platform gateway (per run, default)
}

# Per-workflow credits for a run on the ``platform`` gateway. Sized from
# ``estimate_run_usd(wf, "auto", provider="platform")`` at the default
# gateway rate so each run is charged above its estimated model cost.
# Anything not listed charges the default above;
# ``SETWALL_PLATFORM_LLM_CREDITS_PER_RUN`` overrides the default.
PLATFORM_RUN_CREDITS: dict[str, int] = {
    "auto_edit": 1,
    "refine_prompt": 1,
    "sound_design_pass": 1,
    "distill_craft": 2,  # per transcript; owner-only today, listed so the schedule is complete
    "ui_operator": 5,
}


def platform_run_credits(workflow: str) -> int:
    """Credits a token account pays for one agent run through the platform gateway."""
    default = int(os.environ.get("SETWALL_PLATFORM_LLM_CREDITS_PER_RUN",
                                 str(CREDIT_SCHEDULE["agent_run_platform"])))
    return max(0, PLATFORM_RUN_CREDITS.get(workflow, default))


def feature_cost_estimate_usd(feature: str, **kw: Any) -> float:
    """The operator's estimated spend to deliver a credit-metered feature, at list prices.

    curation: ``images`` (default 12) 512-px thumbnails x 3 judges on Haiku.
    moodboard_identity: ``groups`` (default 6) x ~8 thumbnails on Haiku.
    board_vision: ``pins`` (default 20) full-size images on the vision default
    (``VISION_MODEL``, Sonnet 4.x); owner-only today.
    index: ``images`` embedded on Cohere at the 474-px variant.
    """
    if feature == "curation":
        images = int(kw.get("images", 12))
        per_judge_in = images * IMAGE_TOKENS_512 + 400
        return 3 * estimate_llm_usd("claude-haiku-4-5", per_judge_in, 400)
    if feature == "moodboard_identity":
        groups = int(kw.get("groups", 6))
        return groups * estimate_llm_usd("claude-haiku-4-5", 8 * IMAGE_TOKENS_512 + 200, 150)
    if feature == "board_vision":
        pins = int(kw.get("pins", 20))
        return pins * estimate_llm_usd("claude-sonnet-4", IMAGE_TOKENS_1024 + 400, 400)
    if feature == "index":
        return int(kw.get("images", 1)) * COHERE_IMAGE_USD
    if feature == "plan_shots":
        return 0.0
    raise SetwallError(f"Unknown feature {feature!r}")


# ---------------------------------------------------------------------------
# Agent runs: measured prompt footprints → expected tokens per run
# ---------------------------------------------------------------------------
#
# Measured 2026-09-02 (chars/4) on the shipped prompts and tool results:
# EDITOR_SYSTEM 176 · PROMPT_SYSTEM 92 · SOUND_SYSTEM 94 · DISTILL_SYSTEM 168 ·
# OPERATOR_SYSTEM 152 · editor tool schemas 655 · browser tool schemas 506 ·
# craft_brief 552 · craft_notes(12) 2,419 · search_craft(6) 878 ·
# read_craft_transcript page 932 · one browser snapshot ≈ 1,200.
# A run's input tokens are the SUM over turns of the growing context (every
# turn resends the whole conversation); ``cached_fraction`` is the share of
# that sum a prefix cache serves at the cache-read multiplier.


@dataclass(frozen=True)
class RunProfile:
    """Typical shape of one agent run, from the measured footprints."""

    base_tokens: int  # system + tool schemas + first user prompt
    turns: int  # model calls in a typical run
    growth_per_turn: int  # tokens added to the context by each turn's tool results
    output_per_turn: int
    cached_fraction: float  # share of resent context a prefix cache can serve
    note: str = ""

    @property
    def input_tokens(self) -> int:
        return sum(self.base_tokens + self.growth_per_turn * i for i in range(self.turns))

    @property
    def output_tokens(self) -> int:
        return self.turns * self.output_per_turn


RUN_PROFILES: dict[str, RunProfile] = {
    "auto_edit": RunProfile(2_400, 6, 900, 150, 0.7, "editorial pass on ~30 cuts"),
    "refine_prompt": RunProfile(1_200, 3, 1_200, 100, 0.6),
    "sound_design_pass": RunProfile(1_100, 2, 700, 80, 0.5, "per marker"),
    "distill_craft": RunProfile(1_800, 8, 1_400, 150, 0.7, "per transcript"),
    "ui_operator": RunProfile(2_000, 20, 1_200, 80, 0.8, "20 browser actions"),
}


def estimate_run_usd(
    workflow: str, model: str, *, provider: str | None = None, cached: bool = True,
    units: int = 1,
) -> dict[str, Any]:
    """Expected model spend for a typical run on ``model`` (``units`` markers/transcripts)."""
    prof = RUN_PROFILES.get(workflow)
    if prof is None:
        raise SetwallError(f"No run profile for {workflow!r}")
    inp, out = prof.input_tokens * units, prof.output_tokens * units
    cached_in = int(inp * prof.cached_fraction) if cached else 0
    usd = estimate_llm_usd(model, inp, out, provider=provider, cached_input_tokens=cached_in)
    return {
        "workflow": workflow, "model": model, "input_tokens": inp, "output_tokens": out,
        "cached_input_tokens": cached_in, "usd": usd,
        "credits_at_list": round(usd / CREDIT_USD, 2),
    }


# ---------------------------------------------------------------------------
# Budgets: the guard that stops an agent run before it runs away
# ---------------------------------------------------------------------------


def _tiered_env(name: str, tier: str | None, default: float) -> float:
    if tier:
        raw = os.environ.get(f"{name}_{tier.upper()}")
        if raw:
            return float(raw)
    return float(os.environ.get(name, str(default)))


class BudgetExceededError(SetwallError):
    """A run reached its dollar cap; it stops rather than keeps spending."""


@dataclass
class Budget:
    """A per-run dollar cap on model spend, whoever's key it is.

    Default ``SETWALL_AGENT_BUDGET_USD`` (1.00). A run may lower it with the
    ``budget_usd`` param and raise it only up to ``SETWALL_AGENT_BUDGET_MAX_USD``
    (10.00) — the ceiling belongs to the operator, not the caller.
    """

    cap_usd: float
    spent_usd: float = 0.0
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    log: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def for_run(cls, requested: float | None, *, tier: str | None = None) -> Budget:
        """``SETWALL_AGENT_BUDGET_USD_<TIER>`` / ``_MAX_USD_<TIER>`` win over the
        generic variables when set, so a Free account and an Auteur account can
        carry different ceilings."""
        default = _tiered_env("SETWALL_AGENT_BUDGET_USD", tier, 1.00)
        ceiling = _tiered_env("SETWALL_AGENT_BUDGET_MAX_USD", tier, 10.00)
        cap = default if requested is None else float(requested)
        return cls(cap_usd=max(0.0, min(cap, ceiling)))

    def lower_to(self, cap_usd: float) -> None:
        """Tighten the cap (never loosen) — used to keep a platform-metered run
        from spending more than the credits it was charged are worth."""
        self.cap_usd = max(0.0, min(self.cap_usd, float(cap_usd)))

    @property
    def remaining_usd(self) -> float:
        return round(max(0.0, self.cap_usd - self.spent_usd), 6)

    def check(self) -> None:
        if self.spent_usd >= self.cap_usd:
            raise BudgetExceededError(
                f"Run budget of ${self.cap_usd:.2f} reached (${self.spent_usd:.4f} spent). "
                "Raise budget_usd on the run or split the work."
            )

    def charge(self, model: str, input_tokens: int, output_tokens: int, *, provider: str | None,
               label: str = "") -> float:
        usd = estimate_llm_usd(model, input_tokens, output_tokens, provider=provider)
        self.spent_usd = round(self.spent_usd + usd, 6)
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.log.append({"label": label, "model": model, "input_tokens": input_tokens,
                         "output_tokens": output_tokens, "usd": usd})
        return usd

    def describe(self) -> dict[str, Any]:
        return {
            "cap_usd": self.cap_usd, "spent_usd": round(self.spent_usd, 4),
            "remaining_usd": self.remaining_usd, "calls": self.calls,
            "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
        }


def price_list() -> dict[str, Any]:
    """What a client can show: credits per feature, unit costs, budget defaults."""
    return {
        "credit_usd": CREDIT_USD,
        "credits": dict(CREDIT_SCHEDULE),
        "platform_run_credits": {wf: platform_run_credits(wf) for wf in RUN_PROFILES},
        "platform_run_cost_estimate_usd": {
            wf: estimate_run_usd(wf, "auto", provider="platform")["usd"] for wf in RUN_PROFILES
        },
        "feature_cost_estimate_usd": {
            f: round(feature_cost_estimate_usd(f), 4) for f in CREDIT_SCHEDULE
            if f != "agent_run_platform"
        },
        "per_image_embed_usd": COHERE_IMAGE_USD,
        "sound_effect_usd_estimate": ELEVENLABS_SFX_USD,
        "sound_effect_usd_per_second": ELEVENLABS_SFX_USD_PER_SECOND,
        "agent_budget_default_usd": float(os.environ.get("SETWALL_AGENT_BUDGET_USD", "1.00")),
        "agent_budget_max_usd": float(os.environ.get("SETWALL_AGENT_BUDGET_MAX_USD", "10.00")),
        "typical_run_usd": {
            wf: {
                "claude-haiku-4-5": estimate_run_usd(wf, "claude-haiku-4-5")["usd"],
                "claude-sonnet-5": estimate_run_usd(wf, "claude-sonnet-5")["usd"],
                "claude-opus-5": estimate_run_usd(wf, "claude-opus-5")["usd"],
                "gpt-5-mini": estimate_run_usd(wf, "gpt-5-mini")["usd"],
                "deepseek-v4-flash": estimate_run_usd(wf, "deepseek-v4-flash")["usd"],
            }
            for wf in RUN_PROFILES
        },
        "token_prices_per_mtok": {
            k: {"input": v.input_usd, "output": v.output_usd,
                "cache_read_multiplier": v.cache_read_multiplier, "verified": v.verified,
                "source": v.source}
            for k, v in TOKEN_PRICES.items()
        },
        "note": "Generation and ElevenLabs bill YOUR keys; credits cover curation, moodboard "
                "identity, shot planning and platform-gateway agent runs.",
    }


# ---------------------------------------------------------------------------
# MCP tools
# ---------------------------------------------------------------------------

from mcp.server.fastmcp import Context  # noqa: E402, TC002

from .server import _error_response, _get_lifespan_context, mcp, resolve_cached  # noqa: E402


@mcp.tool()
async def price_list_tool(ctx: Context = None) -> dict[str, Any]:  # type: ignore[assignment,type-arg]
    """Credits per feature, the operator's cost estimates at list prices, and
    agent budget defaults."""
    try:
        await resolve_cached(ctx)
    except SetwallError as exc:
        return _error_response(exc)
    return price_list()


@mcp.tool()
async def usage_report(limit: int = 50, ctx: Context = None) -> dict[str, Any]:  # type: ignore[assignment,type-arg]
    """Your entitlement plus the model spend of your recent agent runs (tokens and
    the dollar estimate at list prices), so a bill is never a surprise."""
    import json

    from .agents import RUN_PREFIX

    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        account = await resolve_cached(ctx)
        import aiosqlite

        db.row_factory = aiosqlite.Row
        if account.is_owner:
            cur = await db.execute(
                "SELECT id, preset, status, steps_json, started_at FROM workflow_runs "
                "WHERE preset LIKE ? ORDER BY id DESC LIMIT ?", (f"{RUN_PREFIX}%", limit),
            )
        else:
            cur = await db.execute(
                "SELECT id, preset, status, steps_json, started_at FROM workflow_runs "
                "WHERE preset LIKE ? AND owner_id = ? ORDER BY id DESC LIMIT ?",
                (f"{RUN_PREFIX}%", account.id, limit),
            )
        runs = []
        total_usd = 0.0
        total_in = total_out = 0
        for row in await cur.fetchall():
            try:
                steps = json.loads(row["steps_json"] or "[]")
            except json.JSONDecodeError:
                steps = []
            budget = next((s.get("output") for s in reversed(steps) if s.get("name") == "budget"),
                          None) or {}
            usd = float(budget.get("spent_usd") or 0.0)
            total_usd += usd
            total_in += int(budget.get("input_tokens") or 0)
            total_out += int(budget.get("output_tokens") or 0)
            runs.append({
                "run_id": row["id"], "workflow": str(row["preset"])[len(RUN_PREFIX):],
                "status": row["status"], "started_at": row["started_at"],
                "spent_usd": round(usd, 4),
            })
        out: dict[str, Any] = {
            "runs": runs, "model_spend_usd": round(total_usd, 4),
            "input_tokens": total_in, "output_tokens": total_out,
        }
        from .database import list_sync_runs

        sync_runs = await list_sync_runs(
            db, owner_id=None if account.is_owner else account.id, limit=limit,
        )
        out["sync"] = {
            "runs": len(sync_runs),
            "pins_added": sum(int(r.get("pins_added") or 0) for r in sync_runs),
            "pins_removed": sum(int(r.get("pins_removed") or 0) for r in sync_runs),
            "embedded": sum(int(r.get("embedded") or 0) for r in sync_runs),
        }
        if not account.is_owner and lc.get("accounts") is not None:
            ent = await lc["accounts"].entitlement(account.id)
            out["entitlement"] = {
                "tier": account.tier, "credits": ent.get("credits"),
                "references_kept": ent.get("refs_kept"), "references_cap": ent.get("refs_cap"),
            }
        return out
    except SetwallError as exc:
        return _error_response(exc)
