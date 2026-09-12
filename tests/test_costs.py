"""The cost model: token prices by model prefix, image tokens, per-feature cost
estimates, the per-run budget guard, and the usage report."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from setwall import agents, costs
from setwall.costs import (
    Budget,
    BudgetExceededError,
    estimate_llm_usd,
    feature_cost_estimate_usd,
    image_tokens,
    price_list,
    token_price,
)
from setwall.database import init_db
from setwall.identity import _LOCAL_OWNER
from setwall.llm import LLMClient, make_credential


class TestPrices:
    def test_prefix_match_and_fallbacks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert token_price("claude-haiku-4-5-20251001").input_usd == 1.00
        assert token_price("gpt-5-mini").output_usd == 2.00
        assert token_price("gpt-5").input_usd == 1.25  # not the mini/nano rows
        assert token_price("some-new-model", "deepseek").input_usd == 1.32
        assert token_price("grok-4-0709").input_usd == 1.25  # retired slug, billed at 4.3
        assert token_price("claude-fable-5-1").cache_read_multiplier == 0.025
        assert token_price("llama-3", "custom").input_usd == 0.0
        monkeypatch.setenv("SETWALL_PLATFORM_LLM_USD_PER_MTOK", "2.0")
        assert token_price("auto", "platform") == costs.TokenPrice(2.0, 8.0)

    def test_estimates(self) -> None:
        # 1M in + 1M out on Haiku = $6; cache reads at a tenth
        assert estimate_llm_usd("claude-haiku-4-5", 1_000_000, 1_000_000) == 6.0
        cached = estimate_llm_usd("claude-haiku-4-5", 1_000_000, 0, cached_input_tokens=1_000_000)
        assert cached == 0.1
        assert image_tokens(512, 512) == 361 and image_tokens(1000, 1000) == 1_296
        assert image_tokens(4000, 4000) == image_tokens(1568, 1568) == 56 * 56
        assert image_tokens(1920, 1080) == image_tokens(1568, 882)
        assert costs.cohere_image_usd(512, 512) == pytest.approx(0.000629, abs=1e-6)
        assert costs.ELEVENLABS_SFX_USD == 0.01

    def test_feature_cost_estimates_and_the_price_list(self) -> None:
        assert 0.01 < feature_cost_estimate_usd("curation") < 0.05
        assert feature_cost_estimate_usd("moodboard_identity") < 0.05
        assert feature_cost_estimate_usd("plan_shots") == 0.0
        assert feature_cost_estimate_usd("index", images=1000) == pytest.approx(0.539, abs=0.001)
        assert feature_cost_estimate_usd("board_vision", pins=20) > 0.1
        with pytest.raises(Exception, match="Unknown feature"):
            feature_cost_estimate_usd("nope")
        pl = price_list()
        assert pl["credit_usd"] == 0.15 and "curation" in pl["feature_cost_estimate_usd"]
        assert pl["credits"]["plan_shots"] == 5
        assert pl["platform_run_credits"]["ui_operator"] == 5
        # a platform run's credits are worth at least its estimated model cost
        for wf, credits in pl["platform_run_credits"].items():
            assert credits * 0.15 >= pl["platform_run_cost_estimate_usd"][wf], wf
        assert all("verified" in v for v in pl["token_prices_per_mtok"].values())

    def test_platform_run_credits(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert costs.platform_run_credits("auto_edit") == 1
        assert costs.platform_run_credits("ui_operator") == 5
        assert costs.platform_run_credits("something_new") == 1
        monkeypatch.setenv("SETWALL_PLATFORM_LLM_CREDITS_PER_RUN", "2")
        assert costs.platform_run_credits("something_new") == 2
        assert costs.platform_run_credits("ui_operator") == 5


class TestBudget:
    def test_cap_ceiling_and_guard(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SETWALL_AGENT_BUDGET_USD", "0.50")
        monkeypatch.setenv("SETWALL_AGENT_BUDGET_MAX_USD", "2.00")
        assert Budget.for_run(None).cap_usd == 0.5
        assert Budget.for_run(5.0).cap_usd == 2.0  # the operator's ceiling wins
        assert Budget.for_run(0.1).cap_usd == 0.1
        monkeypatch.setenv("SETWALL_AGENT_BUDGET_USD_AUTEUR", "1.50")
        monkeypatch.setenv("SETWALL_AGENT_BUDGET_MAX_USD_AUTEUR", "6.00")
        assert Budget.for_run(None, tier="auteur").cap_usd == 1.5
        assert Budget.for_run(9.0, tier="auteur").cap_usd == 6.0
        assert Budget.for_run(9.0, tier="studio").cap_usd == 2.0  # generic ceiling
        tight = Budget.for_run(9.0, tier="auteur")
        tight.lower_to(0.15)
        tight.lower_to(0.30)  # never loosens
        assert tight.cap_usd == 0.15
        b = Budget(cap_usd=0.01)
        b.check()
        usd = b.charge("claude-opus-4-1", 500, 100, provider="anthropic", label="editor")
        assert usd == pytest.approx(0.015) and b.spent_usd == pytest.approx(0.015)
        assert b.remaining_usd == 0.0 and b.calls == 1
        with pytest.raises(BudgetExceededError, match=r"budget of \$0.01 reached"):
            b.check()
        assert b.describe()["input_tokens"] == 500 and b.log[0]["label"] == "editor"


def _client(turns_text: list[str]) -> LLMClient:
    n = {"i": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        text = turns_text[min(n["i"], len(turns_text) - 1)]
        n["i"] += 1
        return httpx.Response(200, json={
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 400_000, "completion_tokens": 50_000},
        })

    return LLMClient(make_credential("openai", "k"), transport=httpx.MockTransport(handler))


class TestRunBudget:
    @pytest.mark.asyncio
    async def test_run_stops_at_the_cap_and_reports_spend(self, tmp_path: Any) -> None:
        db = await init_db(str(tmp_path / "b.sqlite"))
        try:
            async def flow(ctx: agents.RunContext) -> dict[str, Any]:
                await ctx.run_agent("one", [], system="a")   # $0.50 + $0.50 = $1.00 on gpt-5
                await ctx.run_agent("two", [], system="b")   # cap reached before this one
                return {}

            agents.register(agents.WorkflowDef("t_budget", "test", flow))
            client = _client(["ok"])
            params = {"budget_usd": 1.0}
            run_id = await agents.create_run(db, _LOCAL_OWNER, "t_budget", params, client=client)
            result = await agents.execute_run(db, _LOCAL_OWNER, run_id, "t_budget", params,
                                              client=client)
            assert result["status"] == "failed" and "budget of $1.00 reached" in result["error"]
            info = await agents.describe_run(db, run_id, _LOCAL_OWNER)
            model_steps = [s for s in info["steps"] if s["name"] == "model"]
            assert len(model_steps) == 1 and model_steps[0]["output"]["usd"] == pytest.approx(1.0)
            budget = next(s for s in info["steps"] if s["name"] == "budget")
            assert budget["output"]["calls"] == 1 and budget["output"]["spent_usd"] == 1.0

            # a cheaper run finishes and carries its spend into the result + usage_report
            async def cheap(ctx: agents.RunContext) -> dict[str, Any]:
                await ctx.run_agent("one", [], system="a")
                return {"ok": True}

            agents.register(agents.WorkflowDef("t_cheap", "test", cheap))
            params = {"budget_usd": 5.0}
            run_id = await agents.create_run(db, _LOCAL_OWNER, "t_cheap", params, client=client)
            result = await agents.execute_run(db, _LOCAL_OWNER, run_id, "t_cheap", params,
                                              client=client)
            assert result["status"] == "success" and result["model_spend"]["spent_usd"] == 1.0

            ctx = MagicMock()
            ctx.request_context.lifespan_context = {"db": db, "accounts": None, "browser": None}
            ctx.request_context.request = None
            report = await costs.usage_report(ctx=ctx)
            assert report["model_spend_usd"] == pytest.approx(2.0)
            assert report["input_tokens"] == 800_000 and len(report["runs"]) == 2
            assert json.dumps(await costs.price_list_tool(ctx=ctx))
        finally:
            await db.close()


class TestRunProfiles:
    def test_profiles_sum_the_growing_context(self) -> None:
        from setwall.costs import RUN_PROFILES, estimate_run_usd

        op = RUN_PROFILES["ui_operator"]
        assert op.input_tokens == sum(2_000 + 1_200 * i for i in range(20))
        opus = estimate_run_usd("ui_operator", "claude-opus-5")
        haiku = estimate_run_usd("ui_operator", "claude-haiku-4-5")
        assert opus["usd"] == pytest.approx(5 * haiku["usd"]) and opus["credits_at_list"] > 2
        uncached = estimate_run_usd("ui_operator", "claude-opus-5", cached=False)
        assert uncached["usd"] > opus["usd"] * 2  # the prefix cache is the cost lever
        per_marker = estimate_run_usd("sound_design_pass", "claude-haiku-4-5", units=8)
        assert per_marker["input_tokens"] == 8 * RUN_PROFILES["sound_design_pass"].input_tokens
        with pytest.raises(Exception, match="No run profile"):
            estimate_run_usd("nope", "x")
        assert "typical_run_usd" in price_list()
