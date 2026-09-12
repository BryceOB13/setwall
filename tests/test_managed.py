"""Tests for the managed default — the one bounded exception to bring-your-own-key.

The position is "we never sell you the render", and the managed allowance is
the closest the product ever comes to doing so: a few first renders on the
operator's key, recovered in credits. Every test here guards one way that
could quietly become selling generation — a stored key losing to the
allowance, an unpriced model slipping onto the operator's key, a rounding that
subsidises, a receipt whose zero stands alone and looks free, or a summary
that reads "Setwall charged N credits for this render".

Every profile is a real row from ``providers.toml``: ``fal/seedance_2_5_ref2v``
(per-second, priced, a duration range that clamps short asks UP),
``fal/hailuo_minimax`` and ``fal/wan_i2v`` (priced, fixed 5s), ``fal/veo3_i2v``
(priced but over the ceiling) and ``fal/vidu_q2_ref2v`` (unpriced). Variants
are made with ``dataclasses.replace`` so a synthetic price never masquerades as
a real one.
"""

from __future__ import annotations

import logging
import re
from dataclasses import replace
from typing import Any

import pytest

from setwall.billing import CATALOG
from setwall.exceptions import GenerationError, SetwallError
from setwall.generation.capabilities import GenParams
from setwall.generation.job import GenerationJob, JobState
from setwall.generation.negotiate import negotiate_duration
from setwall.generation.registry import ModelProfile, get_registry
from setwall.identity import LOCAL_OWNER_EMAIL, Account
from setwall.managed import (
    DEFAULT_POLICY,
    KEY_SOURCE,
    LEDGER_KIND_PREFIX,
    MANAGED_KEY_BASIS,
    MANAGED_RENDERS_ENV,
    REFUND_KIND_PREFIX,
    ROUTE_BYO,
    ROUTE_MANAGED,
    ROUTE_REFUSED,
    USD_PER_CREDIT,
    ManagedDecision,
    active_policy,
    count_managed_renders,
    eligible_by_rate,
    is_priced,
    managed_eligible,
    managed_receipt_line,
    price_in_credits,
    stamp_receipt,
)
from setwall.receipt import SETWALL_CHARGE_USD, generation_receipt, render_receipt_text

SEEDANCE = "fal/seedance_2_5_ref2v"
HAILUO = "fal/hailuo_minimax"
WAN = "fal/wan_i2v"
VEO3 = "fal/veo3_i2v"
UNPRICED = "fal/vidu_q2_ref2v"

_FORBIDDEN = re.compile(r"\bfree\b|call[ _]sheet", re.IGNORECASE)


# ── helpers ──────────────────────────────────────────────────────────────


def _profile(key: str) -> ModelProfile:
    return get_registry().get(key)


def _keyless() -> Account:
    """A token account with no provider key at all — the managed path's user."""
    return Account(id="acct_new", email="first@example.com", tier="free")


def _byo(provider: str = "fal") -> Account:
    return Account(
        id="acct_hosted",
        email="director@example.com",
        tier="studio",
        provider_keys={provider: "sk-caller-key"},
    )


def _owner(**keys: str) -> Account:
    return Account(
        id="local-owner", email=LOCAL_OWNER_EMAIL, tier="auteur", provider_keys=dict(keys)
    )


def _job(model: str = SEEDANCE, duration_s: float | None = 5.0, **kw: Any) -> GenerationJob:
    defaults: dict[str, Any] = {
        "request_id": "req_managed_1",
        "state": JobState.SUCCEEDED,
        "model_key": model,
        "duration_s": duration_s,
    }
    return GenerationJob(**{**defaults, **kw})


def _strings(value: Any) -> list[str]:
    """Every string reachable inside a nested dict/list/tuple, for word audits."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _strings(v)]
    return []


def _managed(profile_key: str = SEEDANCE, **kw: Any) -> ManagedDecision:
    decision = managed_eligible(_keyless(), _profile(profile_key), DEFAULT_POLICY, **kw)
    assert decision.route == ROUTE_MANAGED, decision.reason
    return decision


class _Ledger:
    """The store double for ``count_managed_renders``: one PostgREST read.

    ``honour_kind_filter=False`` models a store that ignores the ``like``
    clause and returns every row for the account, which is exactly when the
    function's own prefix check has to hold the line.
    """

    def __init__(self, rows: list[dict[str, str]], *, honour_kind_filter: bool = True) -> None:
        self.rows = rows
        self.honour = honour_kind_filter
        self.calls: list[tuple[str, dict[str, str]]] = []

    async def _get(self, table: str, params: dict[str, str]) -> list[dict[str, Any]]:
        self.calls.append((table, params))
        assert table == "usage_events"
        account = params["account_id"].removeprefix("eq.")
        prefix = params["kind"].removeprefix("like.").rstrip("*")
        out = []
        for row in self.rows:
            if row["account_id"] != account:
                continue
            if self.honour and not row["kind"].startswith(prefix):
                continue
            out.append({"kind": row["kind"]})
        return out


# ── the credit's dollar value ────────────────────────────────────────────


def test_usd_per_credit_is_read_off_the_catalog_not_retyped():
    spec = CATALOG["setwall_credits_100"]
    assert pytest.approx(spec["amount"] / 100 / spec["credits"]) == USD_PER_CREDIT
    assert pytest.approx(0.15) == USD_PER_CREDIT
    assert DEFAULT_POLICY.usd_per_credit == USD_PER_CREDIT


# ── key precedence: the user's own key always wins ───────────────────────


def test_stored_key_resolves_to_byo_even_when_otherwise_eligible():
    """Seedance is on the list, the allowance is untouched — and none of that matters."""
    decision = managed_eligible(_byo("fal"), _profile(SEEDANCE), DEFAULT_POLICY, renders_used=0)
    assert decision.route == ROUTE_BYO
    assert decision.managed is False
    assert decision.credits is None
    assert decision.provider_estimate_usd is None
    assert "stored on this account" in decision.reason
    assert "takes precedence" in decision.reason


def test_owner_resolves_to_byo():
    decision = managed_eligible(_owner(), _profile(SEEDANCE), DEFAULT_POLICY)
    assert decision.route == ROUTE_BYO
    assert decision.credits is None
    assert "owner" in decision.reason.lower()


def test_owner_with_a_stored_key_is_told_the_stored_key_pays():
    """The pipeline prefers a stored key for everyone; the env is only the fallback."""
    decision = managed_eligible(_owner(fal="sk-own"), _profile(SEEDANCE), DEFAULT_POLICY)
    assert decision.route == ROUTE_BYO
    assert "stored on this account" in decision.reason
    assert "process environment" not in decision.reason


def test_a_key_for_another_provider_does_not_pay_for_this_one():
    """A runway key cannot fund a fal render, so the fal render is managed."""
    decision = managed_eligible(_byo("runway"), _profile(SEEDANCE), DEFAULT_POLICY)
    assert decision.route == ROUTE_MANAGED
    assert decision.provider == "fal"
    assert "No fal key" in decision.reason


def test_spent_allowance_does_not_override_a_stored_key():
    decision = managed_eligible(_byo("fal"), _profile(SEEDANCE), DEFAULT_POLICY, renders_used=99)
    assert decision.route == ROUTE_BYO


# ── unpriced profiles are refused, by name ───────────────────────────────


def test_unpriced_profile_is_refused_and_the_refusal_names_it():
    profile = _profile(UNPRICED)
    assert not is_priced(profile)
    decision = managed_eligible(_keyless(), profile, DEFAULT_POLICY)
    assert decision.route == ROUTE_REFUSED
    assert decision.refused
    assert UNPRICED in decision.reason
    assert "store_provider_key('fal'" in decision.reason


def test_unpriced_profile_written_onto_the_list_is_still_refused():
    """The explicit list is a review surface, not a bypass of the price check."""
    widened = replace(DEFAULT_POLICY, eligible_profiles=frozenset({UNPRICED}))
    decision = managed_eligible(_keyless(), _profile(UNPRICED), widened)
    assert decision.route == ROUTE_REFUSED
    assert UNPRICED in decision.reason
    assert "no published price" in decision.reason
    assert "an unpriced render is not put on the operator's key" in decision.reason


def test_price_in_credits_refuses_to_invent_a_number_for_an_unpriced_profile():
    with pytest.raises(SetwallError, match=re.escape(UNPRICED)):
        price_in_credits(_profile(UNPRICED), 5.0)


def test_price_in_credits_refuses_a_per_second_rate_with_no_duration():
    with pytest.raises(SetwallError, match="no duration"):
        price_in_credits(_profile(SEEDANCE), None)


def test_eligible_by_rate_never_admits_an_unpriced_profile():
    registry = get_registry()
    wide_open = replace(
        DEFAULT_POLICY,
        ceiling_usd=10_000.0,
        max_duration_s=1_000.0,
        operator_providers=frozenset(p.provider for p in registry.all()),
    )
    admitted = eligible_by_rate(registry, wide_open)
    assert admitted, "a wide-open policy should admit every priced profile"
    for key in admitted:
        assert is_priced(registry.get(key)), key
    assert UNPRICED not in admitted


# ── the allowance exhausts, then refuses ─────────────────────────────────


def test_allowance_exhausts_and_then_refuses():
    cap = DEFAULT_POLICY.renders_per_account
    for used in range(cap):
        decision = _managed(renders_used=used)
        assert decision.ordinal == used + 1
        assert f"{used + 1} of {cap}" in decision.reason
    spent = managed_eligible(_keyless(), _profile(SEEDANCE), DEFAULT_POLICY, renders_used=cap)
    assert spent.route == ROUTE_REFUSED
    assert spent.credits is None
    assert "spent" in spent.reason
    assert f"{cap} of {cap}" in spent.reason
    assert "store_provider_key('fal'" in spent.reason
    over = managed_eligible(_keyless(), _profile(SEEDANCE), DEFAULT_POLICY, renders_used=cap + 5)
    assert over.route == ROUTE_REFUSED


def test_zero_allowance_policy_refuses_the_first_render():
    """Off means off: the refusal names the way out (store a key) and never
    counts an allowance ("0 of 0 used", "not covered") this deployment does
    not run. Same words for a covered model, an unpriced one and a dear one."""
    none = replace(DEFAULT_POLICY, renders_per_account=0)
    reasons = set()
    for key in (SEEDANCE, UNPRICED, VEO3):
        decision = managed_eligible(_keyless(), _profile(key), none)
        assert decision.route == ROUTE_REFUSED
        assert decision.credits is None
        assert decision.renders_allowed == 0
        assert "store_provider_key('fal'" in decision.reason
        assert "runs no renders on the operator's key" in decision.reason
        assert not re.search(r"\d", decision.reason), decision.reason
        assert "covered" not in decision.reason.lower()
        assert "spent" not in decision.reason.lower()
        reasons.add(decision.reason)
    assert len(reasons) == 1
    # A stored key still wins before the switch is even consulted.
    assert managed_eligible(_byo("fal"), _profile(SEEDANCE), none).route == ROUTE_BYO
    assert managed_eligible(_owner(), _profile(SEEDANCE), none).route == ROUTE_BYO


# ── the switch ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, 0),
        ("", 0),
        ("   ", 0),
        ("0", 0),
        ("3", 3),
        (" 2 ", 2),
        ("12", 12),
        ("junk", 0),
        ("-1", 0),
        ("1.5", 0),
    ],
)
def test_active_policy_reads_the_cap_from_the_environment(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(MANAGED_RENDERS_ENV, raising=False)
    else:
        monkeypatch.setenv(MANAGED_RENDERS_ENV, raw)
    policy = active_policy()
    assert policy.renders_per_account == expected
    # The switch sets how many, never what: every other field is the default's.
    assert replace(policy, renders_per_account=DEFAULT_POLICY.renders_per_account) == DEFAULT_POLICY


def test_active_policy_is_off_by_default_and_leaves_the_default_policy_alone(monkeypatch):
    monkeypatch.delenv(MANAGED_RENDERS_ENV, raising=False)
    assert active_policy().renders_per_account == 0
    assert DEFAULT_POLICY.renders_per_account > 0, "the shape keeps its cap; only the switch is off"
    monkeypatch.setenv(MANAGED_RENDERS_ENV, "7")
    assert active_policy().renders_per_account == 7
    assert DEFAULT_POLICY.renders_per_account != 7, "reading the switch must not mutate the default"


@pytest.mark.parametrize("raw", ["junk", "-1", "1.5", "three"])
def test_active_policy_warns_on_a_value_it_cannot_read(monkeypatch, caplog, raw):
    monkeypatch.setenv(MANAGED_RENDERS_ENV, raw)
    with caplog.at_level(logging.WARNING, logger="setwall.managed"):
        assert active_policy().renders_per_account == 0
    messages = [record.getMessage() for record in caplog.records]
    assert any(MANAGED_RENDERS_ENV in m and raw in m for m in messages), messages


@pytest.mark.parametrize("raw", [None, "", "0", "3"])
def test_active_policy_is_quiet_when_the_value_is_deliberate(monkeypatch, caplog, raw):
    if raw is None:
        monkeypatch.delenv(MANAGED_RENDERS_ENV, raising=False)
    else:
        monkeypatch.setenv(MANAGED_RENDERS_ENV, raw)
    with caplog.at_level(logging.WARNING, logger="setwall.managed"):
        active_policy()
    assert not caplog.records


def test_active_policy_off_refuses_every_profile_and_names_the_key(monkeypatch):
    """The hosted default, end to end through the decision: no render rides the
    operator's key, and every refusal tells the account to store its own."""
    monkeypatch.delenv(MANAGED_RENDERS_ENV, raising=False)
    off = active_policy()
    for key in (*sorted(DEFAULT_POLICY.eligible_profiles), UNPRICED, VEO3):
        for duration in (None, 3.0, 8.0):
            decision = managed_eligible(_keyless(), _profile(key), off, duration_s=duration)
            assert decision.route == ROUTE_REFUSED, (key, duration, decision.reason)
            assert "store_provider_key('fal'" in decision.reason
            assert "of 0" not in decision.reason


async def test_count_managed_renders_counts_attempts_and_ignores_refunds():
    """A refunded failure keeps its place in the count: the cap bounds exposure."""
    rows = [
        {"account_id": "acct_new", "kind": f"{LEDGER_KIND_PREFIX}:{SEEDANCE}"},
        {"account_id": "acct_new", "kind": f"{REFUND_KIND_PREFIX}:{SEEDANCE}"},
        {"account_id": "acct_new", "kind": f"{LEDGER_KIND_PREFIX}:{WAN}"},
        {"account_id": "acct_new", "kind": "curation"},
        {"account_id": "acct_other", "kind": f"{LEDGER_KIND_PREFIX}:{SEEDANCE}"},
    ]
    store = _Ledger(rows)
    assert await count_managed_renders(store, "acct_new") == 2
    table, params = store.calls[0]
    assert table == "usage_events"
    assert params["account_id"] == "eq.acct_new"
    assert params["kind"] == f"like.{LEDGER_KIND_PREFIX}:*"


async def test_count_managed_renders_filters_locally_even_if_the_store_does_not():
    rows = [
        {"account_id": "acct_new", "kind": f"{LEDGER_KIND_PREFIX}:{SEEDANCE}"},
        {"account_id": "acct_new", "kind": f"{REFUND_KIND_PREFIX}:{SEEDANCE}"},
        {"account_id": "acct_new", "kind": "shot_plan"},
    ]
    assert await count_managed_renders(_Ledger(rows, honour_kind_filter=False), "acct_new") == 1


async def test_count_managed_renders_is_zero_for_a_fresh_account():
    assert await count_managed_renders(_Ledger([]), "acct_new") == 0


# ── rounding: up, never down, never over ─────────────────────────────────


def test_price_in_credits_rounds_up_where_nearest_would_round_down():
    """Seedance at 5s is $0.485 = 3.23 credits. Nearest says 3; Setwall pays 3.5 cents."""
    seedance = _profile(SEEDANCE)
    assert seedance.estimate_cost_usd(5.0) == pytest.approx(0.485)
    assert round(0.485 / USD_PER_CREDIT) == 3
    assert price_in_credits(seedance, 5.0) == 4


def test_price_in_credits_floors_sub_credit_renders_at_one():
    """$0.05 is a third of a credit; nearest and banker's rounding both say 0."""
    assert _profile(HAILUO).estimate_cost_usd(5.0) == pytest.approx(0.05)
    assert price_in_credits(_profile(HAILUO), 5.0) == 1
    assert _profile(WAN).estimate_cost_usd(5.0) == pytest.approx(0.075)
    assert price_in_credits(_profile(WAN), 5.0) == 1


def test_price_in_credits_does_not_over_round_an_exact_multiple():
    """0.45 / 0.15 is 3.0000000000000004 in binary float; a float ceiling says 4."""
    exact = replace(_profile(SEEDANCE), cost_per_second_usd=None, cost_per_call_usd=0.45)
    assert price_in_credits(exact, None) == 3


def test_price_in_credits_follows_the_policy_rate():
    cheaper_credit = replace(DEFAULT_POLICY, usd_per_credit=0.10)
    assert price_in_credits(_profile(SEEDANCE), 5.0, cheaper_credit) == 5  # 4.85 -> 5


@pytest.mark.parametrize("key", sorted(DEFAULT_POLICY.eligible_profiles))
def test_charged_never_falls_below_the_estimate_and_rounding_is_under_one_credit(key):
    decision = _managed(key)
    assert decision.credits is not None
    assert decision.charged_usd is not None
    assert decision.provider_estimate_usd is not None
    assert decision.charged_usd >= decision.provider_estimate_usd
    assert decision.rounding_usd is not None
    assert 0 <= decision.rounding_usd < USD_PER_CREDIT
    assert decision.charged_usd == pytest.approx(decision.credits * USD_PER_CREDIT)


def test_policy_refuses_a_zero_credit_floor_and_a_negative_allowance():
    with pytest.raises(ValueError, match="minimum_credits"):
        replace(DEFAULT_POLICY, minimum_credits=0)
    with pytest.raises(ValueError, match="renders_per_account"):
        replace(DEFAULT_POLICY, renders_per_account=-1)
    with pytest.raises(ValueError, match="usd_per_credit"):
        replace(DEFAULT_POLICY, usd_per_credit=0.0)


# ── eligible_by_rate against the real registry ───────────────────────────


def test_default_list_equals_what_the_real_rates_say():
    """A price change in providers.toml fails here instead of silently moving a model."""
    assert eligible_by_rate(get_registry(), DEFAULT_POLICY) == DEFAULT_POLICY.eligible_profiles


def test_eligible_by_rate_returns_only_priced_profiles_under_the_ceiling():
    registry = get_registry()
    admitted = eligible_by_rate(registry, DEFAULT_POLICY)
    assert admitted
    for key in admitted:
        profile = registry.get(key)
        assert is_priced(profile), key
        assert profile.provider in DEFAULT_POLICY.operator_providers, key
        decision = _managed(key)
        assert decision.provider_estimate_usd is not None
        assert decision.provider_estimate_usd <= DEFAULT_POLICY.ceiling_usd


def test_veo3_is_priced_but_over_the_ceiling_at_its_shortest_option():
    veo3 = _profile(VEO3)
    assert is_priced(veo3)
    assert min(veo3.durations) == 4.0
    assert veo3.estimate_cost_usd(4.0) == pytest.approx(0.80)
    assert VEO3 not in eligible_by_rate(get_registry(), DEFAULT_POLICY)
    raised = replace(DEFAULT_POLICY, ceiling_usd=1.0)
    assert VEO3 in eligible_by_rate(get_registry(), raised)


def test_eligible_by_rate_only_admits_providers_the_operator_holds_a_key_for():
    runway_only = replace(DEFAULT_POLICY, operator_providers=frozenset({"runway"}))
    admitted = eligible_by_rate(get_registry(), runway_only)
    assert all(get_registry().get(k).provider == "runway" for k in admitted)
    assert SEEDANCE not in admitted


def test_a_profile_off_the_operators_providers_is_refused_even_if_listed():
    runway_only = replace(DEFAULT_POLICY, operator_providers=frozenset({"runway"}))
    decision = managed_eligible(_keyless(), _profile(SEEDANCE), runway_only)
    assert decision.route == ROUTE_REFUSED
    assert "operator holds no fal key" in decision.reason


# ── duration: pinned when unstated, negotiated when stated ───────────────


def test_unstated_duration_is_pinned_to_the_cap_and_said_so():
    seedance = _managed(SEEDANCE)
    assert seedance.duration_s == DEFAULT_POLICY.max_duration_s
    assert seedance.duration_pinned is True
    assert seedance.duration_requested is None
    assert "pinned to 5s" in seedance.reason
    hailuo = _managed(HAILUO)
    assert hailuo.duration_s == 5.0
    assert hailuo.duration_pinned is True


def test_stated_duration_is_priced_at_the_value_the_model_will_run():
    """Seedance accepts 4-30s. A 3s ask runs as 4s and must be charged as 4s.

    Pricing the raw 3s would be $0.291 = 2 credits for a render whose receipt
    prices $0.388 — a subsidy, and two figures on one receipt.
    """
    seedance = _profile(SEEDANCE)
    decision = _managed(SEEDANCE, duration_s=3.0)
    assert decision.duration_s == 4.0
    assert decision.duration_requested == 3.0
    assert decision.duration_substituted is True
    assert decision.duration_pinned is False
    assert decision.provider_estimate_usd == pytest.approx(seedance.estimate_cost_usd(4.0))
    assert decision.credits == 3
    assert "runs 3s as 4s" in decision.reason


def test_stated_legal_duration_is_priced_as_stated():
    decision = _managed(SEEDANCE, duration_s=4.5)
    assert decision.duration_s == 4.5
    assert decision.duration_substituted is False
    assert decision.credits == 3  # 0.4365 / 0.15 = 2.91 -> 3


def test_duration_over_the_cap_is_refused():
    decision = managed_eligible(_keyless(), _profile(SEEDANCE), DEFAULT_POLICY, duration_s=8.0)
    assert decision.route == ROUTE_REFUSED
    assert "capped at 5s" in decision.reason
    assert "8s was asked for" in decision.reason


def test_duration_the_model_rounds_over_the_cap_is_refused_and_explained():
    """veo3 offers 4/6/8s; a 5.5s ask becomes 6s, which is over a 5s cap."""
    veo3_listed = replace(DEFAULT_POLICY, eligible_profiles=frozenset({VEO3}), ceiling_usd=5.0)
    decision = managed_eligible(_keyless(), _profile(VEO3), veo3_listed, duration_s=5.5)
    assert decision.route == ROUTE_REFUSED
    assert "runs as 6s" in decision.reason


def test_non_positive_duration_raises_rather_than_refuses():
    """Storing a key is not the fix for a negative duration, so it is not a refusal."""
    with pytest.raises(GenerationError):
        managed_eligible(_keyless(), _profile(SEEDANCE), DEFAULT_POLICY, duration_s=-1.0)


@pytest.mark.parametrize("key", sorted(DEFAULT_POLICY.eligible_profiles))
def test_managed_duration_survives_the_pipelines_own_negotiation_unchanged(key):
    """What was priced is what the wire carries: resolve_params must not move it."""
    decision = _managed(key)
    assert decision.duration_s is not None
    negotiated = negotiate_duration(_profile(key), GenParams(duration_s=decision.duration_s))
    assert negotiated.value == decision.duration_s
    assert negotiated.substituted is False


def test_a_model_whose_shortest_option_exceeds_the_cap_is_refused():
    tight = replace(DEFAULT_POLICY, eligible_profiles=frozenset({VEO3}), max_duration_s=3.0)
    decision = managed_eligible(_keyless(), _profile(VEO3), tight)
    assert decision.route == ROUTE_REFUSED
    assert "cannot be priced within the 3s managed cap" in decision.reason


def test_estimate_over_the_ceiling_is_refused_with_both_figures():
    tight = replace(DEFAULT_POLICY, ceiling_usd=0.10)
    decision = managed_eligible(_keyless(), _profile(SEEDANCE), tight)
    assert decision.route == ROUTE_REFUSED
    assert "$0.4850" in decision.reason
    assert "$0.10 ceiling" in decision.reason


# ── ledger kinds ─────────────────────────────────────────────────────────


def test_ledger_kinds_follow_the_repo_convention_and_refunds_do_not_match_the_spend_prefix():
    decision = _managed(SEEDANCE)
    assert decision.ledger_kind == f"managed_render:{SEEDANCE}"
    assert decision.refund_kind == f"refund:managed_render:{SEEDANCE}"
    assert not decision.refund_kind.startswith(f"{LEDGER_KIND_PREFIX}:")


# ── the receipt line ─────────────────────────────────────────────────────


def test_receipt_line_states_at_cost_and_that_a_key_removes_charge_and_cap():
    line = managed_receipt_line(_managed(SEEDANCE))
    assert line.startswith("MANAGED RENDER 1 OF 3.")
    assert "not yours" in line
    assert "4 credits ($0.60)" in line
    assert "$0.4850" in line
    assert "rounded up" in line and "never down" in line
    assert "$0.1150 of rounding" in line
    assert "priced at cost" in line
    assert "takes no margin" in line
    assert "not a sale of the render" in line
    assert "store_provider_key('fal', ...)" in line
    assert "both the credit charge and the cap go away" in line


def test_receipt_line_never_calls_the_render_free():
    for key in sorted(DEFAULT_POLICY.eligible_profiles):
        line = managed_receipt_line(_managed(key))
        assert not _FORBIDDEN.search(line), line


def test_receipt_line_mentions_a_pinned_or_substituted_duration():
    assert "pinned to 5s" in managed_receipt_line(_managed(SEEDANCE))
    assert "runs 3s as 4s" in managed_receipt_line(_managed(SEEDANCE, duration_s=3.0))


def test_receipt_line_refuses_non_managed_decisions():
    with pytest.raises(ValueError, match="byo"):
        managed_receipt_line(managed_eligible(_byo(), _profile(SEEDANCE), DEFAULT_POLICY))
    with pytest.raises(ValueError, match="refused"):
        managed_receipt_line(managed_eligible(_keyless(), _profile(UNPRICED), DEFAULT_POLICY))


# ── stamping the receipt ─────────────────────────────────────────────────


def _stamped(decision: ManagedDecision | None = None, **kw: Any) -> dict[str, Any]:
    decision = decision or _managed(SEEDANCE)
    receipt = generation_receipt(
        profile=_profile(decision.profile_key),
        account=_keyless(),
        references_sent=6,
        job=_job(decision.profile_key, duration_s=decision.duration_s),
    )
    return stamp_receipt(receipt, decision, **kw)


def test_stamp_keeps_setwall_charge_at_zero_and_records_credits_on_a_separate_line():
    receipt = _stamped()
    charge = receipt["setwall_charge"]
    assert charge["amount_usd"] == SETWALL_CHARGE_USD == 0.0
    assert charge["stated"].startswith("$0.00")
    assert "no margin" in charge["stated"]
    assert "4 credits ($0.60)" in charge["stated"]  # the zero never stands alone
    assert charge["reason"].startswith("MANAGED RENDER 1 OF 3.")
    assert charge["basis"] == "managed_at_cost"

    managed = receipt["managed_charge"]
    assert managed["credits"] == 4
    assert managed["net_credits"] == 4
    assert managed["refunded"] is False
    assert managed["amount_usd"] == pytest.approx(0.60)
    assert managed["usd_per_credit"] == USD_PER_CREDIT
    assert managed["ledger_kind"] == f"managed_render:{SEEDANCE}"
    assert "at cost" in managed["stated"] and "no margin" in managed["stated"]


def test_stamp_derives_credits_from_the_receipts_own_provider_cost_line():
    """Two figures, one source: the reader can check the rounding by hand."""
    receipt = _stamped()
    cost = receipt["provider_cost"]
    assert cost["basis"] == "rate_card_estimate"  # untouched
    assert cost["amount_usd"] == pytest.approx(0.485)
    assert receipt["managed_charge"]["provider_estimate_usd"] == cost["amount_usd"]
    assert receipt["managed_charge"]["rounding_usd"] == pytest.approx(0.60 - 0.485)


def test_stamp_names_the_operators_key_as_a_fourth_key_source():
    receipt = _stamped()
    paid = receipt["paid_by"]
    assert paid["key_source"] == KEY_SOURCE
    assert paid["key_source"] not in {"caller_stored_key", "operator_env_key", "none_on_file"}
    assert paid["byo_key"] is False
    assert paid["provider"] == "fal"
    assert "managed render 1 of 3" in paid["stated"]
    assert "recovered from this account as 4 credits at cost" in paid["detail"]
    assert paid["basis"] == MANAGED_KEY_BASIS
    assert paid["account_id"] == "acct_new"
    assert paid["is_owner"] is False
    assert "refuses this before any upload" not in paid["detail"]


def test_stamp_summary_leads_with_the_zero_and_does_not_say_setwall_charged_credits():
    summary = _stamped()["summary"]
    assert summary.startswith("This server charged $0.00 for this render")
    assert "no margin" in summary
    assert "recovered as 4 credits ($0.60) at cost" in summary
    assert "charged 4 credits" not in summary
    assert "Store your own fal key" in summary


def test_stamped_receipt_renders_the_zero_then_the_managed_line_beneath_it():
    receipt = _stamped()
    text = render_receipt_text(receipt)
    lines = text.splitlines()
    charged = next(i for i, line in enumerate(lines) if line.startswith("SETWALL CHARGED"))
    assert "$0.00" in lines[charged]
    assert "4 credits ($0.60)" in text
    assert "MANAGED RENDER 1 OF 3." in text
    assert "MANAGED RENDER" in "".join(lines[charged + 1 : charged + 4])
    assert "The operator's fal key (managed render 1 of 3)" in text
    assert "$0.4850 (estimated, not invoiced)" in text
    assert not _FORBIDDEN.search(text), text


def test_stamp_carries_the_decision_for_the_tool_response():
    receipt = _stamped()
    block = receipt["managed"]
    assert block["route"] == ROUTE_MANAGED
    assert block["credits"] == 4
    assert block["duration_s"] == 5.0
    assert block["duration_pinned"] is True
    assert block["line"].startswith("MANAGED RENDER")
    assert block["refunded"] is False


def test_stamp_leaves_byo_and_refused_receipts_untouched():
    byo_receipt = generation_receipt(
        profile=_profile(SEEDANCE), account=_byo(), references_sent=6, job=_job()
    )
    before = {k: (dict(v) if isinstance(v, dict) else v) for k, v in byo_receipt.items()}
    byo_decision = managed_eligible(_byo(), _profile(SEEDANCE), DEFAULT_POLICY)
    assert stamp_receipt(byo_receipt, byo_decision) == before
    assert "managed_charge" not in byo_receipt
    refused = managed_eligible(_keyless(), _profile(UNPRICED), DEFAULT_POLICY)
    assert stamp_receipt(byo_receipt, refused) == before


def test_stamp_refunded_says_the_credits_came_back():
    decision = _managed(SEEDANCE)
    receipt = generation_receipt(
        profile=_profile(SEEDANCE),
        account=_keyless(),
        references_sent=6,
        job=_job(state=JobState.FAILED, error="provider returned no output"),
    )
    stamp_receipt(receipt, decision, refunded=True)
    charge = receipt["setwall_charge"]
    assert charge["amount_usd"] == 0.0
    assert "refunded" in charge["stated"]
    assert "no credits were kept" in charge["stated"]
    managed = receipt["managed_charge"]
    assert managed["refunded"] is True
    assert managed["net_credits"] == 0
    assert managed["amount_usd"] == 0.0
    assert managed["refund_kind"] == f"refund:managed_render:{SEEDANCE}"
    assert "refunded to this account" in receipt["paid_by"]["detail"]
    assert "then refunded" in receipt["summary"]
    assert receipt["managed"]["refunded"] is True
    assert receipt["job"]["note"]  # the stock billed-refusal note still stands


# ── the words that must never appear ─────────────────────────────────────


def test_no_string_the_module_emits_says_free_or_call_sheet():
    """'Free' would describe a managed render as costless; call sheets are not ours."""
    emitted: list[str] = [MANAGED_KEY_BASIS, LEDGER_KIND_PREFIX, REFUND_KIND_PREFIX, KEY_SOURCE]
    accounts = [_keyless(), _byo("fal"), _byo("runway"), _owner(), _owner(fal="k")]
    profiles = [SEEDANCE, HAILUO, WAN, VEO3, UNPRICED]
    for account in accounts:
        for key in profiles:
            for used in (0, DEFAULT_POLICY.renders_per_account):
                for duration in (None, 3.0, 8.0):
                    decision = managed_eligible(
                        account, _profile(key), DEFAULT_POLICY,
                        duration_s=duration, renders_used=used,
                    )
                    emitted.extend(_strings(decision.describe()))
                    if decision.managed:
                        emitted.append(managed_receipt_line(decision))
                        emitted.extend(_strings(_stamped(decision)))
                        emitted.extend(_strings(_stamped(decision, refunded=True)))
                        emitted.append(render_receipt_text(_stamped(decision)))
    tight = replace(DEFAULT_POLICY, ceiling_usd=0.10, operator_providers=frozenset({"runway"}))
    emitted.append(managed_eligible(_keyless(), _profile(SEEDANCE), tight).reason)
    off = replace(DEFAULT_POLICY, renders_per_account=0)
    for key in profiles:
        emitted.append(managed_eligible(_keyless(), _profile(key), off).reason)
    for exc_case in ((UNPRICED, 5.0), (SEEDANCE, None)):
        with pytest.raises(SetwallError) as info:
            price_in_credits(_profile(exc_case[0]), exc_case[1])
        emitted.append(str(info.value))
    assert emitted
    offenders = [s for s in emitted if _FORBIDDEN.search(s)]
    assert not offenders, offenders
