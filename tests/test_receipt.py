"""Tests for the generation receipt — the auditable form of "we never sell the render".

Every profile used here is a real row from ``providers.toml``, chosen because the
registry already contains the two cases the receipt has to keep apart:
``fal/seedance_2_5_ref2v`` carries a published per-second rate and a fallback
chain, and its first fallback ``fal/vidu_q2_ref2v`` carries no price at all. A
reroute between them is therefore also a reroute from priced to unpriced, which
is exactly where a receipt would be tempted to invent a number.
"""

from __future__ import annotations

import pytest

from setwall.generation.job import GenerationJob, JobState
from setwall.generation.narrowing import NarrowingReport, RoutingReport
from setwall.generation.registry import get_registry
from setwall.identity import LOCAL_OWNER_EMAIL, Account
from setwall.receipt import (
    COST_UNAVAILABLE,
    SETWALL_CHARGE_REASON,
    generation_receipt,
    render_receipt_text,
)

PRICED = "fal/seedance_2_5_ref2v"
UNPRICED = "fal/vidu_q2_ref2v"


def _profile(key: str):
    return get_registry().get(key)


def _owner() -> Account:
    """The local owner, with no stored key — falls through to the process env."""
    return Account(id="local-owner", email=LOCAL_OWNER_EMAIL, tier="auteur")


def _byo(provider: str = "fal") -> Account:
    """A token account rendering on its own stored provider key."""
    return Account(
        id="acct_hosted",
        email="director@example.com",
        tier="studio",
        provider_keys={provider: "sk-caller-key"},
    )


def _job(**kwargs) -> GenerationJob:
    defaults = {
        "request_id": "req_abc123",
        "state": JobState.SUCCEEDED,
        "model_key": PRICED,
        "duration_s": 5.0,
    }
    return GenerationJob(**{**defaults, **kwargs})


def _reroute() -> RoutingReport:
    """The first profile declined the reference set; the fallback ran.

    The shape measured on this corpus and encoded in providers.toml's fallbacks.
    """
    return RoutingReport(
        attempted=(PRICED, UNPRICED),
        succeeded_with=UNPRICED,
        narrowing=NarrowingReport(attempts=[7], succeeded_with=7),
    )


# --- Setwall's own charge -------------------------------------------------


@pytest.mark.parametrize("account", [_owner(), _byo()])
@pytest.mark.parametrize("model", [PRICED, UNPRICED])
def test_setwall_charge_is_always_zero_and_carries_its_reason(account, model):
    receipt = generation_receipt(
        profile=_profile(model), account=account, references_sent=6, job=_job(model_key=model)
    )
    charge = receipt["setwall_charge"]
    assert charge["amount_usd"] == 0
    assert charge["currency"] == "USD"
    assert charge["reason"] == SETWALL_CHARGE_REASON
    assert "selection is free" in charge["reason"].lower()
    assert "your provider on your key" in charge["reason"].lower()


def test_zero_is_printed_as_a_figure_not_described():
    """The claim is a line item. A word where the number goes is a slogan."""
    receipt = generation_receipt(
        profile=_profile(PRICED), account=_byo(), references_sent=6, job=_job()
    )
    assert receipt["setwall_charge"]["stated"] == "$0.00"
    assert "$0.00" in render_receipt_text(receipt)


# --- Whose key paid -------------------------------------------------------


def test_byo_key_render_is_named_as_the_callers_own_key():
    receipt = generation_receipt(
        profile=_profile(PRICED), account=_byo(), references_sent=6, job=_job()
    )
    paid = receipt["paid_by"]
    assert paid["key_source"] == "caller_stored_key"
    assert paid["byo_key"] is True
    assert paid["provider"] == "fal"
    assert paid["stated"] == "your own fal key"
    assert paid["account_id"] == "acct_hosted"


def test_owner_key_render_is_distinguished_from_a_byo_render():
    owner = generation_receipt(
        profile=_profile(PRICED), account=_owner(), references_sent=6, job=_job()
    )
    byo = generation_receipt(
        profile=_profile(PRICED), account=_byo(), references_sent=6, job=_job()
    )
    assert owner["paid_by"]["key_source"] == "operator_env_key"
    assert owner["paid_by"]["byo_key"] is False
    assert owner["paid_by"]["is_owner"] is True
    assert owner["paid_by"]["key_source"] != byo["paid_by"]["key_source"]
    assert owner["paid_by"]["stated"] != byo["paid_by"]["stated"]
    assert "owner" in render_receipt_text(owner).lower()


def test_owner_who_stored_a_key_bills_that_key_not_the_environment():
    """The pipeline prefers a stored key for everyone; owner is only the fallback."""
    owner_with_key = Account(
        id="local-owner",
        email=LOCAL_OWNER_EMAIL,
        tier="auteur",
        provider_keys={"fal": "sk-owner-own-key"},
    )
    receipt = generation_receipt(
        profile=_profile(PRICED), account=owner_with_key, references_sent=6, job=_job()
    )
    assert receipt["paid_by"]["key_source"] == "caller_stored_key"
    assert receipt["paid_by"]["is_owner"] is True


def test_hosted_account_with_no_key_is_stated_not_implied():
    """generate_video refuses this case up front; the receipt must not paper over it."""
    keyless = Account(id="acct_none", email="nokey@example.com", tier="free")
    receipt = generation_receipt(
        profile=_profile(PRICED), account=keyless, references_sent=6, job=_job()
    )
    assert receipt["paid_by"]["key_source"] == "none_on_file"
    assert receipt["paid_by"]["byo_key"] is False
    assert "refuses this before any upload" in receipt["paid_by"]["detail"]


# --- Provider cost, and the refusal to invent one -------------------------


def test_unknown_provider_cost_renders_as_words_not_zero_or_null():
    receipt = generation_receipt(
        profile=_profile(UNPRICED),
        account=_byo(),
        references_sent=7,
        job=_job(model_key=UNPRICED, duration_s=5.0),
    )
    cost = receipt["provider_cost"]
    assert cost["amount_usd"] is None
    assert cost["basis"] == "unavailable"
    assert cost["stated"] == COST_UNAVAILABLE
    assert cost["stated"] not in ("", "0", "$0.00")
    text = render_receipt_text(receipt)
    assert COST_UNAVAILABLE in text
    assert "PROVIDER COST       not reported by provider" in text


def test_priced_model_reports_an_estimate_and_says_it_is_not_an_invoice():
    profile = _profile(PRICED)
    receipt = generation_receipt(
        profile=profile, account=_byo(), references_sent=24, job=_job(duration_s=5.0)
    )
    cost = receipt["provider_cost"]
    assert cost["amount_usd"] == profile.estimate_cost_usd(5.0)
    assert cost["basis"] == "rate_card_estimate"
    assert cost["rate"] == {
        "cost_per_second_usd": profile.cost_per_second_usd,
        "duration_s": 5.0,
    }
    assert cost["rate_verified"] is profile.verified
    assert cost["rate_source"] == profile.source
    assert "not an invoice" in cost["caveat"].lower()
    assert "estimated, not invoiced" in cost["stated"]


def test_per_second_rate_with_no_duration_is_not_turned_into_a_number():
    """A missing duration is a gap, not a free render — and not the same gap as no price."""
    receipt = generation_receipt(
        profile=_profile(PRICED),
        account=_byo(),
        references_sent=24,
        job=_job(duration_s=None),
    )
    cost = receipt["provider_cost"]
    assert cost["amount_usd"] is None
    assert COST_UNAVAILABLE in cost["stated"]
    assert "no duration recorded" in cost["stated"]
    assert cost["stated"] != COST_UNAVAILABLE


def test_unresolvable_model_falls_back_to_the_job_estimate_still_labelled_an_estimate():
    """Last resort: the adapter's stamp comes from the same rate table, never an invoice."""

    def _missing(key: str):
        raise LookupError(key)

    receipt = generation_receipt(
        profile=_profile(PRICED),
        account=_byo(),
        references_sent=4,
        routing=RoutingReport(attempted=(PRICED, "fal/retired_model"),
                              succeeded_with="fal/retired_model"),
        job=_job(model_key="fal/retired_model", cost_usd=0.485),
        lookup_profile=_missing,
    )
    cost = receipt["provider_cost"]
    assert cost["amount_usd"] == 0.485
    assert cost["basis"] == "job_record_estimate"
    assert "estimated, not invoiced" in cost["stated"]


# --- Routing: the model that ran, not the one requested -------------------


def test_reroute_lists_both_the_refused_and_the_succeeding_model():
    receipt = generation_receipt(
        profile=_profile(PRICED),
        account=_byo(),
        references_sent=7,
        routing=_reroute(),
        job=_job(model_key=UNPRICED, duration_s=5.0),
    )
    routing = receipt["routing"]
    assert routing["rerouted"] is True
    assert routing["requested_model"] == PRICED
    assert routing["ran_model"] == UNPRICED
    assert routing["refused_by"] == [PRICED]
    assert routing["chain"] == [PRICED, UNPRICED]
    assert "content policy" in routing["stated"]

    text = render_receipt_text(receipt)
    assert PRICED in text
    assert UNPRICED in text


def test_reroute_prices_the_model_that_ran_not_the_one_requested():
    """Seedance is priced and Vidu is not: inheriting the primary's rate would lie."""
    receipt = generation_receipt(
        profile=_profile(PRICED),
        account=_byo(),
        references_sent=7,
        routing=_reroute(),
        job=_job(model_key=UNPRICED, duration_s=5.0),
    )
    assert receipt["provider_cost"]["amount_usd"] is None
    assert receipt["provider_cost"]["stated"] == COST_UNAVAILABLE
    assert receipt["slate"].startswith("7 REFS · FAL/VIDU_Q2_REF2V")


def test_no_reroute_leaves_the_routing_block_quiet():
    receipt = generation_receipt(
        profile=_profile(PRICED),
        account=_byo(),
        references_sent=24,
        routing=RoutingReport(attempted=(PRICED,), succeeded_with=PRICED),
        job=_job(),
    )
    assert receipt["routing"]["rerouted"] is False
    assert receipt["routing"]["refused_by"] == []
    assert "REFUSED BY" not in render_receipt_text(receipt)


# --- References actually sent ---------------------------------------------


def test_reference_count_is_what_reached_the_wire():
    receipt = generation_receipt(
        profile=_profile(PRICED), account=_byo(), references_sent=9, job=_job()
    )
    assert receipt["references"]["sent"] == 9
    assert receipt["slate"].startswith("9 REFS · ")


def test_narrowed_set_reports_what_was_dropped_getting_there():
    routing = RoutingReport(
        attempted=(PRICED,),
        succeeded_with=PRICED,
        narrowing=NarrowingReport(attempts=[24, 12, 6], succeeded_with=6, dropped=18),
    )
    receipt = generation_receipt(
        profile=_profile(PRICED), account=_byo(), references_sent=6, routing=routing, job=_job()
    )
    refs = receipt["references"]
    assert refs["sent"] == 6
    assert refs["narrowed_from"] == 24
    assert refs["dropped"] == 18
    assert refs["attempts"] == [24, 12, 6]
    assert "24, 12, 6" in refs["stated"]


# --- The text block -------------------------------------------------------


def test_text_renderer_never_says_call_sheet():
    """StudioBinder owns that phrase for its literal product. Hard brand rule."""
    receipt = generation_receipt(
        profile=_profile(PRICED),
        account=_byo(),
        references_sent=7,
        routing=_reroute(),
        job=_job(model_key=UNPRICED, duration_s=5.0),
    )
    text = render_receipt_text(receipt).lower()
    assert "call sheet" not in text
    assert "call-sheet" not in text
    assert "callsheet" not in text


def test_text_block_closes_on_the_slate_line():
    receipt = generation_receipt(
        profile=_profile(PRICED), account=_byo(), references_sent=12, job=_job()
    )
    lines = render_receipt_text(receipt).splitlines()
    assert lines[-1] == "-" * 68
    assert lines[-2] == receipt["slate"]
    assert lines[-2].endswith("MADE WITH SETWALL")
    assert lines[-2].startswith("12 REFS · ")
    assert lines[-2].count(" · ") == 3


def test_text_block_stays_inside_the_column_width():
    """Monospace paperwork: a wrapped value column, not a ragged dump."""
    long_reason = generation_receipt(
        profile=_profile(UNPRICED),
        account=_byo(),
        references_sent=7,
        job=_job(model_key=UNPRICED),
    )
    lines = render_receipt_text(long_reason).splitlines()
    body = [line for line in lines if line != long_reason["slate"]]
    assert max(len(line) for line in body) <= 68
    assert any(line.startswith(" " * 20) for line in body)


def test_summary_is_one_line_and_names_all_three_facts():
    receipt = generation_receipt(
        profile=_profile(PRICED),
        account=_byo(),
        references_sent=7,
        routing=_reroute(),
        job=_job(model_key=UNPRICED, duration_s=5.0),
    )
    summary = receipt["summary"]
    assert "\n" not in summary
    assert summary.startswith("Setwall charged $0.00 for this render.")
    assert UNPRICED in summary
    assert "your own fal key" in summary
    assert COST_UNAVAILABLE in summary


def test_failed_job_warns_that_a_refusal_can_still_be_billed():
    """fal may bill a 422 if GPU time was spent; silence there would be a false zero."""
    receipt = generation_receipt(
        profile=_profile(PRICED),
        account=_byo(),
        references_sent=24,
        job=_job(state=JobState.FAILED, error="content_policy_violation"),
    )
    assert receipt["job"]["state"] == "failed"
    assert "may still bill" in receipt["job"]["note"]
    # The value column wraps, so compare against the unwrapped text.
    assert "may still bill" in " ".join(render_receipt_text(receipt).split())


def test_succeeded_job_carries_no_billing_warning():
    receipt = generation_receipt(
        profile=_profile(PRICED), account=_byo(), references_sent=24, job=_job()
    )
    assert "note" not in receipt["job"]
    assert receipt["job"]["request_id"] == "req_abc123"


def test_receipt_is_buildable_without_a_job_at_all():
    """A dry run or a caller holding only the routing report still gets a receipt."""
    receipt = generation_receipt(
        profile=_profile(UNPRICED), account=_byo(), references_sent=7
    )
    assert receipt["routing"]["ran_model"] == UNPRICED
    assert receipt["provider_cost"]["stated"] == COST_UNAVAILABLE
    assert receipt["job"]["request_id"] is None
    render_receipt_text(receipt)  # must not raise
