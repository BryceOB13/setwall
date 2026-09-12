"""The provenance receipt for one generation: who charged what, on whose key.

"The render is never resold" is easy to say. A receipt is different: it is
an audit trail of one generation. So this module states the economics of a
single render as separate, checkable line items — Setwall's charge (always
zero), the model that actually ran, the key that paid for it, the provider's
own price if the repo can source one, and the reference count that reached
the wire.

Three rules hold this file together, and each exists because breaking it would
turn the receipt into the thing it is meant to disprove:

1. **Never assert a dollar figure the repo cannot source.** Most profiles in
   ``providers.toml`` carry no price at all — 4 of 24 as of this writing — so
   "unknown" is the common case, not the edge case. An unknown cost renders as
   the explicit words ``not reported by provider``, never as ``0`` and never as
   an empty field. Zero is a claim; silence is a lie; only the words are honest.
2. **Never call an estimate an invoice.** ``profile.estimate_cost_usd()`` reads
   a rate off our own TOML table and multiplies by duration. So does
   ``GenerationJob.cost_usd``, which is computed from the same call inside the
   adapters — it is not a figure the provider reported back. Every priced line
   therefore carries its basis and the caveat that the provider's own billing is
   the authority.
3. **Report the model that RAN, not the one requested.** A policy refusal can
   move a job to a fallback profile (``generation/narrowing.py``). The model
   that declined and the one that ran
   are different wallets and often different prices — Seedance is priced per
   second in the registry and Vidu is not — so a receipt that names only the
   request would misattribute both.

Board names never appear here. The receipt carries no board identity at all,
because it is meant to be printable under a render, and board names stay off
public surfaces (owner, 2026-08-31).
"""

from __future__ import annotations

import textwrap
from datetime import UTC, datetime
from typing import Any

SETWALL_CHARGE_USD = 0.0
"""What Setwall bills for a generation. Structurally constant, not a promotion:
generation runs on the caller's own provider key, so there is no cost to mark up
and no float to hold."""

SETWALL_CHARGE_REASON = (
    "Selection is free; generation is billed by your provider on your key."
)

COST_UNAVAILABLE = "not reported by provider"
"""The exact words an unsourced cost renders as. Not 0, not null — a number the
repo cannot source must read as an absence, or the receipt is fiction."""

ESTIMATE_CAVEAT = (
    "Estimated from this model's published rate in providers.toml. Not an "
    "invoice — your provider's own billing is the authority."
)

KEY_BASIS = (
    "generate_video reads the provider key from this account's stored keys; "
    "only the local owner falls through to the process environment, and a "
    "token account with no key on file is refused before anything is uploaded."
)

BILLED_REFUSAL_NOTE = (
    "This render did not succeed. A provider may still bill a refused request "
    "if GPU time was spent, so check your provider's own ledger."
)

SLATE_SUFFIX = "MADE WITH SETWALL"

_WIDTH = 68
_LABEL_WIDTH = 20


def _money(value: float, *, places: int = 4) -> str:
    """Format a dollar figure without rounding precision away from a claim."""
    return f"${value:.{places}f}"


def _provider_of(model_key: str, profile: Any | None) -> str:
    """The provider that ran a model.

    Prefers the resolved profile's own field. Falls back to the registry's
    documented ``provider/model`` key convention only when the profile could not
    be resolved, which is a parse of a stable format rather than a guess.
    """
    if profile is not None and getattr(profile, "provider", None):
        return str(profile.provider)
    return model_key.split("/", 1)[0] if "/" in model_key else ""


def _resolve_ran_profile(
    ran_key: str,
    requested: Any,
    lookup: Any | None,
) -> Any | None:
    """The profile of the model that actually ran, or None if unresolvable.

    A reroute lands on a model whose profile the caller may not be holding, and
    the fallback's price is not the primary's. Returning None rather than
    silently reusing ``requested`` is the whole point: an unresolvable model
    yields an unavailable cost, not the wrong one.
    """
    if ran_key == getattr(requested, "key", None):
        return requested
    resolver = lookup
    if resolver is None:
        from .generation.registry import get_registry

        resolver = get_registry().get
    try:
        return resolver(ran_key)
    except Exception:
        return None


def _provider_cost(
    profile: Any | None,
    duration_s: float | None,
    job_cost_usd: float | None,
) -> dict[str, Any]:
    """Price this render, or say plainly that it cannot be priced.

    Args:
        profile: The profile of the model that ran, or None if unresolvable.
        duration_s: Output length, needed by per-second rates.
        job_cost_usd: The estimate the adapter stamped on the job, used only
            when the profile is gone — it comes from the same rate table, so it
            is labelled an estimate either way.

    Returns:
        A block whose ``stated`` field is always a printable string, whose
        ``amount_usd`` is None when nothing can be sourced, and whose ``basis``
        names where the number came from.
    """
    rate: dict[str, Any] = {}
    amount: float | None = None

    estimator = getattr(profile, "estimate_cost_usd", None) if profile is not None else None
    if callable(estimator):
        amount = estimator(duration_s)
        per_second = getattr(profile, "cost_per_second_usd", None)
        per_call = getattr(profile, "cost_per_call_usd", None)
        if per_call is not None:
            rate = {"cost_per_call_usd": per_call}
        elif per_second is not None:
            rate = {"cost_per_second_usd": per_second, "duration_s": duration_s}

    basis = "rate_card_estimate"
    if amount is None and job_cost_usd is not None:
        # The adapter's own estimate, kept only as a last resort. Same table,
        # same caveat — never dressed up as a provider report.
        amount = job_cost_usd
        basis = "job_record_estimate"

    if amount is not None:
        return {
            "amount_usd": amount,
            "stated": f"{_money(amount)} (estimated, not invoiced)",
            "basis": basis,
            "rate": rate or None,
            "rate_source": getattr(profile, "source", None) if profile is not None else None,
            "rate_verified": getattr(profile, "verified", None) if profile is not None else None,
            "caveat": ESTIMATE_CAVEAT,
        }

    # Distinguish "we hold no price" from "we hold a per-second price and no
    # duration". Collapsing them would hide a fixable gap behind a permanent one.
    unpriced = profile is None or (
        getattr(profile, "cost_per_second_usd", None) is None
        and getattr(profile, "cost_per_call_usd", None) is None
    )
    if unpriced:
        reason = (
            "No published price for this model is recorded in providers.toml, "
            "and the provider does not return a cost with the result."
        )
        stated = COST_UNAVAILABLE
    else:
        reason = (
            "This model is priced per second and no output duration was "
            "recorded, so the rate cannot be turned into a figure."
        )
        stated = f"{COST_UNAVAILABLE} — no duration recorded for a per-second rate"
    return {
        "amount_usd": None,
        "stated": stated,
        "basis": "unavailable",
        "reason": reason,
        "rate": rate or None,
    }


def _paid_by(account: Any, provider: str) -> dict[str, Any]:
    """Whose key paid, decided the same way ``generate_video`` decides it.

    The rule is read straight off the pipeline: a stored key for this provider
    is the caller's and rides the adapter; absent one, only the owner falls
    through to the process environment; a token account with neither is refused
    before any upload happens, which is why the third case should never appear
    on a receipt for a completed render.
    """
    stored = getattr(account, "provider_keys", None) or {}
    is_owner = bool(getattr(account, "is_owner", False))
    label = provider or "provider"

    if provider and provider in stored:
        source = "caller_stored_key"
        stated = f"your own {label} key"
        detail = f"Billed to the {label} key stored on this account."
    elif is_owner:
        source = "operator_env_key"
        stated = f"the operator's {label} key (owner-local run)"
        detail = (
            f"Billed to the {label} key in the process environment. Only the "
            f"local owner account reaches this path."
        )
    else:
        source = "none_on_file"
        stated = f"no {label} key on file"
        detail = (
            f"No {label} key is stored on this account. generate_video refuses "
            f"this before any upload or spend, so no render should exist to receipt."
        )

    return {
        "provider": provider or None,
        "key_source": source,
        "byo_key": source == "caller_stored_key",
        "stated": stated,
        "detail": detail,
        "basis": KEY_BASIS,
        "account_id": getattr(account, "id", None),
        "is_owner": is_owner,
    }


def _routing_block(routing: Any, requested_key: str, ran_key: str) -> dict[str, Any]:
    """Which models were tried and which one ran."""
    attempted = [str(k) for k in (getattr(routing, "attempted", ()) or ())]
    chain = attempted or [requested_key]
    if ran_key not in chain:
        chain = [*chain, ran_key]
    refused = [k for k in chain if k != ran_key]
    rerouted = bool(refused)

    block: dict[str, Any] = {
        "requested_model": requested_key,
        "ran_model": ran_key,
        "rerouted": rerouted,
        "chain": chain,
        "refused_by": refused,
    }
    if rerouted:
        block["stated"] = (
            f"{', '.join(refused)} declined this reference set on content policy; "
            f"the fallback {ran_key} ran."
        )
    return block


def _references_block(sent: int, routing: Any) -> dict[str, Any]:
    """How many references reached the wire, and what was dropped getting there."""
    block: dict[str, Any] = {"sent": sent}
    narrowing = getattr(routing, "narrowing", None)
    if narrowing is not None and getattr(narrowing, "narrowed", False):
        attempts = list(getattr(narrowing, "attempts", ()) or ())
        block["narrowed_from"] = attempts[0] if attempts else None
        block["dropped"] = getattr(narrowing, "dropped", 0)
        block["attempts"] = attempts
        block["stated"] = (
            f"{sent} sent after content policy refused the larger set "
            f"({', '.join(str(a) for a in attempts)} tried)."
        )
    return block


def generation_receipt(
    *,
    profile: Any,
    account: Any,
    references_sent: int,
    routing: Any = None,
    job: Any = None,
    duration_s: float | None = None,
    generated_at: datetime | None = None,
    lookup_profile: Any | None = None,
) -> dict[str, Any]:
    """Build the provenance receipt for one generation.

    Every field is sourced from the render that just happened or from the model
    profile that ran it. Nothing here is inferred from a sibling model, and no
    dollar figure appears unless the repo can point at the rate it came from.

    Args:
        profile: The model profile the caller REQUESTED. May differ from the one
            that ran when the fallback chain rerouted.
        account: The calling account. Only ``id``, ``is_owner`` and
            ``provider_keys`` are read.
        references_sent: How many references actually reached the wire, after
            packing and any narrowing — not how many selection produced.
        routing: The ``RoutingReport`` from ``generate_with_routing``, when a
            chain was run. Carries the attempted models and the narrowing report.
        job: The ``GenerationJob``, for request id, state and duration.
        duration_s: Output length in seconds. Falls back to the job's, and only
            matters for per-second rates.
        generated_at: Timestamp for the slate line. Defaults to now, UTC.
        lookup_profile: Resolver for a rerouted model's profile. Defaults to the
            process registry; injectable so a receipt can be built against a
            registry the caller controls.

    Returns:
        A dict with ``setwall_charge``, ``paid_by``, ``provider_cost``,
        ``references``, ``routing``, ``job``, ``slate`` and ``summary``.
    """
    when = generated_at or datetime.now(UTC)
    requested_key = str(getattr(profile, "key", "") or "")
    ran_key = (
        str(getattr(routing, "succeeded_with", None) or "")
        or str(getattr(job, "model_key", None) or "")
        or requested_key
    )
    ran_profile = _resolve_ran_profile(ran_key, profile, lookup_profile)
    provider = _provider_of(ran_key, ran_profile)

    duration = duration_s if duration_s is not None else getattr(job, "duration_s", None)
    job_cost = getattr(job, "cost_usd", None)

    state = getattr(job, "state", None)
    state_value = getattr(state, "value", state)
    succeeded = state_value in (None, "succeeded")

    paid_by = _paid_by(account, provider)
    cost = _provider_cost(ran_profile, duration, job_cost)
    routing_block = _routing_block(routing, requested_key, ran_key)
    references = _references_block(references_sent, routing)

    slate = (
        f"{references_sent} REFS · {ran_key.upper()} · "
        f"{when.date().isoformat()} · {SLATE_SUFFIX}"
    )

    summary = (
        f"Setwall charged {_money(SETWALL_CHARGE_USD, places=2)} for this render. "
        f"{SETWALL_CHARGE_REASON} {ran_key} ran {references_sent} references on "
        f"{paid_by['stated']}; provider cost {cost['stated']}."
    )

    receipt: dict[str, Any] = {
        "kind": "generation_receipt",
        "generated_at": when.isoformat(),
        "setwall_charge": {
            "amount_usd": SETWALL_CHARGE_USD,
            "currency": "USD",
            "stated": _money(SETWALL_CHARGE_USD, places=2),
            "reason": SETWALL_CHARGE_REASON,
        },
        "paid_by": paid_by,
        "provider_cost": cost,
        "references": references,
        "routing": routing_block,
        "job": {
            "request_id": getattr(job, "request_id", None),
            "state": state_value,
            "duration_s": duration,
        },
        "slate": slate,
        "summary": summary,
    }
    if not succeeded:
        receipt["job"]["note"] = BILLED_REFUSAL_NOTE
    return receipt


def _row(label: str, value: str) -> list[str]:
    """One paperwork row: a mono uppercase label, then a wrapped value column."""
    body = textwrap.wrap(value, width=_WIDTH - _LABEL_WIDTH) or [""]
    head = f"{label.upper():<{_LABEL_WIDTH}}{body[0]}"
    return [head, *(f"{'':<{_LABEL_WIDTH}}{line}" for line in body[1:])]


def render_receipt_text(receipt: dict[str, Any]) -> str:
    """Render a receipt as a monospace block, ready to return in a tool response.

    Set in the house paperwork voice: labels name the thing, values are exact,
    and the block closes on the slate line that every Setwall export carries. The
    zero is printed as a figure rather than described, because the whole claim is
    that it is a line item and not a slogan.
    """
    rule = "-" * _WIDTH
    charge = receipt.get("setwall_charge", {})
    paid = receipt.get("paid_by", {})
    cost = receipt.get("provider_cost", {})
    routing = receipt.get("routing", {})
    refs = receipt.get("references", {})
    job = receipt.get("job", {})

    date = str(receipt.get("generated_at", ""))[:10]
    lines: list[str] = [
        rule,
        f"SETWALL · GENERATION RECEIPT · {date}",
        rule,
        *_row("setwall charged", str(charge.get("stated", ""))),
        *_row("", str(charge.get("reason", ""))),
        *_row("provider", str(paid.get("provider") or "unknown")),
        *_row("model ran", str(routing.get("ran_model", ""))),
    ]

    if routing.get("rerouted"):
        lines += _row("requested", str(routing.get("requested_model", "")))
        lines += _row(
            "refused by",
            f"{', '.join(routing.get('refused_by', []))} (content policy)",
        )

    lines += _row("key that paid", str(paid.get("stated", "")))
    lines += _row("provider cost", str(cost.get("stated", "")))
    if cost.get("amount_usd") is not None:
        lines += _row("", str(cost.get("caveat", "")))
    elif cost.get("reason"):
        lines += _row("", str(cost["reason"]))

    lines += _row("references sent", str(refs.get("sent", "")))
    if refs.get("stated"):
        lines += _row("", str(refs["stated"]))

    if job.get("request_id"):
        lines += _row("request id", str(job["request_id"]))
    if job.get("state"):
        lines += _row("state", str(job["state"]))
    if job.get("note"):
        lines += _row("", str(job["note"]))

    lines += [rule, str(receipt.get("slate", "")), rule]
    return "\n".join(lines)
