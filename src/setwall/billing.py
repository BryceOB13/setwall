"""Stripe: the catalog, checkout links, and the webhook that grants tiers.

Optional. Nothing here runs unless the operator sets Stripe keys. The module
is small because generation is never billed through the server: a render
runs on a provider key, so there is no reserve and capture on renders and no
render refund path. ``CATALOG`` holds three example items, one subscription
per paid tier in ``identity.TIER_CAPS`` and one credit top-up:

- ``setwall_studio_monthly``  — subscription (grants: ``TIER_CAPS["studio"]``)
- ``setwall_auteur_monthly``  — subscription (grants: ``TIER_CAPS["auteur"]``)
- ``setwall_credits_100``     — one-time top-up of 100 credits

The amounts in ``CATALOG`` are placeholders for an operator to set before
running ``ensure_catalog``; they are not a recommendation.

Everything is addressed by ``lookup_key``, so re-running the bootstrap is
idempotent and price changes are new prices behind the same key. The webhook
is the ONLY writer of tier changes: checkout completes → entitlement moves.
Raw Stripe API over httpx — form-encoded, redacted errors, no SDK weight.

Subscription descriptions — the text Checkout shows — are DERIVED from
``TIER_CAPS`` by ``tier_description``, never typed, so the text cannot drift
from the grants. ``ensure_catalog`` creates a product once
and never edits it, so ``sync_catalog_descriptions`` exists to push a changed
description onto the live products; run it after any TIER_CAPS change.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import time
from typing import Any, cast

import httpx

from .exceptions import SetwallError
from .identity import TIER_CAPS, AccountStore, entitlement_caps
from .redact import redact

logger = logging.getLogger(__name__)

STRIPE_API = "https://api.stripe.com/v1"
_TIMEOUT = 20.0


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}" + ("" if n == 1 else "s")


def tier_description(tier: str) -> str:
    """What Checkout shows for a subscription, read off TIER_CAPS.

    Value first, guardrail last: credits, video, projects and seats are what
    the buyer is paying for; references kept is listed because Checkout must
    state what the code grants, not because anyone should shop it. ``None``
    caps render as "unlimited" — the word, never a large number.
    """
    caps = TIER_CAPS[tier]
    projects = (
        "unlimited projects" if caps["projects_cap"] is None
        else _count(caps["projects_cap"], "project")
    )
    seats = (
        "unlimited seats" if caps["seats_cap"] is None
        else _count(caps["seats_cap"], "seat")
    )
    video = "kept videos" if caps["video_keep"] else "keyframes only"
    return (
        f"{caps['monthly_credits']:,} planning credits monthly, {video}, "
        f"{projects}, {seats}, {caps['refs_cap']:,} references kept."
    )


CATALOG = {
    "setwall_studio_monthly": {
        "product": "Setwall Studio",
        "amount": 2900, "interval": "month", "tier": "studio",
        "description": tier_description("studio"),
    },
    "setwall_auteur_monthly": {
        "product": "Setwall Auteur",
        "amount": 8900, "interval": "month", "tier": "auteur",
        "description": tier_description("auteur"),
    },
    "setwall_credits_100": {
        "product": "Setwall Credits — 100",
        "amount": 1500, "interval": None, "credits": 100,
        "description": "100 planning credits: shot lists, curation, moodboard identity.",
    },
}


def _key() -> str:
    key = os.environ.get("STRIPE_SECRET_KEY", "")
    if not key:
        raise SetwallError(
            "STRIPE_SECRET_KEY is not set. Use the TEST key (sk_test_...) until "
            "the flow is validated end to end."
        )
    return key


def is_test_mode() -> bool:
    return os.environ.get("STRIPE_SECRET_KEY", "").startswith("sk_test_")


STRIPE_VERSION = "2025-03-31.basil"  # pins the invoice `parent` payload shape


async def _stripe(
    method: str, path: str, data: dict[str, Any] | None = None
) -> dict[str, Any]:
    headers = {"Stripe-Version": STRIPE_VERSION}
    async with httpx.AsyncClient(timeout=_TIMEOUT, auth=(_key(), "")) as http:
        if method.upper() == "GET":
            # GET parameters MUST ride the query string: a form-encoded GET
            # body never reaches Stripe (stripe-node #690 was this exact bug),
            # and an unfiltered /prices list would re-create the catalog and
            # silently move lookup_keys off the prices existing subscriptions use.
            r = await http.request(method, f"{STRIPE_API}{path}", params=data, headers=headers)
        else:
            r = await http.request(method, f"{STRIPE_API}{path}", data=data, headers=headers)
    if r.status_code >= 400:
        raise SetwallError(
            f"Stripe {method} {path} failed: HTTP {r.status_code}: {redact(r.text, 400)}"
        )
    return cast("dict[str, Any]", r.json())


# ── catalog bootstrap (idempotent by lookup_key) ─────────────────────────


async def ensure_catalog() -> dict[str, str]:
    """Create the three prices if absent; return lookup_key → price id."""
    existing = await _stripe(
        "GET", "/prices", {"lookup_keys[]": list(CATALOG), "limit": 10}
    )
    have = {p["lookup_key"]: p["id"] for p in existing.get("data", []) if p.get("lookup_key")}
    out: dict[str, str] = dict(have)

    for lookup, spec in CATALOG.items():
        if lookup in have:
            continue
        product = await _stripe(
            "POST", "/products",
            {"name": spec["product"], "description": spec["description"]},
        )
        price_body: dict[str, Any] = {
            "product": product["id"],
            "unit_amount": spec["amount"],
            "currency": "usd",
            "lookup_key": lookup,
            "transfer_lookup_key": "true",
        }
        if spec["interval"]:
            price_body["recurring[interval]"] = spec["interval"]
        price = await _stripe("POST", "/prices", price_body)
        out[lookup] = price["id"]
        logger.info("Stripe catalog: created %s -> %s", lookup, price["id"])
    return out


async def sync_catalog_descriptions() -> dict[str, str]:
    """Push CATALOG's descriptions onto the live Stripe products.

    Operator-run and idempotent; returns lookup_key → updated / unchanged /
    absent (no price behind the key yet) / unchecked (product not expanded, so
    nothing was written). Needed because ``ensure_catalog`` creates a product once and never
    edits it, so a code-side description change does not reach Checkout on
    its own; after a ``TIER_CAPS`` change this is how the products catch
    up. Prices are never touched: a description edit must not move a
    lookup_key or change what an existing subscription pays.
    """
    existing = await _stripe(
        "GET", "/prices",
        {"lookup_keys[]": list(CATALOG), "limit": 10, "expand[]": ["data.product"]},
    )
    out: dict[str, str] = {lookup: "absent" for lookup in CATALOG}
    for price in existing.get("data", []):
        lookup = price.get("lookup_key")
        if lookup not in CATALOG:
            continue
        product = price.get("product")
        if not isinstance(product, dict):
            # Unexpanded id — cannot compare, and a blind POST is a write
            # on a money surface; report it rather than guess.
            out[lookup] = "unchecked"
            continue
        want = str(CATALOG[lookup]["description"])
        if product.get("description") == want:
            out[lookup] = "unchanged"
            continue
        await _stripe("POST", f"/products/{product['id']}", {"description": want})
        out[lookup] = "updated"
        logger.info("Stripe catalog: description synced for %s", lookup)
    return out


# ── checkout ─────────────────────────────────────────────────────────────


def checkout_return_urls() -> tuple[str, str]:
    """Where Stripe sends the buyer after Checkout: ``(success, cancel)``.

    The server serves no pages of its own, so there is no default: the
    operator names both with ``SETWALL_CHECKOUT_SUCCESS_URL`` and
    ``SETWALL_CHECKOUT_CANCEL_URL``. Checked before any Stripe call.
    """
    success = os.environ.get("SETWALL_CHECKOUT_SUCCESS_URL", "").strip()
    cancel = os.environ.get("SETWALL_CHECKOUT_CANCEL_URL", "").strip()
    if not success or not cancel:
        raise SetwallError(
            "Checkout needs return addresses: set SETWALL_CHECKOUT_SUCCESS_URL "
            "and SETWALL_CHECKOUT_CANCEL_URL."
        )
    return success, cancel


async def checkout_url(account_id: str, email: str, lookup_key: str) -> str:
    """A Stripe Checkout link for one catalog item, tagged with the account."""
    if lookup_key not in CATALOG:
        raise SetwallError(f"Unknown item {lookup_key!r}. Items: {', '.join(CATALOG)}")
    success_url, cancel_url = checkout_return_urls()
    prices = await ensure_catalog()
    spec = CATALOG[lookup_key]
    body: dict[str, Any] = {
        "mode": "subscription" if spec["interval"] else "payment",
        "line_items[0][price]": prices[lookup_key],
        "line_items[0][quantity]": 1,
        "customer_email": email,
        "client_reference_id": account_id,
        "metadata[setwall_account]": account_id,
        "metadata[lookup_key]": lookup_key,
        "success_url": success_url,
        "cancel_url": cancel_url,
    }
    if spec["interval"]:
        body["subscription_data[metadata][setwall_account]"] = account_id
    session = await _stripe("POST", "/checkout/sessions", body)
    return cast("str", session["url"])


# ── webhook: the only writer of tier changes ─────────────────────────────


def verify_signature(
    payload: bytes, sig_header: str, secret: str, *, tolerance_s: int = 300
) -> bool:
    """Stripe-Signature verification: HMAC-SHA256 over 't.payload'.

    During a webhook-secret roll Stripe sends one v1 per active secret; a
    match against ANY of them passes, or live events would be rejected
    mid-roll. Malformed headers return False, never raise.
    """
    try:
        pairs = [kv.split("=", 1) for kv in sig_header.split(",") if "=" in kv]
        t = next(v for k, v in pairs if k == "t")
        v1s = [v for k, v in pairs if k == "v1"]
        if abs(time.time() - int(t)) > tolerance_s:
            return False
    except (ValueError, StopIteration):
        return False
    expected = hmac.new(
        secret.encode(), f"{t}.".encode() + payload, hashlib.sha256
    ).hexdigest()
    return any(hmac.compare_digest(expected, v1) for v1 in v1s)


def _tier_for_lookup(lookup: str | None) -> str | None:
    spec = CATALOG.get(lookup or "")
    if not spec or not spec.get("interval"):
        return None
    return cast("str | None", spec.get("tier"))


async def _reconcile_tier(store: AccountStore, account_id: str, tier: str) -> None:
    """Move the tier and every cap that follows from it; credits and the
    used counters are untouched (the library and the projects stand)."""
    row = entitlement_caps(tier)
    await store.set_tier_caps(
        account_id, tier, refs_cap=row["refs_cap"], video=row["video_keep_allowed"],
        projects_cap=row["projects_cap"], seats_cap=row["seats_cap"],
    )


async def _fulfill_session(obj: dict[str, Any], store: AccountStore) -> str:
    """Grant for one PAID checkout session. Idempotent on the SESSION id, so
    checkout.session.completed and async_payment_succeeded dedupe together."""
    meta = obj.get("metadata") or {}
    account_id = obj.get("client_reference_id") or meta.get("setwall_account")
    lookup = meta.get("lookup_key", "")
    if not account_id:
        return "ignored: no setwall account on session"
    spec = CATALOG.get(lookup)
    if spec is None:
        return f"ignored: unknown lookup_key {lookup!r}"
    if obj.get("payment_status") == "unpaid":
        # Delayed payment methods complete the session before money moves;
        # the grant waits for async_payment_succeeded (Stripe fulfillment doc).
        return "ignored: awaiting async payment"
    customer = obj.get("customer")
    if customer:
        await store.set_stripe_customer(account_id, customer)
    idem = f"cs:{obj.get('id')}"
    if spec["interval"]:
        tier = str(spec["tier"])
        row = entitlement_caps(tier)
        result = await store.apply_grant(
            account_id, idem=idem, kind=f"subscribe:{tier}", stripe_ref=obj.get("id", ""),
            credits_delta=TIER_CAPS[tier]["monthly_credits"], tier=tier,
            refs_cap=row["refs_cap"], video=row["video_keep_allowed"],
            projects_cap=row["projects_cap"], seats_cap=row["seats_cap"],
        )
        return f"{result.get('status')}: tier -> {tier} for {account_id}"
    result = await store.apply_grant(
        account_id, idem=idem, kind="credit_topup", stripe_ref=obj.get("id", ""),
        credits_delta=int(cast("int", spec["credits"])),
    )
    return f"{result.get('status')}: +{spec['credits']} credits for {account_id}"


async def handle_event(event: dict[str, Any], store: AccountStore) -> str:
    """Apply one verified Stripe event to entitlements. Returns a summary.

    Every grant goes through ``apply_grant`` — ledger-first idempotency in one
    Postgres transaction — so redelivery and concurrent delivery are no-ops.
    """
    kind = event.get("type", "")
    obj = (event.get("data") or {}).get("object") or {}

    if kind in ("checkout.session.completed", "checkout.session.async_payment_succeeded"):
        return await _fulfill_session(obj, store)

    if kind == "checkout.session.async_payment_failed":
        return "noted: async payment failed (no grant was made)"

    if kind == "invoice.paid":
        # Renewal → that month's credit grant. Basil payload shape, with the
        # pre-basil fallback; parent.type is checked as the changelog instructs.
        parent = obj.get("parent") or {}
        sub_details = (
            parent.get("subscription_details")
            if parent.get("type") == "subscription_details"
            else None
        ) or obj.get("subscription_details") or {}
        sub_meta = sub_details.get("metadata") or {}
        account_id = sub_meta.get("setwall_account")
        if not account_id or obj.get("billing_reason") != "subscription_cycle":
            return "ignored: not a renewal that grants credits"
        tier = await store.account_tier(account_id)
        if tier is None:
            return "ignored: unknown account"
        grant = TIER_CAPS[tier]["monthly_credits"]
        result = await store.apply_grant(
            account_id, idem=f"in:{obj.get('id')}", kind="monthly_credit_grant",
            stripe_ref=obj.get("id", ""), credits_delta=grant,
        )
        return f"{result.get('status')}: renewal grant +{grant} for {account_id}"

    if kind == "invoice.payment_failed":
        return (
            "noted: payment failed (dunning is Stripe-side; access unchanged "
            "until status resolves)"
        )

    if kind == "customer.subscription.updated":
        # Plan changes (Studio<->Auteur) and delinquency transitions.
        meta = obj.get("metadata") or {}
        account_id = meta.get("setwall_account")
        if not account_id:
            return "ignored: no setwall account on subscription"
        status = obj.get("status", "")
        if status in ("canceled", "unpaid"):
            await _reconcile_tier(store, account_id, "free")
            return f"revoked -> free for {account_id} (status {status})"
        items = ((obj.get("items") or {}).get("data")) or []
        lookup = ((items[0].get("price") or {}).get("lookup_key")) if items else None
        tier = _tier_for_lookup(lookup)
        if tier is None:
            return "ignored: subscription price is not a setwall tier"
        await _reconcile_tier(store, account_id, tier)
        return f"tier reconciled -> {tier} for {account_id}"

    if kind == "customer.subscription.deleted":
        meta = obj.get("metadata") or {}
        account_id = meta.get("setwall_account")
        if not account_id:
            return "ignored: no setwall account on subscription"
        # Only downgrade if THIS subscription backs the current tier — a user
        # who upgraded via a second subscription then canceled the old one
        # must not lose the tier they still pay for.
        items = ((obj.get("items") or {}).get("data")) or []
        lookup = ((items[0].get("price") or {}).get("lookup_key")) if items else None
        deleted_tier = _tier_for_lookup(lookup)
        current = await store.account_tier(account_id)
        if deleted_tier is not None and current is not None and deleted_tier != current:
            return f"ignored: deleted {deleted_tier} sub, account is on {current}"
        await _reconcile_tier(store, account_id, "free")
        # refs_kept, projects_used and seats_used are NOT reset — the library
        # and the projects stand; only growth stops.
        return f"downgrade -> free for {account_id}"

    return f"ignored: {kind}"


async def process_webhook(payload: bytes, sig_header: str, store: AccountStore) -> str:
    secret = os.environ.get("STRIPE_WEBHOOK_SECRET", "")
    if not secret:
        raise SetwallError("STRIPE_WEBHOOK_SECRET is not set; refusing unverified webhooks.")
    if not verify_signature(payload, sig_header, secret):
        raise SetwallError("SIGNATURE_INVALID: Stripe webhook signature verification failed.")
    event = json.loads(payload)
    result = await handle_event(event, store)
    logger.info("Stripe webhook %s: %s", event.get("type"), result)
    return result
