"""Tests for the money paths: identity, entitlements, Stripe webhooks."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from typing import Any

import pytest

from setwall import billing
from setwall.exceptions import SetwallError
from setwall.identity import (
    TIER_CAPS,
    AccountStore,
    decrypt_key,
    encrypt_key,
    hash_token,
)


class FakeStore(AccountStore):
    """In-memory PostgREST double: same verbs, no network."""

    def __init__(self):
        self.accounts: dict[str, dict[str, Any]] = {}
        self.entitlements: dict[str, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []

    @property
    def configured(self) -> bool:
        return True

    async def _get(self, table, params):
        if table == "accounts":
            filters = {
                k: v.removeprefix("eq.") for k, v in params.items() if k != "select"
            }
            return [
                a for a in self.accounts.values()
                if all(str(a.get(k)) == v for k, v in filters.items())
            ]
        if table == "entitlements":
            aid = params["account_id"].removeprefix("eq.")
            return [self.entitlements[aid]] if aid in self.entitlements else []
        if table == "provider_keys":
            return []
        return []

    async def _post(self, table, body, *, params=None):
        if table == "accounts":
            body = {"id": f"acct-{len(self.accounts)+1}", **body}
            self.accounts[body["id"]] = body
            return [body]
        if table == "entitlements":
            body.setdefault("refs_kept", 0)
            body.setdefault("video_keep_allowed", False)
            # 20260902_03 column defaults: no projects yet, the owner's seat
            # is occupied, projects unlimited (NULL), one seat (Free).
            body.setdefault("projects_used", 0)
            body.setdefault("projects_cap", None)
            body.setdefault("seats_used", 1)
            body.setdefault("seats_cap", 1)
            self.entitlements[body["account_id"]] = body
            return [body]
        if table == "usage_events":
            idem = body.get("idempotency_key")
            if idem and any(e.get("idempotency_key") == idem for e in self.events):
                raise SetwallError("duplicate idempotency_key")
            self.events.append(body)
            return [body]
        return []

    async def _patch(self, table, params, body):
        if table == "entitlements":
            aid = params["account_id"].removeprefix("eq.")
            self.entitlements[aid].update({k: v for k, v in body.items() if k != "updated_at"})
        if table == "accounts":
            aid = params["id"].removeprefix("eq.")
            self.accounts[aid].update(body)

    async def _rpc(self, fn, args):
        """In-memory mirror of supabase/migrations/..._rpcs.sql — idempotency
        gate first, guard inside the mutation, all-or-nothing."""
        a = args
        acct = a["p_account"]
        ent = self.entitlements[acct]

        def _dup(idem):
            return idem and any(e.get("idempotency_key") == idem for e in self.events)

        if fn == "apply_grant":
            if _dup(a["p_idem"]):
                return {"status": "duplicate"}
            self.events.append({
                "account_id": acct, "kind": a["p_kind"],
                "quantity": a.get("p_credits_delta") or 0,
                "idempotency_key": a["p_idem"], "stripe_ref": a.get("p_stripe_ref"),
            })
            if a.get("p_tier"):
                self.accounts[acct]["tier"] = a["p_tier"]
                # NULL is a real cap value (unlimited), so these two are
                # applied verbatim whenever the tier moves, never coalesced.
                ent["projects_cap"] = a.get("p_projects_cap")
                ent["seats_cap"] = a.get("p_seats_cap")
            ent["credits"] += a.get("p_credits_delta") or 0
            if a.get("p_refs_cap") is not None:
                ent["refs_cap"] = a["p_refs_cap"]
            if a.get("p_video") is not None:
                ent["video_keep_allowed"] = a["p_video"]
            return {"status": "applied"}

        if fn == "charge_refs":
            if _dup(a.get("p_idem")):
                return {"status": "duplicate", **ent}
            if ent["refs_kept"] + a["p_n"] > ent["refs_cap"]:
                raise SetwallError("Reference cap reached for this account.")
            self.events.append({
                "account_id": acct, "kind": a["p_kind"], "quantity": a["p_n"],
                "idempotency_key": a.get("p_idem"),
            })
            ent["refs_kept"] += a["p_n"]
            return {"status": "applied", "refs_kept": ent["refs_kept"], "refs_cap": ent["refs_cap"]}

        if fn == "release_refs":
            self.events.append({"account_id": acct, "kind": a["p_kind"], "quantity": -a["p_n"]})
            ent["refs_kept"] = max(0, ent["refs_kept"] - a["p_n"])
            return {"status": "released", "refs_kept": ent["refs_kept"]}

        def _charge(used: str, cap: str, label: str) -> dict[str, Any]:
            # charge_project / charge_seat: NULL cap never refuses; a refused
            # charge moves nothing (the SQL's WHERE-clause guard).
            if _dup(a.get("p_idem")):
                return {"status": "duplicate", used: ent[used], cap: ent[cap]}
            if ent[cap] is not None and ent[used] + a["p_n"] > ent[cap]:
                raise SetwallError(f"{label} cap reached for this account.")
            self.events.append({
                "account_id": acct, "kind": a["p_kind"], "quantity": a["p_n"],
                "idempotency_key": a.get("p_idem"),
            })
            ent[used] += a["p_n"]
            return {"status": "applied", used: ent[used], cap: ent[cap]}

        if fn == "charge_project":
            return _charge("projects_used", "projects_cap", "Project")

        if fn == "release_project":
            self.events.append({"account_id": acct, "kind": a["p_kind"], "quantity": -a["p_n"]})
            ent["projects_used"] = max(0, ent["projects_used"] - a["p_n"])
            return {"status": "released", "projects_used": ent["projects_used"]}

        if fn == "charge_seat":
            return _charge("seats_used", "seats_cap", "Seat")

        if fn == "release_seat":
            self.events.append({"account_id": acct, "kind": a["p_kind"], "quantity": -a["p_n"]})
            ent["seats_used"] = max(1, ent["seats_used"] - a["p_n"])  # the owner's seat stays
            return {"status": "released", "seats_used": ent["seats_used"]}

        if fn == "spend_credits":
            if ent["credits"] < a["p_n"]:
                raise SetwallError("Not enough credits.")
            self.events.append({"account_id": acct, "kind": a["p_kind"], "quantity": a["p_n"]})
            ent["credits"] -= a["p_n"]
            return {"status": "applied", "credits": ent["credits"]}

        if fn == "refund_credits":
            self.events.append({"account_id": acct, "kind": a["p_kind"], "quantity": -a["p_n"]})
            ent["credits"] += a["p_n"]
            return {"status": "refunded", "credits": ent["credits"]}

        raise AssertionError(f"unmodeled rpc {fn}")


# ── identity ──────────────────────────────────────────────────────────────


async def test_account_creation_grants_tier_caps():
    store = FakeStore()
    account, token = await store.create_account("artist@example.com", "studio")
    assert token.startswith("sw_")
    ent = await store.entitlement(account.id)
    assert ent["refs_cap"] == TIER_CAPS["studio"]["refs_cap"] == 50_000
    assert ent["credits"] == 250  # created straight at studio: the tier's grant alone


async def test_token_never_stored_in_the_clear():
    store = FakeStore()
    _, token = await store.create_account("a@example.com")
    stored = next(iter(store.accounts.values()))
    assert token not in json.dumps(stored)
    assert stored["api_key_hash"] == hash_token(token)


def test_provider_key_roundtrip(monkeypatch):
    monkeypatch.setenv("SETWALL_KEY_SECRET", "test-secret-of-reasonable-length")
    ct = encrypt_key("fal-key-12345")
    assert "fal-key-12345" not in ct
    assert decrypt_key(ct) == "fal-key-12345"


def test_wrong_secret_fails_closed(monkeypatch):
    monkeypatch.setenv("SETWALL_KEY_SECRET", "secret-one")
    ct = encrypt_key("payload")
    monkeypatch.setenv("SETWALL_KEY_SECRET", "secret-two")
    with pytest.raises(SetwallError, match="decryption"):
        decrypt_key(ct)


# ── quota math ────────────────────────────────────────────────────────────


async def test_refs_charge_refuses_past_cap():
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", "free")
    cap = TIER_CAPS["free"]["refs_cap"]
    await store.charge_refs(account.id, cap - 50, kind="refs:test")
    with pytest.raises(SetwallError, match="cap"):
        await store.charge_refs(account.id, 100, kind="refs:test")
    ent = await store.entitlement(account.id)
    assert ent["refs_kept"] == cap - 50  # the refused charge moved nothing


async def test_credit_spend_refuses_past_the_grant():
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", "free")
    # The free tier opens with 25 credits; five shot plans drain it exactly.
    for _ in range(5):
        await store.spend_credits(account.id, 5, kind="shot_plan")
    with pytest.raises(SetwallError, match="credit"):
        await store.spend_credits(account.id, 5, kind="shot_plan")


# ── stripe webhook ────────────────────────────────────────────────────────


def _signed(payload: dict[str, Any], secret: str) -> tuple[bytes, str]:
    raw = json.dumps(payload).encode()
    t = int(time.time())
    v1 = hmac.new(secret.encode(), f"{t}.".encode() + raw, hashlib.sha256).hexdigest()
    return raw, f"t={t},v1={v1}"


def test_signature_verification_accepts_valid_and_rejects_tampered():
    raw, sig = _signed({"type": "x"}, "whsec_test")
    assert billing.verify_signature(raw, sig, "whsec_test")
    assert not billing.verify_signature(raw + b" ", sig, "whsec_test")
    assert not billing.verify_signature(raw, sig, "whsec_other")
    stale = f"t={int(time.time()) - 4000},v1=deadbeef"
    assert not billing.verify_signature(raw, stale, "whsec_test")


async def test_checkout_completed_moves_tier_and_grants_credits():
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", "free")
    event = {
        "id": "evt_1", "type": "checkout.session.completed",
        "data": {"object": {
            "id": "cs_1", "client_reference_id": account.id, "payment_status": "paid",
            "customer": "cus_9",
            "metadata": {"lookup_key": "setwall_studio_monthly", "setwall_account": account.id},
        }},
    }
    result = await billing.handle_event(event, store)
    assert "studio" in result
    assert store.accounts[account.id]["tier"] == "studio"
    ent = await store.entitlement(account.id)
    assert ent["refs_cap"] == TIER_CAPS["studio"]["refs_cap"]
    assert ent["credits"] == 275  # 25 opening + 250 grant
    assert store.accounts[account.id]["stripe_customer_id"] == "cus_9"


async def test_credit_pack_adds_credits_without_touching_tier():
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", "free")
    event = {
        "id": "evt_2", "type": "checkout.session.completed",
        "data": {"object": {
            "id": "cs_2", "client_reference_id": account.id, "payment_status": "paid",
            "metadata": {"lookup_key": "setwall_credits_100", "setwall_account": account.id},
        }},
    }
    await billing.handle_event(event, store)
    assert store.accounts[account.id]["tier"] == "free"
    assert (await store.entitlement(account.id))["credits"] == 125  # 25 opening + 100 top-up


async def test_subscription_deleted_downgrades_but_keeps_library():
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", "auteur")
    await store.charge_refs(account.id, 5000, kind="refs:test")
    event = {
        "id": "evt_3", "type": "customer.subscription.deleted",
        "data": {"object": {"id": "sub_1", "metadata": {"setwall_account": account.id}}},
    }
    await billing.handle_event(event, store)
    ent = await store.entitlement(account.id)
    assert store.accounts[account.id]["tier"] == "free"
    assert ent["refs_cap"] == TIER_CAPS["free"]["refs_cap"]
    assert ent["refs_kept"] == 5000  # the library stands; only growth stops


async def test_unsigned_webhook_is_refused(monkeypatch):
    monkeypatch.setenv("STRIPE_WEBHOOK_SECRET", "whsec_test")
    with pytest.raises(SetwallError, match="signature"):
        await billing.process_webhook(b"{}", "t=1,v1=bad", FakeStore())


# ── the doctrine, as a test ──────────────────────────────────────────────


def test_catalog_is_the_validated_ladder():
    """The catalog amounts are pinned; a drive-by edit to CATALOG should have
    to argue with this test."""
    c = billing.CATALOG
    assert c["setwall_studio_monthly"]["amount"] == 2900
    assert c["setwall_auteur_monthly"]["amount"] == 8900
    assert c["setwall_credits_100"]["amount"] == 1500
    assert c["setwall_credits_100"]["credits"] == 100  # $0.15/credit exactly
    assert TIER_CAPS["studio"]["monthly_credits"] == 250
    assert TIER_CAPS["auteur"]["monthly_credits"] == 1_000
    # References kept is a guardrail, seats are the tier axis, projects are
    # unlimited (BILLING_DESIGN "Why the project cap had to go").
    assert TIER_CAPS["free"]["refs_cap"] == 1_000
    assert TIER_CAPS["studio"]["refs_cap"] == 50_000
    assert TIER_CAPS["auteur"]["refs_cap"] == 250_000
    assert [TIER_CAPS[t]["seats_cap"] for t in ("free", "studio", "auteur")] == [1, 1, 3]
    assert all(TIER_CAPS[t]["projects_cap"] is None for t in TIER_CAPS)


# ── tenancy and billing invariants, as regression tests ──────────────────


async def test_webhook_replay_grants_exactly_once():
    """Stripe redelivers events; the ledger-first gate must make the second
    delivery a no-op. The pre-fix code minted credits on every retry."""
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", "free")
    event = {
        "id": "evt_r", "type": "checkout.session.completed",
        "data": {"object": {
            "id": "cs_r", "client_reference_id": account.id, "payment_status": "paid",
            "metadata": {"lookup_key": "setwall_credits_100", "setwall_account": account.id},
        }},
    }
    await billing.handle_event(event, store)
    second = await billing.handle_event(event, store)
    assert "duplicate" in second
    # 25 opening + one 100 top-up, not two
    assert (await store.entitlement(account.id))["credits"] == 125


async def test_completed_and_async_succeeded_share_one_grant():
    """Both events fire for one delayed-payment session; idempotency keys on
    the SESSION id, so together they grant once."""
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", "free")
    base = {
        "id": "cs_async", "client_reference_id": account.id, "payment_status": "paid",
        "metadata": {"lookup_key": "setwall_credits_100", "setwall_account": account.id},
    }
    await billing.handle_event(
        {"id": "evt_1", "type": "checkout.session.completed", "data": {"object": base}}, store
    )
    await billing.handle_event(
        {"id": "evt_2", "type": "checkout.session.async_payment_succeeded",
         "data": {"object": base}},
        store,
    )
    assert (await store.entitlement(account.id))["credits"] == 125  # 25 opening + 100 top-up


async def test_unpaid_session_grants_nothing():
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", "free")
    event = {
        "id": "evt_u", "type": "checkout.session.completed",
        "data": {"object": {
            "id": "cs_u", "client_reference_id": account.id, "payment_status": "unpaid",
            "metadata": {"lookup_key": "setwall_studio_monthly", "setwall_account": account.id},
        }},
    }
    result = await billing.handle_event(event, store)
    assert "awaiting" in result
    assert store.accounts[account.id]["tier"] == "free"


async def test_deleting_a_different_tiers_sub_does_not_downgrade():
    """User upgraded Studio->Auteur via a second subscription, then canceled
    the old Studio sub. The Auteur tier they still pay for must survive."""
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", "auteur")
    event = {
        "id": "evt_d", "type": "customer.subscription.deleted",
        "data": {"object": {
            "id": "sub_old", "metadata": {"setwall_account": account.id},
            "items": {"data": [{"price": {"lookup_key": "setwall_studio_monthly"}}]},
        }},
    }
    result = await billing.handle_event(event, store)
    assert "ignored" in result
    assert store.accounts[account.id]["tier"] == "auteur"


async def test_subscription_unpaid_status_revokes():
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", "studio")
    event = {
        "id": "evt_s", "type": "customer.subscription.updated",
        "data": {"object": {
            "id": "sub_1", "status": "unpaid", "metadata": {"setwall_account": account.id},
        }},
    }
    await billing.handle_event(event, store)
    assert store.accounts[account.id]["tier"] == "free"
    assert (await store.entitlement(account.id))["refs_cap"] == TIER_CAPS["free"]["refs_cap"]


def test_signature_accepts_any_v1_during_secret_roll():
    raw, sig = _signed({"type": "x"}, "whsec_new")
    stale_first = sig.replace("v1=", "v1=00deadbeef00,v1=", 1)
    assert billing.verify_signature(raw, stale_first, "whsec_new")
    assert not billing.verify_signature(raw, "t=notanumber,v1=zz", "whsec_new")


def test_account_resolution_precedes_every_use():
    """Invariant: any pipeline tool that touches `account.` must have
    resolved it earlier in its own body."""
    import ast
    import inspect

    from setwall import pipeline

    src = inspect.getsource(pipeline)
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if not isinstance(node, ast.AsyncFunctionDef):
            continue
        if not any("mcp.tool" in ast.unparse(d) for d in node.decorator_list):
            continue
        uses = [
            n.lineno for n in ast.walk(node)
            if isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name) and n.value.id == "account"
        ]
        if not uses:
            continue
        resolves = [
            n.lineno for n in ast.walk(node)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id == "resolve_cached"
        ] + [
            n.lineno for n in ast.walk(node)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id == "require_owner"
        ]
        assert resolves and min(resolves) < min(uses), (
            f"{node.name} uses `account` before resolving it"
        )


def test_every_board_read_names_its_caller():
    """Invariant: ``_board_hashes`` is the tenancy check for board data, so
    every call passes an account, never a literal ``None``, and a tool's
    call passes the account that tool resolved."""
    import ast
    from pathlib import Path

    import setwall

    calls = 0
    for path in Path(setwall.__file__).parent.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "_board_hashes"):
                continue
            calls += 1
            where = f"{path.name}:{node.lineno}"
            assert len(node.args) == 3 and not node.keywords, where
            caller = node.args[2]
            assert not (isinstance(caller, ast.Constant) and caller.value is None), where
        if path.name == "pipeline.py":
            for fn in ast.walk(tree):
                if not isinstance(fn, ast.AsyncFunctionDef):
                    continue
                if not any("mcp.tool" in ast.unparse(d) for d in fn.decorator_list):
                    continue
                for node in ast.walk(fn):
                    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                            and node.func.id == "_board_hashes"):
                        assert ast.unparse(node.args[2]) == "account", (
                            f"{fn.name} reads a board as {ast.unparse(node.args[2])}"
                        )
    assert calls >= 8


async def test_a_board_read_without_a_caller_is_refused():
    from setwall import pipeline

    with pytest.raises(SetwallError, match="without an account"):
        await pipeline._board_hashes(None, "https://example.com/board", None)


def test_sponsor_url_only_without_stripe(monkeypatch):
    """No Stripe key + a sponsor URL → the sponsor link; Stripe set → None."""
    from setwall.pipeline import sponsor_url_if_unpaid

    monkeypatch.delenv("STRIPE_SECRET_KEY", raising=False)
    monkeypatch.delenv("SETWALL_SPONSOR_URL", raising=False)
    assert sponsor_url_if_unpaid() is None
    monkeypatch.setenv("SETWALL_SPONSOR_URL", " https://github.com/sponsors/x ")
    assert sponsor_url_if_unpaid() == "https://github.com/sponsors/x"
    monkeypatch.setenv("STRIPE_SECRET_KEY", "sk_test_1")
    assert sponsor_url_if_unpaid() is None


async def test_checkout_refuses_without_return_addresses(monkeypatch):
    """The server serves no pages, so Checkout has no default place to send a
    buyer back to. The refusal comes before any Stripe request."""
    monkeypatch.setenv("STRIPE_SECRET_KEY", "sk_test_placeholder")
    monkeypatch.delenv("SETWALL_CHECKOUT_SUCCESS_URL", raising=False)
    monkeypatch.delenv("SETWALL_CHECKOUT_CANCEL_URL", raising=False)

    async def no_network(*args, **kwargs):
        raise AssertionError("Stripe must not be called without return addresses")

    monkeypatch.setattr(billing, "_stripe", no_network)
    with pytest.raises(SetwallError, match="SETWALL_CHECKOUT_SUCCESS_URL"):
        await billing.checkout_url("acct-1", "a@example.com", "setwall_studio_monthly")
    monkeypatch.setenv("SETWALL_CHECKOUT_SUCCESS_URL", "https://app.example.test/paid")
    monkeypatch.setenv("SETWALL_CHECKOUT_CANCEL_URL", "https://app.example.test/")
    assert billing.checkout_return_urls() == (
        "https://app.example.test/paid", "https://app.example.test/",
    )
