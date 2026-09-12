"""The meter: seats are the tier axis, projects are
unlimited, references kept is a guardrail.

What is pinned here and why:

- Cap enforcement for projects and seats at every tier, including the
  unlimited (NULL) case, against the in-memory mirror of the RPCs.
- The named-error contract across the SQL/Python seam: the migration raises
  PROJECTS_CAP / SEATS_CAP and ``AccountStore._rpc`` translates exactly those
  names, checked on the real HTTP code path with a fake transport.
- A downgrade leaves ``projects_used`` and ``seats_used`` untouched, as
  ``refs_kept`` is: the work stands, only growth stops.
- Checkout descriptions are DERIVED from TIER_CAPS. A typed description
  can drift from the grants, and Checkout is the one surface where a wrong
  number is a claim made to a buyer.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import httpx
import pytest

from setwall import billing, identity
from setwall.exceptions import SetwallError
from setwall.identity import TIER_CAPS, AccountStore, entitlement_caps
from tests.test_billing_identity import FakeStore

REPO = Path(__file__).resolve().parents[1]
MIGRATION = REPO / "supabase" / "migrations" / "20260902_03_setwall_project_seat_meter.sql"


# ── the ladder ────────────────────────────────────────────────────────────


def test_tier_caps_carry_projects_and_seats_with_explicit_unlimited():
    """Unlimited is None, which lands as SQL NULL. A large integer would still
    be a number a buyer can hit and a number Checkout would print."""
    for tier, caps in TIER_CAPS.items():
        for key in ("projects_cap", "seats_cap"):
            assert key in caps, f"{tier} lacks {key}"
            value = caps[key]
            assert value is None or (isinstance(value, int) and 0 < value < 1_000), (
                f"{tier}.{key}={value!r}"
            )


def test_ladder_matches_billing_design():
    """BILLING_DESIGN's ladder: seats 1 / 1 / 3, projects unlimited everywhere
    ("Why the project cap had to go": a project cap pays users to merge
    unrelated worlds into one retrieval pool, degrading the ranking that is
    the product)."""
    assert [TIER_CAPS[t]["seats_cap"] for t in ("free", "studio", "auteur")] == [1, 1, 3]
    assert all(TIER_CAPS[t]["projects_cap"] is None for t in TIER_CAPS)


def test_entitlement_caps_is_keyed_like_the_columns():
    row = entitlement_caps("auteur")
    assert set(row) == {"refs_cap", "video_keep_allowed", "projects_cap", "seats_cap"}
    assert row["seats_cap"] == 3 and row["projects_cap"] is None
    with pytest.raises(SetwallError, match="Unknown tier"):
        entitlement_caps("enterprise")


# ── caps land on the row ──────────────────────────────────────────────────


@pytest.mark.parametrize("tier", ["free", "studio", "auteur"])
async def test_new_account_lands_every_cap(tier: str):
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", tier)
    ent = await store.entitlement(account.id)
    for key, want in entitlement_caps(tier).items():
        assert ent[key] == want, f"{tier}.{key}"
    assert ent["projects_used"] == 0
    assert ent["seats_used"] == 1  # the owner occupies a seat


@pytest.mark.parametrize("tier", ["studio", "auteur"])
async def test_checkout_lands_seat_and_project_caps(tier: str):
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", "free")
    event = {
        "id": "evt_1", "type": "checkout.session.completed",
        "data": {"object": {
            "id": f"cs_{tier}", "client_reference_id": account.id, "payment_status": "paid",
            "metadata": {"lookup_key": f"setwall_{tier}_monthly", "setwall_account": account.id},
        }},
    }
    await billing.handle_event(event, store)
    ent = await store.entitlement(account.id)
    assert ent["seats_cap"] == TIER_CAPS[tier]["seats_cap"]
    assert ent["projects_cap"] is None
    assert ent["refs_cap"] == TIER_CAPS[tier]["refs_cap"]


async def test_credit_topup_does_not_touch_caps():
    """A grant that does not move the tier must not re-apply (or NULL out)
    the seat and project caps — the SQL keys that on p_tier."""
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", "auteur")
    event = {
        "id": "evt_2", "type": "checkout.session.completed",
        "data": {"object": {
            "id": "cs_topup", "client_reference_id": account.id, "payment_status": "paid",
            "metadata": {"lookup_key": "setwall_credits_100", "setwall_account": account.id},
        }},
    }
    await billing.handle_event(event, store)
    ent = await store.entitlement(account.id)
    assert ent["seats_cap"] == 3 and ent["credits"] == 1_100


async def test_plan_change_reconciles_every_cap():
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", "studio")
    event = {
        "id": "evt_3", "type": "customer.subscription.updated",
        "data": {"object": {
            "id": "sub_1", "status": "active", "metadata": {"setwall_account": account.id},
            "items": {"data": [{"price": {"lookup_key": "setwall_auteur_monthly"}}]},
        }},
    }
    await billing.handle_event(event, store)
    ent = await store.entitlement(account.id)
    assert store.accounts[account.id]["tier"] == "auteur"
    assert ent["seats_cap"] == 3 and ent["refs_cap"] == TIER_CAPS["auteur"]["refs_cap"]


# ── seat enforcement ──────────────────────────────────────────────────────


@pytest.mark.parametrize("tier", ["free", "studio"])
async def test_single_seat_tiers_refuse_the_first_invite(tier: str):
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", tier)
    with pytest.raises(SetwallError, match=r"[Ss]eat"):
        await store.charge_seat(account.id, kind="seat:invite")
    assert (await store.entitlement(account.id))["seats_used"] == 1


async def test_auteur_seats_enforced_at_three():
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", "auteur")
    await store.charge_seat(account.id, kind="seat:invite")
    await store.charge_seat(account.id, kind="seat:invite")
    with pytest.raises(SetwallError, match=r"[Ss]eat"):
        await store.charge_seat(account.id, kind="seat:invite")
    assert (await store.entitlement(account.id))["seats_used"] == 3  # refused charge moved nothing


async def test_release_seat_reopens_a_slot_but_never_evicts_the_owner():
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", "auteur")
    await store.charge_seat(account.id, 2, kind="seat:invite")
    await store.release_seat(account.id, kind="seat:remove")
    await store.charge_seat(account.id, kind="seat:invite")  # the freed slot
    await store.release_seat(account.id, 10, kind="seat:remove")
    assert (await store.entitlement(account.id))["seats_used"] == 1


async def test_unlimited_seats_never_refuse():
    """NULL cap = unlimited in the WHERE clause (Enterprise 'everyone')."""
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", "auteur")
    await store.set_tier_caps(
        account.id, "auteur", refs_cap=250_000, video=True, projects_cap=None, seats_cap=None
    )
    await store.charge_seat(account.id, 500, kind="seat:invite")
    assert (await store.entitlement(account.id))["seats_used"] == 501


# ── project enforcement ───────────────────────────────────────────────────


@pytest.mark.parametrize("tier", ["free", "studio", "auteur"])
async def test_projects_are_unlimited_on_every_tier(tier: str):
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", tier)
    await store.charge_project(account.id, 1_000, kind="project:create")
    assert (await store.entitlement(account.id))["projects_used"] == 1_000


async def test_project_cap_is_enforced_when_one_is_set():
    """No tier caps projects today; the machinery must still hold if the
    number ever becomes non-NULL, because it is data, not code."""
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", "studio")
    await store.set_tier_caps(
        account.id, "studio", refs_cap=50_000, video=True, projects_cap=2, seats_cap=1
    )
    await store.charge_project(account.id, kind="project:create")
    await store.charge_project(account.id, kind="project:create")
    with pytest.raises(SetwallError, match=r"[Pp]roject"):
        await store.charge_project(account.id, kind="project:create")
    assert (await store.entitlement(account.id))["projects_used"] == 2
    await store.release_project(account.id, kind="project:archive")
    await store.charge_project(account.id, kind="project:create")
    await store.release_project(account.id, 99, kind="project:archive")
    assert (await store.entitlement(account.id))["projects_used"] == 0


async def test_charge_project_dedupes_on_idempotency_key():
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", "free")
    first = await store.charge_project(account.id, kind="project:create", idem="proj:abc")
    second = await store.charge_project(account.id, kind="project:create", idem="proj:abc")
    assert first["status"] == "applied" and second["status"] == "duplicate"
    assert (await store.entitlement(account.id))["projects_used"] == 1


# ── downgrade ─────────────────────────────────────────────────────────────


async def test_downgrade_leaves_projects_and_seats_used_untouched():
    """The library stands; only growth stops — for projects and seats exactly
    as for refs_kept. An over-cap account after a downgrade cannot add, but
    nothing it built is taken away."""
    store = FakeStore()
    account, _ = await store.create_account("a@example.com", "auteur")
    await store.charge_project(account.id, 7, kind="project:create")
    await store.charge_seat(account.id, 2, kind="seat:invite")
    event = {
        "id": "evt_d", "type": "customer.subscription.deleted",
        "data": {"object": {"id": "sub_1", "metadata": {"setwall_account": account.id}}},
    }
    await billing.handle_event(event, store)
    ent = await store.entitlement(account.id)
    assert store.accounts[account.id]["tier"] == "free"
    assert ent["seats_cap"] == 1 and ent["projects_cap"] is None
    assert ent["projects_used"] == 7
    assert ent["seats_used"] == 3
    with pytest.raises(SetwallError, match=r"[Ss]eat"):
        await store.charge_seat(account.id, kind="seat:invite")
    await store.charge_project(account.id, kind="project:create")  # still unlimited


# ── the SQL/Python seam ───────────────────────────────────────────────────


class _FakeAsyncClient:
    """Stands in for httpx.AsyncClient so the REAL _rpc translation runs."""

    def __init__(self, response: httpx.Response) -> None:
        self._response = response

    async def __aenter__(self) -> _FakeAsyncClient:
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    async def post(self, *args: object, **kwargs: object) -> httpx.Response:
        return self._response


@pytest.mark.parametrize(
    ("named_error", "expected"),
    [
        ("PROJECTS_CAP", "Project cap"),
        ("SEATS_CAP", "Seat cap"),
        ("REFS_CAP", "Reference cap"),
        ("NO_CREDITS", "credits"),
    ],
)
async def test_rpc_translates_named_postgres_errors(monkeypatch, named_error: str, expected: str):
    body = f'{{"code":"P0001","message":"{named_error}","details":null,"hint":null}}'
    response = httpx.Response(400, text=body)
    monkeypatch.setattr(identity.httpx, "AsyncClient", lambda **kw: _FakeAsyncClient(response))
    store = AccountStore()
    with pytest.raises(SetwallError, match=expected):
        await store._rpc("charge_seat", {"p_account": "x", "p_n": 1, "p_kind": "t", "p_idem": None})


def test_migration_raises_exactly_what_identity_translates():
    """The named errors are the contract between the SQL and the client;
    both halves are text in this repo, so keep them in step here."""
    sql = MIGRATION.read_text()
    translator = inspect.getsource(AccountStore._rpc)
    for name in ("PROJECTS_CAP", "SEATS_CAP"):
        assert f"raise exception '{name}'" in sql, name
        assert name in translator, name
    for fn in ("charge_project", "release_project", "charge_seat", "release_seat"):
        assert f"function setwall.{fn}(" in sql, fn
        assert hasattr(AccountStore, fn), fn
    # NULL cap = unlimited, enforced in the WHERE clause, not app-side.
    assert "(projects_cap is null or projects_used + p_n <= projects_cap)" in sql
    assert "(seats_cap is null or seats_used + p_n <= seats_cap)" in sql
    # The owner's seat is never released.
    assert "greatest(1, seats_used - p_n)" in sql
    # apply_grant grew two parameters; the old overload must be dropped or
    # PostgREST sees an ambiguous call.
    old_signature = "setwall.apply_grant(uuid,text,text,text,int,text,int,boolean)"
    assert f"drop function if exists {old_signature}" in sql


# ── Checkout says what the code grants ────────────────────────────────────


def _numbers_before(desc: str, noun: str) -> list[int]:
    return [int(m.replace(",", "")) for m in re.findall(rf"([\d,]+) {noun}", desc)]


@pytest.mark.parametrize("lookup", ["setwall_studio_monthly", "setwall_auteur_monthly"])
def test_catalog_descriptions_match_tier_caps(lookup: str):
    """Every number Checkout shows is the number the entitlement row gets.
    The stale-description bug (descriptions quoting the pre-2026-08-31
    grants) must not be reintroducible by editing one and not the other."""
    spec = billing.CATALOG[lookup]
    caps = TIER_CAPS[spec["tier"]]
    desc = spec["description"]
    assert _numbers_before(desc, "references kept") == [caps["refs_cap"]]
    assert _numbers_before(desc, "planning credits") == [caps["monthly_credits"]]
    if caps["seats_cap"] is None:
        assert "unlimited seats" in desc
    else:
        assert _numbers_before(desc, "seats?") == [caps["seats_cap"]]
    if caps["projects_cap"] is None:
        assert "unlimited projects" in desc
        assert not _numbers_before(desc, "projects?")
    else:
        assert _numbers_before(desc, "projects?") == [caps["projects_cap"]]
    assert ("kept videos" in desc) == caps["video_keep"]


def test_catalog_descriptions_are_derived_not_typed():
    """The structural fix: the literal in CATALOG IS tier_description(), so
    there is no second copy of the numbers to fall behind."""
    for spec in billing.CATALOG.values():
        if spec.get("tier"):
            assert spec["description"] == billing.tier_description(spec["tier"])
    assert billing.tier_description("auteur").endswith("references kept.")
    assert "1 seat," in billing.tier_description("studio")
    assert "3 seats," in billing.tier_description("auteur")


async def test_sync_catalog_descriptions_posts_only_on_drift(monkeypatch):
    """ensure_catalog never edits a product, so the live description is only
    as fresh as the last sync; the sync must write drift and nothing else."""
    calls: list[tuple[str, str, dict | None]] = []
    auteur_desc = billing.CATALOG["setwall_auteur_monthly"]["description"]

    async def fake_stripe(method: str, path: str, data: dict | None = None) -> dict:
        calls.append((method, path, data))
        if method == "GET":
            return {"data": [
                {"lookup_key": "setwall_studio_monthly",
                 "product": {"id": "prod_s", "description": "10,000 references kept, stale"}},
                {"lookup_key": "setwall_auteur_monthly",
                 "product": {"id": "prod_a", "description": auteur_desc}},
            ]}
        return {"id": path.rsplit("/", 1)[-1]}

    monkeypatch.setattr(billing, "_stripe", fake_stripe)
    out = await billing.sync_catalog_descriptions()
    assert out == {
        "setwall_studio_monthly": "updated",
        "setwall_auteur_monthly": "unchanged",
        "setwall_credits_100": "absent",
    }
    posts = [c for c in calls if c[0] == "POST"]
    assert posts == [(
        "POST", "/products/prod_s",
        {"description": billing.CATALOG["setwall_studio_monthly"]["description"]},
    )]
    assert calls[0][1] == "/prices" and "expand[]" in (calls[0][2] or {})
