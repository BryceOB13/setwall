"""The managed render, where it actually happens: ``pipeline.generate_from_refs``.

``tests/test_managed.py`` proves the *decision* — who is eligible, what a
render costs in credits, what the receipt line may and may not say. Nothing
proved the *path*: that the credits are spent immediately before the only
step that costs the operator anything, that they come back when the render
does not, that a priced decision never reroutes onto an unpriced fallback,
and that the money is settled exactly once on every exit.

Those are the ways this could quietly become "we sold you a render and kept
the money": a spend on a path that returns early, a refund that fires twice,
a refund that never fires because the adapter raised instead of returning a
failed job, or a fallback chain that runs a model nobody priced on the
operator's key. One test each.

The render itself is never called: ``generate_with_routing`` is replaced, so
these tests spend no provider time and assert only on the bookkeeping around
it.
"""

from __future__ import annotations

from typing import Any

import pytest

from setwall.exceptions import SetwallError
from setwall.generation import ImageRef
from setwall.generation.job import GenerationJob, JobState
from setwall.generation.narrowing import RoutingReport
from setwall.generation.registry import get_registry
from setwall.generation.transport import WireForm, WireImage
from setwall.identity import Account
from setwall.managed import DEFAULT_POLICY, ROUTE_MANAGED, managed_eligible
from setwall.pipeline import generate_from_refs

SEEDANCE = "fal/seedance_2_5_ref2v"


# ── doubles ──────────────────────────────────────────────────────────────


class _Accounts:
    """The account store, recording money moves in the order they happen."""

    def __init__(self) -> None:
        self.moves: list[tuple[str, str, int, str]] = []
        self.fail_refund = False

    async def spend_credits(self, account_id: str, credits: int, *, kind: str) -> None:
        self.moves.append(("spend", account_id, credits, kind))

    async def refund_credits(self, account_id: str, credits: int, *, kind: str) -> None:
        if self.fail_refund:
            raise RuntimeError("PostgREST is down")
        self.moves.append(("refund", account_id, credits, kind))

    @property
    def kinds(self) -> list[str]:
        return [f"{move}:{kind}" for move, _, _, kind in self.moves]


class _Db:
    """Enough aiosqlite surface for the ledger insert the core always writes."""

    def __init__(self) -> None:
        self.commits = 0

    async def commit(self) -> None:
        self.commits += 1


def _keyless() -> Account:
    """A token account with no provider key: the managed path's user."""
    return Account(id="acct_new", email="first@example.com", tier="free")


def _profile(key: str = SEEDANCE) -> Any:
    return get_registry().get(key)


def _decision(profile: Any = None, **kw: Any) -> Any:
    decision = managed_eligible(_keyless(), profile or _profile(), DEFAULT_POLICY, **kw)
    assert decision.route == ROUTE_MANAGED, decision.reason
    return decision


def _refs() -> list[ImageRef]:
    return [ImageRef(public_url="https://cdn.example/a.png", mime="image/png", origin="test")]


def _job(state: JobState = JobState.SUCCEEDED, **kw: Any) -> GenerationJob:
    return GenerationJob(
        request_id="req_1", state=state, model_key=SEEDANCE, duration_s=5.0,
        output_url="https://cdn.example/out.mp4", **kw,
    )


@pytest.fixture
def core(monkeypatch):
    """Everything under ``generate_from_refs`` except the money, stubbed.

    Returns a dict the test reads afterwards: ``chain`` is the profile list
    the router was handed (the reroute question), ``call`` the per-profile
    callable (so a test can invoke it and see the key check), ``ledger`` the
    asset row the core wrote.
    """
    seen: dict[str, Any] = {"job": _job()}

    async def resolve_many(self, refs, profile):
        return [
            WireImage(form=WireForm.HTTPS_URL, value=ref.public_url or "", via="public_url")
            for ref in refs
        ]

    async def routing(images, profiles, call, **kw):
        if seen.get("routing") is not None:
            return await seen["routing"](images, profiles, call, **kw)
        seen["chain"] = [p.key for p in profiles]
        seen["call"] = call
        if isinstance(seen["job"], Exception):
            raise seen["job"]
        return seen["job"], RoutingReport(attempted=(profiles[0].key,),
                                          succeeded_with=profiles[0].key)

    async def insert_asset(db, **kw):
        seen["ledger"] = kw
        return 42

    monkeypatch.setattr("setwall.generation.TransportResolver.resolve_many", resolve_many)
    monkeypatch.setattr("setwall.pipeline.generate_with_routing", routing)
    monkeypatch.setattr("setwall.database.insert_asset", insert_asset)
    return seen


async def _run(core_, accounts, *, managed=None, dry_run=False, profile=None, **kw):
    return await generate_from_refs(
        _Db(), _keyless(), profile or _profile(), _refs(), "a slow push through fog",
        managed=managed, accounts=accounts, dry_run=dry_run, **kw,
    )


# ── the spend ────────────────────────────────────────────────────────────


async def test_credits_are_spent_before_the_render_and_only_once(core):
    """Order matters: an upload rides the operator's key inside the render."""
    accounts = _Accounts()
    decision = _decision()
    core["paid_when_called"] = None

    async def watch(images, profiles, call, **kw):
        core["paid_when_called"] = list(accounts.moves)
        core["chain"] = [p.key for p in profiles]
        core["call"] = call
        return core["job"], RoutingReport(attempted=(profiles[0].key,),
                                          succeeded_with=profiles[0].key)

    core["routing"] = watch

    await _run(core, accounts, managed=decision)

    assert core["paid_when_called"] == [("spend", "acct_new", decision.credits,
                                         decision.ledger_kind)]
    assert accounts.moves == core["paid_when_called"]  # nothing moved after


async def test_a_delivered_render_keeps_the_charge_and_says_so(core):
    accounts = _Accounts()
    decision = _decision()

    result = await _run(core, accounts, managed=decision)

    assert accounts.kinds == [f"spend:{decision.ledger_kind}"]
    assert result["managed"] == decision.describe()
    assert result["receipt"]["managed"]["refunded"] is False
    assert result["receipt_text"]
    import json

    ledger = json.loads(core["ledger"]["metadata_json"])
    assert ledger["managed"] == decision.describe()


async def test_an_unmanaged_render_carries_no_managed_block_and_moves_no_money(core):
    accounts = _Accounts()

    result = await _run(core, accounts)

    assert accounts.moves == []
    assert result["managed"] is None
    assert "managed" not in result["receipt"]


# ── the refunds ──────────────────────────────────────────────────────────


async def test_a_render_that_did_not_succeed_gives_the_credits_back(core):
    accounts = _Accounts()
    decision = _decision()
    core["job"] = _job(JobState.FAILED, error="provider said no")

    result = await _run(core, accounts, managed=decision)

    assert accounts.kinds == [f"spend:{decision.ledger_kind}", f"refund:{decision.refund_kind}"]
    assert result["receipt"]["managed"]["refunded"] is True


async def test_a_raising_render_refunds_exactly_once_and_re_raises(core):
    accounts = _Accounts()
    decision = _decision()
    core["job"] = SetwallError("the provider hung up")

    with pytest.raises(SetwallError, match="hung up"):
        await _run(core, accounts, managed=decision)

    assert accounts.kinds == [f"spend:{decision.ledger_kind}", f"refund:{decision.refund_kind}"]


async def test_a_refund_that_itself_fails_does_not_mask_the_render_error(core, caplog):
    accounts = _Accounts()
    accounts.fail_refund = True
    decision = _decision()
    core["job"] = SetwallError("the provider hung up")

    with pytest.raises(SetwallError, match="hung up"):
        await _run(core, accounts, managed=decision)

    assert "managed refund failed" in caplog.text


# ── the routing ──────────────────────────────────────────────────────────


async def test_a_managed_render_never_reroutes_onto_an_unpriced_fallback(core):
    profile = _profile()
    assert profile.fallbacks, "this test needs a profile that declares fallbacks"

    await _run(core, _Accounts(), managed=_decision(profile=profile), profile=profile)
    assert core["chain"] == [profile.key]

    await _run(core, _Accounts(), profile=profile)
    assert core["chain"][0] == profile.key
    assert len(core["chain"]) > 1


async def test_the_managed_call_reaches_the_provider_without_a_stored_key(core, monkeypatch):
    """The one case a keyless token account may run: it was priced and paid.

    The adapter is constructed with ``api_key=None``, which is how it falls
    through to the operator's own environment credential. Every other keyless
    account is refused before this point.
    """
    sent: dict[str, Any] = {}

    class _Adapter:
        def __init__(self, api_key: str | None = None) -> None:
            sent["api_key"] = api_key

        async def execute(self, profile, wire, scene, resolved, **kw):
            sent["ran"] = profile.key
            return _job()

    # Patched before the run: the per-profile callable closes over the adapter
    # table built inside generate_from_refs.
    monkeypatch.setattr("setwall.pipeline.FalAdapter", _Adapter)

    await _run(core, _Accounts(), managed=_decision())
    job = await core["call"](_profile(), _refs())

    assert job.state is JobState.SUCCEEDED
    assert sent["ran"] == SEEDANCE
    assert sent["api_key"] is None


async def test_a_keyless_account_without_a_managed_decision_is_still_refused(core):
    await _run(core, _Accounts())
    call = core["call"]

    with pytest.raises(SetwallError, match="store_provider_key"):
        await call(_profile(), _refs())


# ── the paths that must not spend ────────────────────────────────────────


async def test_a_dry_run_reports_the_decision_and_spends_nothing(core):
    accounts = _Accounts()
    decision = _decision()

    result = await _run(core, accounts, managed=decision, dry_run=True)

    assert result["dry_run"] is True
    assert result["managed"] == decision.describe()
    assert accounts.moves == []


async def test_a_managed_render_without_an_account_store_raises_before_spending(core):
    with pytest.raises(SetwallError, match="account store"):
        await _run(core, None, managed=_decision())
    assert "chain" not in core  # the router was never reached


# ── the gate in generate_video ───────────────────────────────────────────


async def test_the_gate_pins_the_duration_it_priced_and_hands_the_decision_down(monkeypatch):
    """What was priced is what is sent.

    ``managed_eligible`` may pin or clamp the duration (a model that rounds a
    3 second ask up to 5 is priced at 5). The gate therefore overwrites
    ``duration_s`` with the decision's, and the render core receives both the
    decision and the account store, because it is the core that spends.
    """
    import setwall.pipeline as pipeline

    decision = _decision(duration_s=3.0)  # what the caller asks, repriced
    accounts = _Accounts()
    seen: dict[str, Any] = {}

    async def fake_core(db, account, profile, ordered, scene, **kw):
        seen.update(kw)
        return {"job": {"state": "succeeded"}, "sent": {"model": profile.key}}

    async def fake_select(board_url, scene, **kw):
        return {"selection": {"images": []}}

    async def fake_hashes(db, board_url, account):
        return [], {}

    async def fake_board(db, board_url):
        return {"id": 1}

    async def fake_count(store, account_id):
        return 0

    monkeypatch.setattr(pipeline, "resolve_cached", lambda ctx: _awaitable(_keyless()))
    monkeypatch.setattr(pipeline, "_get_lifespan_context",
                        lambda ctx: {"db": _Db(), "accounts": accounts})
    monkeypatch.setattr(pipeline, "active_policy", lambda: DEFAULT_POLICY)
    monkeypatch.setattr(pipeline, "count_managed_renders", fake_count)
    monkeypatch.setattr(pipeline, "select_references", fake_select)
    monkeypatch.setattr(pipeline, "_board_hashes", fake_hashes)
    monkeypatch.setattr(pipeline, "get_board_by_url", fake_board)
    monkeypatch.setattr(pipeline, "generate_from_refs", fake_core)

    out = await pipeline.generate_video("https://board", "a slow push", model=SEEDANCE,
                                        duration_s=3.0, ctx=None)

    assert "error" not in out
    assert seen["managed"] == decision
    assert seen["accounts"] is accounts
    assert seen["duration_s"] == decision.duration_s
    assert seen["duration_s"] != 3.0  # the ask was repriced, not passed through


async def test_the_gate_refuses_when_the_allowance_is_off(monkeypatch):
    """The hosted default: no key, no renders, and a refusal that says what to do."""
    import setwall.pipeline as pipeline
    from setwall.managed import MANAGED_RENDERS_ENV

    monkeypatch.delenv(MANAGED_RENDERS_ENV, raising=False)
    reached = False

    async def fake_select(board_url, scene, **kw):
        nonlocal reached
        reached = True
        return {"selection": {"images": []}}

    monkeypatch.setattr(pipeline, "resolve_cached", lambda ctx: _awaitable(_keyless()))
    monkeypatch.setattr(pipeline, "_get_lifespan_context",
                        lambda ctx: {"db": _Db(), "accounts": _Accounts()})
    monkeypatch.setattr(pipeline, "select_references", fake_select)

    out = await pipeline.generate_video("https://board", "a slow push", model=SEEDANCE,
                                        ctx=None)

    assert "store_provider_key" in out["message"]
    assert not reached  # refused before selection, so nothing was spent or served


def _awaitable(value: Any) -> Any:
    """A coroutine already holding ``value``, for patching an async helper."""

    async def _coro() -> Any:
        return value

    return _coro()
