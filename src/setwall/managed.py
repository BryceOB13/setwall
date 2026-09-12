"""The managed allowance: a bounded number of first renders on the operator's key.

Generation runs on the caller's own provider key; that is the path
everything else uses. A mandatory key means a new account cannot render
until it has opened a provider account, so this module carries one optional
exception, as data:

- an account gets a SMALL, FIXED number of renders on the operator's key;
- only CHEAP, SHORT, PRICED profiles qualify — chosen off the real rates in
  ``providers.toml``, because an unpriced render cannot be charged honestly;
- each one is billed in the credits that already exist, at the provider's
  own rate converted at the documented top-up price and rounded UP to a
  whole credit, so the operator neither subsidises a render nor marks one
  up beyond the rounding stated on the receipt;
- the receipt says all of that in words, because the honesty rule is that a
  managed render must never look free and must never read as the server
  selling generation. Credits here cover the provider's bill on a borrowed
  key. They are not a price for the render.

Everything that decides is a pure function of the account, the profile and a
``ManagedPolicy``; nothing here touches the network except the ledger count,
which is one PostgREST read.

The allowance is OFF unless the operator turns it on. ``DEFAULT_POLICY`` is
the shape of the exception (which models, how long, how much); how many
renders an account actually gets comes from ``SETWALL_MANAGED_RENDERS`` through
``active_policy``, and an unset variable means zero, so a deployment that
says nothing runs every render on the caller's own key.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, replace
from decimal import ROUND_CEILING, Decimal
from typing import TYPE_CHECKING, Any, TypedDict, cast

from .billing import CATALOG
from .exceptions import SetwallError
from .generation.capabilities import GenParams
from .generation.negotiate import negotiate_duration
from .receipt import SETWALL_CHARGE_USD

if TYPE_CHECKING:
    from .generation.registry import ModelProfile, ModelRegistry

logger = logging.getLogger(__name__)

MANAGED_RENDERS_ENV = "SETWALL_MANAGED_RENDERS"
"""The switch. Unset, empty or ``0`` leaves the allowance off; a positive
integer is the number of renders an account may put on the operator's key."""


def _usd_per_credit_from_catalog() -> float:
    """The credit's dollar value, read off the Stripe catalog rather than retyped.

    ``setwall_credits_100`` is $15.00 for 100 credits. If that pack is ever
    re-priced, the managed rate follows it without a second edit — and a
    second copy of the number is exactly how a receipt starts lying.
    """
    spec = CATALOG["setwall_credits_100"]
    # The catalog is a loosely typed dict of Stripe specs; these two fields are
    # integers by construction (cents and a credit count), and a test holds
    # the derived value at $0.15 so a mistyped catalog cannot slip past.
    cents = cast("int", spec["amount"])
    credits = cast("int", spec["credits"])
    return cents / 100 / credits


USD_PER_CREDIT = _usd_per_credit_from_catalog()
"""$0.15 as of this writing — sourced from ``billing.CATALOG`` at import."""

LEDGER_KIND_PREFIX = "managed_render"
"""Every managed spend is ``managed_render:<model key>`` in ``usage_events``, so
the allowance is counted by prefix off the ledger and needs no new column."""

REFUND_KIND_PREFIX = "refund:managed_render"
"""Refund rows follow the repo's ``refund:<kind>`` convention. They do NOT match
the spend prefix, which is deliberate: a failed attempt still counts against
the allowance (see ``count_managed_renders``)."""

KEY_SOURCE = "setwall_managed_key"
"""``paid_by.key_source`` on a receipt for a managed render — a fourth value
beside the three ``receipt._paid_by`` knows, so nothing downstream can mistake
a managed render for a BYO one."""

MANAGED_KEY_BASIS = (
    "This render ran on the operator's provider key under the managed "
    "allowance: a fixed number of first renders per account, on cheap priced "
    "models only, billed in credits at the provider's rate rounded up to a "
    "whole credit. A stored key for the provider always takes precedence."
)

ROUTE_BYO = "byo"
ROUTE_MANAGED = "managed"
ROUTE_REFUSED = "refused"


class _Common(TypedDict):
    """The fields every decision from one ``managed_eligible`` call shares.

    Typed so the ``**common`` unpack into ``ManagedDecision`` is checked field
    by field rather than collapsing to ``dict[str, object]``.
    """

    profile_key: str
    provider: str
    renders_used: int
    renders_allowed: int
    usd_per_credit: float


@dataclass(frozen=True, slots=True)
class ManagedPolicy:
    """The managed allowance, as data.

    Attributes:
        renders_per_account: How many renders an account may put on the
            operator's key, ever. Zero is off, and is what ``active_policy``
            returns unless ``SETWALL_MANAGED_RENDERS`` says otherwise.
            Attempts count, not successes — the cap bounds the operator's
            exposure on their own key, and a provider may bill a refused request
            (``receipt.BILLED_REFUSAL_NOTE``).
        eligible_profiles: Registry keys that may ride the operator key.
            Written out explicitly so eligibility is reviewable in one place;
            ``eligible_by_rate`` derives the same set from the live rate table
            and the test suite holds the two equal, so a price change in
            ``providers.toml`` fails a test instead of silently admitting or
            evicting a model.
        max_duration_s: The longest managed render. Per-second models are
            pinned to this when the caller states no duration, because an
            unstated duration leaves the wire empty and the provider choosing
            — which cannot be priced before it runs.
        ceiling_usd: The most the provider may charge for one managed render,
            at the pinned duration. The rule that selects ``eligible_profiles``.
        operator_providers: Providers the operator holds a key for. A profile
            on any other provider has no key to fall through to.
        usd_per_credit: The credit's dollar value; defaults to the catalog's.
        minimum_credits: The floor. One credit is the smallest thing the ledger
            can move, and a zero-credit render would look free.
    """

    renders_per_account: int
    eligible_profiles: frozenset[str]
    max_duration_s: float
    ceiling_usd: float
    operator_providers: frozenset[str] = frozenset({"fal", "runway"})
    usd_per_credit: float = USD_PER_CREDIT
    minimum_credits: int = 1

    def __post_init__(self) -> None:
        if self.renders_per_account < 0:
            raise ValueError("renders_per_account cannot be negative")
        if self.usd_per_credit <= 0:
            raise ValueError("usd_per_credit must be positive")
        if self.minimum_credits < 1:
            # Zero credits would print as a render that cost nothing, which the
            # honesty rule forbids: managed renders must never look free.
            raise ValueError("minimum_credits must be at least 1")


DEFAULT_POLICY = ManagedPolicy(
    # Three is enough to see the claim: one render as selected, one after
    # re-ordering the same set, one after swapping a reference. It is not
    # enough to make a habit of — that is what a key is for.
    renders_per_account=3,
    # The rate table as of 2026-09-01 prices 4 of 24 profiles, all fal video.
    # At the 5s cap: hailuo_minimax $0.05, wan_i2v $0.075, seedance $0.485 —
    # inside the ceiling. veo3_i2v is $0.80 at its shortest option (4s) — out.
    # Seedance is in on purpose: it is generate_video's default and the
    # reference-to-video profile the selection path is fitted to.
    eligible_profiles=frozenset({
        "fal/hailuo_minimax",
        "fal/seedance_2_5_ref2v",
        "fal/wan_i2v",
    }),
    max_duration_s=5.0,
    ceiling_usd=0.50,
)


def active_policy() -> ManagedPolicy:
    """``DEFAULT_POLICY`` with the cap read from ``SETWALL_MANAGED_RENDERS``.

    Unset, empty or ``0`` is OFF: zero renders on the operator's key, which is
    the default, because generation runs on the caller's own key
    (a settled decision). A positive integer is the cap. Anything else, a
    negative number or a word, is OFF too, with a warning in the log rather
    than a crash on the front door or a silent allowance nobody meant.

    Read on every call, not at import, so a test or a redeploy that changes
    the variable is seen without a restart and nothing caches the answer.
    """
    raw = os.environ.get(MANAGED_RENDERS_ENV, "").strip()
    if not raw:
        return replace(DEFAULT_POLICY, renders_per_account=0)
    try:
        renders = int(raw)
    except ValueError:
        renders = -1
    if renders < 0:
        logger.warning(
            "%s=%r is not a whole number of renders; the managed allowance stays off",
            MANAGED_RENDERS_ENV,
            raw,
        )
        return replace(DEFAULT_POLICY, renders_per_account=0)
    return replace(DEFAULT_POLICY, renders_per_account=renders)


@dataclass(frozen=True, slots=True)
class ManagedDecision:
    """Whether one render may go on the operator's key, and on what terms.

    Attributes:
        route: ``byo`` (the caller's own key pays, as always), ``managed``
            (the operator's key pays, credits are charged) or ``refused``.
        reason: Why, in the words the caller reads. A refusal always names
            the way out: storing their own key.
        profile_key: The model asked for.
        provider: Its provider — the key that would be borrowed.
        renders_used: Managed attempts already on this account's ledger.
        renders_allowed: The policy's cap.
        credits: What this render costs in credits when managed; None otherwise.
        provider_estimate_usd: The rate-card estimate the credits were derived
            from; None when not managed.
        duration_s: The duration the render must be sent at when managed. This
            is the NEGOTIATED value — what the wire will carry and what the
            receipt's provider-cost line prices — never the raw request.
        duration_requested: What the caller asked for, when they asked. Kept so
            a substitution (seedance clamps 3s up to 4s) is printed rather than
            silently priced.
        duration_pinned: True when the caller stated none and the policy chose.
        usd_per_credit: The conversion the credits were priced at.
    """

    route: str
    reason: str
    profile_key: str
    provider: str
    renders_used: int
    renders_allowed: int
    credits: int | None = None
    provider_estimate_usd: float | None = None
    duration_s: float | None = None
    duration_requested: float | None = None
    duration_pinned: bool = False
    usd_per_credit: float = USD_PER_CREDIT

    @property
    def managed(self) -> bool:
        return self.route == ROUTE_MANAGED

    @property
    def refused(self) -> bool:
        return self.route == ROUTE_REFUSED

    @property
    def duration_substituted(self) -> bool:
        """True when the model changed the duration the caller asked for."""
        return (
            self.duration_requested is not None
            and self.duration_s is not None
            and self.duration_requested != self.duration_s
        )

    @property
    def ordinal(self) -> int:
        """Which managed render this would be: "1 of 3", not "0 of 3"."""
        return self.renders_used + 1

    @property
    def charged_usd(self) -> float | None:
        """The credits' dollar value — what the user actually parted with."""
        if self.credits is None:
            return None
        return round(self.credits * self.usd_per_credit, 4)

    @property
    def rounding_usd(self) -> float | None:
        """The gap between the credits charged and the provider's estimate.

        Stated on the receipt because it is the only difference between the
        two figures.
        """
        if self.charged_usd is None or self.provider_estimate_usd is None:
            return None
        return round(self.charged_usd - self.provider_estimate_usd, 4)

    @property
    def ledger_kind(self) -> str:
        return f"{LEDGER_KIND_PREFIX}:{self.profile_key}"

    @property
    def refund_kind(self) -> str:
        return f"{REFUND_KIND_PREFIX}:{self.profile_key}"

    def describe(self) -> dict[str, Any]:
        """Render for a tool response or a receipt block."""
        return {
            "route": self.route,
            "managed": self.managed,
            "reason": self.reason,
            "model": self.profile_key,
            "provider": self.provider,
            "renders_used": self.renders_used,
            "renders_allowed": self.renders_allowed,
            "credits": self.credits,
            "charged_usd": self.charged_usd,
            "provider_estimate_usd": self.provider_estimate_usd,
            "rounding_usd": self.rounding_usd,
            "usd_per_credit": self.usd_per_credit,
            "duration_s": self.duration_s,
            "duration_requested": self.duration_requested,
            "duration_pinned": self.duration_pinned,
            "duration_substituted": self.duration_substituted,
        }


# ── pricing ──────────────────────────────────────────────────────────────


def _pinned_duration(profile: ModelProfile, policy: ManagedPolicy) -> float | None:
    """The duration a managed render is sent at when the caller stated none.

    The longest legal duration at or under the policy cap: the cap clamped
    into a range, or the largest declared option that fits. None when the
    model's shortest legal duration already exceeds the cap — such a model is
    not a managed model, and the caller is told so rather than handed a
    silently longer, dearer render.
    """
    if profile.durations:
        fitting = [d for d in profile.durations if d <= policy.max_duration_s]
        return max(fitting) if fitting else None
    if profile.duration_range:
        low, high = profile.duration_range
        if low > policy.max_duration_s:
            return None
        return min(policy.max_duration_s, high)
    # No duration facts at all: a still model, or a video model whose output
    # length is fixed and undeclared. Per-call pricing needs no duration.
    return None


def is_priced(profile: ModelProfile) -> bool:
    """Whether the rate table holds ANY price for this model."""
    return profile.cost_per_call_usd is not None or profile.cost_per_second_usd is not None


def provider_estimate_usd(profile: ModelProfile, duration_s: float | None) -> float | None:
    """The provider's estimated charge, straight off the profile's rate.

    Identical to what the receipt prints as ``provider_cost`` — the managed
    charge must derive from the same figure the receipt shows, or the two
    lines of one receipt would disagree.
    """
    return profile.estimate_cost_usd(duration_s)


def price_in_credits(
    profile: ModelProfile,
    duration_s: float | None,
    policy: ManagedPolicy = DEFAULT_POLICY,
) -> int:
    """Convert the provider's real dollar rate to whole credits, rounding UP.

    Up, never to nearest and never down, for one reason: a credit is the
    smallest thing the ledger can move, so the rounding remainder is either
    the operator's or the account's, and if it were the account's then the
    operator would be paying part of the provider's bill. The
    remainder is stated on the receipt (``ManagedDecision.rounding_usd``) so
    the direction is visible, not hidden.

    Decimal, not float: ``0.45 / 0.15`` in binary floating point is
    ``3.0000000000000004``, which a float ceiling turns into 4 credits for a
    render that 3 covers exactly. Over-rounding still favours the operator, but it
    is no longer "at cost", and the receipt would be wrong.

    Args:
        profile: The model to price.
        duration_s: Output length, needed by per-second rates.
        policy: Carries the credit's dollar value and the floor.

    Raises:
        SetwallError: If the model is unpriced, or is priced per second and no
            duration was given. Returning a number here would be inventing one.
    """
    estimate = provider_estimate_usd(profile, duration_s)
    if estimate is None:
        if not is_priced(profile):
            raise SetwallError(
                f"{profile.key} has no published price in providers.toml, so a "
                f"credit price cannot be honestly derived for it."
            )
        raise SetwallError(
            f"{profile.key} is priced per second and no duration was given, so "
            f"its rate cannot be turned into a credit price."
        )
    ratio = Decimal(str(estimate)) / Decimal(str(policy.usd_per_credit))
    credits = int(ratio.to_integral_value(rounding=ROUND_CEILING))
    return max(policy.minimum_credits, credits)


# ── eligibility ──────────────────────────────────────────────────────────


def eligible_by_rate(registry: ModelRegistry, policy: ManagedPolicy) -> frozenset[str]:
    """The profiles the RATES say qualify, independent of the written list.

    A model qualifies when the operator holds a key for its provider, the
    table prices it, it has a legal duration at or under the cap (or needs
    none), and its estimate at that duration is within the ceiling. The
    default policy's explicit set is held equal to this by test, so the list
    and the rule cannot drift apart unnoticed.
    """
    out: set[str] = set()
    for profile in registry.all():
        if profile.provider not in policy.operator_providers or not is_priced(profile):
            continue
        duration = _pinned_duration(profile, policy)
        estimate = provider_estimate_usd(profile, duration)
        if estimate is None or estimate > policy.ceiling_usd:
            continue
        out.add(profile.key)
    return frozenset(out)


def _key_hint(provider: str) -> str:
    """The way out of every refusal, in the pipeline's own words."""
    return (
        f"Store your own {provider} key with store_provider_key('{provider}', ...). "
        f"Generation on your key has no credit charge and no cap."
    )


def managed_eligible(
    account: Any,
    profile: ModelProfile,
    policy: ManagedPolicy = DEFAULT_POLICY,
    *,
    duration_s: float | None = None,
    renders_used: int = 0,
) -> ManagedDecision:
    """Decide whether this render may go on the operator's key, and at what cost.

    The order of the checks is the order of precedence. A stored key for the
    provider wins before anything else is asked — the managed path exists for
    accounts with NO key, never as an alternative for accounts with one — and
    the owner's environment key is the only other way to BYO, checked second
    because the pipeline and ``receipt._paid_by`` both prefer a stored key over
    the environment. Then the profile must be on the list and priced, the
    duration must fit the cap, the estimate must fit the ceiling, and finally
    the allowance must not be spent. Every refusal names the way out.

    Args:
        account: The calling account. Only ``is_owner`` and ``provider_keys``
            are read.
        profile: The model asked for.
        policy: The rules.
        duration_s: The duration the caller asked for, or None for the
            model's default. A managed render pins None to the policy cap
            (clamped into what the model accepts) so it can be priced before
            it runs; the decision says so. A stated duration is negotiated
            against the model's declared options or range FIRST, exactly as
            the pipeline will negotiate it on the wire, and the negotiated
            value is what gets priced — pricing the raw request would charge
            2 credits for a 3s seedance ask that the model clamps to a 4s,
            3-credit render, and print two figures on one receipt.
        renders_used: Managed attempts already on this account's ledger —
            ``count_managed_renders`` is the source.

    Returns:
        A ``ManagedDecision`` whose ``route`` is ``byo``, ``managed`` or
        ``refused``.

    Raises:
        GenerationError: For a non-positive ``duration_s``, from the same
            negotiation the pipeline runs. Not a refusal, because storing a
            key is not the fix for a negative duration.
    """
    provider = str(profile.provider)
    stored = getattr(account, "provider_keys", None) or {}
    common: _Common = {
        "profile_key": profile.key,
        "provider": provider,
        "renders_used": renders_used,
        "renders_allowed": policy.renders_per_account,
        "usd_per_credit": policy.usd_per_credit,
    }

    if provider in stored:
        return ManagedDecision(
            route=ROUTE_BYO,
            reason=(
                f"Billed to the {provider} key stored on this account. Your own "
                f"key always takes precedence over the managed allowance."
            ),
            **common,
        )
    if getattr(account, "is_owner", False):
        return ManagedDecision(
            route=ROUTE_BYO,
            reason=(
                f"Owner-local run: the {provider} key in the process environment "
                f"is the owner's own, so there is nothing to manage."
            ),
            **common,
        )

    if policy.renders_per_account == 0:
        # Off. Said before any eligibility check so the refusal never describes
        # an allowance ("not covered", "0 of 0 used") that this deployment
        # does not run; the only fact that matters is the way out.
        return ManagedDecision(
            route=ROUTE_REFUSED,
            reason=(
                f"No {provider} key on this account, and this server runs no renders "
                f"on the operator's key. {_key_hint(provider)}"
            ),
            **common,
        )
    if profile.key not in policy.eligible_profiles:
        covered = ", ".join(sorted(policy.eligible_profiles)) or "none"
        return ManagedDecision(
            route=ROUTE_REFUSED,
            reason=(
                f"No {provider} key on this account, and {profile.key} is not "
                f"covered by the managed allowance. Covered: {covered}. "
                f"{_key_hint(provider)}"
            ),
            **common,
        )
    if provider not in policy.operator_providers:
        return ManagedDecision(
            route=ROUTE_REFUSED,
            reason=(
                f"No {provider} key on this account, and the operator holds no "
                f"{provider} key to run a managed render on. {_key_hint(provider)}"
            ),
            **common,
        )
    if not is_priced(profile):
        return ManagedDecision(
            route=ROUTE_REFUSED,
            reason=(
                f"No {provider} key on this account, and {profile.key} has no "
                f"published price in providers.toml, so a managed render of it "
                f"could not be charged honestly, so an unpriced render is not put "
                f"on the operator's key. {_key_hint(provider)}"
            ),
            **common,
        )

    pinned = False
    duration = duration_s
    if duration is None:
        duration = _pinned_duration(profile, policy)
        pinned = duration is not None
    else:
        # What the wire will carry, not what was typed. Non-strict, like the
        # pipeline's own resolve_params: the nearest option or the clamped
        # range value. The receipt prices the same negotiated figure.
        duration = negotiate_duration(profile, GenParams(duration_s=duration)).value
    if duration is not None and duration > policy.max_duration_s:
        asked = (
            f"{duration_s:g}s was asked for"
            if duration_s is not None and duration_s == duration
            else f"{duration_s:g}s was asked for, which {profile.key} runs as {duration:g}s"
        )
        return ManagedDecision(
            route=ROUTE_REFUSED,
            reason=(
                f"Managed renders are capped at {policy.max_duration_s:g}s; "
                f"{asked}. Ask for {policy.max_duration_s:g}s "
                f"or less, or store your own {provider} key for the model's full "
                f"range: store_provider_key('{provider}', ...)."
            ),
            **common,
        )

    estimate = provider_estimate_usd(profile, duration)
    if estimate is None:
        # Priced per second but no legal duration fits the cap: the model's
        # shortest output is already longer than a managed render may be.
        return ManagedDecision(
            route=ROUTE_REFUSED,
            reason=(
                f"No {provider} key on this account, and {profile.key} cannot be "
                f"priced within the {policy.max_duration_s:g}s managed cap. "
                f"{_key_hint(provider)}"
            ),
            **common,
        )
    if estimate > policy.ceiling_usd:
        return ManagedDecision(
            route=ROUTE_REFUSED,
            reason=(
                f"No {provider} key on this account, and {profile.key} is estimated "
                f"at ${estimate:.4f} for {duration:g}s, above the ${policy.ceiling_usd:.2f} "
                f"ceiling for a managed render. {_key_hint(provider)}"
            ),
            **common,
        )

    if renders_used >= policy.renders_per_account:
        return ManagedDecision(
            route=ROUTE_REFUSED,
            reason=(
                f"The managed allowance on this account is spent: "
                f"{renders_used} of {policy.renders_per_account} renders used. "
                f"Attempts count whether or not they succeeded; credits for any "
                f"that failed were refunded. {_key_hint(provider)}"
            ),
            **common,
        )

    credits = price_in_credits(profile, duration, policy)
    if pinned:
        duration_note = (
            f" Duration pinned to {duration:g}s so the render could be priced before it ran."
        )
    elif duration_s is not None and duration is not None and duration != duration_s:
        duration_note = (
            f" {profile.key} runs {duration_s:g}s as {duration:g}s, and {duration:g}s "
            f"is what was priced."
        )
    else:
        duration_note = ""
    return ManagedDecision(
        route=ROUTE_MANAGED,
        reason=(
            f"No {provider} key on this account; managed render "
            f"{renders_used + 1} of {policy.renders_per_account} on the operator's "
            f"{provider} key, {credits} credit{'s' if credits != 1 else ''} at cost."
            f"{duration_note}"
        ),
        credits=credits,
        provider_estimate_usd=estimate,
        duration_s=duration,
        duration_requested=duration_s,
        duration_pinned=pinned,
        **common,
    )


# ── the ledger count ─────────────────────────────────────────────────────


async def count_managed_renders(store: Any, account_id: str) -> int:
    """Managed ATTEMPTS on this account, read off ``usage_events`` by kind prefix.

    Spend rows are ``managed_render:<model>``; refunds are
    ``refund:managed_render:<model>`` and do not match the prefix, so a failed
    render keeps its place in the count even though its credits came back.
    That is the point: the cap bounds what the operator's key will spend
    for one account, and a provider may bill a refused request.

    Args:
        store: An ``AccountStore`` (or a double with its ``_get``).
        account_id: The account.
    """
    # The store has no public read for usage_events; its own methods go
    # through _get the same way.
    rows = await store._get(
        "usage_events",
        {
            "account_id": f"eq.{account_id}",
            "kind": f"like.{LEDGER_KIND_PREFIX}:*",
            "select": "kind",
        },
    )
    return sum(1 for r in rows if str(r.get("kind", "")).startswith(f"{LEDGER_KIND_PREFIX}:"))


# ── the receipt ──────────────────────────────────────────────────────────


def _usd(value: float, places: int = 4) -> str:
    return f"${value:.{places}f}"


def _credits(n: int) -> str:
    return f"{n} credit{'s' if n != 1 else ''}"


def managed_receipt_line(decision: ManagedDecision) -> str:
    """The sentence a managed render's receipt carries.

    Four things it must say, in this order, because each is the answer to the
    question the previous one raises: whose key ran it (not yours); what that
    cost in credits (a figure, never "free"); why that is not a sale of
    the render (at cost, rounded up, remainder printed); and how to make both
    the charge and the cap go away (store your own key).

    Raises:
        ValueError: For a decision that is not managed. A BYO render has no
            managed line, and a refused one has no render to receipt.
    """
    if not decision.managed or decision.credits is None:
        raise ValueError(f"no managed receipt line for a {decision.route!r} decision")
    provider = decision.provider
    estimate = decision.provider_estimate_usd or 0.0
    rounding = decision.rounding_usd or 0.0
    charged = decision.charged_usd or 0.0
    if decision.duration_pinned and decision.duration_s is not None:
        duration_note = (
            f" Duration was pinned to {decision.duration_s:g}s so it could be priced first."
        )
    elif decision.duration_substituted:
        duration_note = (
            f" {decision.profile_key} runs {decision.duration_requested:g}s as "
            f"{decision.duration_s:g}s, and {decision.duration_s:g}s is what was priced."
        )
    else:
        duration_note = ""
    return (
        f"MANAGED RENDER {decision.ordinal} OF {decision.renders_allowed}. "
        f"This render ran on the operator's {provider} key, not yours, and "
        f"{_credits(decision.credits)} ({_usd(charged, 2)}) was charged for it: "
        f"the provider's estimated cost of {_usd(estimate)}, rounded up to the "
        f"next whole credit, never down ({_usd(rounding)} of rounding). Managed "
        f"credits are priced at cost — they cover the provider's bill on a "
        f"borrowed key, and this server takes no margin on the render, so this "
        f"is not a sale of the render.{duration_note} Store your own "
        f"{provider} key with store_provider_key('{provider}', ...) and both the "
        f"credit charge and the cap go away."
    )


def stamp_receipt(
    receipt: dict[str, Any],
    decision: ManagedDecision,
    *,
    refunded: bool = False,
) -> dict[str, Any]:
    """Make a ``generation_receipt`` honest about a managed render, in place.

    ``receipt.generation_receipt`` knows three ways a render can be paid for
    and states the server's own charge as a structural zero. That zero
    STAYS: it is the server's charge for the render itself, and a managed
    render has none. The credits are a different thing, a recovery of the provider's bill
    on a borrowed key, so they go on their own ``managed_charge`` line rather
    than into ``setwall_charge.amount_usd``. Folding them into the charge would
    make the summary read "charged 4 credits for this render", which is
    the one sentence the receipt exists to disprove.

    The zero must never stand alone, though — "$0.00" with four credits gone
    would look free. So ``setwall_charge.stated`` names the credits beside the
    zero, and the managed line rides in ``setwall_charge.reason``, which
    ``render_receipt_text`` prints directly under the charge. ``paid_by`` is
    replaced — the stock block says "no key on file, refused before upload",
    which is false for a render that ran. The provider cost block is left
    alone: the credits were derived from that very figure, and the receipt
    shows both so the reader can check the rounding.

    Args:
        receipt: The dict from ``generation_receipt``. Mutated and returned.
        decision: A managed decision; anything else is returned untouched.
        refunded: True when the render failed and the credits were returned.
            The charge line then says so, because a receipt that says
            "charged" for credits that came back is wrong in the direction
            that matters most to the account holder.
    """
    if not decision.managed or decision.credits is None:
        return receipt
    line = managed_receipt_line(decision)
    charged = decision.charged_usd or 0.0
    provider = decision.provider
    prior = receipt.get("paid_by", {}) or {}
    credits_text = f"{_credits(decision.credits)} ({_usd(charged, 2)})"

    if refunded:
        recovered = (
            f"{credits_text} was charged and then refunded — the render did not "
            f"succeed, so no credits were kept"
        )
        net_credits = 0
    else:
        recovered = f"the provider's bill was recovered as {credits_text} at cost"
        net_credits = decision.credits

    receipt["setwall_charge"] = {
        "amount_usd": SETWALL_CHARGE_USD,
        "currency": "USD",
        "stated": f"{_usd(SETWALL_CHARGE_USD, 2)} — no margin on the render; {recovered}",
        "reason": line,
        "basis": "managed_at_cost",
    }
    receipt["managed_charge"] = {
        "credits": decision.credits,
        "net_credits": net_credits,
        "refunded": refunded,
        "amount_usd": charged if not refunded else 0.0,
        "currency": "USD",
        "usd_per_credit": decision.usd_per_credit,
        "provider_estimate_usd": decision.provider_estimate_usd,
        "rounding_usd": decision.rounding_usd,
        "stated": (
            f"{credits_text} — {'charged, then refunded' if refunded else 'at cost'}: "
            f"the provider's bill on the operator's {provider} key, no margin"
        ),
        "ledger_kind": decision.ledger_kind,
        "refund_kind": decision.refund_kind if refunded else None,
        "basis": "managed_at_cost",
    }
    receipt["paid_by"] = {
        "provider": provider,
        "key_source": KEY_SOURCE,
        "byo_key": False,
        "stated": (
            f"The operator's {provider} key (managed render "
            f"{decision.ordinal} of {decision.renders_allowed})"
        ),
        "detail": (
            f"Billed to the operator's {provider} key and "
            f"{'refunded to' if refunded else 'recovered from'} this account "
            f"as {_credits(decision.credits)} at cost."
        ),
        "basis": MANAGED_KEY_BASIS,
        "account_id": prior.get("account_id"),
        "is_owner": bool(prior.get("is_owner", False)),
    }
    receipt["managed"] = {**decision.describe(), "line": line, "refunded": refunded}

    ran = str(receipt.get("routing", {}).get("ran_model", decision.profile_key))
    sent = receipt.get("references", {}).get("sent", "")
    cost = receipt.get("provider_cost", {}).get("stated", "")
    receipt["summary"] = (
        f"This server charged {_usd(SETWALL_CHARGE_USD, 2)} for this render and took "
        f"no margin. It ran on the operator's {provider} key because this account has "
        f"none stored, and {recovered}. {ran} ran {sent} references; provider "
        f"cost {cost}. Store your own {provider} key to remove the credit charge "
        f"and the cap."
    )
    return receipt
