"""Accounts: who is calling, what tier they're on, which keys are theirs.

The identity model, deliberately minimal:

- An account is a row in Supabase (`setwall.accounts`) plus a materialized
  entitlement row — the "what is left" read on the hot path, never a ledger
  sum (BILLING_DESIGN deep dive 2).
- Authentication is a bearer token minted at account creation, shown once,
  stored only as a SHA-256 hash. MCP clients pass it per session; the local
  stdio server needs none and resolves to the owner account.
- Provider keys (fal, Runway...) are per-account, encrypted app-side with
  ``SETWALL_KEY_SECRET`` before they touch Supabase. The server's own
  generation keys are a fallback for the owner, and for the bounded
  managed allowance when the operator turns it on (``managed.py``).

Supabase access is PostgREST over httpx with the service-role key and the
``setwall`` schema profile — no SDK dependency, and every error body passes
through the redactor before it can reach a log or a tool response.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import secrets
from dataclasses import dataclass, field
from typing import Any, cast

import httpx

from .exceptions import AuthRequiredError, SetwallError
from .redact import redact

logger = logging.getLogger(__name__)

TIER_CAPS: dict[str, dict[str, Any]] = {
    # The tier ladder this repository ships. The names are also a CHECK
    # constraint on ``setwall.accounts.tier`` and the keys of
    # ``billing.CATALOG``, so changing the ladder means editing all three.
    #
    # ``monthly_credits`` is granted when the account is created on the tier
    # and again by each paid renewal the billing webhook records. An account
    # on the free tier gets it once.
    #
    # ``refs_cap`` bounds how many images one account can have embedded on
    # the operator's embedding key; a kept reference is about 133KB all-in
    # (docs/HOSTING.md). Projects are unlimited on every tier
    # (BILLING_DESIGN "Why the project cap had to go"): a project cap pushes
    # unrelated work into one retrieval pool, which degrades the ranking.
    # The columns and functions exist so the number is data, not a code
    # change.
    #
    # ``None`` means unlimited and lands as SQL NULL. Never encode
    # "unlimited" as a large integer: a large integer is still a number an
    # account can hit.
    "free": {
        "refs_cap": 1_000, "monthly_credits": 25, "video_keep": False,
        "projects_cap": None, "seats_cap": 1,
    },
    "studio": {
        "refs_cap": 50_000, "monthly_credits": 250, "video_keep": True,
        "projects_cap": None, "seats_cap": 1,
    },
    "auteur": {
        "refs_cap": 250_000, "monthly_credits": 1_000, "video_keep": True,
        "projects_cap": None, "seats_cap": 3,
    },
}


def entitlement_caps(tier: str) -> dict[str, Any]:
    """The cap columns an entitlement row carries for ``tier``, keyed as the
    SQL columns are.

    The one translation from TIER_CAPS to row shape, shared by account
    creation, Stripe fulfilment and tier reconciliation — three writers of
    the same four columns is exactly how a new cap lands in one path and not
    the others.
    """
    if tier not in TIER_CAPS:
        raise SetwallError(f"Unknown tier {tier!r}. Tiers: {', '.join(TIER_CAPS)}")
    caps = TIER_CAPS[tier]
    return {
        "refs_cap": caps["refs_cap"],
        "video_keep_allowed": caps["video_keep"],
        "projects_cap": caps["projects_cap"],
        "seats_cap": caps["seats_cap"],
    }


class AccountExistsError(SetwallError):
    """A write hit a unique constraint: the email (or token hash) is taken."""


class AccountStoreUnavailableError(SetwallError):
    """The account store could not be reached or answered with a server error."""


LOCAL_OWNER_EMAIL = os.environ.get("SETWALL_OWNER_EMAIL", "owner@setwall.local")
_TIMEOUT = 15.0


@dataclass
class Account:
    id: str
    email: str
    tier: str
    stripe_customer_id: str | None = None
    provider_keys: dict[str, str] = field(default_factory=dict)

    @property
    def is_owner(self) -> bool:
        # The owner is the stdio sentinel account, never an email match: a
        # self-serve account could otherwise claim the owner's address and inherit
        # every gate, every tenant's boards and the operator's provider keys.
        return self.id == "local-owner"


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _fernet() -> Any:
    """Fernet keyed from SETWALL_KEY_SECRET — standard authenticated encryption.

    Protects provider keys at rest in Supabase against a leaked database
    dump; docs/HOSTING.md describes the vault/KMS step that would replace
    it. Never hand-rolled: AES-CBC + HMAC from the cryptography package.

    The Fernet key is one unsalted SHA-256 of the secret, with no key
    stretching. That is sound only when the secret is high-entropy random
    data (32 bytes or more from a generator), not a passphrase. There is no
    key version on a stored row, so the secret cannot be rotated in place.
    """
    from cryptography.fernet import Fernet

    secret = os.environ.get("SETWALL_KEY_SECRET", "")
    if not secret:
        raise SetwallError("SETWALL_KEY_SECRET is not set; cannot handle provider keys.")
    derived = base64.urlsafe_b64encode(hashlib.sha256(secret.encode()).digest())
    return Fernet(derived)


def encrypt_key(plaintext: str) -> str:
    return cast("str", _fernet().encrypt(plaintext.encode()).decode())


def decrypt_key(ciphertext: str) -> str:
    from cryptography.fernet import InvalidToken

    try:
        return cast("str", _fernet().decrypt(ciphertext.encode()).decode())
    except InvalidToken as exc:
        raise SetwallError(
            "Provider key failed decryption — wrong SETWALL_KEY_SECRET?"
        ) from exc


class AccountStore:
    """PostgREST client for the setwall schema. Server-side only."""

    def __init__(self) -> None:
        self.base = os.environ.get("SUPABASE_URL", "").rstrip("/")
        self.key = os.environ.get("SETWALL_SUPABASE_SERVICE_KEY", "")

    @property
    def configured(self) -> bool:
        return bool(self.base and self.key)

    def _headers(self, *, write: bool = False) -> dict[str, str]:
        h = {
            "apikey": self.key,
            "Authorization": f"Bearer {self.key}",
            "Accept-Profile": "setwall",
        }
        if write:
            h["Content-Profile"] = "setwall"
            h["Prefer"] = "return=representation"
        return h

    async def _get(self, table: str, params: dict[str, str]) -> list[dict[str, Any]]:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as http:
            r = await http.get(
                f"{self.base}/rest/v1/{table}", headers=self._headers(), params=params
            )
        if r.status_code >= 400:
            raise SetwallError(
                f"Account store read failed ({table}): "
                f"HTTP {r.status_code}: {redact(r.text)}"
            )
        return cast("list[dict[str, Any]]", r.json())

    async def _post(
        self, table: str, body: Any, *, params: dict[str, str] | None = None,
        merge: bool = False,
    ) -> list[dict[str, Any]]:
        headers = self._headers(write=True)
        if merge:
            # PostgREST upsert: on_conflict names the key, this header makes
            # the conflict merge instead of 409ing.
            headers["Prefer"] = "resolution=merge-duplicates,return=representation"
        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT) as http:
                r = await http.post(
                    f"{self.base}/rest/v1/{table}",
                    headers=headers, json=body, params=params or {},
                )
        except httpx.HTTPError as exc:
            raise AccountStoreUnavailableError(
                f"Account store write failed ({table}): {type(exc).__name__}"
            ) from exc
        if r.status_code == 409 or '"23505"' in r.text:
            raise AccountExistsError(
                f"Account store write refused ({table}): a row with that key exists."
            )
        if r.status_code >= 500:
            raise AccountStoreUnavailableError(
                f"Account store write failed ({table}): HTTP {r.status_code}"
            )
        if r.status_code >= 400:
            raise SetwallError(
                f"Account store write failed ({table}): "
                f"HTTP {r.status_code}: {redact(r.text)}"
            )
        return r.json() if r.content else []

    async def _patch(self, table: str, params: dict[str, str], body: dict[str, Any]) -> None:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as http:
            r = await http.patch(
                f"{self.base}/rest/v1/{table}", headers=self._headers(write=True),
                params=params, json=body,
            )
        if r.status_code >= 400:
            raise SetwallError(
                f"Account store update failed ({table}): "
                f"HTTP {r.status_code}: {redact(r.text)}"
            )

    async def _delete(self, table: str, params: dict[str, str]) -> None:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as http:
            r = await http.delete(
                f"{self.base}/rest/v1/{table}", headers=self._headers(write=True),
                params=params,
            )
        if r.status_code >= 400:
            raise SetwallError(
                f"Account store delete failed ({table}): "
                f"HTTP {r.status_code}: {redact(r.text)}"
            )

    # ── accounts ──────────────────────────────────────────────────────────

    async def create_account(self, email: str, tier: str = "free") -> tuple[Account, str]:
        """Mint an account and its bearer token. The token is returned ONCE."""
        if tier not in TIER_CAPS:
            raise SetwallError(f"Unknown tier {tier!r}. Tiers: {', '.join(TIER_CAPS)}")
        token = f"sw_{secrets.token_urlsafe(32)}"
        rows = await self._post(
            "accounts",
            {"email": email.lower().strip(), "tier": tier, "api_key_hash": hash_token(token)},
        )
        acct = rows[0]
        # projects_used / seats_used are left to the column defaults (0 and
        # 1: the owner occupies a seat) exactly as refs_kept is.
        try:
            await self._post(
                "entitlements",
                {
                    "account_id": acct["id"],
                    "credits": TIER_CAPS[tier]["monthly_credits"],
                    **entitlement_caps(tier),
                },
            )
        except SetwallError:
            # No transaction spans the two inserts. Without this, a failed
            # entitlement insert (a schema behind the code, a transient 5xx)
            # left an account with no plan row: the email reads as taken and
            # every metered call fails. Undo the half-made account instead.
            try:
                await self._delete("accounts", {"id": f"eq.{acct['id']}"})
            except SetwallError:
                logger.exception("could not remove half-made account %s", acct["id"])
            raise
        return (
            Account(id=acct["id"], email=acct["email"], tier=acct["tier"]),
            token,
        )

    async def resolve_token(self, token: str) -> Account | None:
        rows = await self._get(
            "accounts",
            {
                "api_key_hash": f"eq.{hash_token(token)}",
                "select": "id,email,tier,stripe_customer_id",
            },
        )
        if not rows:
            return None
        a = rows[0]
        keys = await self._get(
            "provider_keys",
            {"account_id": f"eq.{a['id']}", "select": "provider,key_ciphertext"},
        )
        provider_keys = {}
        for k in keys:
            try:
                provider_keys[k["provider"]] = decrypt_key(k["key_ciphertext"])
            except SetwallError:
                logger.warning("Provider key for %s failed decryption; skipped", k["provider"])
        return Account(
            id=a["id"], email=a["email"], tier=a["tier"],
            stripe_customer_id=a.get("stripe_customer_id"), provider_keys=provider_keys,
        )

    async def set_provider_key(self, account_id: str, provider: str, plaintext: str) -> None:
        await self._post(
            "provider_keys",
            {
                "account_id": account_id,
                "provider": provider,
                "key_ciphertext": encrypt_key(plaintext),
            },
            params={"on_conflict": "account_id,provider"},
            merge=True,
        )

    # ── entitlements: hot-path read + ATOMIC mutations via Postgres RPC ──
    #
    # Every mutation is a single SQL function (supabase/migrations/
    # 20260828_02_*_rpcs.sql for refs and credits, 20260902_03_*_meter.sql for
    # projects and seats): the idempotency INSERT is the gate, cap/balance
    # checks live in the UPDATE's WHERE clause, and a raise rolls the whole
    # thing back. An app-side read-then-patch cannot give that: it loses
    # updates under concurrency and double-grants on a redelivered webhook.

    async def _rpc(self, fn: str, args: dict[str, Any]) -> dict[str, Any]:
        headers = self._headers(write=True)
        async with httpx.AsyncClient(timeout=_TIMEOUT) as http:
            r = await http.post(
                f"{self.base}/rest/v1/rpc/{fn}", headers=headers, json=args
            )
        if r.status_code >= 400:
            body = r.text
            if "REFS_CAP" in body:
                raise SetwallError(
                    "Reference cap reached for this account. Upgrade the tier or "
                    "prune boards; selection on what you already keep stays free."
                )
            if "PROJECTS_CAP" in body:
                raise SetwallError(
                    "Project cap reached for this account. Upgrade the tier or "
                    "archive a project; existing projects and selection on them "
                    "are unaffected."
                )
            if "SEATS_CAP" in body:
                raise SetwallError(
                    "Seat cap reached for this account. A higher tier carries "
                    "more seats (see upgrade_link); remove a collaborator to "
                    "free one."
                )
            if "NO_CREDITS" in body:
                raise SetwallError(
                    "Not enough credits. Credits come with a paid tier's renewal "
                    "or as a top-up (see upgrade_link)."
                )
            raise SetwallError(
                f"Account store rpc {fn} failed: HTTP {r.status_code}: {redact(body)}"
            )
        out = r.json()
        return out if isinstance(out, dict) else {"status": "applied"}

    async def entitlement(self, account_id: str) -> dict[str, Any]:
        rows = await self._get("entitlements", {"account_id": f"eq.{account_id}", "select": "*"})
        if not rows:
            raise SetwallError("Account has no entitlement row — contact the operator.")
        return rows[0]

    async def charge_refs(
        self, account_id: str, n: int, *, kind: str, idem: str | None = None
    ) -> dict[str, Any]:
        """Atomically reserve n references against the cap. Refuses past it."""
        return await self._rpc(
            "charge_refs",
            {"p_account": account_id, "p_n": n, "p_kind": kind, "p_idem": idem},
        )

    async def release_refs(self, account_id: str, n: int, *, kind: str) -> dict[str, Any]:
        """Refund reserved references (embed shortfall, failed persist)."""
        return await self._rpc(
            "release_refs", {"p_account": account_id, "p_n": n, "p_kind": kind}
        )

    # Projects and seats: same shape as refs (used counter + cap, atomic
    # charge/release, cap check in the WHERE clause). A NULL cap is unlimited
    # and the SQL never refuses; today every tier's projects are unlimited,
    # so charge_project is bookkeeping until the number changes.

    async def charge_project(
        self, account_id: str, n: int = 1, *, kind: str, idem: str | None = None
    ) -> dict[str, Any]:
        """Atomically count n new projects against the cap. Refuses past it."""
        return await self._rpc(
            "charge_project",
            {"p_account": account_id, "p_n": n, "p_kind": kind, "p_idem": idem},
        )

    async def release_project(
        self, account_id: str, n: int = 1, *, kind: str
    ) -> dict[str, Any]:
        """Give back a project slot (archived, or a create that failed to persist)."""
        return await self._rpc(
            "release_project", {"p_account": account_id, "p_n": n, "p_kind": kind}
        )

    async def charge_seat(
        self, account_id: str, n: int = 1, *, kind: str, idem: str | None = None
    ) -> dict[str, Any]:
        """Atomically count n new seats against the cap. Refuses past it.

        The owner already occupies one seat (``seats_used`` starts at 1), so
        a cap of 1 refuses the first invite — the invariant is
        ``seats_used <= seats_cap`` with no off-by-one to remember.
        """
        return await self._rpc(
            "charge_seat",
            {"p_account": account_id, "p_n": n, "p_kind": kind, "p_idem": idem},
        )

    async def release_seat(
        self, account_id: str, n: int = 1, *, kind: str
    ) -> dict[str, Any]:
        """Free a seat (collaborator removed). Never drops below the owner's."""
        return await self._rpc(
            "release_seat", {"p_account": account_id, "p_n": n, "p_kind": kind}
        )

    async def spend_credits(self, account_id: str, n: int, *, kind: str) -> dict[str, Any]:
        return await self._rpc(
            "spend_credits", {"p_account": account_id, "p_n": n, "p_kind": kind}
        )

    async def refund_credits(self, account_id: str, n: int, *, kind: str) -> dict[str, Any]:
        """Compensate a spent credit when the paid work failed downstream."""
        return await self._rpc(
            "refund_credits", {"p_account": account_id, "p_n": n, "p_kind": kind}
        )

    async def apply_grant(
        self, account_id: str, *, idem: str, kind: str, stripe_ref: str,
        credits_delta: int = 0, tier: str | None = None,
        refs_cap: int | None = None, video: bool | None = None,
        projects_cap: int | None = None, seats_cap: int | None = None,
    ) -> dict[str, Any]:
        """Idempotent Stripe fulfillment: ledger-first gate, then the grant.
        A replayed event returns status=duplicate and moves nothing.

        ``refs_cap``/``video`` follow coalesce semantics (None = unchanged).
        ``projects_cap``/``seats_cap`` cannot, because None is a real value
        (unlimited): the SQL applies them verbatim whenever ``tier`` is set
        and leaves them alone otherwise, so pass both from TIER_CAPS on every
        tier-moving grant.
        """
        return await self._rpc(
            "apply_grant",
            {
                "p_account": account_id, "p_idem": idem, "p_kind": kind,
                "p_stripe_ref": stripe_ref, "p_credits_delta": credits_delta,
                "p_tier": tier, "p_refs_cap": refs_cap, "p_video": video,
                "p_projects_cap": projects_cap, "p_seats_cap": seats_cap,
            },
        )

    async def account_tier(self, account_id: str) -> str | None:
        rows = await self._get("accounts", {"id": f"eq.{account_id}", "select": "tier"})
        return rows[0]["tier"] if rows else None

    async def set_stripe_customer(self, account_id: str, customer: str) -> None:
        await self._patch("accounts", {"id": f"eq.{account_id}"}, {"stripe_customer_id": customer})

    async def set_tier_caps(
        self, account_id: str, tier: str, *, refs_cap: int, video: bool,
        projects_cap: int | None, seats_cap: int | None,
    ) -> None:
        """Tier/cap reconciliation WITHOUT credits (subscription.updated path).

        Only caps move. ``refs_kept``, ``projects_used`` and ``seats_used``
        are deliberately absent from the PATCH: on a downgrade the library
        and the projects stand and only growth stops, which is also why a
        downgraded account can sit above a cap until it releases something.
        """
        await self._patch("accounts", {"id": f"eq.{account_id}"}, {"tier": tier})
        await self._patch(
            "entitlements", {"account_id": f"eq.{account_id}"},
            {
                "refs_cap": refs_cap, "video_keep_allowed": video,
                "projects_cap": projects_cap, "seats_cap": seats_cap,
            },
        )


_LOCAL_OWNER = Account(id="local-owner", email=LOCAL_OWNER_EMAIL, tier="auteur")


async def resolve_account(bearer: str | None, store: AccountStore) -> Account:
    """The one entry point: token → account; no token → the local owner.

    stdio has no headers and is by definition the machine's owner. The owner
    account is never quota-checked (their storage is their disk) and falls
    back to the process env for provider keys — exactly today's behavior.
    """
    if not bearer:
        return _LOCAL_OWNER
    if not store.configured:
        raise SetwallError(
            "Bearer token supplied but the account store is not configured "
            "(SUPABASE_URL / SETWALL_SUPABASE_SERVICE_KEY)."
        )
    account = await store.resolve_token(bearer)
    if account is None:
        raise AuthRequiredError("Unknown API token.")
    return account
