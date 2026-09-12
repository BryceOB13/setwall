"""The ledger functions, run on a real PostgreSQL.

The rest of the suite exercises the account layer against an in-memory
mirror of these functions (``FakeStore`` in ``test_billing_identity.py``).
This module applies ``supabase/migrations/`` to a database and calls the
plpgsql itself, so the atomicity, cap and privilege claims in
``docs/ACCOUNTS.md`` are checked against the SQL that ships.

It needs a database it may wipe: set ``SETWALL_TEST_PG_DSN`` to a superuser
connection string for a scratch database (CI uses a service container). The
``setwall`` schema in that database is dropped and rebuilt. Without the
variable, or without ``psql`` on the path, every test here is skipped.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

DSN = os.environ.get("SETWALL_TEST_PG_DSN", "")
MIGRATIONS = Path(__file__).resolve().parent.parent / "supabase" / "migrations"
API_ROLES = ("anon", "authenticated")

pytestmark = pytest.mark.skipif(
    not DSN or shutil.which("psql") is None,
    reason="set SETWALL_TEST_PG_DSN (a scratch database) and install psql to run",
)


def psql(
    sql: str, *, role: str | None = None, check: bool = True
) -> subprocess.CompletedProcess[str]:
    """Run ``sql`` in one psql session, optionally as a non-superuser role."""
    script = (f"set role {role};\n" if role else "") + sql
    proc = subprocess.run(
        ["psql", DSN, "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1", "-f", "-"],
        input=script, capture_output=True, text=True, timeout=60,
    )
    if check and proc.returncode != 0:
        raise AssertionError(f"psql failed: {proc.stderr.strip()}\n{script}")
    return proc


def scalar(sql: str, *, role: str | None = None) -> str:
    return psql(sql, role=role).stdout.strip().splitlines()[-1]


def call(fn_sql: str) -> dict[str, object]:
    """Call a ledger function as the service role and parse its jsonb reply."""
    out: dict[str, object] = json.loads(scalar(f"select {fn_sql};", role="service_role"))
    return out


@pytest.fixture(scope="module", autouse=True)
def schema() -> None:
    for role in (*API_ROLES, "service_role"):
        attrs = "nologin bypassrls" if role == "service_role" else "nologin"
        psql(
            f"do $$ begin if not exists (select from pg_roles where rolname = '{role}') "
            f"then create role {role} {attrs}; end if; end $$;"
        )
    psql("drop schema if exists setwall cascade;")
    for path in sorted(MIGRATIONS.glob("*.sql")):
        proc = subprocess.run(
            ["psql", DSN, "-X", "-q", "-v", "ON_ERROR_STOP=1", "-f", str(path)],
            capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, f"{path.name}: {proc.stderr.strip()}"


@pytest.fixture
def account() -> str:
    """A fresh account with 25 credits and a reference cap of 10."""
    email = f"{uuid.uuid4().hex}@example.com"
    account_id = scalar(
        "insert into setwall.accounts (email, api_key_hash) "
        f"values ('{email}', '{uuid.uuid4().hex}') returning id;",
        role="service_role",
    )
    psql(
        "insert into setwall.entitlements (account_id, credits, refs_cap) "
        f"values ('{account_id}', 25, 10);",
        role="service_role",
    )
    return account_id


def ledger_rows(account_id: str) -> int:
    return int(scalar(
        f"select count(*) from setwall.usage_events where account_id = '{account_id}';",
        role="service_role",
    ))


def entitlement(account_id: str, column: str) -> str:
    return scalar(
        f"select {column} from setwall.entitlements where account_id = '{account_id}';",
        role="service_role",
    )


def test_a_charge_past_the_cap_raises_and_leaves_no_ledger_row(account: str) -> None:
    assert call(f"setwall.charge_refs('{account}', 10, 'index')")["status"] == "applied"
    before = ledger_rows(account)

    refused = psql(
        f"select setwall.charge_refs('{account}', 1, 'index');",
        role="service_role", check=False,
    )

    assert refused.returncode != 0
    assert "REFS_CAP" in refused.stderr
    assert ledger_rows(account) == before
    assert entitlement(account, "refs_kept") == "10"


def test_a_spend_past_the_balance_raises_and_leaves_no_ledger_row(account: str) -> None:
    assert call(f"setwall.spend_credits('{account}', 25, 'curation')")["credits"] == 0
    before = ledger_rows(account)

    refused = psql(
        f"select setwall.spend_credits('{account}', 1, 'curation');",
        role="service_role", check=False,
    )

    assert refused.returncode != 0
    assert "NO_CREDITS" in refused.stderr
    assert ledger_rows(account) == before
    assert entitlement(account, "credits") == "0"


def test_concurrent_charges_stop_exactly_at_the_cap(account: str) -> None:
    attempts = 30

    def one(_: int) -> int:
        return psql(
            f"select setwall.charge_refs('{account}', 1, 'index');",
            role="service_role", check=False,
        ).returncode

    with ThreadPoolExecutor(max_workers=attempts) as pool:
        codes = list(pool.map(one, range(attempts)))

    assert codes.count(0) == 10
    assert entitlement(account, "refs_kept") == "10"
    assert ledger_rows(account) == 10


def test_a_charge_with_a_repeated_key_applies_once(account: str) -> None:
    key = uuid.uuid4().hex
    first = call(f"setwall.charge_refs('{account}', 3, 'index', '{key}')")
    second = call(f"setwall.charge_refs('{account}', 3, 'index', '{key}')")

    assert (first["status"], second["status"]) == ("applied", "duplicate")
    assert entitlement(account, "refs_kept") == "3"
    assert ledger_rows(account) == 1


def test_a_grant_with_a_repeated_key_applies_once(account: str) -> None:
    key = uuid.uuid4().hex
    grant = (
        f"setwall.apply_grant('{account}', '{key}', 'topup', 'ref_1', 100, "
        "null, null, null, null, null)"
    )

    assert call(grant)["status"] == "applied"
    assert call(grant)["status"] == "duplicate"
    assert entitlement(account, "credits") == "125"


def test_a_seat_charge_past_the_cap_is_refused(account: str) -> None:
    refused = psql(
        f"select setwall.charge_seat('{account}', 1, 'invite');",
        role="service_role", check=False,
    )

    assert refused.returncode != 0
    assert "SEATS_CAP" in refused.stderr
    assert entitlement(account, "seats_used") == "1"


def test_a_second_account_on_the_same_email_is_refused(account: str) -> None:
    email = scalar(
        f"select email from setwall.accounts where id = '{account}';", role="service_role"
    )

    refused = psql(
        "insert into setwall.accounts (email, api_key_hash) "
        f"values ('{email}', '{uuid.uuid4().hex}');",
        role="service_role", check=False,
    )

    assert refused.returncode != 0
    assert "duplicate key" in refused.stderr


def test_no_function_is_executable_by_public_or_the_api_roles() -> None:
    """Holds for functions added by later migrations too: the check reads the catalog."""
    open_functions = psql(
        "select p.oid::regprocedure from pg_proc p "
        "join pg_namespace n on n.oid = p.pronamespace "
        "where n.nspname = 'setwall' and ("
        "  has_function_privilege('anon', p.oid, 'execute') or "
        "  has_function_privilege('authenticated', p.oid, 'execute') or "
        "  exists (select 1 from aclexplode(coalesce(p.proacl, acldefault('f', p.proowner))) a "
        "          where a.grantee = 0 and a.privilege_type = 'EXECUTE'));"
    ).stdout.strip()

    assert open_functions == ""


@pytest.mark.parametrize("role", API_ROLES)
def test_an_api_role_cannot_grant_itself_credits_even_with_schema_usage(
    role: str, account: str
) -> None:
    """The misconfiguration the privileges migration is written for.

    An operator who grants USAGE on the schema to the public API roles has
    broken the documented rule; the functions and tables must still refuse.
    """
    psql(f"grant usage on schema setwall to {role};")
    try:
        granted = psql(
            f"select setwall.apply_grant('{account}', '{uuid.uuid4().hex}', 'gift', "
            "'none', 100000, 'auteur', 250000, true, null, null);",
            role=role, check=False,
        )
        read = psql("select count(*) from setwall.accounts;", role=role, check=False)
    finally:
        psql(f"revoke usage on schema setwall from {role};")

    assert granted.returncode != 0
    assert "permission denied" in granted.stderr
    assert read.returncode != 0
    assert entitlement(account, "credits") == "25"


@pytest.mark.parametrize("role", API_ROLES)
def test_an_api_role_has_no_usage_on_the_schema(role: str) -> None:
    assert scalar(f"select has_schema_privilege('{role}', 'setwall', 'usage');") == "f"
