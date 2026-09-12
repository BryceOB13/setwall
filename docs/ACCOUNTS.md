# Accounts: provisioning, tenancy, keys, metering and the ledger

This is the account layer of Setwall as the code implements it. Every
statement names the module that does it and, where one exists, the test that
holds it. The design reasoning (why selection is never metered, why
generation runs on the caller's key) is in
[BILLING_DESIGN.md](../BILLING_DESIGN.md); the scaling design that is not
built is in [HOSTING.md](HOSTING.md).

## Two modes

| | stdio (default) | HTTP (`SETWALL_TRANSPORT=streamable-http`) |
|---|---|---|
| Who is calling | one local owner, `identity._LOCAL_OWNER` (id `local-owner`) | an account resolved from `Authorization: Bearer sw_...` |
| Account store | not needed | Postgres through PostgREST (`identity.AccountStore`) |
| Provider keys | the process environment (`.env`) | stored per account, encrypted |
| Quotas and credits | never checked | checked on every metered path |
| Sees | every row | its own rows |

A tool call on the HTTP transport with no bearer token is refused; it never
falls through to the owner (`server.account_from_ctx`, held by
`tests/test_http_surface.py::test_http_ctx_shape_reaches_account_resolution`
and, for every registered tool,
`test_no_registered_tool_answers_over_http_without_a_token`). On the REST
routes a missing or unknown token is a 401.
The owner is identified by the sentinel id, never by email, so an account
created with the owner's address gains nothing (`identity.Account.is_owner`).

A "token account" is an account resolved from a bearer token, as opposed to
the stdio owner. Two environment variables keep an older word for the same
thing: `SETWALL_HOSTED_IMPORT` and `SETWALL_SYNC_HOSTED_BOARDS` apply to
token accounts' boards. The first migration's filename
(`..._beta_schema.sql`) is likewise historical; renaming an applied
migration would break existing databases.

## Creating an account

All three entry points end in one call,
`AccountStore.create_account(email, tier)`.

| | `POST /api/v1/admin/accounts` | `POST /api/v1/accounts` | `create_account` MCP tool |
|---|---|---|---|
| Code | `server._admin_create_accounts`, `provisioning.py` | `server._create_account_http`, `provisioning.py` | `pipeline.create_account` |
| Caller | the operator, with `SETWALL_ADMIN_TOKEN` | anyone who can reach the server | the owner only (stdio) |
| Per request | 1 to 100 accounts | 1 | 1 |
| Tier | any tier in `identity.TIER_CAPS` | always `free`; a paid tier named in the request adds a Checkout link | any tier in `identity.TIER_CAPS` |
| Rate limit | none | yes (below) | none |

What `create_account` does, in order (`identity.py`):

1. Generates the token: `sw_` followed by `secrets.token_urlsafe(32)`
   (32 random bytes).
2. Inserts the `setwall.accounts` row with the lower-cased email, the tier,
   and `api_key_hash`, the SHA-256 of the token. The token itself is never
   written anywhere (`test_token_never_stored_in_the_clear`,
   `test_account_creation_mints_token_once`).
3. Inserts the `setwall.entitlements` row: the tier's opening credits and its
   caps, translated by `entitlement_caps` (`test_account_creation_grants_tier_caps`).
4. If step 3 fails, deletes the row from step 2 and re-raises. The two
   inserts are separate PostgREST requests, not one transaction; the delete
   is the compensation. If the delete also fails the error is logged and an
   account row without an entitlement row remains.
5. Returns the account and the token. This is the only time the token exists
   in the clear.

`accounts.email` and `accounts.api_key_hash` are both `unique`. A second
request for the same email is refused with a message that says the token
cannot be looked up again. The store client raises a typed
`AccountExistsError` for a unique violation and `AccountStoreUnavailableError`
for a network failure or a 5xx, so a caller can tell the two apart
(`test_the_store_client_types_a_conflict_and_an_outage`).

What the code does not do:

- It does not verify that the caller controls the email address.
- It has no token recovery, rotation or revocation call. A lost token means
  a new account under a different email, or an operator editing the row.
- It cannot delete or deprovision an account. Deleting the `accounts` row by
  hand cascades to the entitlement, the ledger rows and the provider keys,
  but the account's boards, projects, edits and cached files in the SQLite
  store and on disk are left behind; nothing purges them.
- It has no suspend or disable flag. An account stops working when its row
  is gone and the five-minute cache has expired.
- It cannot list or look up accounts; the operator reads the table.
- It has no operator-defined tiers. The tier names are a `CHECK` constraint
  on `accounts.tier`, the keys of `identity.TIER_CAPS` and the tiers named
  in `billing.CATALOG`. Changing the ladder means changing all three and the
  tests that pin them.

### The operator route

`POST /api/v1/admin/accounts` is how an operator provisions accounts on a
running HTTP server.

- It exists only when `SETWALL_ADMIN_TOKEN` is set to at least 32
  characters; otherwise it answers 404. A shorter value counts as unset
  (`test_a_short_operator_token_leaves_the_route_absent`).
- The request carries `Authorization: Bearer <that token>`, compared in
  constant time; anything else is a 401. The operator token is not an
  account token and opens no other route
  (`test_the_operator_token_is_not_an_account_token`).
- The body is `{"accounts": [{"email": "...", "tier": "free"}, ...]}` with 1
  to 100 entries; `tier` is optional and may be any tier.
- The reply is 200 with `created` (a count) and `results`, one per entry in
  order. A result's `status` is `created` (with `account_id`, `tier` and
  `api_token`, shown once), `exists` (the email already has an account, or
  appeared earlier in the same request), `invalid` (bad email or unknown
  tier) or `failed` (the store did not answer). Sending the same batch
  again therefore creates nothing twice, but it cannot return a token a
  second time (`test_operator_route_reports_each_entry`).
- The public limiter is not consulted
  (`test_operator_route_creates_a_batch_on_any_tier_outside_the_limiter`).

Accounts in a batch are created one after another, each with the two store
requests described above. There is no transaction across a batch: a failure
part-way leaves the earlier accounts in place. The route's throughput has
not been measured. Provisioning more than 100 accounts is more than one
request.

### The HTTP route

`POST /api/v1/accounts` takes `{"email": "...", "tier": "free"}` as JSON and
answers JSON. A body that is not JSON is refused with 400
(`test_account_creation_refuses_a_body_that_is_not_json`). The reply carries
`account_id`, `email`, `tier`, `requested_tier`, `api_token`, `mcp_url`, a
ready-to-paste `config` block for an MCP client, and `checkout_url` (null
unless a paid tier was requested and Stripe is configured). It is sent with
`Cache-Control: no-store`.

| status | when |
|---|---|
| 200 | created |
| 400 | not JSON, no `@` in the email or longer than 200 characters, unknown tier |
| 409 | that email already has an account |
| 429 | over the rate limit |
| 503 | the account store is not configured (`SUPABASE_URL`, `SETWALL_SUPABASE_SERVICE_KEY`) or did not answer |

Validation and the store-configured check run before the limiter, so a
malformed request or an unconfigured server does not consume an attempt
(`test_a_bad_request_does_not_consume_a_rate_limit_attempt`,
`test_an_unconfigured_store_does_not_consume_an_attempt`).

### The rate limit, and what it does not cover

`provisioning.creation_allowed` keeps two counters in process memory: a
sliding hour per client address (default 3) and a calendar-day total for the
process (default 200). `SETWALL_ACCOUNTS_PER_IP_HOUR` and
`SETWALL_ACCOUNTS_PER_DAY` change them; a missing, zero, negative or
unparseable value falls back to the default rather than switching the limit
off (`test_account_creation_limits_*`).

What the limit is keyed on, and where it stops:

- **The client address is the socket peer** (`provisioning.client_address`).
  `X-Forwarded-For` is ignored unless the peer is listed in
  `SETWALL_TRUSTED_PROXIES` (addresses or CIDR ranges, empty by default).
  When it is, the address is the right-most entry in the header that is not
  itself a trusted proxy: the hop the operator's proxy appended. Entries to
  the left of it are supplied by the client and are never used
  (`test_a_trusted_proxy_supplies_the_rightmost_untrusted_hop`,
  `test_a_spoofed_forwarded_header_does_not_evade_the_limit`).
- **Behind a proxy with no trusted proxy configured, every request has the
  proxy's address**, so the per-address limit becomes a limit of 3 an hour
  for everyone. Set `SETWALL_TRUSTED_PROXIES`.
- **The address table is bounded** at 10,000 entries. When it is full,
  entries whose attempts have aged out are dropped; if it is still full a
  new address is refused. Live counts are never discarded
  (`test_a_full_address_table_refuses_new_addresses_and_keeps_live_counts`).
- **The daily total can be used up by anyone.** 200 accepted creations from
  enough distinct addresses close self-serve creation for the rest of the
  day. The operator route is not affected.
- **The counters belong to one process.** They reset on restart and are not
  shared between replicas, so a deployment with more than one process needs
  the limit at the proxy as well.

## Authenticating a request

`server.resolve_cached` turns the bearer token into an `Account`:

1. Hash the token (SHA-256) and look the hash up in a process-level cache
   (TTL 300 seconds; 512 entries, the oldest dropped when it is full).
2. On a miss, `AccountStore.resolve_token` reads the account by
   `api_key_hash`, then reads its `provider_keys` rows and decrypts them.
   That is two PostgREST requests per cache miss.
3. An unknown token is refused with "Unknown API token."
   (`exceptions.AuthRequiredError`; a 401 on the REST routes).

The cache is why a change made directly in the database (a tier edit, a
deleted account) can take up to five minutes to reach a running process.
`store_provider_key` clears the cache so a newly stored key is used at once.

`tests/test_billing_identity.py::test_account_resolution_precedes_every_use`
checks that every tool in the pipeline resolves the account before it uses
it.

## Tenant isolation

Isolation is enforced in two places with two different mechanisms.

**The account store (Postgres).** Three things together keep it to the
server:

1. `supabase/migrations/20260828_01` enables row level security on all four
   tables and defines no policies.
2. `supabase/migrations/20261211_04` revokes every privilege on the schema,
   its tables, its sequences and its functions from `PUBLIC`, `anon` and
   `authenticated`, and grants them to `service_role` only. This matters for
   the functions in particular: they are `security definer`, PostgreSQL
   grants `EXECUTE` on a new function to `PUBLIC` by default, and the two
   earlier migrations revoked it only from `anon` and `authenticated` by
   name, which leaves the `PUBLIC` grant standing.
3. The schema is never granted to `anon` or `authenticated`.

Rule 3 is the operator's to keep, and rule 2 is what holds if it is broken:
`tests/test_sql_ledger.py` grants `USAGE` on the schema to each API role and
checks that `apply_grant` and a table read are still refused. A later
migration that adds a function must revoke `EXECUTE` from `PUBLIC` for it
(a per-schema default privilege cannot do that in advance); the same test
module fails if any function in the schema is executable by `PUBLIC`,
`anon` or `authenticated`.

Only the server, holding the service-role key, reaches the data, and every
`AccountStore` call filters by `account_id`.

**Board data (SQLite and the file cache).** Rows that belong to an account
carry `owner_id`: `boards`, `assets`, `workflow_runs`, `sync_runs`, `edits`,
`projects` and what hangs off them. There is no row-level security in SQLite;
the check is application code at a small number of places every tool goes
through. This is weaker than a structural guarantee: a new code path that
skips the check reads across accounts, and only review and tests stand in
the way. `pipeline._board_hashes` takes the account as a required argument
and refuses `None`, and `test_every_board_read_names_its_caller` fails if a
call omits it.

| what | where the check lives | held by |
|---|---|---|
| reading, re-indexing or syncing a board | `pipeline._board_hashes`, the ownership checks in `index_board`, `index_source` and `sync.py` | `tests/test_archive_source.py`, `tests/test_sync.py` |
| projects, roles, worlds | `projects/store.py`: a store is bound to one account at construction | `tests/test_project_access.py` |
| file bytes (`/api/v1/assets/{id}`, `/api/v1/images/{hash}`) | `serving.asset_visible`, `serving.visible_image`, `serving.path_is_served` | `tests/test_http_surface.py::test_byte_routes_scope_and_headers` |
| edits | `edit._scoped_edit_row` | `tests/test_edit.py` |
| agent runs and usage | `owner_id` filter in `agents.py`, `costs.usage_report` | `tests/test_agents.py` |
| locked knowledge blocks | `owner_id` in `knowledge/blocks.py` | `tests/test_knowledge.py::test_owner_scoping_isolates_tenants` |

A row another account owns is reported as not found, not as forbidden. Rows
with no `owner_id` predate tenancy and belong to the owner. The 19 older
tools in `server.py` read unscoped tables and use the server's own provider
keys, so `server.require_owner` refuses them for every token account.

Two things are shared across accounts by design:

- **Vectors.** The embedding store is keyed by content hash and embedding
  model, not by account, for every source: public board images, uploads and
  kept renders alike. An image two accounts both index is embedded once.
  What an account may read is decided by board ownership, not by the vector
  table. Two consequences are not designed
  away. First, a reference is charged only when its image is newly embedded,
  so whether an upload was charged tells the uploading account whether some
  other account already holds the identical file. Second, the reference cap
  counts images an account was first to embed, not images it holds, so an
  account whose images are already in the pool can hold more than its cap.
  BILLING_DESIGN.md (deep dive 4) says an uploaded image's vector should not
  be pooled; that split is not built.
- **A board URL has one owner per store.** `boards.url` is unique, so a
  second account indexing the same public board URL is refused with
  "already indexed by a different account". BILLING_DESIGN.md describes the
  provenance split that would lift this; it is not built.

## Provider keys

An account stores its own keys for generation (fal, Runway, Higgsfield),
audio (ElevenLabs) and language models with `store_provider_key` or
`POST /api/v1/provider_keys`.

- **Encryption.** `identity.encrypt_key` uses Fernet from the `cryptography`
  package (AES-128-CBC with an HMAC-SHA256 tag). The Fernet key is one
  unsalted SHA-256 of `SETWALL_KEY_SECRET`, base64-encoded, with no key
  stretching. That is sound only for a high-entropy secret: use 32 or more
  random bytes from a generator, not a passphrase. One secret encrypts every
  account's keys; isolation between accounts is the `account_id` column, not
  a per-account key.
- **At rest.** `setwall.provider_keys` holds `(account_id, provider,
  key_ciphertext)`. A copy of the database without the secret yields no
  provider key (`test_provider_key_roundtrip`).
- **Failing closed.** With the wrong secret, decryption raises and the key is
  skipped with a warning; it is never passed through as ciphertext
  (`test_wrong_secret_fails_closed`). With no secret set, storing or reading
  a key raises.
- **In memory.** Decrypted keys live on the cached `Account` object for up to
  five minutes.
- **Never echoed.** `account_status` lists provider names only. Error text
  from a provider or from the account store passes through `redact.py`
  before it reaches a log or a response (`tests/test_readiness_hardening.py`).
- **Not built.** There is no rotation of `SETWALL_KEY_SECRET`: a stored row
  carries no key version, so changing the secret makes every stored key
  undecryptable until the account stores it again. A KMS or vault is design
  only ([HOSTING.md](HOSTING.md)).

A token account's render uses that account's key. If it has none, the render
is refused before anything is uploaded; the server's own key is used only
for the owner and for the optional managed allowance (`managed.py`, off
unless `SETWALL_MANAGED_RENDERS` is set).

## What is metered, and what stops an account

The caps are data: `identity.TIER_CAPS`, one row per tier.

| tier | references kept | opening credits | keep video bytes | projects | seats |
|---|---|---|---|---|---|
| free | 1,000 | 25 | no | unlimited | 1 |
| studio | 50,000 | 250 | yes | unlimited | 1 |
| auteur | 250,000 | 1,000 | yes | unlimited | 3 |

Unlimited is SQL `NULL`, never a large number. Credits are granted when the
account is created and, for a paid tier, on each paid renewal invoice
(`billing.handle_event`). Nothing refills a free account's credits.

| what | metered how | refuses with |
|---|---|---|
| `select_references` | not metered | never |
| a newly embedded reference (index, keep, upload) | `charge_refs` before the embedding call; a shortfall or a failure is released (`pipeline._embed_metered`) | `REFS_CAP` |
| keeping a video's bytes | a flat 25 references on top of its keyframes (`pipeline.VIDEO_BYTES_SURCHARGE_REFS`), where the tier allows it | `REFS_CAP` |
| curation, moodboard identity (1 credit), a shot plan (5) | `spend_credits` before the model call, `refund_credits` if it fails | `NO_CREDITS` |
| an agent run on the `platform` gateway | credits per workflow (`costs.platform_run_credits`), refunded on failure | `NO_CREDITS` |
| any agent run | a dollar budget per run; each model call is added to it and the run stops once the cap is reached (`costs.Budget`) | `BudgetExceededError` |
| a managed render | credits, and a per-account count of attempts read from the ledger | policy refusal |
| projects, seats | `charge_project`, `charge_seat` | `PROJECTS_CAP`, `SEATS_CAP` |
| generation | not metered by Setwall | the provider, on the caller's key |
| board imports | a per-account count over 24 hours (`sync.assert_import_budget`, counted in SQLite) | import limit |

The charge comes before the work. An account at its cap is refused before the
server spends anything on it. `tests/test_meter.py` and
`tests/test_billing_identity.py` hold the caps and the refusals against an
in-memory store; `tests/test_sql_ledger.py` holds the cap and balance
refusals against the SQL; `tests/test_costs.py` holds the budgets. The
credit amounts are `costs.CREDIT_SCHEDULE`, which is also what
`price_list_tool` reports.

A reference is charged when its vector is newly embedded. An image whose
vector is already in the store, embedded by any account, is not charged
again ("Vectors" above).

## The ledger

`setwall.usage_events` is the ledger: one row per mutation with the account,
a `kind`, a signed `quantity`, an optional unique `idempotency_key` and an
optional Stripe reference. `setwall.entitlements` is the materialised
balance read on the request path. Every mutation is one Postgres function
(`supabase/migrations/20260828_02`, `20260902_03`), called through
`AccountStore._rpc`.

What the SQL guarantees. Items 1 to 3 are checked against the plpgsql
itself by `tests/test_sql_ledger.py`, which applies the migrations to a
PostgreSQL service in CI:

1. **Ledger and balance move together or not at all.** Each function inserts
   the ledger row and updates the entitlement in one transaction. The cap or
   balance check is in the `UPDATE`'s `WHERE` clause; when no row matches
   the function raises, and the raise rolls the ledger insert back too.
2. **A cap cannot be passed by concurrent calls.** The check and the
   increment are one statement on one row, so two calls cannot both read the
   old value (`test_concurrent_charges_stop_exactly_at_the_cap`: 30
   concurrent charges of 1 against a cap of 10 end at 10 with 10 ledger
   rows).
3. **A grant applies once.** `apply_grant` inserts its idempotency key first
   (`cs:<checkout session>` or `in:<invoice>`); a second delivery finds the
   key, changes nothing and returns `duplicate`. Stripe redelivery and
   concurrent delivery are both no-ops
   (`test_webhook_replay_grants_exactly_once`,
   `test_completed_and_async_succeeded_share_one_grant`).
4. **Only the webhook moves a tier.** `POST /stripe/webhook` verifies the
   signature against `STRIPE_WEBHOOK_SECRET` and refuses an unsigned or
   tampered payload (`test_unsigned_webhook_is_refused`,
   `test_signature_verification_accepts_valid_and_rejects_tampered`).
   A downgrade lowers caps and leaves the library in place
   (`test_subscription_deleted_downgrades_but_keeps_library`).

What it does not guarantee:

- **Charges are not idempotent.** `charge_refs`, `charge_project` and
  `charge_seat` accept an idempotency key but the pipeline does not pass
  one, and `spend_credits` takes none. A client that retries a metered call
  is charged for each attempt that reaches the function. The in-process
  duplicate guard on generation (`pipeline._IN_FLIGHT`) covers one process.
- **Refunds are compensation, not a transaction.** A credit is spent, the
  work runs, and a failure calls `refund_credits`. A process that dies
  between the two leaves the spend in place.
- **Nothing reconciles the ledger against the balance.** The entitlement row
  is authoritative on the request path. A job that re-derives it from the
  ledger is described in BILLING_DESIGN.md and is not built.
- **The `status` column is unused.** Every row is written `captured`. The
  reserve, capture and release states in the schema belong to a design in
  BILLING_DESIGN.md that the functions do not implement.
- **Most of the suite does not run the SQL.** Outside
  `tests/test_sql_ledger.py`, the tests use an in-memory double of the store
  (`tests/test_billing_identity.py::FakeStore`) that implements the same
  contract in Python. The SQL tests need a database: CI provides one, and
  locally they are skipped unless `SETWALL_TEST_PG_DSN` is set. They cover
  the functions and the privileges, not PostgREST or a Supabase project.

## Billing

Billing is optional. With `STRIPE_SECRET_KEY` unset nothing is sold: every
account stays on the free tier and `upgrade_link` returns
`SETWALL_SPONSOR_URL` if the operator set one. With it set, `billing.py`
holds a three-item catalog addressed by Stripe lookup key, builds Checkout
links tagged with the account id, and the webhook applies grants through
`apply_grant`. Checkout needs `SETWALL_CHECKOUT_SUCCESS_URL` and
`SETWALL_CHECKOUT_CANCEL_URL`; the server serves no pages to send a buyer
back to (`test_checkout_refuses_without_return_addresses`).

The amounts and product names in `billing.CATALOG` are placeholders. An
operator sets their own before running `ensure_catalog`. Without billing, an
operator places an account on a paid tier through the operator route or the
owner's tool.

## What bounds scale today

Nothing in this layer has been load-tested. There is no measured number of
accounts per instance, requests per second, or concurrent sessions, and no
test runs two server processes against one store. What can be said is which
component holds which state.

| state | where it lives | consequence |
|---|---|---|
| accounts, entitlements, ledger, provider keys | Postgres, reached over PostgREST with a new HTTP client per call | shared by any number of server processes; each uncached request costs two round trips, each metered operation one more, each on a new connection |
| resolved accounts | a dict in each process, 512 entries, TTL 300 s | not shared; a removed account keeps resolving for up to five minutes; with more than 512 active accounts in that window the oldest entries are re-read |
| account creation limiter | a dict in each process | per-process limits; not shared |
| boards, pins, vectors, projects, edits, runs | one SQLite file (WAL mode) through one connection per process | one writer; in practice one server process per data directory |
| image cache and generated files | the local filesystem under `SETWALL_DATA_DIR` | one node |
| duplicate-generation guard | a set in each process | does not span processes |
| board sync scheduler, agent runs | asyncio tasks in the server process | stop with the process; a run's steps so far stay in `workflow_runs` |

So the account store can serve many accounts and many processes, and the
board store cannot yet: SQLite and the local file cache tie a deployment to
one process on one node. Ranking loads one board's vectors into memory per
selection, so memory follows concurrent selections rather than the number of
accounts, but that too is reasoning from the code, not a measurement.

What a larger deployment would change is written down in
[HOSTING.md](HOSTING.md): board data in Postgres behind the existing
`database.py` seam, bytes in object storage, the duplicate guard as an
advisory lock, the limiter and the account cache in a shared store. None of
it is built.

## Setting it up

1. Create a Postgres database reachable through PostgREST at `/rest/v1`. A
   Supabase project is the shape this was written against.
2. Apply all four files in `supabase/migrations/` in filename order. On
   plain PostgreSQL create the `anon`, `authenticated` and `service_role`
   roles first, with `service_role` created `BYPASSRLS` as Supabase does
   (`create role service_role nologin bypassrls`), because the tables enable
   row level security with no policies; the migrations name them and fail if they do not exist. The
   fourth file is what gives `service_role` its privileges: with only the
   first three applied, the server's writes are refused with "permission
   denied for schema setwall".
3. Expose the `setwall` schema to the API (in Supabase: API settings,
   exposed schemas). **Do not grant `USAGE` on the schema to `anon` or
   `authenticated`.** Exposing a schema and granting it are separate steps,
   and the server needs only the service role.
4. Set `SUPABASE_URL`, `SETWALL_SUPABASE_SERVICE_KEY` and
   `SETWALL_KEY_SECRET` (random data, not a passphrase). To provision
   accounts as the operator, set `SETWALL_ADMIN_TOKEN` to at least 32 random
   characters. Behind a proxy, set `SETWALL_TRUSTED_PROXIES`.
5. Start the server with `SETWALL_TRANSPORT=streamable-http` and create
   accounts:

```bash
curl -s http://127.0.0.1:8000/api/v1/admin/accounts \
  -H "authorization: Bearer $SETWALL_ADMIN_TOKEN" \
  -H 'content-type: application/json' \
  -d '{"accounts": [{"email": "first@example.com", "tier": "free"}]}'
```

Each result's `api_token` is the bearer token for `/mcp` and `/api/v1/*`.

To check the SQL yourself, point `SETWALL_TEST_PG_DSN` at a scratch database
you can afford to lose (the tests drop and rebuild the `setwall` schema in
it) and run `uv run pytest tests/test_sql_ledger.py`.

What has not been done: the privileges migration was run on local
PostgreSQL 14 and runs in CI on PostgreSQL 16; it has not been applied to a
Supabase project as part of this work, and PostgREST is not part of any
test.
