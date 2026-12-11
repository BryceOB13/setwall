# Setwall

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

The server is licensed AGPL-3.0-only; the ComfyUI node pack under
`integrations/comfyui/` is MIT.

Setwall is a self-hostable framework for reference-driven image and video
generation: an MCP server, a REST API over the same tool implementations,
and a multi-tenant account layer underneath both. The account layer is what
lets one deployment serve many accounts: an account is created with one API
call, gets a bearer token, stores its own provider keys encrypted, sees only
its own data, and is metered and capped through atomic Postgres functions
that write a ledger. On top of that, the tools index a board of reference
images, rank and order them for a scene, fit the set to a target model's
limits, and send the pixels to a provider on the calling account's key. It
serves no web pages; every route answers JSON or file bytes. You run it
yourself.

```
create account ──► bearer token ──► store provider key ──► index ──► select ──► generate
POST /api/v1/accounts   sw_...      Fernet, per account     embed    rank +     the account's
(self-serve), or                                             a board  order     own key; receipt
POST /api/v1/admin/accounts
(the operator, in batches)
```

## The account and tenancy model

[docs/ACCOUNTS.md](docs/ACCOUNTS.md) is the full description. The short
form, with the module that implements each claim and the test that holds it:

**How an account is created.** Three entry points, one store call
(`identity.AccountStore.create_account`):

- `POST /api/v1/admin/accounts`: the operator's route. It exists only when
  `SETWALL_ADMIN_TOKEN` is set and takes that token as its bearer. One
  request creates up to 100 accounts on any tier and returns a result per
  entry (`created` with the token, `exists`, `invalid` or `failed`), so a
  repeated request does not duplicate an email. The public rate limit does
  not apply (`server._admin_create_accounts`).
- `POST /api/v1/accounts` with `{"email": "..."}`: self-serve and
  unauthenticated, JSON only, always opens on the free tier, and limited to
  3 per client address per hour and 200 per day per process by default
  (`server._create_account_http`, `provisioning.py`).
- the `create_account` MCP tool: owner only, any tier, no limit, reached
  over stdio (`pipeline.create_account`).

The token is `sw_` plus 32 random bytes, returned once and stored only as a
SHA-256 hash. An entitlement row with the tier's caps and opening credits is
written with it; if that second insert fails the account row is removed.
Held by `tests/test_billing_identity.py` (`test_token_never_stored_in_the_clear`,
`test_account_creation_grants_tier_caps`) and `tests/test_http_surface.py`
(the `test_account_creation_*` and `test_operator_route_*` tests). The batch
route creates its accounts one after another, two store requests each; it
has not been timed. There is no email verification, no token rotation, and
no call that lists, suspends or deletes an account.

**How tenants are isolated.** Over HTTP no tool returns data without a
bearer token, and a call without one never falls through to the local owner
(`server.account_from_ctx`,
`test_no_registered_tool_answers_over_http_without_a_token`). In the account
store, row level security is on with no policies, and
`supabase/migrations/20261211_04` revokes every privilege on the schema, its
tables and its functions from `PUBLIC`, `anon` and `authenticated` and grants
them to `service_role` alone, so only the server's service-role key reaches
them. `tests/test_sql_ledger.py` checks this on a real PostgreSQL in CI,
including that an API role handed `USAGE` on the schema by mistake still
cannot call a metering function. Board data carries an `owner_id` and is
checked in application code, not by the database, at the places every tool
passes through: `pipeline._board_hashes` for boards, `projects/store.py` for
projects and worlds, `serving.py` for file bytes, `edit.py` for edits.
Another account's row reads as not found. Held by
`tests/test_project_access.py`, `tests/test_archive_source.py`,
`tests/test_sync.py`, `test_every_board_read_names_its_caller` and
`test_byte_routes_scope_and_headers`. The 19 older tools in `server.py`
predate tenancy and are refused for every token account
(`server.require_owner`). Embedding vectors are the exception to
per-account scoping: they are pooled by image content
([docs/ACCOUNTS.md](docs/ACCOUNTS.md), "Vectors").

**How provider keys are encrypted.** Each account stores its own keys
(`store_provider_key`, `POST /api/v1/provider_keys`). They are encrypted
with Fernet before they leave the process, under a key derived from one
server secret, `SETWALL_KEY_SECRET` (`identity.encrypt_key`). A wrong secret
fails closed: the key is skipped, never passed through. Keys are never
echoed back, and provider or store error text is redacted before it reaches
a log or a response (`redact.py`). Held by `test_provider_key_roundtrip`,
`test_wrong_secret_fails_closed` and `tests/test_readiness_hardening.py`.
The Fernet key is a single SHA-256 of the secret with no key stretching, so
the secret must be random data, not a passphrase. It cannot be rotated
without re-storing every key.

**How usage is metered and capped.** Caps are data
(`identity.TIER_CAPS`): references kept, credits, seats, projects. Selection
is never metered. A reference is charged when its image is newly embedded,
before the embedding call, and released on a shortfall
(`pipeline._embed_metered`); an image some account has already embedded is
not charged again, so the cap counts new embeddings rather than images
held. The
credit-metered extras (curation, a shot plan, moodboard identity, an agent
run on the `platform` gateway) spend before the model call and refund on
failure; every agent run stops at a dollar budget (`costs.Budget`).
Generation is not metered: it runs on the account's own provider key. Held
by `tests/test_meter.py`, `tests/test_costs.py`,
`tests/test_managed.py` and `tests/test_billing_identity.py`.

**What the ledger guarantees.** Every quota or credit mutation is one
Postgres function (`supabase/migrations/20260828_02`, `20260902_03`) that
inserts a `usage_events` row and updates the entitlement in the same
transaction, with the cap check in the `UPDATE`'s `WHERE` clause. A refused
charge leaves no ledger row, and concurrent charges cannot pass a cap:
`tests/test_sql_ledger.py` applies the migrations to a PostgreSQL service in
CI and checks both, with 30 concurrent charges against a cap of 10. A
Stripe grant is keyed by an idempotency key, so a redelivered webhook
applies once (`test_webhook_replay_grants_exactly_once`). What it does not
guarantee: the reference and credit charges carry no idempotency key, so a
retried call is charged again; refunds are compensation, not a transaction;
and nothing reconciles the ledger against the balance. The rest of the suite
runs against an in-memory double of the store, not the SQL.

## Architecture

```
 MCP client ─┐                                 ┌─ Postgres via PostgREST (account store)
 REST client ├─► /mcp, /api/v1/*  ─► resolve ──┤    accounts, entitlements,
 ComfyUI     ┘   one tool function   account   │    usage_events (ledger), provider_keys
                 per operation       (cached)  │
                                               └─ SQLite + local files (board store)
 sources                                            boards, pins, float32 vectors tagged
 ───────                                            with their embedding model, projects,
 public Pinterest board ─┐                          edits, runs; image cache by sha256
 Are.na channel          │
 export archive (zip)    ├─► index ─► hosted embedder (image and text in one space)
 Met / Smithsonian (CC0) │
 kept renders (keyframes)┘

 select:   scene text ─► query vector (cached) ─► cosine over one matrix per board
           ─► incremental MMR ─► slot order for the target model
 generate: providers.toml profile ─► fit, pack, pick transport
           ─► fal / Runway / Higgsfield on the account's key
           ─► receipt; a declined request narrows, then tries the fallback chain
```

Three surfaces share one implementation: MCP tools (stdio or streamable
HTTP), the REST facade `/api/v1/*`, and the ComfyUI node pack, which is a
REST client. Every REST route runs the same tool function through a stub
context (`server.HTTP_STATE`), so authentication, quotas and metering are
not duplicated.

There are two modes. On stdio there are no accounts: the server is one
local owner reading keys from `.env`, and nothing is metered. On HTTP every
tool call carries a token, the account store is required, and each account
is scoped and capped as described above. The routes that take no account
token are `/health`, the two account-creation routes and the Stripe
webhook.

### Module tour

- **Server.** `server.py` is the FastMCP instance and the plain-HTTP routes;
  `__main__.py` runs it on stdio or HTTP, where `build_http_app` adds CORS.
- **Accounts, keys, metering, ledger.** `identity.py` (account store, token
  hashing, key encryption, `TIER_CAPS`), `provisioning.py` (the creation
  limiter, the client-address rule, the operator-token check), `billing.py` (optional Stripe catalog,
  checkout and webhook), `costs.py` (model-call metering and run budgets),
  `managed.py` (an optional, bounded render allowance on the operator's key,
  charged in credits, off unless configured), `receipt.py` (the provenance
  receipt for each generation), `serving.py` (tenant-scoped file bytes),
  `redact.py`, `netsafety.py` (outbound fetch restrictions).
- **Ranking.** `selection/ranking.py`: cosine over one numpy matrix per
  board, incremental MMR for diversity, then an order for the target model's
  slot semantics, with a reason per image. `selection/propensity.py` logs
  what was served at which position.
- **Embeddings.** `embedding/` with `embedders.toml` (5 hosted embedders).
  The store records the model per vector and refuses to mix models.
- **Generation.** `generation/providers.toml` is the model table (25
  profiles: capacity, wire formats, duration and ratio spelling, fallbacks,
  dated prices where known); `registry.py` validates it at load.
  `fitting.py`, `packing.py`, `negotiate.py` and `narrowing.py` fit a
  selection to a profile; `adapters/` speak to fal, Runway and Higgsfield;
  `transport.py` decides how bytes reach a URL-only model.
- **Sources and sync.** `http_fetch.py` reads public boards over HTTP with
  `scraper.py` and `browser.py` as an owner-only browser fallback;
  `sources/` holds the Are.na, museum and archive readers; `sync.py`
  reconciles a board with its source.
- **Language models and agents.** `llm.py` is one client over a dozen
  vendors and any OpenAI-compatible endpoint; `agents.py` runs bounded
  tool-use loops with approval gates; `ui_operator.py` drives a generation
  tool's web app behind a gate before any submit.
- **Edit, sound, export.** `edit.py`, `sound.py`, `timeline.py` (OTIO and
  EDL sidecars), `export_bundle.py`.
- **Knowledge.** `knowledge/`: executable recipes and destinations as TOML,
  285 craft notes, a roster of 27 AI-native directors, and film and campaign
  references (metadata and links only). No transcripts ship.
- **Projects.** `projects/`: projects, roles and named worlds.

### Design notes

- **No vector database, by measurement.** Vectors are float32 blobs in
  SQLite. The dot product alone is 0.08 ms at 2k images and 11 ms at 100k
  on one development machine; MMR is where the time goes, so that is what
  was optimised. `python -m setwall.benchmark` reproduces the comparison from a
  saved corpus.
- **Reference order is an output.** Models weight early references harder
  and some address them positionally, so a selection is ordered for the
  target model and every image carries a reason.
- **Provider facts are data.** Each profile names its source and most carry
  a read date; an unmappable value raises at load rather than being dropped.
- **Vectors carry their provenance.** Cosine similarity between vectors from
  two models does not error, it returns confident nonsense, so the store
  refuses to mix them (`embedding/store.py`).
- **Decisions reversed by measuring them.**
  [docs/DECISIONS.md](docs/DECISIONS.md) keeps each settled decision with
  its numbers.

## The tool surface

68 MCP tools are registered. The 49 below are the current surface; a few
of them are owner only, as marked. The other 19 (the older text-based
surface in `server.py`) are all owner only.

| group | tools |
|---|---|
| accounts and keys | `create_account` (owner), `account_status`, `store_provider_key`, `test_provider_key`, `llm_providers`, `upgrade_link` |
| usage | `usage_report`, `price_list_tool`, `storage_report` |
| index and sync | `index_board`, `index_source`, `sync_board`, `sync_status` |
| select | `select_references`, `record_selection_feedback`, `build_moodboard`, `contact_sheet`, `export_selection` |
| generate | `generate_video`, `keep_generation` |
| plan | `plan_shots` |
| worlds | `suggest_worlds`, `create_world`, `list_worlds`, `rename_world` |
| edit | `create_edit`, `plan_edit`, `edit_status`, `list_edits_tool`, `add_edit_marker`, `move_edit_marker`, `remove_edit_marker`, `render_edit_marker`, `attach_edit_sound`, `export_edit_tool` |
| sound | `generate_sound_effect`, `sfx_prompt_preview` |
| agents | `list_agent_workflows`, `run_agent_workflow`, `agent_run_status`, `approve_agent_run`, `cancel_agent_run` |
| craft | `search_craft`, `read_craft_transcript` (reads only transcripts the operator has indexed; none ship), `craft_notes`, `ai_directors`, `craft_stats`, `craft_refs`, `index_craft_source` (owner) |

The three that carry the main path:

| tool | what it does | spends |
|---|---|---|
| `index_board` | read and embed a board, deduplicated by image content | the operator's embedding key; counted against the account's reference cap |
| `select_references` | rank and order the board for a scene, with a reason per image | nothing; `curate=true` adds three vision judges for one credit |
| `generate_video` | fit those pixels to a model and send them, with narrowing and fallbacks | the account's own provider key |

Language-model calls (curation, moodboard identity, agent runs) resolve in
this order: `X-LLM-*` request headers, the account's stored key, then the
server's environment. An agent run on a token account must bring its own key
or use the credit-metered `platform` gateway; the operator's key is not
spent on it otherwise (`server.llm_client_for`).

## The REST API

All routes are JSON unless they return file bytes. Everything under
`/api/v1/` except the two account-creation routes needs
`Authorization: Bearer sw_...`; a missing or unknown token is a 401. CORS
origins come from `SETWALL_CORS_ORIGINS`.
`test_the_http_app_serves_exactly_the_documented_routes` holds this table.

| route | does |
|---|---|
| `GET /health` | liveness; also reports where this deployment's source is published |
| `POST /api/v1/accounts` | create one free-tier account; returns the token once |
| `POST /api/v1/admin/accounts` | operator only: create up to 100 accounts on any tier; 404 unless `SETWALL_ADMIN_TOKEN` is set |
| `GET /api/v1/account` | the calling account's tier, caps, usage and stored provider names |
| `POST /api/v1/provider_keys` | store a provider key for the calling account |
| `POST /api/v1/index` · `/select` · `/generate` · `/keep` | the main path |
| `POST /api/v1/export` | the ordered export bundle: `NN_role.ext` by rank, a contact sheet, a cheatsheet, a zip |
| `POST /api/v1/upload` | send bytes in (a `.zip` export becomes `index_source("upload:<id>")`) |
| `GET\|HEAD /api/v1/images/{hash}` · `/api/v1/assets/{id}` | the exact bytes a board indexed; the account's own files |
| `GET\|POST /api/v1/edits` · `GET /api/v1/edits/{id}` · `POST /api/v1/edits/{id}/export` | the edit pipeline; an export writes `.otio` and `.edl` beside the MP4 |
| `GET\|POST /api/v1/boards/sync` | reconcile a board with its source; recent sync runs |
| `POST /stripe/webhook` | Stripe events, signature-verified; answers 404 unless `STRIPE_WEBHOOK_SECRET` is set |
| `/mcp` | the MCP endpoint (streamable HTTP) |

`integrations/comfyui/` is a ComfyUI node pack over this API: Select
References returns the ordered batch as an `IMAGE` batch, Generate renders
on the account's key, Keep sends the result back to the board.
[docs/EDITOR_DOOR.md](docs/EDITOR_DOOR.md) covers that surface.

## Self-hosting quickstart

Requirements: Python 3.12 or newer, [uv](https://docs.astral.sh/uv/), and
`ffmpeg` for the video paths.

### 1. Install and test

```bash
git clone https://github.com/BryceOB13/setwall && cd setwall
uv sync --all-extras
uv run pytest -q          # offline; no key and no network needed
```

The suite is about 1,400 tests and runs in one to two minutes. CI
(`.github/workflows/ci.yml`) runs ruff, mypy and pytest on Python 3.12 and
3.14, and a third job runs `tests/test_sql_ledger.py` against a PostgreSQL
16 service. Locally those tests are skipped unless `SETWALL_TEST_PG_DSN`
points at a scratch database. `make dev`, `make test`, `make lint` and `make typecheck` wrap the
same commands.

### 2. Run it for one local user (stdio, no accounts)

```bash
cp .env.example .env      # set COHERE_API_KEY, and FAL_KEY or RUNWAYML_API_SECRET
make mcp                  # or: uv run setwall-mcp
```

Mount it from any MCP client:

```json
{
  "mcpServers": {
    "setwall": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/setwall", "python", "-m", "setwall"]
    }
  }
}
```

### 3. Run it for many accounts (HTTP)

The account store is Postgres reached through PostgREST. A Supabase project
is the shape this was written against.

1. Apply all four files in `supabase/migrations/` in filename order. On
   plain PostgreSQL, create the `anon`, `authenticated` and `service_role`
   roles first, with `service_role` created `BYPASSRLS` as Supabase does
   (`create role service_role nologin bypassrls`): the tables enable row
   level security with no policies. The last file grants the schema, its tables and its
   functions to `service_role` and to nobody else; without it the server
   cannot write an account.
2. Expose the `setwall` schema to the API (in Supabase: API settings,
   exposed schemas). Do not grant `USAGE` on the schema to `anon` or
   `authenticated`. Some setup guides for custom schemas include such a
   grant; leave it out.
3. In `.env` set `SUPABASE_URL`, `SETWALL_SUPABASE_SERVICE_KEY`,
   `SETWALL_KEY_SECRET` (random data, for example `openssl rand -base64 48`;
   not a passphrase), `COHERE_API_KEY`, and point `DATABASE_PATH` and
   `SETWALL_DATA_DIR` at durable storage. To provision accounts yourself,
   also set `SETWALL_ADMIN_TOKEN` to at least 32 random characters.
4. Start the server and create accounts:

```bash
make serve                # SETWALL_TRANSPORT=streamable-http uv run setwall-mcp

curl -s http://127.0.0.1:8000/health

# the operator, in batches, on any tier
curl -s http://127.0.0.1:8000/api/v1/admin/accounts \
  -H "authorization: Bearer $SETWALL_ADMIN_TOKEN" -H 'content-type: application/json' \
  -d '{"accounts": [{"email": "a@example.com"}, {"email": "b@example.com", "tier": "studio"}]}'

# self-serve, one free-tier account, rate limited
curl -s http://127.0.0.1:8000/api/v1/accounts \
  -H 'content-type: application/json' -d '{"email": "first@example.com"}'
```

Each created account comes back with its `api_token`, shown once. The
self-serve reply also carries a ready `config` block for an MCP client.
Then store a provider key and use the API:

```bash
TOKEN=sw_...
curl -s http://127.0.0.1:8000/api/v1/provider_keys -H "authorization: Bearer $TOKEN" \
  -H 'content-type: application/json' -d '{"provider": "fal", "api_key": "..."}'
curl -s http://127.0.0.1:8000/api/v1/account -H "authorization: Bearer $TOKEN"
```

Without the account store configured the server still starts: `/health`
answers, account creation answers 503, and every other route asks for a
token.

`HOST` defaults to `127.0.0.1`. Put a TLS-terminating proxy in front before
exposing it and set `SETWALL_PUBLIC_URL` to the public origin. The
self-serve rate limit is keyed on the socket peer. Behind a proxy every
request has the proxy's address, so set `SETWALL_TRUSTED_PROXIES` to the
proxy's address or CIDR range; the limit then uses the right-most
`X-Forwarded-For` entry that is not a trusted proxy, which is the hop your
proxy appended. Values a client puts in that header are never used. The
limiter is per process and resets on restart; a deployment with more than
one process needs the limit at the proxy as well. The `Dockerfile` builds the same server with `ffmpeg` and no browser,
listening on `0.0.0.0:8000` with its data under `/data`:

```bash
docker build -t setwall .
docker run --env-file .env -v setwall-data:/data -p 8000:8000 setwall
```

Leave `DATABASE_PATH`, `SETWALL_DATA_DIR` and `GENERATED_ASSETS_DIR` out of
the env file you pass to the container, so the image's `/data` paths apply.

Billing is optional. Leave `STRIPE_SECRET_KEY` unset and nothing is sold:
self-serve accounts stay on the free tier, and the operator route and the
owner's tool place an account on any tier directly.

## Repository layout

```
src/setwall/
  server.py, __main__.py     FastMCP instance, transports, the HTTP routes and REST facade
  identity.py, provisioning.py
                             account store, tokens, key encryption, tier caps, creation limiter
  billing.py, costs.py, managed.py, receipt.py
                             optional Stripe billing, metering and budgets, managed allowance, receipts
  serving.py, redact.py, netsafety.py, storage.py
                             tenant-scoped file serving, redaction, outbound fetch limits, the cache
  pipeline.py                index_board, select_references, generate_video, the account tools
  database.py                the SQLite board store
  selection/                 ranking (cosine + MMR + order), curation judges, propensity log
  embedding/                 embedders.toml, adapters, the provenance-guarded vector store
  generation/                providers.toml, registry, fitting, packing, narrowing, transport, adapters/
  sources/, http_fetch.py, scraper.py, browser.py, sync.py
                             board import (HTTP first, browser fallback) and board sync
  edit.py, timeline.py, sound.py, video.py, export_bundle.py
                             the edit pipeline, OTIO/EDL sidecars, sound, bundles
  agents.py, llm.py, ui_operator.py, workflows/
                             bounded agent runs and the language-model client
  knowledge/                 recipes.toml, destinations.toml, the craft notes and references
  projects/                  projects, roles, worlds
  apps/                      the contact sheet renderer (a self-contained HTML file a tool returns)
  shotplan.py, shotlist.py, intake.py, framing.py, coverage.py
                             shot planning
  formatters/, vision.py, matching.py, prompt_intellect.py, models.py
                             the older text-based surface (owner only)
supabase/migrations/         the account schema, the atomic metering functions, the privileges
integrations/comfyui/        the ComfyUI node pack (MIT)
scripts/                     ranking timing, embedding-space check, a video prep utility
tests/                       the suite; tests/fixtures holds synthetic data only
docs/                        design documents (below)
Dockerfile, Makefile         the container image and the make targets
```

Documents:

- [docs/ACCOUNTS.md](docs/ACCOUNTS.md): provisioning, tenancy, keys, metering and the ledger, as built
- [BILLING_DESIGN.md](BILLING_DESIGN.md): the reasoning behind the tenancy and metering design
- [docs/HOSTING.md](docs/HOSTING.md): the multi-process scaling design (mostly not built)
- [DESIGN.md](DESIGN.md): the design rules the code follows, on one page
- [docs/history/DESIGN_2026-08.md](docs/history/DESIGN_2026-08.md): the original design proposal with its dated amendments, kept as history
- [docs/DECISIONS.md](docs/DECISIONS.md): settled decisions with the measurements behind them
- [GENERATION_PREFLIGHT.md](GENERATION_PREFLIGHT.md): the generation failure taxonomy and the preflight design
- [docs/EDITOR_DOOR.md](docs/EDITOR_DOOR.md): the REST surface for editors, the ComfyUI node, OTIO/EDL sidecars
- [docs/BENCHMARKING.md](docs/BENCHMARKING.md), [docs/BENCHMARK_2026-09.md](docs/BENCHMARK_2026-09.md): the offline retrieval benchmark; a comparison protocol that has not been run
- [docs/SOURCES_2026-09.md](docs/SOURCES_2026-09.md): board sync, the archive source, the craft reference sites
- [docs/KNOWLEDGE_SCHEMA.md](docs/KNOWLEDGE_SCHEMA.md), [docs/COMPOSITION_CORPUS.md](docs/COMPOSITION_CORPUS.md), [docs/RECIPES_CORPUS.md](docs/RECIPES_CORPUS.md): the recipe schema and the research behind shot planning
- [docs/OPEN_SOURCE_2026-09.md](docs/OPEN_SOURCE_2026-09.md): the licence comparison behind AGPL-3.0

## Status and limitations

Setwall is a working beta built by one person.

**Not measured.** Nothing here has been load-tested. There is no measured
number of accounts per deployment, requests per second, concurrent sessions
or account-creation throughput, and no test runs two server processes
against one store. The latency figures in this README and in
docs/DECISIONS.md are single-process timings of ranking on one development
machine. The sizing table in docs/HOSTING.md is arithmetic, not an observed
deployment.

**What bounds scale today.**

- *The board store is SQLite on local disk.* Boards, pins, vectors,
  projects, edits and runs live in one SQLite file through one connection
  per process, and the image cache is the local filesystem. That ties a
  deployment to one server process on one node. A larger deployment would
  move board data to Postgres behind the existing `database.py` seam and
  bytes to object storage ([docs/HOSTING.md](docs/HOSTING.md)); neither is
  built.
- *The account store is Postgres and is not the structural limit.* It can
  be shared by any number of processes. Its client is unpooled: each
  uncached request costs two PostgREST round trips and each metered
  operation one more, each over a new HTTP connection.
- *Per-process state.* The resolved-account cache (512 accounts, five-minute
  TTL, so a change made in the database can take that long to apply), the
  account-creation rate limiter and the duplicate-generation guard are
  dictionaries in one process. With more than one process none of them is
  shared.
- *A board URL has one owner per store.* `boards.url` is unique, so two
  accounts cannot index the same public board URL in one deployment.
- *Agent runs and the sync scheduler are in-process tasks* and stop with the
  process.

**Account layer gaps.** Not built:

- email verification, and token rotation or revocation;
- deleting or deprovisioning an account. Removing the `accounts` row
  cascades to its entitlement, ledger rows and provider keys in Postgres,
  but nothing removes that account's boards, projects, edits and cached
  files from the SQLite store and the disk;
- a suspend or disable flag;
- listing or looking up accounts through the API (the operator reads the
  `accounts` table);
- operator-defined tiers. The three tiers are fixed in three places that
  must agree: `identity.TIER_CAPS`, a `CHECK` constraint on
  `accounts.tier`, and `billing.CATALOG`, whose amounts are placeholders.
  Changing the ladder means editing source, SQL and tests;
- rotation of `SETWALL_KEY_SECRET` (no key version is stored with a
  ciphertext);
- an idempotency key on reference and credit charges;
- a job that reconciles the ledger against the entitlement balance;
- per-account accounting of pooled vectors: the reference cap counts newly
  embedded images, and uploads share the vector pool with public images.

**Elsewhere.**

- Board import over HTTP reads an undocumented response shape and can break
  when it changes; it has no retry or resume logic.
- Preflight is partial: wire-ratio and duration typing are validated from
  the profile; the static validator, canary render and refusal ledger in
  GENERATION_PREFLIGHT.md are design.
- Designed, not built: the `fill` and `patch` generation modes, video
  max-pooling in the ranker, the Resolve script and Premiere panel, and any
  learning from the propensity log.
- Provider profiles are dated and sourced, not live; prices, limits and
  endpoints change under them.
- The Stripe path is covered by tests against recorded event shapes.
- The privileges migration was checked on local PostgreSQL 14 and runs in CI
  on PostgreSQL 16. It has not been applied to a Supabase project as part of
  this work.
- Nineteen older tools in `server.py` are text-based and owner only.
- No transcripts ship. The craft notes are own-words summaries of publicly
  available tutorials, cite their source videos by id, and are distributed
  under AGPL-3.0-only with the rest of the repository.

## License

The repository is public under AGPL-3.0-only (`LICENSE`); the ComfyUI node
pack under `integrations/comfyui/` is MIT. If you run a modified copy for
others over a network, AGPL section 13 asks you to offer them its source:
set `SETWALL_SOURCE_URL` and `GET /health` reports it (default: this
repository). `NOTICE` carries the non-affiliation statement. Contributions
are accepted under the Developer Certificate of Origin
([CONTRIBUTING.md](CONTRIBUTING.md)); report vulnerabilities privately
([SECURITY.md](SECURITY.md)).

## Responsible use

Setwall is not affiliated with Pinterest, Are.na, or any provider it can
send to. Board import reads public boards without an account, the way a
browser would, and does not read private boards. Whoever runs an import is
responsible for it and for having the right to use the images they import.
An operator serving other people can cap imports per account or switch them
off (`SETWALL_MAX_IMPORTS_PER_DAY`, `SETWALL_HOSTED_IMPORT`); export
archives, Are.na and the CC0 museum sources are the alternatives. Generation
runs under each provider's own terms on the caller's key.

Accounts created on your deployment are your users. You are responsible for
what you tell them about their data, for the email addresses and provider
keys you hold for them, and for keeping `SETWALL_KEY_SECRET` and the
service-role key and `SETWALL_ADMIN_TOKEN` out of reach. The self-serve
account-creation route is unauthenticated by design; keep its rate limit on
and put it behind a proxy you control.

## History

This repository is a curated public release of a privately developed project;
the commit history was reorganised for publication.
