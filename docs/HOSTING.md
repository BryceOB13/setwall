# Scaling a deployment: the multi-process design

Written 2026-08-19. Status: **design document.** What is built is a subset:
one server process, accounts in Postgres (see [ACCOUNTS.md](ACCOUNTS.md)),
board data in SQLite and the image cache on local disk. Nothing below has
been built or load-tested unless it says so. The sizing is arithmetic from
measured local facts (420 images = 51MB cache + 8MB DB; a full
`select_references` ranking pass, MMR included, at 57 ms over 100k vectors,
recorded before the current shortlist step), not a measurement of a
multi-account deployment. Companion docs:
[BILLING_DESIGN.md](../BILLING_DESIGN.md) (tenancy, dedup boundary),
[DESIGN.md](../DESIGN.md) (design rules).

Naming: the code calls the tenant column `owner_id`, and this document does
too. Where a row below says RLS, that is the design; today the `owner_id`
check for board data is application code.

## What changes and what deliberately does not

Built today: stdio for one local owner, or one HTTP process with token
accounts; SQLite, a disk cache, per-account encrypted keys.
The design here: several processes over HTTP, board data in Postgres, bytes
in object storage.

**Settled decisions that survive hosting unchanged:**

- **No vector database.** Vectors stay float32 blobs in a Postgres `bytea`
  column; ranking loads one board's matrix into process memory exactly as it
  does from SQLite. The measured numbers (0.08 ms for the dot product alone
  at 2k images; MMR is 99.5% of a selection's cost) do not change because
  the blob moved hosts. pgvector is
  not needed and adding it would re-litigate a settled call.
- **Generation on the account's own keys, every tier.** Provider keys are
  per-account secrets, never a shared server key. With no key stored,
  generation refuses and names `store_provider_key`; selection still works.
- **Selection free and unlimited.** No quota check on `select_references`.

## The three stores

### 1. Relational: SQLite → Postgres (Supabase)

Table-for-table port; `database.py` already funnels everything through one
module, so the seam exists. Additions, not rewrites:

| Table | Change | Status |
|---|---|---|
| boards, pins | `owner_id` column + RLS policy | column built (SQLite, checked in application code); RLS not built |
| pin_embeddings (vector store) | `owner_id` nullable, **NULL means shared**: public-domain and public-web embeddings are computed once and served to every tenant; uploads are per owner | not built: every vector is in one shared pool today |
| selection_events/slots/outcomes | `owner_id`; propensity data never crosses tenants | not built |
| projects, sources, collections | `owner_id` + RLS | column built; RLS not built |
| assets, workflow_runs | `owner_id` + RLS | column built; RLS not built |

The `ensure_table_shape()` legacy-rename guard ports as-is — Postgres will
grow its own namesake collisions eventually.

### 2. Bytes: disk cache → object storage (Supabase Storage / S3)

Content-hash keys, exactly like the local layout, in buckets that encode the
ownership tier — because ownership IS the eviction and dedup policy:

```
refs-public-web/{hash}.jpg      re-fetchable → lifecycle rule may evict (the
                                object-store twin of SETWALL_IMAGE_CACHE_MB)
refs-public-domain/{hash}.jpg   museum corpus: embed once, serve every tenant
owner-{id}/refs/{hash}.jpg      private uploads: quota-metered, never shared
owner-{id}/generated/…          artifacts + keyframes: never auto-evicted —
                                provider URLs expire, these are the only copy
```

The transport ladder already models "provider fetches a URL / we upload
bytes"; object storage is one more rung with a signed-URL resolver, not a new
concept.

### 3. Secrets: `.env` → per-account encrypted keys

Built: provider keys are stored per account under Fernet with one server
secret (`identity.py`). Design: move them to a vault or KMS, decrypted per
request. Either way they are never logged and never in tool responses.
Server-owned keys shrink to two: `COHERE_API_KEY` (embedding) and a
language-model key for the credit-metered calls.

## Transport and process shape

- `mcp.run(transport="streamable-http")`, which `__main__.py` selects with
  `SETWALL_TRANSPORT=streamable-http`. Auth is a bearer token per account,
  resolved to an account id on each call (built).
- Container needs: Python 3.12+, **ffmpeg** (keyframes), and NOT Playwright in
  v1 — HTTP-first ingest covers public boards, and shipping without the
  browser halves the image and removes its whole CVE surface. The browser
  fallback stays an owner-only, local feature.
- The `_IN_FLIGHT` double-bill guard is in-process state. With more than
  one process it would key on `(owner_id, board, scene, model, video)` and
  move to a Postgres advisory lock so two replicas cannot double-bill.
- The account-creation limiter (`provisioning.py`) and the resolved-account
  cache (`server.resolve_cached`) are per-process too; with replicas the
  limit belongs at the proxy or in a shared store.

## Sizing (measured, then multiplied)

Per reference kept: ~126KB object bytes + ~6KB vector + ~1KB rows.

| | Storage cap implied | Object bytes | DB bytes |
|---|---|---|---|
| Free (1,000 refs) | ~130MB | ~126MB | ~7MB |
| Studio (50,000 refs) | ~6.5GB | ~6.3GB | ~350MB |
| Auteur (250,000 refs) | ~33GB | ~31.5GB | ~1.75GB |

The caps are `identity.TIER_CAPS`. By the same multiplication, 100 accounts all at
the Free cap would hold about 13GB of objects and 700MB of rows. That is
arithmetic, not an observed deployment. Today the image cache sits on local
disk, bounded by `SETWALL_IMAGE_CACHE_MB`.

## Migration order (each step ships alone)

Steps 1, 4 and 5 are built in the form [ACCOUNTS.md](ACCOUNTS.md) describes
(an `owner_id` column checked in application code rather than RLS, bearer
auth, the streamable-HTTP entry point, the container image, quota RPCs).
Steps 2 and 3 are not.

1. **Owner column + auth**: a single local owner by default, so nothing
   local breaks. *Built: `owner_id` checked in application code, not RLS.*
2. **`database.py` → asyncpg** behind the existing function seam; SQLite
   remains the local/dev engine (both dialects behind one module). *Not built.*
3. **Object-storage rung** in the transport ladder + bucket layout above.
   *Not built.*
4. **streamable-http entrypoint** beside stdio, container image with ffmpeg.
   *Built.*
5. **Quota enforcement** at ingest/keep time (the only two write paths).
   *Built.*
6. Deploy as a container, single region first; the server is CPU-light
   (ranking is milliseconds; renders happen on providers' GPUs). *The image
   is built; running more than one replica is not supported until steps 2
   and 3 exist.*

## Provisioning

For the full design: create the Postgres database, apply the schema from
steps 1-2, create the four buckets, and point `DATABASE_URL` at it. The
account schema in use today is in `supabase/migrations/`; setting it up is
the last section of [ACCOUNTS.md](ACCOUNTS.md).
