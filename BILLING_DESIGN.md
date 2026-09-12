# Design: users, tenancy, and metering usage

Setwall began as a single-user local server. This is the design that lets
one server hold many accounts: who an account is, how tenants are kept
apart, what is metered, and how a charge is made so that it can neither be
lost nor applied twice. [docs/ACCOUNTS.md](docs/ACCOUNTS.md) describes the
same layer as built, guarantee by guarantee; this document is the reasoning.

**What is built.** Accounts, entitlements, the usage ledger and per-account
encrypted provider keys live in Postgres (`supabase/migrations/`,
`identity.py`). Quota and credit mutations are atomic Postgres functions,
ledger first (`20260828_02`, `20260902_03`), reachable by the service role
only (`20261211_04`). Quota is enforced on every kept-reference path. A
Stripe catalog, checkout and webhook exist in `billing.py` and are inert
unless Stripe keys are configured. `costs.py` meters model calls and
enforces agent-run budgets, held by `tests/test_costs.py`.

**What is design only.** Shared projects and roles, bring-your-own storage,
dashboards, the outbox and provider reconciliation in deep dive 1, the job
that re-derives the entitlement from the ledger in deep dive 2, the
per-source vector split in deep dive 4, the reservations in deep dive 5 and
the truncated-vector working set and counted import in deep dive 6. Each of
those sections describes a design; where the built behaviour differs it says
so.

## Start from the cost curve, because it is lopsided

Every metering decision falls out of one observation: the operations a
server performs differ in cost by three orders of magnitude.

| Operation | Real cost | Notes |
|---|---|---|
| **Generation** | $0.05 – $1.00+ per clip | fal video ~$0.010–0.028/sec; Runway bills output seconds |
| **LLM judging (curation, agent runs)** | cents per call | metered per call in `costs.py` at dated list prices |
| Indexing a board | ~$0.11 per 200 images | Cohere at `/474x/` (`costs.cohere_image_usd`); one-time per unique image |
| Storage | rounding error | 100K vectors = 614MB at 1536-dim fp32, 205MB truncated to 512 |
| **Selection** | ~free | one cached query embed + a NumPy dot product |

**Generation is the only large cost, and the operator does not carry it.**
Selection costs almost nothing to serve.

That shapes the meter: **meter what costs the operator something
(references embedded, model calls made on the operator's key), and never
meter selection.**

The one asymmetry worth naming up front: generation is expensive and
already billed by its provider, so it runs on the caller's own provider key. A model call the
server makes on its own key (the curation judges, a `platform` agent run) is
cheap, bounded before the call, and metered in credits.

## Requirements

**Functional**

1. An account holder connects boards and sees only their own.
2. Every billable operation is metered and attributed to an account.
3. An account is stopped, or upgraded, before it spends more than it has.

**Below the line:** teams and org hierarchies, SSO, annual invoicing,
marketplace, affiliate. All are additive later.

**Non-functional**

1. **A usage event must never be lost.** Durability beats latency.
2. **Isolation must be structural, not a `WHERE` clause people remember to write.**
   One missing filter is a cross-tenant data leak. *Met for the account
   store (privileges and row level security in Postgres). Not met for board
   data: the built check is application code
   ([docs/ACCOUNTS.md](docs/ACCOUNTS.md), "Tenant isolation"); a structural
   check arrives only with the Postgres port in
   [docs/HOSTING.md](docs/HOSTING.md), which is not built.*
3. **Quota checks sit on the hot path** — under ~10ms, so they cannot be a sum
   over an append-only ledger.
4. **Per-tenant cost must be attributable to within a few percent.**
5. **A failed generation must not bill.** Providers fail, and a charge for
   nothing is the error an account holder is least likely to forgive.

## Core entities

- **Account** — the billable party. A person today, an org later; making it a
  separate entity from User now costs nothing and avoids a migration.
- **User** — a person. Maps to one Account initially; only Account exists in the schema.
- **Board** — owned by an Account.
- **Image / Vector** — keyed by `content_hash`. Deduplication boundary is
  provenance, see the deep dive.
- **UsageEvent** — append-only meter. Never updated, only appended.
- **Entitlement** — the materialized "what is left", read on the hot path.
- **Ledger** — credits granted and consumed.

## How a server with many accounts authenticates at all

Worth stating early because it constrains everything. MCP servers are launched
by a client, so there is no browser to redirect.

- **Local:** stdio, no token; the server resolves to the local owner account
  and reads provider keys from `.env`.
- **HTTP:** MCP over streamable HTTP with a bearer token minted at account creation,
  shown once and stored only as a SHA-256 hash. The MCP server itself only
  ever validates a token.

This keeps the server stateless with respect to identity, which is what
makes per-request attribution straightforward and lets any number of
processes share the account store. Board data is a different matter: it is
single-process today (README, "What bounds scale today").

## Deep dives

### 1. Metering that cannot quietly lose money

The naive version writes a usage row after the provider call returns, and loses
the event every time the process dies mid-flight.

Use an **outbox**: record intent (`status=reserved`) before calling the
provider, in the same transaction that reserves the entitlement; record outcome
(`captured` or `released`) after. The provider's request id and the server's
idempotency key both live on the row, so a retry is recognisably the same operation rather
than a second charge.

Then **reconcile against the provider's own usage record**. A meter and a
provider's bill will diverge (retries, partial failures, rounding on billed
seconds). Store the provider's reported cost alongside the estimate and alert
on drift past a few percent.

The outbox and the provider reconciliation are not built; the `status`
column they would use is always `captured`. As built, the idempotency INSERT
is the gate: each RPC in
`20260828_02_setwall_atomic_billing_rpcs.sql` inserts the ledger row first and
a `RAISE` rolls back everything, so ledger and entitlement cannot diverge and
a replayed webhook is a no-op. An earlier app-side read-then-patch version
lost updates under concurrency; that is why the mutation lives in Postgres.

### 2. Quota enforcement without summing the ledger

Checking "can this account afford this?" by summing an append-only table gets
slower every day, on the hot path.

Keep a materialized **Entitlement** row per account (remaining credits,
references kept, seats used), updated in the same transaction as the usage
event and read with one indexed lookup. That much is built.

The design intends the ledger to be the source of truth and the entitlement
a cache that a periodic job would re-derive and correct, with any
disagreement treated as a bug. That job is not built: today the entitlement
row is authoritative on the request path and nothing compares it with the
ledger.

### 3. Generation always runs on the caller's key

**Decided: generation runs on the account's own provider key.** Accounts
bring their own Runway, fal and Higgsfield keys; the server does not resell
inference.

This removes a large amount of machinery:

- **No exposure to provider prices.** A provider raising prices, or an
  account choosing an expensive model, changes nothing for the operator.
- **No refund path for renders.** The quality of a clip is between the
  account holder and the provider.
- **No reserve, capture and release on renders.** A failed generation costs
  the operator nothing.

What is still metered is what the server does: **references stored,
indexed and organized.** The `UsageEvent` model stays, because indexing cost
per account has to be known, but it never gates a generation.

**The narrow exception, entered deliberately: model calls on the server's
key.** Opt-in curation (`curate=true`) and `platform` agent runs call a
language model on the operator's key, so they are a real cost and bring back
a credit ledger and a refund rule. Why that is acceptable where reselling
generation is not:

- **The exposure is bounded and known before the call.** The server picks
  the model, the prompt and the token ceiling, so it can cap the spend.
- **The failure line is mechanical.** An errored call refunds its credits
  (`refund_credits`); dissatisfaction with a result does not.

`managed.py` is a second, bounded exception: an optional first-render
allowance on the operator's key, priced in credits and off by default.

### 4. Deduplication across tenants, and where it must stop

Vectors key on `content_hash`, so the same image indexed by two accounts is
embedded once, and an image already in the pool costs nothing to index
again.

The boundary matters. An image on a public board is already public, and
sharing its vector across tenants leaks nothing. An **uploaded** image is
not public, and the design is that its vector is not pooled: provenance
would be a column on the image row, not a convention.

```
source = 'public_web'  -> global vector pool, shared
source = 'user_upload' -> per-account namespace, never shared
```

**Not built.** Today every vector is in one pool keyed by content hash and
embedding model, uploads included. What an account can read is still decided
by board ownership, but pooling has two visible effects that this design
would remove: an upload that is not charged reveals that another account
already holds the identical file, and the reference cap counts newly
embedded images rather than images held.
[docs/ACCOUNTS.md](docs/ACCOUNTS.md) ("Vectors") states this as a current
limitation.

### 5. Reserving so failures do not bill

Design only; the built charge is a single step that is released on failure
(`pipeline._embed_metered`, `refund_credits`), with no reservation row and
no TTL. Two things consume entitlement before their cost is known: an agent run
(tokens, unknown until it finishes) and an import (image slots, known up front —
see deep dive 6). Both two-phase the same way:

1. **Reserve** on submit — decrement the entitlement, write `status=reserved`,
   at a *worst-case* estimate. For an agent run that is the token ceiling; for
   an import it is the counted image total.
2. **Capture actuals** on success, **release** on failure. An agent that used
   3k of a reserved 20k tokens returns the difference.
3. **TTL the reservation**, so a crashed worker frees the hold on its own rather
   than stranding it until someone notices.

The TTL is what makes this self-healing instead of needing a sweeper.
Reserving the *ceiling* rather than an estimate is the part that matters: a
run that does not stop reaches the limit it already reserved, instead of
spending past one nobody checked.

### 6. Holding 100,000 images without provisioning for 100,000 images

Design only. A large cap suggests provisioning for that number and paying
for headroom nobody uses, so the first step is to check what is actually
bought in advance. Most of it is not.

| Resource | Shape | Pre-bought? |
|---|---|---|
| Embedding API calls | about $0.54/1k images at `/474x/`, per call | **No** — incurred at ingest, self-defers |
| Cached image bytes | ~$0.023/GB/mo; 100k uploads ≈ 20GB ≈ $0.50/mo | **No** — billed on what is stored |
| Row storage | negligible | No |
| **Vector working set** | RAM, a step function per node | **Yes — and it is the only one** |

So the question is narrower than it looks. There is nothing to buy in advance
except memory, and two properties collapse most of that too.

**Truncate the dimensions.** Cohere's Matryoshka truncation is verified in
`embedders.toml` — 1536 → 512 is a supported operation, not a hack. That is
6,144 bytes per vector down to 2,048:

```
100,000 vectors @ 1536-dim fp32   614 MB
100,000 vectors @  512-dim fp32   205 MB     <- hot
             top ~200 reranked at full 1536 from disk, ~1.2 MB read
```

Search the truncated vectors, then rerank the top candidates against
full-precision vectors read from disk. Quality loss is bounded by the rerank
depth and is measurable on the existing eval. (int8 on top of that is a further
4x on paper, but NumPy integer matmul does not go through BLAS — that one needs
timing before it is believed, not assuming.)

**Only the working set is hot.** Selection is scoped to a *project*, and a project is hundreds
to low thousands of images — nobody searches 100,000 vectors at once. Load
vectors per project with an LRU, and the resident set tracks **concurrent active
projects, not stored images**. A 100k-image account with one project open is
~2 MB resident. Capacity planning is then driven by concurrency, which changes
slowly and predictably, instead of by library size, which arrives in bursts.

#### The burst that matters

Bulk import is the one path that can outrun a meter, and it has a property that
solves it: **a board scrape returns its pin count before a single embedding call
is made.** The spend is knowable before it is committed. So ingest becomes:

```
count pins  ->  reserve N slots (TTL'd, one transaction)  ->  embed in batches
                     |                                            |
                     +-- over the limit? fail here,               +-- each batch
                         before spending a cent                       commits its
                                                                      reservation
```

Three consequences, in order of how much money they save:

1. **An import that exceeds the account's limit fails before any embedding call.**
   Nothing is spent on images the account cannot keep, and the error carries
   the arithmetic: *"this board adds 8,400 images; you have 2,100 slots
   left."*
2. **An import that fits the limit but exceeds what is provisioned just
   proceeds**, because provisioning here is bookkeeping against pay-per-use
   resources, not procurement. A low-water mark at 70% of a node's resident
   budget triggers the next allocation asynchronously, so the common path never
   blocks on it.
3. **Reservations TTL**, so an abandoned import returns its slots without a
   sweeper — the same self-healing shape as deep dive 5.

**Fail rather than silently truncate.** When a board does not fit, the tempting
move is to index the best N. You cannot: ranking needs vectors, and vectors are
the thing you are refusing to buy. Indexing the first N in board order would be
arbitrary and would look like a working import. Fail with the number.

One more admission gate worth having: cap a single `index_board` call, and
require an explicit confirmation above some size, so a very large board does
not arrive as an unannounced embedding bill.

## What is metered

The unit is **references kept**, across any source. Not API calls, not
generations, not projects. An image is one reference. A video is its
keyframes (typically 8) plus, if the bytes themselves are kept, a flat **25
references** (`pipeline.VIDEO_BYTES_SURCHARGE_REFS`), which is its storage
told in the same unit.

The caps are data: `identity.TIER_CAPS` holds, per tier, the reference cap,
the monthly credit grant, whether video bytes may be kept, and the project
and seat caps; `entitlement_caps` is the one translation from that table to
the entitlement row, shared by account creation, fulfilment and tier
reconciliation. `None` means unlimited and lands as SQL NULL, never as a
large integer. The reference cap is a guardrail against runaway storage, not
a rationed quantity: a kept reference is about 133KB all-in
(`docs/HOSTING.md`).

| | metered | how |
|---|---|---|
| Selection | never | `select_references` has no quota check |
| References kept | cap per account | `charge_refs` / `release_refs` |
| Projects, seats | cap per account (projects are unlimited on every tier) | `charge_project`, `charge_seat` and their releases |
| Metered extras (curation, a shot plan, moodboard identity, `platform` agent runs, managed renders) | credits | `spend_credits` / `refund_credits` |
| Generation | never by the server | the caller's provider key |

### Video in the store: keyframes are ranked, bytes are a surcharge

`keep_generation` folds a finished render back into the store: shot-aware
keyframes are extracted, embedded, and pinned to a board, where the ranker
treats them like any other reference, so the next generation can be steered
by the last one. The meter falls out of one measured fact: **the rankable
part of a video is ~1/20th of its bytes.** Eight keyframes ≈ 1MB; the 5-15s clip they came from is 5-40MB.

So:

- **Keeping keyframes only costs just its frames** (about 8 references) and
  is available on every tier. The pixels that steer the next render are
  metered like any other reference.
- **Keeping the video bytes costs a flat 25 references** where the tier
  allows it (`video_keep`); the constant and its arithmetic are in
  `pipeline.py`.
- **Provider URLs expire in days** (Runway documents 1-2), so "keep" is a
  decision with a deadline, and the tool says so. An account that keeps only
  frames loses nothing the ranker uses.
- **A larger organisation would bring its own bucket** (see "Larger
  organisations").

### Why the project cap had to go

An earlier design capped projects per tier. That was wrong on two counts.

**It is not a cost axis.** A project holds any number of boards, so ten
projects and one project differ by nothing that costs anything to serve.

**It degrades selection.** An account at its project limit puts the next
piece of work into an existing project. Two unrelated sets of references
then share one retrieval pool, and MMR diversifies across images that were
never meant to be ranked together. The cap would make ranking worse for
exactly the accounts that reach it.

Meter what costs something to serve. Projects cost nothing to hold. The
`projects_cap` column and its RPCs exist so the number is data, and it is
NULL on every tier.

### Sources beyond Pinterest

A **project** is the organising unit a person works in (one film, one
campaign) and it holds images from wherever they came from.
Boards become one *kind* of source inside a project rather than the top-level
object.

That matters structurally: it is what lets sources
expand without a data migration. `source_type` on the image row (`pinterest`,
`upload`, `folder`, `arena`, `figma`, `url`) is the same column the dedup
boundary already needs, so multi-source and the privacy split are one design,
not two.

## Agent work plans, it does not render

Where an agent does preparatory work (a shot plan, a reference pack per shot,
a refined prompt), it returns a **plan**, never a video. The user runs
generation on their own keys. So there is no render queue to operate and no
billing surface for generation; the deliverable is structured data.

**It also never describes an image in words.** The agent reads the user's
text and chooses pictures; it does not caption the board and feed prose to
the model. A scene description ranks images, it never substitutes for them.

Every model call in an agent run is metered at the vendor's dated list price
and the run stops at its dollar cap (`costs.Budget`, default $1.00, with an
operator ceiling and per-tier overrides in `.env`). A `platform`-metered run
charges credits per workflow (`PLATFORM_RUN_CREDITS`) and its budget is
lowered to what those credits are worth, so it cannot spend more than it
was charged. Prompt caching matters here: the project manifest and the
craft rules are identical across the turns of a run, so most input tokens
are cache hits.

## Larger organisations (design only)

An organisation with several people on one account raises requirements a
single account does not. None of this is built; each item is listed because
the design leaves room for it:

- **Shared projects and roles.** Several people contributing to one project,
  with someone able to lock its named worlds.
- **Bring-your-own storage.** Point the server at the organisation's own
  bucket so that it holds vectors and metadata only. Vectors key on content
  hash and images are referenced by URL where possible, so the data model
  allows it.
- **SSO and audit.** SAML/OIDC, and an append-only log of who selected what
  and which images went to which provider. The `usage_events` table is the
  starting point for that log.
- **Provider allowlisting.** Barring specific model providers per account.
  Since the registry is data, this is a per-account filter over
  `providers.toml`.
- **Deletion and retention.** Deleting an account's data on request,
  including its vectors. This depends on the per-source vector split in deep
  dive 4, which is not built, and on account deletion, which is not built
  either.
- **Usage per project.** Per-project rollups of references kept.

Generation stays on the account's own keys in this case too.

## Storing imported images on a shared server

Holding copies of imported images for many accounts is a different
proposition from one person caching their own board locally. The design
choices that follow from that:

1. **Store vectors and hashes, not full images, wherever possible.** The
   origin URL is kept; for board pins that URL is the image, and the
   transport ladder already prefers it.
2. **Keep full-resolution copies scoped to the account that imported them**,
   rather than in a shared pool.
3. **Honour deletion**: when a pin leaves the source, `sync_board` marks it
   removed (`removed_at`) and it stops serving in selections.
4. **A kill switch and a daily cap** for board import by token accounts
   (`SETWALL_HOSTED_IMPORT`, `SETWALL_MAX_IMPORTS_PER_DAY`).

`NOTICE` states who is responsible for an import.

## Measured: three-judge curation

Measured across four boards (12-image K=12 selections, three independent
vision judges each, compared against a free appearance-arithmetic baseline).
Result: kept, with no board on which the judges did worse than the
baseline.

The number that carries it, on the four-board experiment: **7 of 7 majority conflicts fall
outside the arithmetic top quartile** while all three judges returned the
*identical* keep-6 set (Jaccard 1.0 vs 0.347 chance). Two boards hit perfect
judge agreement; the weakest still ran 1.85× chance.

Why arithmetic cannot replicate it, structurally: the judges' dominant catches
are **same-role duplication** (three near-identical mall atria — dangerous
*because* they are similar, hence invisible to a most-distant metric),
**semantic scene contradictions** (bar vs sofa, 1990s vs 1970s), and
**text-leak hazards** (a legible slogan on a sign, unanimously dropped on
two boards, that arithmetic ranks as an inlier). Arithmetic actively
misfires in the other direction: its biggest outliers were unanimous *keeps* on
all three new boards — an outlier-pruning heuristic would discard the judges'
best references and retain the worst.

What was built from it:
- **A three-judge majority vote**, not a single pass: one judge
  misidentified an image on the most heterogeneous board and the vote
  absorbed it. The charged unit is the aggregated verdict (three small
  vision calls).
- The unit is **keep/drop curation**. Pair-level conflict *explanations*
  fragment agreement and are returned as advisory text, never as the charged
  output.
- Opt-in (`curate=true`), one credit, and the free path stays free:
  `select_references` spending nothing remains settled.
