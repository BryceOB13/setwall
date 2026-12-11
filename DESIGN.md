# Design

A short map of how Setwall is put together today. The README's
"Architecture" section has the diagram and the module tour; this page states
the design rules the code follows and points to the document behind each.

## Two layers

**The account layer** makes one server usable by many accounts: creating
accounts, bearer tokens, per-account encrypted provider keys, tenant
scoping, quotas, credits and a ledger. It is described as built in
[docs/ACCOUNTS.md](docs/ACCOUNTS.md); the reasoning is in
[BILLING_DESIGN.md](BILLING_DESIGN.md); the multi-process design that is
mostly not built is in [docs/HOSTING.md](docs/HOSTING.md).

**The reference pipeline** is what an account uses: index a board of images,
rank and order them for a scene, fit the set to a target model, send the
pixels to a provider on the account's key.

Both are reached through one set of tool functions, exposed as MCP tools and
as a REST facade that calls the same functions.

## Rules the code follows

1. **Pixels are the payload.** The scene text is a query used to rank
   images. A board image is not converted to prose and sent to a generation
   model on the main path (`selection/ranking.py`, `pipeline.py`).
2. **Reference order is an output.** A selection is ordered for the target
   model's slot semantics and every image carries a reason.
3. **Provider facts are data.** Model capacity, wire formats and fallbacks
   live in `generation/providers.toml` and are validated at load
   (`generation/registry.py`).
4. **Vectors carry their embedding model.** The store refuses to compare
   vectors from two models (`embedding/store.py`).
5. **No vector database.** Vectors are float32 blobs beside the rows that own
   them; ranking is a matrix product in process memory. The measurements
   behind this are in [docs/DECISIONS.md](docs/DECISIONS.md).
6. **The account is resolved before anything else.** Over HTTP every tool
   call carries a token; a call without one is refused. Board data is
   scoped by an `owner_id` checked in application code
   (`pipeline._board_hashes`, `projects/store.py`, `serving.py`, `edit.py`).
7. **The charge precedes the work.** A quota or credit mutation is one
   Postgres function that writes the ledger row and the balance together
   (`supabase/migrations/`), called before the server spends anything.
8. **Generation runs on the caller's key.** The server does not bill
   renders; the optional managed allowance in `managed.py` is the one
   bounded exception and is off unless configured.

## Where the rest is written down

- [docs/DECISIONS.md](docs/DECISIONS.md): settled decisions with the
  measurements behind them.
- [GENERATION_PREFLIGHT.md](GENERATION_PREFLIGHT.md): the generation failure
  taxonomy and the preflight design.
- [docs/SOURCES_2026-09.md](docs/SOURCES_2026-09.md): board sync and the
  image sources.
- [docs/history/DESIGN_2026-08.md](docs/history/DESIGN_2026-08.md): the
  original design proposal and its dated amendments, kept as history. Parts
  of it were superseded; it says which.
