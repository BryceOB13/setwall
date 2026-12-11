# The knowledge schema — recipes, destinations, locked blocks

Designed and shipped 2026-08-30, from two research passes (a gap sweep and a
survey of each tool's ingestion surface) and the distilled practitioner
corpus. This is the schema that locks the research so users consume it inside
their projects without reading a tutorial.

## Requirements, from the use cases

Functional, each traced to a demand cluster found in the research:

1. **Lock what drifts.** A project holds character / wardrobe / location /
   palette-light / style / guard blocks, stored **verbatim and versioned**,
   injected into every generation. (Demand: character recasting, the #1
   cluster; corpus rule: "paraphrase is drift".)
2. **Recipes are data.** Community workflows encode as typed steps —
   `deterministic | generate | judge` — with inputs a board can feed and
   per-destination emissions. Users state intent; Setwall performs the
   tutorial.
3. **Destinations are data.** Each external tool's ingestion surface —
   transport, URL-fetch constraints, automation posture — is a row consulted by
   `export_selection` and the bridge builds, never hardcoded. (Facts about
   third-party tools rot fast.)
4. **Everything refutable, nothing hidden.** Provenance + confidence are
   mandatory and surfaced; a wrong recipe is marked `refuted` with a note,
   not deleted. (Doctrine: log facts, never labels — today's constants have
   been refuted before.)

Non-functional: scale is trivial (tens of recipes, 17 destinations, hundreds
of blocks per heavy project) — so **no serving-performance work is
justified**; the load-bearing properties are *drift-resistance* (byte
integrity) and *load-time validation* (unmappable raises, never drops), the
same doctrine as `providers.toml`.

## Entities — the two-plane split

```
 SHIPPED KNOWLEDGE (repo, TOML, validated at import)
 ┌────────────────────────┐   emission.dest must exist   ┌───────────────────────┐
 │ recipes.toml           │ ───────────────────────────▶ │ destinations.toml     │
 │  Recipe: typed steps,  │        (cross-checked)       │  Destination:         │
 │  emissions, provenance,│                              │  transport, posture,  │
 │  confidence, refutable │                              │  URL requirements     │
 │  [advisory] soft caps  │                              └───────────────────────┘
 └────────────────────────┘
            │ produces_block must be a BlockType
            ▼
 USER STATE (SQLite, tenant-scoped, immutable versions)
 ┌──────────────────────────────────────────────────────┐
 │ locked_blocks: (owner, project, type, name, version) │
 │  content + sha256, derived_from, recipe_key          │
 └──────────────────────────────────────────────────────┘
```

- `src/setwall/knowledge/registry.py` — loader + validation for both TOMLs.
- `src/setwall/knowledge/blocks.py` — `BlockStore` over `locked_blocks`.
- `[advisory]` in recipes.toml — corpus-wide soft caps (`effective_k` 4,
  `max_identities` 2) that outrank advertised limits; a measured per-profile
  override wins when one exists.

## The deep dives (the parts that were actually hard)

1. **Verbatim integrity.** Rows are immutable — a change INSERTs version
   n+1 — and every read recomputes SHA-256 against the recorded hash. An
   out-of-band edit to the database raises `BlockIntegrityError` instead of
   silently drifting into a render. Tested including a deliberate tamper.
2. **The NULL-owner trap.** `boards.owner_id` uses NULL for the machine
   owner, but SQLite treats NULLs as *distinct* in UNIQUE indexes — a NULL
   owner would make the `(owner, project, type, name, version)` constraint
   toothless. `locked_blocks.owner_id` is `NOT NULL DEFAULT ''` with `''` as
   the machine-owner sentinel (`OWNER_LOCAL`).
3. **The namesake trap, again.** This database has already carried
   same-named tables from a deleted backend; `init_db` now routes
   `locked_blocks` through `ensure_table_shape` before creating it, and the
   test suite creates an alien `locked_blocks` and proves it gets archived,
   not destroyed.
4. **Posture as a constraint, not a comment.** `clean` rows have a
   documented programmatic path; `manual_only` rows have no import API, so a
   person performs the in-app steps and `ui_operator` acts only behind its
   approval gate before any submit; `hostile` rows are never operated. A
   `hostile` row with an automated transport fails at load and in a test,
   and `ui_operator` refuses it.

## The advisory plane: the craft corpus (2026-09-02)

`knowledge/craft.py` holds a second, deliberately separate plane: a
transcript index (FTS5-searchable; no transcripts ship with the repository) and 285 *craft notes* distilled under one
rule — guidance states a transferable principle (what and why); a specific
move, lens, slider or literal fragment lives only in `example_prompt`. 60
notes carry `provider = director` (film grammar from named directors) and a
roster of 27 AI-native directors rides along. Notes have no emissions and no
destinations; they inform prompts (`craft_brief`, `refine_prompt`, the
`auto_edit` editorial pass) and never drive an integration. Miner automation
lives here as `distill_craft`; the recipe rows above stay hand-triaged until
the row shape settles, exactly as the trigger below says.

## What a recipe costs (settled 2026-08-31)

**The step taxonomy is the price list.** `Recipe.credit_cost` derives it —
one credit per `judge` step, nothing else — so pricing cannot drift from
what a recipe actually does:

| Step kind | Whose money | Charged |
|---|---|---|
| `deterministic` | nobody's — local compute over profile data | **free** |
| `generate` | the caller's own fal/Runway key | **never resold** |
| `judge` | Setwall's Anthropic key | **1 credit**, as `curate=true` |

Today that makes 9 of the 16 shipped recipes free to run and 7 cost one
credit, including the two earliest rows (`moderation_reroute`,
`resolve_frame_first`). This is deliberate: most of the community pain the
miner found is *dialect and sequencing*, which is arithmetic — charging for
it would price arithmetic as if it were a model call.

The miner itself is never metered per user. Mining produces corpus rows the
way `providers.toml` holds model facts: R&D amortized across everyone, not
a service anyone rents. If a live "mine my specific failure" tool is ever
built, its LLM extraction is a judge-class spend and prices like one.

## Deliberately NOT built yet (triggers named)

- **Tool surface for blocks and recipes** (`lock_block`, recipe invocation
  from intent strings): the schema was the prerequisite. `export_selection`
  has since shipped (`export_bundle.py`); the block tools have not.
- **Miner automation** (transcript sweeps writing recipe rows): manual
  batches until ~3 batches reveal the stable row shape. Premature automation
  would freeze the schema on batch-1 assumptions.
- **Per-profile `effective_k` overrides in providers.toml**: only when a
  per-model figure is actually *measured*; until then the advisory default
  applies and touching the validated generation registry buys nothing.
- **Block-per-shot usage tracking** (which version rendered which shot):
  when the shot-list assembly tool un-parks; `workflow_runs` already carries
  the join point.
