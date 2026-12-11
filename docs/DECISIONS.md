# Settled decisions and provider behaviours

The decisions the code rests on, each with the measurement or reasoning that
settled it, followed by the provider and platform behaviours worth knowing
before adding a model or a source. Several entries record a recommendation
that was reversed by measuring it; those are kept because the reversal is the
useful part.

## What this is

A server that turns a board of visual references into **the right pictures,
in the right order, delivered to a generation model**. Pinterest is one
source, not the product.

**It moves pixels. It never describes an image in words.** A user's scene
description is a query used to rank images; it is never a substitute for
them.

Priority order of use cases, because it decides which models matter:

1. **Video-to-video steered by board images**: restyling footage, background
   replacement. The headline.
2. Image generation from board images.
3. Image-to-video from a board-derived still.

## Settled decisions

| Decision | Why |
|---|---|
| No vector database | Right call, and the first reason given for it was wrong. Re-measured 2026-08-19: the dot product is **0.08ms at 2k and 11ms at 100k**, but full `select_references` is **16ms at 2k and 57ms at 100k**, because MMR is O(k·n) and costs 4 to 50 times the scan. A vector database accelerates the 0.5% and leaves the 99.5% alone. These timings predate the relevance shortlist: MMR now runs over the top 4k candidates (`DEFAULT_POOL_MULTIPLIER`), so re-run `python -m setwall.benchmark` for current numbers. If ranking gets slow, shrink the pool; do not add an index. |
| Hosted embeddings, not local | No GPU, a small container, and a hosted deployment stays possible. |
| Generation always on the **user's own keys** | The server never holds a render balance, so there is no reserve, capture or refund path. |
| Tiers gate **references kept**, never selections | Selection is cheap to serve; the references a tier keeps are what consume storage and embedding work. |
| Truncate to best-K by default; fusion is opt-in | Never spend a generation the caller did not ask for. |
| Reference **order** is a first-class output | Kling addresses references as `@Image1`; most models weight early references harder. |
| Roles are ranked, never auto-assigned | Measured 0/6 correct raw, 3/6 calibrated. A wrong role silently corrupts output. |
| **No intent vector added to the query** | Refuted by measurement 2026-08-19. `query + w·intent` lifts *non-matching* pairs by +0.10 to +0.19 and genuine matches by only +0.02 to +0.04: it **compresses good/bad separation by 33%**. An uncentred intent vector is similar to its own board by definition, so it is a constant offset on every image of that board. It raises the score without improving the selection. |
| The fallback when a provider declines is **data on the profile** | `fallbacks = [...]` in `providers.toml`. Narrowing the reference set (24, 12, 6) did not change the outcome in testing, so the next step is the next profile. Each fallback gets a set fitted to its own capacity. Other failures never move to a fallback. |
| K is **slot groups**, not a scalar | Five shapes: scalar, conditional, shared budget (Kling: 7 across classes), independent sub-caps (Nano Banana: 6+5+3), single canvas. One structure covers all, and scalar profiles are unchanged. Runway's 400 responses confirmed the kind-cap ("5 human / 9 object"). The original conditional exemplar (Vidu 7 → 4 with a plate) was refuted by a schema re-fetch: that endpoint takes no video at all. The shape stays in the test harness on a synthetic profile. |
| Selection is free; `curate=true` is the one exception | Three small-model judges, majority vote; keep/drop is the charged unit and conflicts are advisory. In a four-board experiment the judges caught what arithmetic is structurally blind to (same-role duplication is dangerous *because* the images are similar). See BILLING_DESIGN.md. |
| The default for boards of people is `hailuo3`, **for compatibility, not quality** | The quality ranking is n=1 (directional only). Seedance profiles do not accept inputs containing faces (`forbids_faces`; declined 5 of 5 in testing). The cost of the swap is real: 30 references the provider does not bill become 9 it does, and renders take 10 to 13 minutes instead of 1 to 3. Seedance stays the default for place-boards. |
| **No clustering into universes** | Refuted by measurement 2026-08-19, replicated twice. Cosine k-means silhouette over k=2..8: 0.162 / 0.182 / 0.264 / 0.227 on four real boards, three of four below the 0.25 "no substantial structure" line. **The partition is not there.** Stable ids cannot be stabilised for a partition that does not exist, and Hungarian alignment would preserve the numbering while the meaning moved. `projects/worlds.py` (groups a person names and fills) shipped instead. |
| Money mutations are Postgres RPCs, ledger-first | The idempotency INSERT is the gate. An app-side read-then-patch double-grants on a redelivered webhook and loses updates under concurrency. |
| The charge is the gate (reserve before embed) | A refused account must cost the server nothing; embed-then-charge would leave stored vectors unpaid. |
| The older tool surface is owner-only | The 19 tools in `server.py` predate tenancy: they read unscoped tables and use the server's keys, so they are reachable on stdio only. Token accounts get the pipeline tools. |

## Provider and platform behaviours worth knowing

**Provider endpoints rot fast, and the failures are not always loud.**

- Runway retired `gen4_aleph` on 2026-07-30; it hard-fails.
- `fal-ai/kling-video/v1.5/standard/image-to-video` is dead (404).
- **`fal-ai/luma-dream-machine` is live but text-to-video**: no image field,
  so routing a board there silently discards every reference and still bills.
- Re-audit `providers.toml` against live schemas periodically. fal exposes
  real input schemas at
  `fal.ai/api/openapi/queue/openapi.json?endpoint_id=<id>`.

**Content moderation is a routing problem, not a retry problem.** fal marks
`content_policy_violation` (HTTP 422) non-retryable and says sensitivity
varies *between partners*. Observed: one board was declined by Seedance at
every reference count, so retrying the same model does not help.
`fal-ai/veo3/image-to-video` is the only fal video endpoint that exposes a
documented moderation parameter (`safety_tolerance` 1 to 6, default 4). fal may still bill a 422 if GPU
time was spent.

**Providers disagree about the TYPE of a value, not just its range.** fal's
Seedance wants duration as the string `'5'`, Veo3 wants `'4s'`, Vidu a bare
integer, most a number. Same class: `gen4_turbo`'s `promptImage` is a scalar
where others take arrays, and ratio conventions are per model, not per
provider (`hailuo3` takes the reduced string `"16:9"`; Seedance's pixel enum
differs from gen4's: its 4:3 is `1112:834`, not `1104:832`). This seam is
modelled on the profile: `image_wire`, `ratio_arg` / `ratio_wire`,
`ratio_required` / `ratio_default`, `seed_arg` and `static_args`, validated at
load; unmappable values raise, never drop; duration serializes only when the
profile declares duration facts. Only five Runway models accept
`contentModeration`, so it is profile data too. When adding a model, fetch
its input schema and fill these fields; never infer them from a sibling
route.

**Silent-failure shapes to check on every new source or provider.** Are.na's
image host can answer HTTP 202 with an empty body; the downloader treats 202
or zero bytes as a failed download. Smithsonian's image service serves 79-megapixel
originals that exceed Cohere's 50M-pixel cap; embed the bounded `max=800`
variant. Runway's `/v1/generate/video` router silently caps references at 4.
A free validation probe finds these: a POST with a missing required field
fails before GPU time and the error names what the API actually accepts.

**Recasting, not drift.** N independent plate generations with zero character
references are N independent castings: wardrobe holds because it was
described; skin, hair and build are recast because they were unconditioned.
`generation/consistency.py` blocks it before spend; the fix is crops of the
approved plate as leading references plus a byte-identical locked block.

**Prompt craft has a measured failure mode.** Leading with camera and
lighting over a static scene produces furniture. Subject and action come
first, the verb carries the shot, one named camera move, then lighting
direction and temperature. 20 to 50 words.

**A local database can carry same-named tables from an older schema.**
`CREATE TABLE IF NOT EXISTS` then no-ops and inserts fail on a missing
column. `ensure_table_shape()` in `database.py` renames an incompatible
namesake to `<table>_legacy` before creating the table.

**Stripe GET parameters must ride the query string.** httpx `data=` on a GET
form-encodes a body Stripe never reads, so a `/prices` filter would silently
match nothing.

## Propensity logging

Every `select_references` records slot position (0-based, matching
`ScoredImage`; the convention is documented at both ends because an
off-by-one silently corrupts bias correction), relevance, pool size and the
relevance distribution. `record_selection_feedback` keys outcomes on
`(event_id, position)`. The log holds facts, never labels. The learning that
would consume the log is not built.
