# Sources, 2026-09-02: board sync, the archive source, and the craft reference sites

What this records: the official Pinterest API research and why Setwall does
not use it, board sync as built on the HTTP path, the design of an API
adapter that could sit behind the same seam, and the verdict on each
creative-reference site considered, with the mechanism used where one was
built.

Companion to the source survey ("Source APIs beyond Pinterest") and the
freshness policy (deep dive 5) in the design record,
[history/DESIGN_2026-08.md](history/DESIGN_2026-08.md).

## 1. Pinterest API v5: researched, not used

### What the API offers (OpenAPI 5.28.0, docs, 2026-09-02)

| Need | v5 answer |
|---|---|
| List a user's boards | `GET /v5/boards` — own and collaborated; `privacy` ALL / PUBLIC / PROTECTED / SECRET |
| One board | `GET /v5/boards/{id}` — `pin_count`, `board_pins_modified_at`, `privacy` |
| A board's pins | `GET /v5/boards/{id}/pins` — `bookmark` paging, `page_size` ≤ 250, no sort, no `since` |
| Sections | `/boards/{id}/sections`, `/sections/{id}/pins` |
| A pin | `GET /v5/pins/{id}` — `media.images` at exactly `150x150`, `400x300`, `600x`, `1200x` (no originals), `dominant_color`, `link`, `created_at`, `ai_disclosures` |
| Board by URL, other users' boards | **not available**; `search/partner/pins` is a beta search, not a board read |
| Change signal | `board_pins_modified_at` — there are no webhooks |
| Auth | OAuth2 code grant; access token 30 days; continuous refresh token 60 days, refreshable indefinitely; scopes `boards:read`, `boards:read_secret`, `pins:read`, `pins:read_secret`, `user_accounts:read` |
| Access tiers | Trial: 1,000 requests/day/app, reviewed each business day. Standard: 1,000/min/user, needs a demo video of the OAuth flow |
### Why it is not used

Setwall takes a board URL and indexes that public board. The official API
cannot do that: it has no board-by-URL read and cannot read another user's
public board (the "not available" row above). It lists only the boards the
authorising account owns or collaborates on. An API adapter would therefore cover a
different input, a signed-in user's own boards, and would add an OAuth flow
to do it, so none is implemented. Board import reads public boards over
plain HTTP (`http_fetch.py`), without an account, and does not read private
boards. The adapter seam (section 3) is designed so an API source for a
user's own boards can be added later.

## 2. Built: board sync on the HTTP path

`sync.py` keeps an indexed board equal to its source:

- **`BoardSource`** — the seam. `probe(board)` is the cheap change signal
  (one page load + one feed page → `pin_count` from the page's embedded
  state, and a signature over the first page's pin ids); `list_pins(board,
  limit)` is the membership. `HttpBoardSource` implements it over
  `http_fetch`; `ArenaBoardSource` over the Are.na adapter (no cheap probe
  there — channels are small).
- **`reconcile_board`** — probe; skip if the signature is unchanged (one
  page, no listing); otherwise list, diff on `pins.source_pin_id`,
  download and upsert what is new, re-fetch kept pins whose cache file was
  evicted, mark what is gone. **Removal drops the board↔pin edge
  (`removed_at`) and keeps the vector and the cached file** — a pin that
  returns is alive again and nothing is re-embedded. A truncated listing
  removes nothing. A pin already on another account's board is counted
  `skipped_foreign`, never moved (`pin_url` is globally unique). Every run
  is a `sync_runs` row with counters and request counts.
- **Freshness** (`freshness_for`) from columns alone, no network:
  `index_board` and `select_references` answer with `board_freshness{source,
  synced_at, age_min, ttl_min, stale, syncable, note}`;
  `SETWALL_FRESHNESS_TTL_MIN` (60). Museum result sets and archives report
  `syncable=false` with the reason.
- **Tools and routes**: `sync_board(board_url, force, max_pins)`,
  `sync_status(board_url, limit)`, `index_board(force_refresh=True)`,
  `POST|GET /api/v1/boards/sync`; `usage_report` gains a `sync` block.
- **Scheduler**: HTTP transports only (it rides the Starlette lifespan, which
  runs at app boot — the FastMCP lifespan runs at the first MCP *session*),
  default **off**; `SETWALL_SYNC_INTERVAL_MIN` (floor 30, jittered), owner
  boards only unless `SETWALL_SYNC_HOSTED_BOARDS=1` (then reconciled with
  `embed=False`: no charge without a request). Probe first, listing only on
  change — the cost the design record's deep dive 5 warned about is one
  feed page per board per interval.

Schema: `boards` + `source_type, source_board_id, source_signature,
source_modified_at, last_synced_at, sync_cursor, privacy, retention`;
`pins` + `source_pin_id, last_seen_at, removed_at`; new `sync_runs`. Every
legacy reader of `get_pins_by_board` sees live pins only
(`include_removed=False`).

## 3. Designed, not built: the official API adapter

The design, should it be built (nothing of it is in `src/`):

- `sources/pinterest_api.py`: `PinterestApiSource` implementing both the
  `Source` protocol (refs `pinterest:board:<id>` and `<owner>/<slug>`,
  resolved through `GET /v5/boards`) and `BoardSource` — `probe` =
  `GET /v5/boards/{id}` with `board_pins_modified_at` as the signature,
  `list_pins` = `/boards/{id}/pins` at `page_size=250`.
- Credentials: the `Source` protocol gains `credential: str | None = None`
  on `fetch` and a `credential_for(account)` ladder (stored per-account
  triple packed with `encode_stored_key` → owner `PINTEREST_ACCESS_TOKEN`),
  refresh-before-expiry; Are.na's dead `token=` becomes `credential=`;
  `SOURCE_KEY_PROVIDERS = ("pinterest", "arena")` join the known providers.
- OAuth on the REST facade: `GET /api/v1/connect/pinterest` (HMAC state on
  `SETWALL_KEY_SECRET`), `/callback`, `DELETE`.
- Prerequisite outside the code: a registered app with Standard access.

## 4. The sites

None of these sites is the source of the images it shows, so no image from
them enters the store. What several of them do carry is structured metadata (credits,
techniques, formats), and that is what the builds take.

| Site | API / feed | What it holds | Verdict | Built as |
|---|---|---|---|---|
| **Cosmos** (cosmos.so) | no public API | users' saves | **export zip only**: the user's own export is the supported path | the archive source: Premium "images only" export → `POST /api/v1/upload` → `index_source("upload:<id>")` |
| **Same.energy** | no official API; site unmaintained | re-hosted images from other platforms | not built | ledger row |
| **Coverjunkie** | no API; archive behind Substack | magazine covers | metadata only, not built | ledger row |
| **Eyecandy** (eyecannndy.com) | no API; `/technique/<slug>`, `/director/<slug>/`, `/breakdown/<slug>` | a named technique taxonomy with example clips | **metadata, high value**: the technique taxonomy | `craft_sources/eyecandy.py`: technique rows + exemplar films; the asset host is never requested (a test fails if it is) |
| **Short of the Week / Shortverse** | SOTW RSS `/feed/`; Shortverse `/films/<slug>` with dt/dd Genres / **Techniques** / Duration / Country | short films | metadata only | `craft_sources/shortverse.py` |
| **Tooooools** (tooooools.app) | no API; client-side WebGL | image effects | link only: nothing to ingest | ledger row (effects are commodity numpy if ever wanted) |
| **ArchivePDF** | Strapi; page scans | magazine scans | metadata only, not built | ledger row |
| **Directors' Library** (directorslibrary.com) | **open WP REST** `/wp-json/wp/v2/search?subtype=any`, `/video/{id}?_embed=1`; taxonomies aspect_ratio / location / agency / record_label / festival / award / film-school; credits in the HTML body | film credits and taxonomies | **metadata only, built first** | `craft_sources/directors_library.py`: credits via `label_values`, taxonomies → ratio/country/tags, first Vimeo/YouTube iframe → `embed_url`; thumbnails stay links |
| **Muse by Clios** | open WP REST; Crawl-delay 10 | campaign write-ups | metadata only, not built | ledger row |

### Where the metadata lands

`knowledge/craft_refs.py`: table `craft_refs` (+ FTS5) — `source,
source_ref UNIQUE, url, title, kind (film | technique | campaign | cover |
director), creators_json, techniques_json, format, aspect_ratio, year,
country, runtime_s, synopsis, thumbnail_url, embed_url, tags_json`.
Thumbnails and embeds are URLs a UI may show; nothing is fetched into the
image cache and nothing is embedded — `select_references` never sees a
reference film. Eyecandy's techniques are `kind="technique"` rows, not craft
notes (notes are principle-level by invariant).

Hooks: `search_craft` returns `refs` beside transcript hits; `craft_brief(...,
refs=True)` appends up to three "Reference films:" lines within the same
character budget; `craft_stats` carries `refs`. Tools: `craft_refs(query,
source, kind, technique)` for everyone; `index_craft_source(source, query |
url, limit)` owner-only — it is server egress, paced by `_polite.py`
(robots.txt honoured, crawl-delay or `SETWALL_CRAFT_MIN_DELAY_S` between
requests, `SETWALL_CRAFT_MAX_PAGES_PER_RUN` after which the run ends with
what it has, a User-Agent that names the project).

### The archive source (exports from platforms with no API)

`sources/archive.py` — `ArchiveSource(name="archive", ownership=USER,
retention="user-export")`. Refs: `upload:<asset_id>` (a `.zip` sent to
`POST /api/v1/upload`, resolved through the asset's owner), a `file://` URI,
`archive:<path>`, a `.zip` path or an existing absolute folder (local
installs only; a token account is pointed at the upload route). Extraction
is once per archive bytes under `data/archives/<sha[:16]>/`, refuses
zip-slip entries and symlinks, skips `__MACOSX` and dotfiles, and rejects an
archive whose declared uncompressed size or file count is over
`SETWALL_MAX_ARCHIVE_MB` / `SETWALL_MAX_ARCHIVE_FILES` before extracting a
byte. Bytes are copied verbatim (stripping EXIF would change the content
hash). `download_image` reads `file://` only with `local_ok=True`, which
only this source passes.

## 5. Verifying sync by hand

On a board you control: `index_board`, then `sync_board` reports `skipped`;
pin and unpin at the source and the next sync reports `pins_added` /
`pins_removed`. Setting `SETWALL_SYNC_INTERVAL_MIN=60` on an HTTP deployment
turns the scheduler on for the operator's boards; `sync_status` shows each
pass.
