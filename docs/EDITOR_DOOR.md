# The editor door — reaching the creative who never opens a chat client

Status: researched and built 2026-09-02 (first build: the shared server
foundation + the ComfyUI node pack). The Resolve script and the Premiere
panel are planned here, not built. Every vendor fact below was read on
2026-09-02 from the vendor's own docs or their public GitHub source
(`developer.adobe.com`, `docs.comfy.org` and `blackmagicdesign.com` are
mirrored on GitHub). Anything marked **UNVERIFIED** rests on a secondary source.

## Why

Setwall reached users through MCP clients, a REST facade and the
`ui_operator` that drives generation web apps. The editor who cuts in
Resolve or Premiere, or wires graphs in ComfyUI, could not find it. The
product only helps that person if "paste a board → ordered reference pack →
into the generator" runs where they already work. This is that door.

## The three doors

| | ComfyUI custom node | DaVinci Resolve | Premiere Pro |
|---|---|---|---|
| Language / toolchain | Python; `NODE_CLASS_MAPPINGS`, `pyproject [tool.comfy]` | Python script under Workspace > Scripts (`DaVinciResolveScript`); Studio-only Electron "Workflow Integration" plugin | TypeScript UXP panel (GA since 25.6, late 2025); CEP still loads |
| Distribution | `comfy node publish` → registry.comfy.org: automated security scan, no human review, no fee; one click in ComfyUI-Manager; "Install Missing Custom Nodes" makes any shared workflow an acquisition channel | Copy files; no marketplace, no review, no cut | Independent `.ccx`: no review; Creative Cloud Marketplace: ~10-day review, FastSpring 10% fee |
| What the API can do | Return an ordered IMAGE batch (`[B,H,W,C]` float32), strings, VIDEO | `MediaPool.ImportMedia`, `AppendToTimeline`, `Timeline.AddMarker`, `Export(EXPORT_OTIO / EDL / FCPXML)`, `ImportTimelineFromFile`; native OTIO import since 18.5 | `project.importFiles`, `SequenceEditor.createInsertProjectItemAction`, `Markers.createAddMarkerAction`, `ProjectConverter.exportAsOpenTimelineIO` (26.2+); OTIO import in the app |
| Auth norm | Env var / config file, never a widget (a widget's value is saved into every shared workflow JSON) | a local script with a token file | OAuth sample in the SDK; ElevenLabs and Higgsfield panels take the user's own account |
| Caveats | Comfy Partner Nodes are a closed, Comfy-metered roster with no BYOK — irrelevant; a community node is the right surface | The external scripting bridge is reported Studio-only since 19.1 (**UNVERIFIED**); in-app scripts run on Free — test on Free before promising | A new toolchain; Adobe's partner-model program is closed and admits model vendors, not routers |
| Precedents | fal, Replicate, ElevenLabs community nodes (env-var keys) | "GenAI for Resolve": $24 once + the user's fal credits | ElevenLabs, Higgsfield, TwelveLabs, Frame.io panels |

After Effects (CEP only; comp, not cut), Final Cut Pro (a signed Swift app
plus App Review) and CapCut (no public developer program) are out of scope
for a small team.

**The cheapest cross-host win is not a plugin.** Resolve and Premiere both
import OpenTimelineIO natively. An `.otio` sidecar beside the exported MP4
(markers at every transition and treatment, inserted clips as external
references) lands the whole edit in either NLE today with zero plugin code,
and a CMX3600 EDL covers every older cutter. That shipped first.

**Order:** (1) the server foundation every door shares; (2) the ComfyUI
node pack; (3) a Resolve Workspace script; (4) a Premiere UXP panel; the
generation tools' own UIs stay on `ui_operator` and the export bundle.

## What shipped (build 1)

### The server foundation

- **CORS** on the HTTP transports (`server.build_http_app`,
  `SETWALL_CORS_ORIGINS`, default `*`). `__main__` now builds the Starlette
  app itself and runs uvicorn, because FastMCP's runner has no middleware
  hook; `/mcp` is wrapped too. `allow_headers=*` because `X-LLM-*` is a
  header family. Credentials are only allowed with explicit origins.
- **Byte-serving**: `GET|HEAD /api/v1/images/{content_hash}` (the exact
  pixels a board indexed) and `GET|HEAD /api/v1/assets/{id}` (bundle files,
  exports, uploads, sounds, kept videos). Bearer-gated and tenant-scoped
  (`assets.owner_id` is written; older sound rows keep it in
  `metadata_json` and both count); a token account is served only from the
  server's own roots; a foreign row is a 404, a never-downloaded ledger row a
  410. `Content-Type`, `Content-Length`, `ETag`, HEAD, no redirect — the
  `runway_api` URL requirements — so the route can serve providers once
  signed URLs land. No `?token=`: a credential in a URL lands in provider and
  httpx logs. `SETWALL_PUBLIC_URL` is the origin written into the URLs we
  hand out (a TLS-terminating proxy hides https from uvicorn).
- **The export bundle** (`export_bundle.py`, bridge build 01): the
  `export_selection` tool and `POST /api/v1/export` write `NN_role.ext` by
  rank, `contact_sheet.png`, `cheatsheet.txt` (the `@ImageN` role-addressed
  scaffold plus the recipe's guards), `selection.json`, `bundle.zip`. Roles
  are caller-supplied, default `ref`, never guessed. The destination row
  (`folder_drag` only) supplies the cap and the naming note.
- **Timeline emission** (`timeline.py`): `export_edit` writes
  `<stem>_setwall.otio` and `.edl` beside the MP4. One video track: source
  runs from their offset, inserted clips from their own frame 0 for the
  region's length (exactly as ffmpeg pads or trims them), a marker per
  `edit_markers` row (cyan transitions, magenta treatments, the prompt as
  the comment), cuts as one-frame white markers on request, an SFX audio
  track where the effect's duration is known. The OTIO document is
  hand-written `otio_json` — OpenTimelineIO 0.18 ships no wheels for the
  container image's Python — and the real library round-trips it in the tests.
  Non-drop-frame only, documented. The MP4 and both sidecars are `assets`
  rows with URLs.
- **Edit routes**: `GET|POST /api/v1/edits`, `GET /api/v1/edits/{id}`,
  `POST /api/v1/edits/{id}/export`; plus `POST /api/v1/generate`,
  `POST /api/v1/provider_keys` and a raw-body `POST /api/v1/upload`
  (`X-Filename`, size cap, extension whitelist, owned `upload` asset) so a
  plugin never needs an MCP client.
- **Destinations as data**: `davinci_resolve` and `premiere_pro` rows
  (`folder_drag`, `clean`, `verified = false` until an import is exercised
  by hand), `EmissionKind.timeline_otio`, and a `timeline_handoff` recipe
  (`close`, not `shipped`, for the same reason).

### The ComfyUI node pack (`integrations/comfyui/`)

Outside the `setwall` package so the wheel and the Docker image never carry
it and the server stays torch-free. `setwall_client.py` (stdlib + `requests`,
no torch, no PIL) and `tensors.py` (numpy-first) are exercised by the
server's own test-suite against the real REST app; `nodes.py` is the thin
ComfyUI layer.

| node | does |
|---|---|
| Setwall: Select References | `/api/v1/select` → fetches each reference from `/api/v1/images/{hash}` (fallback: public URL, then the server's `local_path` when it is on this disk) → ordered IMAGE batch (rank 1 first) + the cheatsheet (slate line, `@ImageN: why (rel · nov)`, notes, curation) + selection JSON. `k` 0 = the model's capacity. `resize`: fit (letterbox onto black) / cover (centre-crop) / pad (mid-grey, largest) / none (refuses a mixed set), on the rank-1 canvas shrunk to `max_edge`. `IS_CHANGED` is nan so the selection re-runs each queue. |
| Setwall: Index Board | `/api/v1/index` |
| Setwall: Generate | `/api/v1/generate` on the account's stored key; downloads the result into ComfyUI's output dir and returns a VIDEO (`VideoFromFile`) when the ComfyUI build has the API, else the path |
| Setwall: Keep | a VIDEO, an IMAGE batch (encoded via `VideoFromComponents`) or a path → `/api/v1/upload` → `/api/v1/keep` |
| Setwall: Provider Key | `/api/v1/provider_keys` (remove the node before sharing a workflow) |

Credentials: `SETWALL_URL` / `SETWALL_TOKEN` or `config.ini` (in
`.comfyignore`). There is deliberately no token widget. The Bearer travels
only to the configured Setwall origin, never to a CDN or a provider URL.

## The next doors

### Build 2 — DaVinci Resolve Workspace script (Python)

`integrations/resolve/setwall_resolve.py` (planned; not in the repository), dropped in
`Fusion/Scripts/Utility/`, so it appears under Workspace > Scripts on every
page. Reads the token from `~/.setwall/token` (or the env), calls the same
REST client, and: (a) `POST /api/v1/export` → `MediaPool.ImportMedia` of
the bundle files as a bin named after the scene, with `cheatsheet.txt` in
the bin's notes; (b) `POST /api/v1/edits/{id}/export` →
`ImportTimelineFromFile(<stem>_setwall.otio)` (or `.edl` on older builds),
media relinked from the edit directory; (c) `Timeline.AddMarker` per
transition when the user prefers markers on the current timeline over a new
one. Test on Resolve **Free** first: the external bridge is reported
Studio-only since 19.1, in-app scripts are not. No marketplace; distribution
is a zip and a README. Flip `verified = true` on the `davinci_resolve` row
after the first real import.

### Build 3 — Premiere Pro UXP panel (TypeScript)

Start from Adobe's `premiere-api` sample (manifest v5, min 25.1) and the
`oauth-workflow-sample` for login; the panel calls `/api/v1/select`,
`/export`, `/edits/*` with the Bearer, `project.importFiles` for the
bundle, `SequenceEditor.createInsertProjectItemAction` for rendered clips,
`Markers.createAddMarkerAction` per transition, all inside
`project.executeTransaction`. Ship the independent `.ccx` first (no review;
users see a "trusted sources" warning); submit to the Marketplace once the
flow is stable (~10 business days, 10% on paid listings, test credentials
and a privacy policy required). Flip `verified = true` on `premiere_pro`
after the first real import.

### Not planned

After Effects (CEP panel would run nearly unchanged from a Premiere CEP
panel, but UXP panels are not available in AE and it is a comp tool), Final
Cut Pro (Swift + App Store), CapCut (no public program).

## Open verification steps

- Open a real export's `.otio` and `.edl` in Resolve (File > Import >
  Timeline) and Premiere (File > Import), confirm clip boundaries and
  markers, then flip `verified = true` on the two destination rows.

## Deliberately not built yet

- **Signed, expiring asset URLs** (HMAC on `SETWALL_KEY_SECRET`) so an
  unauthenticated fetcher (Runway's URL fetch) can read a bundle file; the
  transport ladder's data-URI / upload rungs stay the provider path until
  then.
- **Per-request `X-*` generation keys** on `/api/v1/generate`; the account's
  stored key is the path today (`POST /api/v1/provider_keys`).
- **Drop-frame timecode**; see `timeline.py`.

## Sources

Comfy-Org/docs (custom-nodes walkthrough, backend images_and_masks,
registry publishing + standards, partner-nodes overview + pricing);
Comfy-Org/comfy-cli; Comfy-Org/ComfyUI `comfy_api_nodes/`; ComfyUI-Manager
README; gokayfem/ComfyUI-fal-API, replicate/comfyui-replicate,
jerilseb/ComfyUI-ElevenLabs. Blackmagic Resolve scripting README v21.0.4
(X-Raym mirror); thatcherfreeman/resolve-scripts workflow-integration docs;
pulseedit.com (Free-vs-Studio scripting, UNVERIFIED). AdobeDocs/uxp-premiere-pro
(changelog, class reference, distribution + review guidelines);
AdobeDocs/uxp-premiere-pro-samples; news.adobe.com (MAX 2025, Runway
partnership, Topaz). Apple Workflow Extensions docs.
AcademySoftwareFoundation/OpenTimelineIO releases + adapters;
OpenTimelineIO-Plugins pyproject.
