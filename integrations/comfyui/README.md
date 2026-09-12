# Setwall for ComfyUI

Your board, ranked and ordered for the shot, as an `IMAGE` batch with rank 1
first, plus the `@ImageN` cheatsheet for your prompt. Renders go out on
**your** provider key and can be kept back on the board so the next
selection is steered by the last generation.

## Order is the payload

Reference-conditioned models address their inputs positionally (`@Image1`,
`image_urls[0]`) and weight the early slots hardest, so a set of references
is not a bag of pictures. The batch comes out of Select References in the
order Setwall chose, and the cheatsheet says why each frame sits where it
does, so you can disagree with it.

## Install

1. ComfyUI-Manager: search for **Setwall**, or `comfy node install
   comfyui-setwall`. Or copy this folder to
   `ComfyUI/custom_nodes/comfyui-setwall`.
2. Get a token from the Setwall server you run or have an account on:
   `POST /api/v1/accounts` with `{"email": "..."}` as JSON, or ask its
   operator (the owner-only `create_account` tool). It is shown once.
3. Credentials, one of:
   - environment: `SETWALL_URL=https://your-setwall-host SETWALL_TOKEN=sw_...`
     (the default URL is `http://127.0.0.1:8000`, a server on this machine)
   - `config.ini` next to the nodes (copy `config.example.ini`).

   There is deliberately **no token widget**: a widget's value is saved into
   every workflow JSON you share.
4. Restart ComfyUI. The nodes are under **Setwall**.

`requests` is the only dependency (ComfyUI-Manager installs it).

## Nodes

| node | in | out | spends |
|---|---|---|---|
| **Setwall: Index Board** | `board_url`, `max_pins` | status JSON | nothing; counted against the account's reference cap (1,000 on the default free tier) |
| **Setwall: Select References** | `board_url`, `scene`, `k`, `target_model`, `order`, `diversity`, `resize`, `max_edge`, `curate` | `images` (IMAGE batch in rank order), `cheatsheet` (STRING), `selection_json` | nothing; `curate` spends 1 credit (a free account opens with 25) |
| **Setwall: Generate** | `board_url`, `scene`, `model`, `source_video`, `duration_s`, `aspect`, `seed`, `dry_run` | `video` (VIDEO), `job_json` | your fal / Runway key; the provider bills the render |
| **Setwall: Keep** | `board_url` + a `VIDEO`, an `IMAGE` batch or a `video_path` | keep JSON | nothing; kept keyframes count as references (the free tier keeps keyframes, not the video) |
| **Setwall: Provider Key** | `provider`, `api_key` | status JSON | nothing (remove the node before sharing the workflow) |

Selection is free and unlimited on every account. `k` is 0 by default,
which means the target model's own reference capacity; set it to ask for
fewer. `target_model` is a registry key such as `fal/seedance_2_5_ref2v`
or `runway/aleph2`; its capacity decides how many frames you get, and a
wrong key comes back as a named server error.

The batch is in **selection order**: image 0 is rank 1. Feed it to an
IPAdapter batch, a reference-image input, or split it with an Image From
Batch node; `cheatsheet` is the `@Image1 ... @ImageN` scaffold to paste into
the prompt.

`examples/select_references.api.json` is a minimal API-format workflow.

## One batch, one canvas

ComfyUI's `IMAGE` batch has a single height and width; a reference board
does not. Every frame is normalized onto a canvas taken from **slot 1**, the
slot the model weights hardest, shrunk so its longest edge is at most
`max_edge` (1024 by default). Frames only ever shrink: a reference is
evidence, not a canvas. `resize` picks the policy:

- `fit` letterboxes onto black. Nothing is cropped away.
- `cover` fills the canvas and centre-crops the overflow. Nothing is padded.
- `pad` centres every frame at its native scale on mid-grey, on a canvas
  the size of the largest reference.
- `none` leaves the pixels alone and refuses a mixed set rather than
  guessing.

ComfyUI's own loader silently drops mismatched frames; that is not done
here, because losing slot 3 changes what the model is told. If a downstream
node wants each reference at its native shape, split the batch with Image
From Batch.

## The cheatsheet

It opens with a slate line:

```
4 REFS · FAL/SEEDANCE_2_5_REF2V · 2026-09-12 · MADE WITH SETWALL
@Image1: the anchor: closest to the scene (rel 0.51 · nov 1.0)
@Image2: adds the cool key light the anchor lacks (rel 0.44 · nov 0.8)
```

then the ranker's notes and the curation verdict when you asked for one.
The board's name is never in it, so the string can be wired into a text
node and burned into an export.

## How it reaches the server

Everything goes through Setwall's REST facade (`/api/v1/select`, `/index`,
`/generate`, `/keep`, `/upload`, `/provider_keys`, `/images/{hash}`) with
your Bearer token. Reference bytes are fetched from `/api/v1/images/{hash}`,
the exact pixels that were embedded, falling back to the public URL and
then to the server's own file when ComfyUI runs on the same machine. The
token never travels to any other host. A zero-byte answer from an image
host is reported as an error naming the slot, never batched as a blank
frame.

## Publishing

`pip install comfy-cli`, create a publisher at registry.comfy.org (id
`setwall`), generate a token, then from this directory
`comfy node validate && comfy node publish`. `.comfyignore` keeps
`config.ini` out of the archive.
