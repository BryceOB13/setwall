# Generation preflight — stop the error before it costs money

Findings from a live evaluation on 2026-08-19: **twenty-plus real generations
across five boards and nine model profiles**, including a same-plate benchmark
of five video models. **14 of 15 shots landed.** Every failure in this document
was observed live, not reasoned about.

The goal: *a system that catches what each model can throw, prevents it where
possible, and flags it before it is thrown where not.* This is the error
taxonomy, the design that follows from it, and the state of each item: what is
fixed and what is open.

**Status.** Sections 1, 4.1 and 4.4 describe fixes that are in the code. The
three-gate preflight in section 3 is a design: its static rules exist piecewise
(per-profile wire-ratio tables that raise on an unmappable aspect, route
selection that follows what the caller supplied), while the single
`validate_payload` entry point, the canary and the two ledgers are not built.

Read alongside [DESIGN.md](DESIGN.md) and the design record in
[docs/history/DESIGN_2026-08.md](docs/history/DESIGN_2026-08.md).

**Shot ids.** Labels such as B/01 or C/03 are entries in the evaluation run's
shot list, which is not part of this repository. Each id is used here only as
a handle; the facts that matter (duration, model, what failed) are stated
where the id appears:

| id | what this document says about it |
|---|---|
| B/01 | 24s single take on `fal/seedance_2_5_ref2v`; refused on output; never delivered |
| B/02, B/03 | passed on twenty board pins of architecture |
| C/01, C/02 | `fal/kling_v25_turbo`; passed once `duration_format` was declared |
| C/03 | 10s wide on `fal/seedance_2_5_ref2v`; delivered after conditioning on a generated first frame |
| E/01 | a plate with rendered faces; refused by Seedance |

---

## 1. Two fixes that came out of the run

### `src/setwall/generation/providers.toml`

`fal/kling_v25_turbo` was missing `duration_format`. It declared
`durations = [5.0, 10.0]`, defaulted to `"number"`, and sent `5.0` where fal's
schema demands the literal string `"5"`, so the request was rejected with a
422. Added `duration_format = "int_string"`; C/01 and C/02 went through on the
next submit.

This is the same defect class as an earlier fix ("Duration is typed per
provider, not just ranged"). **It recurred on a different endpoint because
nothing enforces the pairing.** That is the argument for §3.1, and the reason a
test alone is not sufficient.

### `src/setwall/generation/adapters/fal.py`

`_MODERATION_HINTS` matched `"content policy"` with a space. fal writes the
machine field as `content_policy_violation` with underscores, and the human
message for the case we hit said "potential **copyright** violation". Neither
matched, so a moderation refusal fell through to a generic `GenerationError`,
invisible to `narrowing.py` and to any policy that might act on it.

Added `content_policy` and `copyright` to the hints, **and** split output
refusals from input refusals:

- Refusal on `image_urls` → "retry with fewer references" (the existing ladder).
- Refusal on `generated_video` → the render already happened, it may already be
  billed, and narrowing will not reliably help. Different remedy, different
  message.

The old message told the caller to narrow references on an output violation,
which is wrong advice that costs money to disprove.

---

## 2. The error taxonomy, from live failures

Eight classes. The split that matters is **statically preventable** versus
**only detectable by spending something**.

| # | Class | Observed as | Preventable before spend? |
|---|---|---|---|
| 1 | Serialization type | Kling `5.0` vs `"5"` → 422 | **Yes**, statically |
| 2 | Enum value | Runway ratio `1280:720` not in `text_to_image` enum → 400 | **Yes**, statically |
| 3 | Silent field drop | Unrecognized aspect vanishes, request 400s for a *different* reason | **Yes**, statically |
| 4 | Capability/route | `runway/seedance2_5` needs `source_video`, refused without it | **Yes**, statically |
| 5 | Moderation — prompt | Vidu: `"Input is sensitive"` | No. Reported to the caller. |
| 6 | Moderation — references | Seedance declined board pins on `image_urls` | No. Narrowing ladder. |
| 7 | Moderation — output | Seedance rendered 24s, then refused it on copyright | **No. Canary only.** |
| 8 | Transport | `fal status check failed:` (empty) mid-poll | No. Retry policy. |

Two more that are known but were not hit this run: **dead endpoints**
(`gen4_aleph` retired 2026-07-30, Kling v1.5 standard 404s) and **silent
discard** (`fal-ai/luma-dream-machine` is text-to-video — it accepts a board,
drops every reference, and bills).

Classes 1–4 and silent-discard account for **5 of the 7 distinct failures this
run**. They are all free to catch. That is where the leverage is.

---

## 3. The system

Three gates, cheapest first. Nothing reaches a provider until it clears the gate
above it.

```
  build payload
       │
  ┌────▼──────────────────────────────┐
  │ GATE 1 · STATIC    free, offline  │  classes 1,2,3,4,8-silent
  │ validate against the profile      │
  └────┬──────────────────────────────┘
       │  clean
  ┌────▼──────────────────────────────┐
  │ GATE 2 · PROBE     free, live     │  schema drift the registry missed
  │ deliberately-invalid submit       │
  └────┬──────────────────────────────┘
       │  schema agrees
  ┌────▼──────────────────────────────┐
  │ GATE 3 · CANARY    ~1/6 cost      │  class 7, and 5/6 cheaply
  │ min-duration render first         │
  └────┬──────────────────────────────┘
       │
    full spend
```

### 3.1 Gate 1 — static validation

The registry already holds the facts. Nothing checks the payload against them.

Add `validate_payload(profile, payload) -> list[Violation]`, called by both
adapters immediately before `submit`, raising `PreflightError` on any violation.
It must assert:

- **Every constrained field is present and in its legal set.** If a profile
  declares `durations`, the emitted duration must be one of them *after*
  serialization — the Kling bug was legal-before, illegal-after.
- **Serialization type is declared wherever a legal set is.** Make
  `durations`/`duration_range` without `duration_format` a **registry load
  error**, not a runtime surprise. This is the rule that stops class 1 from
  recurring a third time.
- **No silent drops.** If an aspect, duration or ratio cannot be mapped, raise.
  Never omit the field. Class 3 is worse than class 2 because the resulting
  error names the wrong cause.
- **Required companions.** `video_to_video_with_image_refs` without
  `source_video` fails here rather than at the provider.
- **Capability honesty.** If the profile cannot consume images and the caller
  passed images, refuse. This is the `luma-dream-machine` guard: never let a
  caller pay for a generation that silently discarded the board.

Ratio/enum sets belong in `providers.toml` alongside everything else — the
repo's facts-in-toml principle. Runway's image enum is fetchable free:

```bash
curl -s -X POST -H "Authorization: Bearer $RUNWAY_API_KEY" \
  -H "X-Runway-Version: 2024-11-06" -H "Content-Type: application/json" \
  -d '{"model":"gemini_image3.1_flash","promptText":"probe","ratio":"bogus"}' \
  https://api.dev.runwayml.com/v1/text_to_image
```

The 400 body lists every legal value. **Fails before GPU time, so it is free.**

### 3.2 Gate 2 — the free probe

Provider schemas rot faster than the registry. A deliberately-invalid submit
answers "does my payload shape still match?" for nothing:

- **Runway** validates synchronously. Omit a required field → 400 with the full
  issue list, no GPU time, no charge. Confirmed.
- **fal** does *not* validate synchronously — it **queues**, then 422s. Measured
  `inference_time: 0.023s`, no output, balance unchanged. Effectively free but
  **not structurally free**, and it burns a queue slot. Treat as cheap, not
  costless.

Run this in CI nightly per profile, not per user request. A profile whose probe
shape changes should fail the build — that is how `verified = true` stays true
instead of decaying into a claim.

### 3.3 Gate 3 — the canary

**This is the only answer to class 7.** An output-moderation refusal is a
property of a video that does not exist until it is rendered. It cannot be
predicted; it can only be discovered more cheaply.

Output moderation trips on *content*, not duration. So render the shortest legal
duration first, and only commit to the full length once it clears:

| Shot | Full | Canary | Saved on refusal |
|---|---|---|---|
| B/01, 24s Seedance @ $0.097/s | $2.33 | 4s = $0.39 | **$1.94** |

Make this the default above roughly 10 seconds. Below that the canary costs
more than it saves.

### 3.4 The risk score — "flag it before it is thrown"

Everything above is mechanical. This is the part that talks to the user. Before
any spend, return a preflight report:

```
model            fal/seedance_2_5_ref2v
duration         24s          est. $2.33
references       20  (20 third-party board pins)
gates            static PASS · probe PASS
risk             ELEVATED — output-copyright
  └ this model has refused generated output on copyright when
    conditioned on many third-party images (observed 2026-08-19)
  └ canary: 4s for $0.39 first?          [recommended]
```

Risk inputs, all already available:

- **Reference provenance.** `ImageRef.origin` already distinguishes an imported
  board pin from a first frame we generated. **Board pins are third-party
  photographs.** That is a known property of the input, not a guess.
  Many third-party refs into a model with output-copyright moderation is the
  single strongest predictor we have. B/03 passed on the same twenty pins.
- **Subject sensitivity.** Boards of people trip input moderation far more.
  Make it a scored input rather than folklore.
- **Per-profile refusal history.** See §3.5.
- **Cost.** Risk only matters scaled by what it costs to be wrong.

### 3.5 Two ledgers

**Refusal ledger.** Every `ContentRejectedError`, with profile, field, whether
input or output, reference count and provenance mix. After a few dozen rows the
risk score stops being hand-tuned. This is also the only way the
fallback chains in `providers.toml` stay honest as provider policies drift.

**Billed-without-delivery ledger.** The one that protects money. Record any job
that consumed provider time and returned no asset.

> A balance read taken immediately after a job lags: B/01's refused
> generation looked unbilled on the first read and was billed. Never conclude
> "not billed" from it. Sample later, or reconcile against the provider's own
> usage record.

### 3.6 Transport retry (class 8)

`generate_with_narrowing` correctly raises transport failures immediately —
sending fewer pictures does not fix a network error, and each retry costs money.
But C/03 died on a **status poll**, after a successful submit. The generation may
have completed on fal's side; the request id was lost with the exception.

Two changes:

- **Persist the request id at submit time**, before any polling. A lost poll
  should be recoverable by re-polling, not a total loss.
- **Retry the poll with backoff.** Polling is free. Only *submission* costs.
  Conflating the two is what turned a transient blip into a dead shot.

---

## 4. Issues found, and where each stands

### 4.1 Runway image profiles could not emit a legal ratio (fixed)

As observed, `runway/gemini_image3.1_flash`:

- `aspect="16:9"` → emitted `ratio="1280:720"`, **not in** `text_to_image`'s enum → 400.
- `aspect="2752:1536"` (legal) → **silently dropped**, ratio missing → 400.

Video ratios were being applied to image endpoints. The six first frames in the
run were rendered at `ratio="2752:1536"` (1.792, the closest offered to 16:9).

This is the canonical class-3 bug. Each Runway image profile now carries its
own `ratio_wire` table in `providers.toml`, and `ModelProfile.wire_ratio`
raises on an aspect it cannot express rather than omitting the field.

### 4.2 Two shots never delivered

| Shot | Model | Cause | Unblocked by |
|---|---|---|---|
| B/01 "The oner" 24s | `fal/seedance_2_5_ref2v` | Output copyright refusal. **Billed, delivered nothing.** | Condition on a generated first frame instead of 20 board pins. Canary first. |
| C/03 "The wide" 10s | `fal/seedance_2_5_ref2v` | Three ways: wrong endpoint, then reference refusal, then transport error mid-poll. Never produced a frame. | Same — first frame instead of board refs. §3.6 fixes the third. |

**Resolved the same day, and only half the way expected.** C/03 was rescued: fed
its own generated first frame instead of board pins, it went through on the
first submit. **B/01 was not.** Conditioned on our own plate, at ONE reference,
Seedance still refused it on content policy — so the copyright hypothesis was
wrong, or at least incomplete. It is subject moderation on the crowd scene, and
narrowing cannot help because there is nothing left to narrow.

B/01 now has no viable route: Seedance takes the duration but declines the
plate, veo3 caps at 8s, and an 8s cut of a three-block
24s oner is a different shot. **Left undelivered rather than truncated.** See
§4.5 — this is that gap biting for the second time, and it is the strongest
argument for fixing §4.4.

### 4.3 Routing table correction

`runway/seedance2_5` is the best target for the headline use case **only when
you have footage to restyle**: it sits on `/v1/video_to_video` and requires
`promptVideo`. For making new footage from board images, the correct door to
the same model is `fal/seedance_2_5_ref2v` (reference-to-video, 30 images,
`$0.097/s`). The distinction is easy to get wrong, so it is recorded here and
in the profile notes.

### 4.4 `route_for` picked the endpoint by capability precedence, not by the request (fixed)

`adapters/runway.py::_ROUTES` resolved in a fixed order, with
`VIDEO_TO_VIDEO_WITH_IMAGE_REFS` above `IMAGE_TO_VIDEO`:

```python
(Capability.VIDEO_TO_VIDEO_WITH_IMAGE_REFS, "video_to_video"),   # <- always wins
(Capability.IMAGE_TO_VIDEO,                 "image_to_video"),
```

So **any profile declaring both was forced into restyle mode even when the
caller supplied no footage.** Restyling is the headline use case, but that is
an argument about *defaults*, and it was implemented as an *absolute*. The
route should be a function of what was supplied, not of what the profile can
theoretically do:

```
source_video + images  -> video_to_video
images, no video       -> image_to_video      (if the profile supports it)
```

**This was the root cause of three failures in one run.** B/02, B/03 and C/03
all stopped on "restyles existing footage, so it needs a source video" while
holding a perfectly good set of board images. It also removed
`runway/hailuo3` (5–15s, 9 refs) from image-to-video work, which matters because
it is the **only long-duration path on Runway**, and so the only long-duration
fallback on a second provider. See §4.5.

`route_for(profile, has_source_video=...)` now follows the request: without
footage, a profile that can animate images takes `image_to_video`.

### 4.5 No long-duration fallback

Discovered generating World E (see §8). Seedance refused a crowd plate on
content policy **at one reference, where that reference was our own generated
image** — so this is subject moderation, not copyright, and narrowing cannot
help: there is nothing left to narrow.

The last profile in the fallback chain is `fal/veo3_i2v`, which caps at
**8 s**, and the shot's whole point was a 15-second unbroken hold. The
profiles that hold that long are `fal/seedance_2_5_ref2v` (30s) and
`runway/hailuo3` (15s), and the first of them is the model that just declined.

**The registry has no long-duration fallback for this case.** The §4.4 fix
makes `runway/hailuo3` reachable as a 15-second option on a second provider.
Whether that provider accepts a given request is its own decision; a shot can
end with no route, and the tool should say so.

---

## 5. Open items

### 5.1 Board ingestion: plain HTTP first (official-API adapter not planned)

> **Superseded 2026-09-02:** the official API cannot read a board by URL or
> another user's public board, so no adapter is planned; see
> [docs/SOURCES_2026-09.md](docs/SOURCES_2026-09.md) section 1. The text below
> is the earlier assessment, kept as a record.

Board ingestion moved from a browser to plain HTTP paging during the same
period. Measured on two public boards:

```
a 31-pin board    2 pages   1.3s
a 204-pin board  10 pages   7.1s      (browser path: about 2 minutes)
```

Both boards ingested and embedded completely on the HTTP path, which is what
settled the ladder: HTTP first, the browser only as a local fallback.

**An official-API adapter was considered as a second route.** The HTTP
path reads a response shape that can change without notice, the same category
of dependency that produced the endpoint rot in §2. The documented API is:

```
GET https://api.pinterest.com/v5/boards
GET https://api.pinterest.com/v5/boards/{board_id}/pins
Authorization: Bearer <token>      scopes: boards:read, pins:read
```

Reading your *own* boards is available on the free **Trial** tier — the sandbox
restriction applies to *created* pins being creator-only, not to reads. No
Standard-access review, no demo video, no OAuth review. Trial is rate limited
per-day-per-app rather than per-minute-per-user, irrelevant at this scale.

**Prerequisite:** an app registered at developers.pinterest.com with the
two read scopes, and its token.
Verify Trial token lifetime on the dashboard first; some sources cite 24-hour
test tokens, which would need the refresh-token flow rather than a static
token. **Unverified.** The API reads only the authorising account's boards,
not a board by URL; see
[docs/SOURCES_2026-09.md](docs/SOURCES_2026-09.md). No adapter is implemented.

It would sit behind the same interface the HTTP path uses, so acquisition has
two independent routes rather than one.

### 5.2 Open design questions

- Should Gate 3 (canary) be **default-on** above 10s, or opt-in? It changes
  cost and latency for every long generation.
- On an ELEVATED risk score, does the pipeline **block and ask**, or proceed and
  log? Blocking is safer; it also makes the MCP tool interactive, which it
  currently is not.

---

## 6. Build order

1. **Gate 1 static validation** + make missing `duration_format` a load error.
   Free, catches 5 of 7 observed failures, no provider calls.
2. **Fix the Runway image ratio profiles** (§4.1). Done.
3. **Persist request id at submit; retry polls with backoff** (§3.6). Small,
   recovers lost work.
4. **Refusal + billed-without-delivery ledgers** (§3.5). Cheap, and everything
   adaptive downstream depends on the data existing.
5. **Gate 3 canary** (§3.3), then the risk score (§3.4) once the ledger has rows.
6. **Gate 2 probe in nightly CI** (§3.2).
7. **An official-API board adapter** (§5.1). Not planned; see the note there.

Steps 1–3 are the ones that stop a user hitting these. The rest makes it
adaptive.

---

## 7. Measured facts

Provenance, so nobody re-derives these.

- `fal/veo3_i2v` `$0.20/s` — the only profile carrying a real cost field.
- `fal/seedance_2_5_ref2v` `$0.097/s`; references bill free.
- fal invalid submit: queued, 422, `inference_time 0.023s`, balance unchanged.
- Runway invalid submit: synchronous 400, no task created, free.
- Runway `text_to_image` legal ratios include `1024:1024`, `1344:768` (1.750),
  `1536:672` (2.286), `2752:1536` (1.792), `3168:1344` (2.357). **No `1280:720`.**
- A retry of a declined request returns the same answer, which is why the
  step after narrowing is the next profile in the fallback chain.
- Balance reads **lag**. Do not conclude "not billed" from an immediate read.

---

## 8. Board-conditioned plates — the bridge past `max_images = 1`

**New capability, confirmed live 2026-08-19.** `runway/gemini_image3.1_flash`
accepts `referenceImages` on `/v1/text_to_image` — an array of `{uri, tag}`,
where each tag is addressed in the prompt as `@tag`. Up to 14. Board pins can be
passed straight in as Pinterest CDN URLs; Runway fetches them.

That matters more than it sounds, because it removes a hard ceiling. Half the
video registry takes exactly **one** image — `fal/veo3_i2v`,
`fal/kling_v25_turbo`, `runway/gen4_turbo` — so a caller with a board either
picks a multi-reference model or abandons board conditioning entirely. Now
there is a third option:

```
board pins ──► gemini_image3.1_flash (up to 14 refs) ──► plate ──► any 1-image video model
```

The board conditions the plate; the plate conditions the video. **This is how
board fidelity reaches the single-image video models.**

### Why it is worth the extra hop — measured

A benchmark was run to compare video models: one plate, one prompt, five models.
The plate was generated from *text only*. The review of the results was
immediate: the characters were wrong, and the environment had lost the warmth,
the architecture and the greenery of the board.

The cause was not the video models. It was that the benchmark silently replaced
board conditioning with a text-derived plate. Re-rendering the same prompt from
a plate built on eight real board pins restored all of it: warm amber
throughout, trailing greenery on every balcony, polished terrazzo returning warm
speculars, period storefronts glowing.

**Same prompt skeleton, same model. Only the references differed.** That is this
repo's thesis — *it moves pixels, it never describes an image in words* —
demonstrated by accidentally violating it. No quantity of "warm natural
saturation" in a prompt reconstructs what real photographs supply.

Methodological note for anyone benchmarking later: that run changed **two**
variables at once (conditioning source *and* prompt wording). The model
comparison survived because every model got the same handicap, but it was never
a like-for-like rerun of the original shot, and it should not have been presented
as one. Change one variable.

---

## 9. Recommended routing — measured, not assumed

Twenty-plus live generations. Everything below was observed; anything inferred
is marked.

### What each model actually does

| Model | Refs | Duration | Output res | Camera obedience | Moderation notes |
|---|---|---|---|---|---|
| `runway/hailuo3` (**MiniMax H3**) | 9 | 5–15s | **2560×1440** | **Best measured** — the only model that fully performed a prompted camera rise | Runway's policy applies |
| `fal/veo3_i2v` | 1 | 4/6/8s | 1280×720 | Good; rise landed | exposes a documented moderation parameter (`safety_tolerance`) |
| `fal/vidu_q2_ref2v` | 7 | ~4s | 1280×720 | Performed the rise, but softest image of the set | declined one prompt in this run |
| `fal/seedance_2_5_ref2v` | 30 | 4–30s | — | not isolated | **Refuses visible faces in references — 3 of 3** |
| `fal/kling_v25_turbo` | 1 | 5/10s | 1924×1076 | **Poor** — barely moved | no moderation parameter |
| `fal/wan_i2v` | 1 | 4/5s | 1280×720 | **Poor** — barely moved | not tested |
| `fal/hailuo_minimax` (01) | 1 | 5s | 1280×720 | **Poor** — held the plate nearly frame-for-frame | not tested |
| `runway/gemini_image3.1_flash` | **14** | still | 2752×1536 | n/a — the plate builder | no refusals in this run |

### The rule that explains most refusals

**Seedance refuses on visible faces in the reference image, not on prompt text.**
B/02 and B/03 passed with twenty board pins and prompts that explicitly described
crowds — those pins were mall architecture. Every plate carrying rendered faces
was refused: B/01, E/01, and the benchmark plate. Three for three.

So: **Seedance is for places. It is not for people.** That single rule would
have prevented three of this run's failures.

### Recommended spine, by use case

1. **Headline — video-to-video steered by a board.** `runway/seedance2_5`
   remains correct *when you have footage*: 30 references, billed free, 4–30s.
   Unchanged. Just never send it a reference set with faces in it.

2. **Board → video with no footage in hand.** The new default:
   ```
   board pins → runway/gemini_image3.1_flash (≤14 refs) → plate → runway/hailuo3
   ```
   H3 gives the longest duration outside Seedance, four times the pixels of
   anything on fal, and the best camera obedience measured. Relies on the §4.4
   routing fix.

3. **Fallback when a provider declines.** `fal/veo3_i2v` is the last entry in
   the fallback chain of `fal/seedance_2_5_ref2v`. Cost: capped at 8s, one
   reference image.

4. **Places, long, cheap.** `fal/seedance_2_5_ref2v` at $0.097/s, up to 30s.
   Architecture and landscape only.

5. **When plate fidelity matters more than motion.** `fal/kling_v25_turbo` —
   highest resolution on fal (1924×1076) and it barely moves the camera, which
   is a feature when the plate is already the shot.

### What to stop doing

- **Do not put faces in Seedance references.** Three refusals, one of which
  rendered first and billed anyway.
- **Do not benchmark by changing two variables.** See §8.
- **Do not assume every long shot has a route.** When the long-duration
  profiles decline a request, nothing else in the registry holds that long
  (§4.5), and the shot is reported as undelivered.
