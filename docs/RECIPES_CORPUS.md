# Recipes corpus — batch 1 (distilled practitioner corpus, 2026-08-30)

The first input batch for the recipe pipeline: community workflows encoded as recipes Setwall can execute for
the user with minimal intervention. Style: like `providers.toml`, a recipe is
data — trigger, inputs, steps, per-model emission, provenance.

**Provenance tier for this batch:** `distilled-corpus` — a maintained
distillation of 209 publicly available practitioner tutorials on AI video
generation, cross-checked against vendor documentation,
current to Aug 2026, with per-claim confidence marks (`HIGH`/`MED`/`LOW`)
which are carried through below. A second batch (per-video provenance)
should be deduplicated against this file.

**Step triage legend:** `[D]` deterministic (code, no model), `[G]`
generation step (runs on the user's keys through our routing), `[J]`
LLM/vision judge (same machinery as `curate=true`).

---

## R1. cast-lock — character sheet from a board  `HIGH`

The direct answer to the #1 verified demand cluster (character recasting).

- **Trigger:** "lock this character" + a board or an approved image.
- **Steps:** `[J]` pick the best front-facing candidate(s) from the board →
  `[G]` generate the 8-cell sheet (4 full-body angles over 4 aligned face
  crops, plain background, one fixed light; suppression clause against grid
  lines/labels; 2K, 4K if it will be cropped) via the NanoBanana edit route
  (profile exists: `nano_banana_pro_edit`) → `[D]` upscale 2× then crop
  panels to per-angle files named by angle; separate face crops (a small
  face inside a full-body frame cannot be read as identity — `MED`) →
  `[D]` store crops as first-class library assets under the character.
- **Setwall status:** CLOSE — `consistency.py` + contact-sheet code +
  the fal profile exist; the assembly is new.
- **Guards:** never feed the whole sheet as one reference (some models
  recreate the sheet layout); flat even light on the sheet, never glamour
  (`MED`); not for photoreal-skin-critical work — use a plain portrait
  (`LOW-MED`).

## R2. angle-harvest — turnaround from one still via video  `HIGH`

- **Trigger:** one good still, need multi-angle coverage.
- **Steps:** `[G]` i2v with minimal motion prompt (slow orbit / subject
  turns slowly; longest affordable duration) through existing routing →
  `[D]` ffmpeg frame extraction (ffmpeg is already in the deploy image) →
  `[D]` blur/deform filter (Laplacian variance threshold; harvest EARLY
  frames — identity drifts within the clip) → `[D]` crop + upscale →
  library assets.
- **The high-leverage variant** (`MED`): **angle-matched first frames** —
  pick the turnaround frame whose angle matches the shot about to be
  generated, composite into the location plate, use as first frame. `[J]`
  angle-matching is a vision-judge call. Replaces omni-reference workflows
  on camera-moving shots.
- **Setwall status:** CLOSE — every step is existing machinery + glue.

## R3. indexed-refs package — ordered refs with stated roles  `HIGH`

- **Trigger:** every `select_references` serve for a generation.
- **Steps:** `[D]` emit alongside the ordered refs a role-stated prompt
  scaffold: each image's handle + role ("image 1 = character, image 3 =
  location plate, image 4 = grade reference"), every character tied to a
  place AND an action, positional language when two subjects share frame,
  explicit final-framing anchor.
- **Registry facts to encode (this is providers.toml data):**
  - `effective_k`: **3–4 references before diminishing returns**, far below
    advertised caps (`HIGH`) — a per-profile field next to the advertised
    K-shapes we already model.
  - `max_identities`: **2** — three mix, four drop subjects (`HIGH`).
  - Elements/ingredients-style modes are the *worst* consistency mechanism
    available (`HIGH` negative) — a routing verdict, steering those
    endpoints away from consistency jobs.
- **Setwall status:** SHIPPED core (order IS first-class); the scaffold
  emission and the two registry fields are new data, not code.

## R4. locked-block — verbatim identity text, generated once  `HIGH`

- **Trigger:** character created (R1) or first serve for a board.
- **Steps:** `[J]` derive a 15–25-word locked phrase from the reference
  images, ordered by drift rate: hair first (the #1 drift vector), garments
  largest→smallest with each colour adjacent to its garment, body type,
  marks, one fixed capture-medium tag → `[D]` store verbatim on the
  character/project; inject *unchanged* into every prompt (copy, never
  paraphrase — paraphrase is drift); extended facial detail only on
  close-ups, dropped on wides (detail density collapses wide framing,
  `HIGH`).
- **Setwall status:** CLOSE — `consistency.py` already enforces the locked
  block concept; the derivation + storage is new.

## R5. last-frame chaining — exceed clip length  `HIGH`

- **Trigger:** "continue this shot" on a kept generation.
- **Steps:** `[D]` trim the final ~0.5s (deformation accumulates), extract
  last clean frame (ffmpeg) → `[D]` re-attach character sheet + style ref
  (the frame alone will not carry identity) → `[J]` restate prior context
  in the bridging prompt → `[G]` route as i2v → periodic `[D]` re-upscale
  (compression loss accumulates per hop).
- **Setwall status:** CLOSE — `keep_generation` already stores the video
  and frames; the chain step is glue. Prefer this over native extend
  (palette/identity drift heavily documented past ~10s, `HIGH`).

## R6. keyframe-pair — start/end frame interpolation  `HIGH`

- **Trigger:** transformation, entrance/exit, environment jump, or a big
  move a model refuses.
- **Steps:** `[G]` generate both stills with the SAME character ref, style
  ref, lighting language → `[J]` verify pair-consistency (mismatched
  backgrounds are a named cause of morph artefacts; matched light
  direction and angle required) → `[D]` emit pair + a SHORT bridge prompt
  (transition only, ≤1 camera instruction; long prompts degrade
  interpolation) → duration from the profile's legal set, 4–8s band.
- **Setwall status:** CLOSE — needs the pair-consistency judge; profiles
  already know which endpoints take start+end frames.

## R7. saturation-guard — grade continuity  `HIGH`

- **Trigger:** every video generation, automatically.
- **Steps:** `[D]` inject the guard tail into every video prompt (explicit
  colour-preservation clause; prefer describing the environment's light
  over naming a saturation level — "muted colours" alone yields flat grey,
  `LOW-MED` warning) → `[D]` optionally grade keyframes BEFORE i2v so the
  grade is baked in.
- **Setwall status:** MISSING but trivial — a per-profile static prompt
  tail, same mechanism as `static_args`.

## R8. style-slot — one pinned style reference everywhere  `HIGH`

- **Trigger:** project-level; set once.
- **Steps:** `[D]` reserve a style slot in the ordered output — one style
  reference attached to every generation, weight guidance 15–50/100 where
  the model exposes it → `[D]` one fixed capture-medium tag stored on the
  project, injected into every prompt (the primary cross-shot glue) →
  guard: style refs leak *content* (props appear on characters) — lower
  weight, `HIGH`.
- **Setwall status:** CLOSE — ordering already exists; the reserved slot +
  project-level tag storage is new.

## R9. location-plate — environment as a reusable asset  `HIGH`

- **Trigger:** first shot in a location.
- **Steps:** `[G]` generate the plate once, 2K+, before character work →
  `[D]` store as named asset → subsequent shots insert characters into the
  plate (composite or angle-matched first frame per R2) instead of
  re-describing → `[J]` simplification pass: few architectural details
  survive cuts; no legible signage (text renders wrong everywhere —
  request blank faces, composite type in the edit, `MED`).
- **Setwall status:** CLOSE — asset storage exists via keep flow.

## R10. production-bible — blocks generated once, pasted verbatim  `HIGH`

- **Trigger:** `plan_shots` (already a 10-credit tool).
- **Steps:** `[J]` generate character/wardrobe/location/palette-light/style
  blocks from the board + brief → `[D]` store versioned; inject verbatim
  into every shot prompt in assembly order (shot size/move → locked phrase
  + wardrobe → one action beat → location phrase → lighting + saturation
  guard → style clause + medium tag → keep-still clause → negatives only
  where the profile honours them) → version bump regenerates affected
  shots rather than living with two versions in one cut.
- **Setwall status:** CLOSE — this upgrades `plan_shots` output from a
  list into the bible + per-shot assembled prompts.

## R11. wardrobe-restate — clothing survives nothing  `HIGH`

- **Trigger:** every prompt with a recurring character.
- **Steps:** `[D]` inject full garment list every prompt (clothing not
  mentioned gets dropped, including on trained models); largest→smallest,
  colour adjacent; `[D]` per-profile negation only where negatives are
  honoured (some models invert them — a registry fact worth encoding).
- **Setwall status:** MISSING but trivial once R4/R10 exist.

## R12. qc-gate — per-clip continuity check  `MED` (as automation)

- **Trigger:** every generation returned, before the user sees it.
- **Steps:** `[J]` vision-judge the clip's frames against the ordered
  failure list (hands, deformation, small-face melt, saturation creep vs
  reference, unwanted mouth motion, reversed camera, identity drift past
  ~10s, wardrobe drift vs locked block) → surface verdicts as advisory
  (same posture as curation: facts + advice, never silent rejection).
- **Setwall status:** CLOSE — the 3-judge machinery from `curate=true`
  pointed at output frames instead of board images. Honest expectation to
  set in-product: these techniques move keep-rate from ~1-in-10 to
  ~1-in-3, not to 1 (`HIGH`).

---

## Encoding notes

- R3's two registry fields (`effective_k`, `max_identities`) and R7/R11's
  prompt tails go into `providers.toml`-adjacent data now; they are facts,
  not features, and they improve every serve immediately.
- R1/R2/R5 compose into the flagship flow: **board → cast-lock → angle
  harvest → shot generation with angle-matched first frames → chained
  continuation** — every step on the user's keys, every intermediate
  landing back in their library. This is the "minimal intervention" story:
  the user states intent once; the tutorial's twenty manual steps happen
  inside Setwall.
- Recipes must carry their confidence marks into any UI ("HIGH-confidence
  community practice" vs "contested") — same honesty rule as `verified`
  on provider profiles.
