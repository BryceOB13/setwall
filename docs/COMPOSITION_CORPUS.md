# The composition corpus

Distilled 2026-08-19 from a six-part survey of shot-composition teaching
material, using the same overlap method as the recipes corpus
([RECIPES_CORPUS.md](RECIPES_CORPUS.md)):
**a rule taught independently by 3+ sources is consensus; one source is
attributed taste.** Every rule is stated in its encodable form because it
feeds the shot-list generator. This is the corpus, not the code: `plan_shots`
(`shotplan.py`, `shotlist.py`, `coverage.py`) implements lens and room
feasibility, shot numbering and coverage checks; the composition validator
described below is not built.

## Consensus rules (3+ independent sources)

- **[6 sources → composition validator]** Eyes sit on the upper-third line, ~0.33 of frame height from top, at every shot size; headroom scales inversely with shot size while the eye-line anchor stays fixed; in ECU crop the head-top, never the chin. Encode: eye_y=0.33 anchor as the composition validator's primary check.

- **[3 sources → composition validator]** Rule-of-thirds base grid: points of interest on the four interior intersections (as starting-point defaults, not laws); horizon on a horizontal third line chosen by sky-vs-ground story weight, never center. Encode: grid=[0.333,0.667], poi_anchor set, horizon_y selector.

- **[4 sources → composition validator]** Lead/look room: the open side of frame goes in front of the gaze or motion vector — roughly 2/3 in front of the face, 1/3 behind; identical mapping for movement (lead the mover). Encode: subject_x = 0.667 if gaze frame-left else 0.333.

- **[4 sources → composition validator]** Centered/symmetrical framing is allowed only with an intent from an enumerable trigger list: {symmetry, power/dominance, ritual, confrontation, scale, unease, defining-moment, fast-cut action}. Encode: center framing gated on shot.intent membership, else thirds placement.

- **[5 sources → composition validator]** Framing violations carry codified intents and must be flagged deliberate, never auto-corrected: short-siding = trapped/introspective; extreme short-side (face against frame edge) = utterly alone; max lead room = cornered; lower-quadrant subject + oppressive headroom = oppression/paranoia (environment as antagonist). Encode: violation rows require an intent tag.

- **[5 sources → composition validator]** Stage in depth: compose in FG/MG/BG layers with a foreground anchor default for dialogue singles; depth staging composes reverses on two planes (why external reverses are strong), enables block-and-reveal instead of cutting, and reduces shot count for long takes or low setup budgets. Encode: fg_anchor default true; staging_mode=DEPTH_STACKED when take_type=long or budget low.

- **[3 sources → composition validator]** Frame-within-a-frame: environmental apertures (window, door, mirror, arch, foreground occlusion) re-frame the subject with intent tags {focus, entrapment, voyeurism}. Encode: inner_frame boolean + type enum per shot row.

- **[5 sources → coverage sets]** Hitchcock's Rule: screen size of any element is proportional to its story importance at that moment; governs both face sizing and insert existence, and the same object grows in size across the scene as its narrative weight grows. Encode: importance_score -> size index mapping driving insert rows with an importance trajectory.

- **[4 sources → coverage sets]** Monotonic size-to-register ladder: EWS=isolation/scale, WS=context, FS=action/body, MS=neutral dialogue, MCU=emotion+gesture, CU=intimacy/peak, ECU=visceral detail/obsession. Encode: SIZE_REGISTER dict; generator picks size by beat register lookup.

- **[7 sources → coverage sets]** Wide-to-tight escalation funnel: establish wide before tight coverage; size tightens monotonically with beat intensity; never open a scene on an ECU unless disorientation is intended; return to wide only at structural resets, deflation, or aftermath. Encode: first-shot size ceiling + non-decreasing size index keyed to intensity, reset allowed at dramatic-block boundaries.

- **[5 sources → coverage sets]** Close-up scarcity economy: a CU reads as important only by contrast with preceding wider coverage and must be earned by a revelation/decision/confession beat; standard dialogue defaults to MCU. Encode: CU requires a peak-tagged beat plus ≥1 prior shot two sizes wider in the same scene.

- **[6 sources → coverage sets]** Angle register defaults WITH mandatory context override: low=power/threat, high=vulnerability/judgment, eye-level=neutral default, overhead=abstraction/transcendence — but when the camera is a character's POV the register attaches to the viewer, not the subject. Encode: ANGLE_REGISTER map + POV override clause; non-eye-level rows require a register justification tag.

- **[8 sources → coverage sets]** 180-degree one-side rule keyed to the head-to-head line of interest (or motion path): all setups in a coverage block share line_side; the line pivots when subjects pivot (track it beat-by-beat in fights) and a separate line exists per interacting pair at tables/groups. Encode: line_of_interest per pair, line_side constraint on all rows.

- **[6 sources → coverage sets]** Legal line-cross method set — every crossing must cite one: neutral shot on the axis, cutaway/insert reset, continuous traveling cross inside one shot, character restaging shown on screen, motion-masked cut, onlooker head-turn, or hold-empty-frame beat. Unmotivated crossing is legal only as flagged expressive disorientation. Encode: LineCrossMethod enum required on any side-flip.

- **[6 sources → coverage sets]** 30-degree rule with the 20mm variant: successive setups on the same subject need ≥30 degrees of arc change OR ≥20mm focal-length change (which legalizes the axial punch-in); pair every size change with an angle change or the cut jumps. Deliberate violation is a flagged style choice. Encode: cut validator with two alternative clauses + jumpcut_ok flag.

- **[5 sources → coverage sets]** Matched reverse pairs (reciprocating imagery): singles of dialogue partners match in size, lens, camera height, and tilt, on mirrored arc angles, with opposite eyeline directions (and complementary vertical eyelines for height differences), and the editor gets equal coverage counts per character. All soft constraints with an explicit story override. Encode: reverse_pair constraint block + coverage_count equality validator.

- **[4 sources → coverage sets]** Dirty single is the dialogue default (partner sliver preserves connection/pressure); clean single is for isolation, reactions, and decision beats; the pair normally matches cleanliness, and deliberate asymmetry is an emphasis device. Encode: cleanliness enum, default DIRTY, beat_type {reaction, decision} -> CLEAN.

- **[3 sources → coverage sets]** Every setup must name the narrative/editorial function it uniquely serves (Mackendrick's invisible-witness test 'what do I need to see now', Proferes' camera-as-narrator function per setup, blockreeldao's editorial-function test [that third source UNVERIFIED]). Encode: required non-null function field per row; duplicate-function rows above the safety set flagged for cut.

- **[3 sources → coverage sets]** Screen-direction constancy for movement: all cameras covering continuous movement sit one side of the motion path; any direction change must be shown on screen; reset direction legally via a neutral head-on/tail-away shot or an empty-frame beat. Encode: motion-path one-side constraint + neutral_buffer requirement on flips.

- **[6 sources → coverage sets]** Reaction shot at every significant beat — the most-cited coverage gap across all lanes: every reveal/decision/emotional-shift beat maps to ≥1 listener CU; capture reactions even if unplanned for use. Encode: validator that maps each peak beat to a listener row or emits GAP.

- **[5 sources → movement mapping]** Blocking precedes camera: choreography/blocking is an input to move and coverage selection, never an output; the operator matches the actor's pace, never the reverse; fight shot lists derive from stunt-rehearsal beats; the blocking pipeline (private rehearsal -> marking -> light with stand-ins -> shoot) runs before setups are locked. Encode: pipeline dependency order blocking -> shot rows.

- **[9 sources → movement mapping]** Motivation gate: no camera move without a stated reason (subject motion, reveal, conceal, interiority, spatial tour, POV); static is the default frame; unmotivated moves are a marked, budgeted narrator's intrusion allowed when performance and dialogue cannot carry the subtext. Encode: required motivation enum on every non-static row; unmotivated rows budgeted per scene.

- **[4 sources → movement mapping]** Push-in = interiority (realization, internal decision, dawning threat, key detail); speed maps arousal mode, not valence: creep/slow = building tension or dread, fast/crash = shock — crash-zoom is genre-gated to stylized/comedic material. Encode: beat->push_in mapping with speed column and tone guard.

- **[5 sources → movement mapping]** Pull-back = context/isolation/abandonment/aftermath (subject shrinks, environment dominates), plus two other functions: the recontextualizing reveal at frame edge, and scene-closing punctuation. Encode: beat {defeat, aftermath, scene_end, recontextualize} -> pull_back with emphasis parameter.

- **[5 sources → movement mapping]** Handheld = embodied subjectivity and documentary-coded crisis realism; tripod/static = omniscient, formal, composition-first — and the calibration caveat (peer-reviewed): movement buys immersion/embodiment, not emotion, so platform choice is genre code, selected by scene type {chaos, panic, pursuit} vs {formal dialogue, tableau}. Encode: platform semantic tags + scene-type selector.

- **[4 sources → movement mapping]** Marked moves are scarcity-budgeted: push-ins, boom reveals, dolly-zooms, whip pans, and unmotivated moves lose impact with repetition — four independent teachers use the word 'sparingly'. Encode: per-scene/per-film counters that substitute static or motivated alternatives when exhausted (specific quota numbers are unsourced — see numbers section).

- **[4 sources → editing handles]** Cut on movement: hide cuts inside subject or camera motion, cutting roughly one-third into an action and completing it in the next shot; motion vector direction/energy must carry across the cut; cut placement modulates meaning (pre-completion=anticipation, mid-move=seamless, post-settle=resolution). Encode: cut_in_point = action_start + duration/3 + shared motion_vector sign constraint on adjacent rows.

- **[4 sources → editing handles]** Handles are numeric per-shot fields, not vibes: roll 3-5s before action, hold 2-3s after (consensus band 2-5s); never wind up the 'cut' call audibly or cut early — the take tail is protected footage. Encode: handle_pre_s / handle_post_s columns, defaults 3/3, min 2, bumped to 5 for dissolve-adjacent rows.

- **[4 sources → editing handles]** Overlap the full action in every setup: repeat the beat span (entrance to exit) in each angle — specifically repeat entrances and physical business in the close-ups instead of starting the CU on the line; matched movement is what makes cuts seamless and forgives continuity errors. Encode: every coverage row inherits the master's full action_range.

- **[4 sources → editing handles]** Cutaway/transition insurance: plan ≥2-3 transition options (cutaways, details, environment) per major scene change — the one the editor needs is the one not captured; cutaways are also the standard rescue for crossed axes and dialogue compression. Encode: ≥2 insert/cutaway rows auto-emitted per scene change with a validator.

- **[5 sources → editing handles]** Room tone is a shot-list row: 30-60s of ambient silence per location/setup, same microphones as dialogue, recorded immediately after the scene with the set frozen; grab wild lines when production audio is compromised. Encode: auto-appended room_tone row per location, duration 45s, mic=same_as_dialogue.

## Contested — both poles kept, never averaged

- MASTER PRIORITY UNDER TIME PRESSURE — Pole A (classical/existing-corpus doctrine + Wikipedia camera-coverage): shoot and protect the master first; coverage must match it. Pole B (editor Nicole Boyd, single source but from the edit suite): the master is 'the least necessary of all' — it has the most continuity constraints and weakest performances; under compression drop wide takes before close-up takes, and take allocation should favor CUs. Murch's Rule of Six (emotion 51% > spatial continuity 9%) structurally supports Boyd. Turns on: whether the edit is protected by geography insurance or by performance capture. Encode as a priority toggle keyed to scene type — never average.
- ANGLE SEMANTICS: AUTOMATIC VS CONTEXTUAL — Pole A (StudioBinder/soundstripe/pixflow): fixed mapping, low=power, high=weak. Pole B (CineD with documented counterexamples): a low angle transfers vulnerability to the WATCHER when it is a POV (E.T.), and overhead reads as transcendence, not diminishment (Shawshank). Turns on: whose point of view the camera embodies. Encode as default map + mandatory POV/context override clause, not a probability blend.
- HEADROOM VS FORMAT HEIGHT — direct numeric conflict: 9:16 vertical (a taller frame) wants headroom ~20% TIGHTER than TV (AXIS AI, single source), while IMAX (also taller than 1.85) reportedly tolerates MORE headroom (Deakins attribution, UNVERIFIED); Scope 2.39 wants less. The 'headroom monotone in frame height' claim cannot hold both. Turns on: viewing context — giant-screen eye-rest behavior vs phone UI/crop hazards — not frame geometry. Encode headroom_factor per (aspect_ratio, viewing_context) pair, not per aspect ratio alone.
- 9:16 UI SAFE ZONES — vendors numerically disagree and none cites an official on-canvas spec: top 130-200px, bottom 334-484px organic (450-540 ads), right 140-180px, left 60-90px on 1080x1920. Turns on: reverse-engineering different app builds/regions. Encode the conservative union (~850x1160 centered) with a mandatory periodic re-audit flag; do not average the margins.
- PHI GRID VS RULE OF THIRDS — 38.2/61.8 vs 33.3/66.7: two schools whose advocates each claim the more 'natural' placement; explicitly not interchangeable per-shot. Turns on: project-level aesthetic system choice. Encode as a project-scoped grid enum that all anchors resolve against.
- ECU SCHOOLS — Pole A (Tarantino/PTA): ECUs as exclamation points landing on beat peaks. Pole B (Fincher): ECUs as hyphens/semicolons — connective procedural inserts. Turns on: where ECUs land in the beat structure. Encode as style enum {emphatic_ecu, connective_ecu} switching insert placement logic.
- FIGHT COVERAGE PHILOSOPHY — Pole A geography-first (The Raid, Fury Road, John Wick): wider lenses, held masters, fewer cuts, audience always oriented. Pole B impact-first (Bourne): tight singles, long lenses, fast cuts, geography sacrificed for felt hits. PrevisPro's finding: the failure mode is not choosing ('bad action isn't filmed badly, it's covered indecisively'). Turns on: what the sequence sells. Encode as a mandatory pre-choice parameter that sets lens range, master hold, and cut rate — never blended mid-scene.
- LOVE-SCENE COVERAGE — Pole A: wide + mid + CU so modesty and intensity are adjustable in the edit. Pole B (Atom Egoyan): one uninterrupted master, no cuts. Turns on: edit flexibility vs minimizing actor exposure and preserving intimacy continuity. Both poles agree the shot list is frozen before shoot day. Encode as school enum; the frozen-list constraint is shared doctrine.
- WIDE-LENS CLOSE-UP — Pole A (Artlist/SIRUI/Kubrick reading): a marked proxemic violation reserved for menace, unease, complicity with madness. Pole B (Coen/Deakins practice per Every Frame a Painting): wide-lens singles with near-lens eyelines as the house-standard dialogue mode producing claustrophobic empathy and legible environments. Turns on: whether the project declares wide-close in its per-project lens rules of engagement. Encode as project preset vs per-shot violation flag.
- NUMBERS AS LAW VS CONVENTION — Peter Ward's BBC-lineage textbook (full text checked) deliberately refuses ALL numeric composition formulas, teaching principles only, while the rest of the corpus trades in numeric conventions. Only SMPTE safe areas are standards-grade. Turns on: confidence class. Encode every non-SMPTE number as a default with confidence_class='convention' metadata, exposed as overridable, never as a hard constraint.

## Singleton but sharp — attributed taste, never doctrine

- Arijon: no more than FOUR distinct camera distances per dialogue scene, grouped as two reciprocal pairs; swap the near/far assignment at the scene midpoint for dynamism; the closer distance encodes dominance.
- Arijon: triangle-position strength ranking — external reverses strongest (depth composition, open body position), apex/profile weakest (reserve for scene open/close or rhythm pause); when shrinking group coverage cut to a REVERSE of the prior position, never an axial punch-in.
- Arijon: external-reverse screen split — facing player gets 2/3 of frame width, back-to-camera player 1/3 with soft focus; on widescreen put the featured player in the center third from both reverses so attention never leaves screen center.
- Arijon: three-player line rotation — the turn that rotates the line of interest MUST be witnessed on screen; the witnessing camera becomes apex of the new triangle; template editing string 1-2-1-2-1-3-4-3-4-1-2-1-2.
- Gray Kotzé (In Depth Cine): the only complete lens-per-size table in the corpus — EWS 18-25mm, WS 24-35, MS 35-50, MCU 50-75, CU 50-100, ECU 100+ with diopter (Super 35).
- Noam Kroll: 85mm covers ~80% of his close-ups on S35 (135mm for the same rendering on full frame); 85 beats 135 indoors because it works in confined spaces.
- Shane Hurlbut ASC: establish per-project lens 'rules of engagement' mapping character psychology to focal bands — confined→long compression, heroic/immersive→wide close; keep the mapping consistent across the film.
- Sidney Lumet (12 Angry Men, via Making Movies): lens ramp 35→50→100mm across the film with monotonically DESCENDING camera height to build claustrophobia — a scene-arc modifier, not a per-shot rule.
- David Fincher (via four secondary analyses of one practice): tracking speed locked exactly to subject speed, start and stop with the subject 'down to the footstep' — deviation from exact match is what becomes visible.
- Walter Murch: Rule of Six weights (emotion 51 / story 23 / rhythm 10 / eye-trace 7 / 2D plane 5 / 3D space 4) as a shot-list DROP-ORDER — under time pressure trim geography-serving rows first, emotion-serving rows last.
- Nicole Boyd (editor): hide the foreground actor's mouth in every OTS so their lines can be re-timed/replaced under the shot; no overlapping dialogue in singles (overlaps are built in post); never let the same character end one scene and open the next — shoot a neutral exit option.
- Danny Matthews (United Post House): organize the shot list into four editorial zones — emotional anchors / structural transitions / safety coverage / sound & texture — and treat missing coverage as a superlinearly compounding cost, not per-scene independent warnings.
- Scott Hill ACE: minimum two cameras for unrepeatable comedic/high-energy performance because co-stars peak on takes 3-5 while the star warms up at take 8+ — the master will never hold as a oner.
- Peter D. Marshall (Raindance): two-camera fight protocol — Take 1: camA 25mm@24fps, camB 75mm@40fps; Take 2: swap → ≥12 distinct angles from 3 positions; shoot slow motion in camera (post-slowing looks ghosty), long lens carries the high frame rate.
- PrevisPro: the fight shot unit is the INTENT→ACTION→REACTION triplet chained per choreography beat, with the hit always on the longest lens of the three.
- Mathew Rudenberg (cinematography.com): a six-person dinner dialogue consumes most of a production day even at three cameras; the stylized escape hatches that delete the eyeline bookkeeping are Tarantino's circling dolly or Anderson's centered symmetrical statics.
- Tony Zhou (Every Frame a Painting) — single origin but independently surfaced by three lanes: the Drive quadrant system (each 2x2 quadrant carries an independent story beat; dialogue two-shots need disjoint quadrants) and Kurosawa's motion layers (nature/group/individual/camera — a held master needs ≥1 non-camera moving element).
- Tools for Film: multi-ratio protect math — protect_width_fraction = target_AR/source_AR, so a 16:9 extraction from 2.39 keeps only the central 74.5%; no eyes or critical action outside the protect rect in any CU or medium.
- Steven Katz (corroborated by Neil Oseman): eyeline-to-lens offset shrinks as the shot tightens — CU eyelines nearly graze the lens, wides tolerate wide offsets; zero offset is direct address.
- Lewis McGregor (PremiumBeat): dream smear via slow shutter (below 180-equivalent) is an in-camera look — if the sequence doubles as an internal flashback the scene must be shot twice, clean and smeared.
- Videomaker: the driver always faces screen RIGHT and the passenger screen LEFT regardless of the car's travel direction — an in-car facing convention independent of the travel-direction constancy rule.
- Wikipedia camera-coverage (DOC, single source): the clean-frame insert rule — at every planned insert point the action stops and the frame holds static 1-2s, the mid-shot equivalent of a handle placed at the cut point.
- Franklin Peterson (Fair Play editor): maintain a 'bank of looks' — one extra silent-listening CU variant per character per scene; silent looks can subtly or drastically re-author the performance in the edit.

## Coverage rows the 8-row table lacks

### phone_call  (3 sources)
- single side A (2 angles minimum)
- single side B (2 angles minimum)
- insert: hand on phone
- environment cutaway per side
- silent listening/reaction holds
- CONSTRAINT: A faces frame-right, B faces frame-left — mirrored opposite eyelines substitute for the 180 line
- ON-SET: live off-camera line reader for real reaction timing
- script marker: INTERCUT WITH
- tone gate: split-screen reads comedic/retro unless framed as video-call UI

### driving_dialogue  (4 sources)
- front two-shot through windshield
- CU driver through side window (hostess tray angle)
- CU passenger through side window
- interior handheld/rigged
- exterior handheld at open side windows (Easyrig)
- METHOD pre-choice: process trailer / tow rig / real driving / poor man's process (4 PMP variants)
- CONSTRAINT: rotating polarizer mandatory through glass; rig lights/mics on lens plane to kill reflections
- CONSTRAINT: hood mount never with a real driver; driver faces frame-right, passenger frame-left; travel direction constant across cuts unless neutral buffer inserted

### walk_and_talk  (4 sources)
- moving medium two-shot, front-follow (Steadicam retreating; gaits: don_juan/crab/backwards)
- dolly front-follow with mid-take overtake converting to rear-follow (two directions from one setup)
- static long-lens focus pull (straight paths only)
- static angled pan as subjects cross frame
- handheld Easyrig wide-lens fallback
- BLOCKING LAW: dialogue beats pre-mapped to physical landmarks with business at stops
- EXCLUSION: never for quiet/intimate scenes — kinetic energy dilutes them; use for exposition, urgency, location establishment, transitions

### fight  (4 sources)
- MANDATORY pre-choice: geography-first vs impact-first (sets lens range, master hold, cut rate)
- per choreo beat: INTENT shot (wide or eye-CU)
- per choreo beat: ACTION shot on the longest lens (85-135mm compression sells the hit)
- per choreo beat: REACTION shot (receiver or witness)
- OTS both directions (punches read best over-the-shoulder) + two-shot = 3 positions minimum
- axis tracked beat-by-beat as combatants pivot; axial down-the-line shots as bridges only
- stunt-double swap for whichever performer is back-to-camera
- PIPELINE: shot-list from stunt rehearsal choreography, not the script

### love_scene  (5 sources)
- school A: wide + mid + CU (modesty/intensity adjustable in edit)
- school B: single uninterrupted master oner (Egoyan)
- CONSTRAINT: shot list frozen before shoot day — nothing negotiated while actors are exposed
- closed set with crew whitelist: director, DP, focus puller, boom op, intimacy coordinator
- prep rows: IC shot/nudity interview, stunt-style choreography rehearsal, barriers/bodysuits, robe on standby, nudity rider, schedule mid-shoot never first/last day
- optional flags: actor final-cut approval (Forster), storyboards disclosed at casting (Clarke)

### meal_table  (4 sources)
- geography master first: full seat map, protagonist-biased composition, locks the primary eyeline
- per conversational pair: OTS/CU coverage on that pair's OWN 180 line (separate line per interacting pair)
- CU variants shot with both eyeline directions when schedule permits
- priority: dramatic turning points over angle completionism
- move menu: slider, parallax, fly-over, push-in, pull-back, jib, vertical parallax, outward curve
- booth trap: accept brief short-lit beats rather than restaging off the wall
- stylized bypass deleting eyeline bookkeeping: circling dolly or centered symmetrical statics

### montage_training  (2 sources)
- per exercise: wide full-body (action) + tight face (emotion)
- per exercise arc: attempt → struggle → mastery
- one recurring motif thread intercut between exercises
- big beats synced to music key moments
- unifier set: one music track, quick cuts, optional VO, minimal dialogue, repeated camera moves
- function enum drives the recipe: compress time / comedic build / character development / place-gestalt / parallel storylines / thematic juxtaposition
- fake reps rigging for take-to-take consistency

### dream_flashback  (3 sources)
- style kit (pick a consistent subset): slow-mo, diffusion, vignette, canted angles, backlit haze, non-causal cuts — with one narrative anchor for clarity
- in-camera smear via slow shutter; shoot clean + smeared if the sequence doubles as internal flashback
- transition menu: cross dissolve / bloom-to-white off a bright practical / whoosh + visual wipe / dry hard cut for late-discovered disorientation
- grade table: BW=past, cool tint 50-75% opacity=past timeline, glow=memory, cross-process=unreliable memory
- audio: swoosh on every transition, reverb on remembered lines, optional reverse-reverb pre-echo

### crowd_party  (2 sources)
- tight-pack extras — frame density beats headcount
- long lens + shallow DOF blurs background extras for reuse
- extras staged on separated depth planes for parallax
- individual-face cut-ins implying masses
- back-of-head reuse with re-blocking
- composite repeated passes of the same extras for wides
- ops checklist: storyboard mandatory, ≥2 ADs + wranglers, walkies with spares, bullhorn, welfare stations as the real schedule constraint
- sound: extras pantomime while principals record clean, walla layered in post [UNVERIFIED]

## The numbers (sourced only)

- eye_y ≈ 0.33 of frame height from top (upper-third eye-line) — 6 sources; the ONLY hard number the composition lane converges on. The 0.30-0.38 acceptance band is a derived validator default, not itself sourced.
- thirds grid at 0.333/0.667 — 3+ sources; phi grid at 0.382/0.618 — 3 sources (competing school, project-level choice, see contested).
- look room ≈ 2/3 of frame width in front of the gaze, 1/3 behind — 4 sources.
- SMPTE ST 2046-1: safe action = 93% of frame, safe title = 90% (legacy analog 90%/80%); consumer overscan historically ~5% — 3 sources; the only STANDARDS-grade numbers in the entire corpus.
- multi-ratio protect: protect_width_fraction = target_AR/source_AR; 2.39→16:9 keeps central 74.5% (12.75% sacrificial per side); 1.85→16:9 keeps 96% — 1 source (Tools for Film), formula independently verifiable.
- anamorphic: 2.0x/1.5x/1.3x squeeze → native on 16:9 sensor: format-dependent / 2.66:1 / 2.37:1; horizontal-equivalent focal = focal/squeeze (a 50mm 2x has a 25mm's horizontal FOV) — 1 source (Kotzé).
- 9:16 headroom ~20% tighter than conventional TV — 1 source (AXIS AI, conflicts with unverified IMAX claim, see contested). 9:16 UI margins: top 130-200px, bottom 334-484px organic / 450-540px ads, right 140-180px, left 60-90px on 1080x1920; conservative union ≈ 850x1160 centered — 4 vendors DISAGREEING, no official spec, re-audit flag required.
- 30-degree minimum arc change between successive setups on the same subject — 6 sources; the 20mm focal-delta alternative that legalizes the axial punch-in — 1 source (Wikipedia's '20mm/30-degree rule').
- 180-degree arc divides into 30-degree slices → 5-6 usable stations per side — 1 source (Grammar of the Shot); 7 combined camera sites per side from the triangle systems — 1 source (Arijon).
- size step at a cut: ≥2 named sizes preferred, ≥1 minimum when paired with ≥30-degree angle change — 2 sources (Murch, Thompson — both via secondary; Thompson's PDF unreadable, verify against print before DOC-final).
- ≤4 distinct camera distances per dialogue scene, grouped as 2 reciprocal pairs — 1 source (Arijon).
- external-reverse screen split: facing player 2/3 width, back player 1/3 — 1 source (Arijon).
- lens-per-size (S35): EWS 18-25 / WS 24-35 / MS 35-50 / MCU 50-75 / CU 50-100 / ECU 100+mm — 1 source (Kotzé). Portrait band 85-135mm for CUs — 3 sources (Kroll, Kotzé, Fstoppers); distortion onset below ~24mm at close distance — 2 sources; 85mm ≈ 80% of Kroll's CUs, 135mm FF-equivalent — 1 source.
- fight lens functions: 24-35mm geography / 35-50 masters / 85-135 impact / 200+ observer — 1 source (PrevisPro). Fight two-cam protocol 25mm@24fps + 75mm@40fps, swap take 2 → ≥12 angles — 1 source (Marshall). Impact-style benchmark: 42s / 31 cuts ≈ 0.74 cuts/sec (MI: Fallout bathroom) — 1 source (StudioBinder).
- Lumet claustrophobia ramp: 35→50→100mm across acts with descending camera height — 1 source (Lumet via NFS).
- handles: 3-5s pre-roll, 2-3s post-hold; consensus band 2-5s — 4 sources. Clean-frame insert hold: 1-2s static at each planned cut point — 1 source (Wikipedia camera-coverage, DOC).
- room tone: 30-60s per location, same mics, immediately after the scene — 5 sources.
- post-line hold ~2s beyond the last word before cutting — 2 sources (Matthews, Paul Rogers). Listener-coverage minimum ~10s per angle — 1 source, unbylined, UNVERIFIED.
- cutaway insurance: ≥2-3 transition options per scene change; interviews get a dedicated +30 min cutaway block — 2 sources (Matthews, VideoUniversity).
- Murch Rule of Six weights: emotion 51 / story 23 / rhythm 10 / eye-trace 7 / 2D plane 5 / 3D space 4 — 1 source (Murch, self-described 'a little facetious'; the ORDERING is the doctrine, usable directly as row-priority weights).
- planning bounds: ≥1 shot per beat lower bound; 15-25 setups/day band — 1 source (Storybirdie). Take diminishing returns after 4-6 per angle — 1 source, unbylined, UNVERIFIED (Fincher's 20+ regime is the documented exception).
- take-peak offsets: co-stars peak takes 3-5, star warms up take 8+ — 1 source (Scott Hill ACE). Intensity ladder: 3 variants per key line (hot/medium/cool or calm/assertive/vulnerable) — 2 sources (Cassidy on Russell; Matthews).
- 6-person dinner dialogue ≈ 0.8-1.0 production day even at 3 cameras — 1 source (Rudenberg). Proferes efficiency benchmark: 13 setups → 32 edited shots (~1:2.5) — 1 source. Enter-late fix: first ~30s of scene coverage droppable — 1 source (Infinite Creation). Dual-ratio frame guides cost ~15-30s per setup — 1 source (Tools for Film).
- perception calibration (peer-reviewed, n=1 study): camera movement raises scene involvement (p≤0.01) and embodiment (p<0.001) but NOT valence/arousal; handheld vs Steadicam vs dolly indistinguishable on feeling-of-moving (p=0.81) — 1 source (PMC10352452).
- EXCLUDED AS INVENTED (lane-encoding defaults, no source stated the number): per-film move quotas (~1 dolly-zoom/film, ~1-2 push-ins/scene, ~1 unmotivated move/scene), max_CU_fraction ≤0.3 per scene, coverage-debt warn-at-2/error-at-3 thresholds, phone-call ≥2-angles-per-side (forum only). The sourced content behind the quotas is only the qualitative word 'sparingly' (4 sources); keep the counters, expose the limits as unsourced defaults.