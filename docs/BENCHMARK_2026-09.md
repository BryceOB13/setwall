# Benchmark protocol, 2026-09-08: reference board to generation

A protocol for comparing ways of taking a reference board to a generated
clip. It has not been run, so this document reports no results.
[BENCHMARKING.md](BENCHMARKING.md) covers the offline harness that exists.

## Protocol

Inputs: two real boards (one place board, one people board) and
one fixed 30-word scene per board, passed as file paths, never retyped.

Arms (five) plus a control:

| Arm | Path |
|---|---|
| Setwall | `select_references` → fal Seedance 2.5 / Vidu Q2 |
| Higgsfield MCP | Cinema Studio 4.0 with the same images uploaded by hand |
| Flora MCP | the board as a folder, Flora's routing |
| Magnific Spaces | node canvas, same model where offered |
| Krea 2 | moodboard → Seedance |
| Control | Runway API with hand-picked references, same model, to separate selection from model quality |

Measure per arm, n=3 seeds, facts not verdicts:

1. Board fidelity: Cohere similarity of output keyframes (`video.extract_keyframes`) to the selected references and to the whole board.
2. Selection agreement: Jaccard against a blind three-rater pick of the best six references.
3. Order sensitivity: the same set reversed, delta in (1).
4. How often a provider declines a request, and how often the fallback chain then completes it.
5. Dollars per accepted clip at list price (`costs.py`).
6. Wall-clock to first clip.
7. Prompt round-trips to acceptance.
8. Whether the ordered references and the cut reach Resolve without manual steps.

Judging: the three-judge majority in `curation.py` plus two humans. Log to
`propensity` (facts only). Run cost is bounded by each product's credits;
the Setwall arm costs embeddings plus renders on the operator's keys.
