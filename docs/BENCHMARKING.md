# Measuring reference selection

The protocol in [BENCHMARK_2026-09.md](BENCHMARK_2026-09.md)
proposes a multi-product generation experiment. Start with a smaller question:
does diversified selection beat a relevance-only list on your own shot briefs?
The offline harness implements that comparison without provider calls.

## Run

From an installed checkout:

```bash
python -m setwall.benchmark corpus.npz --k 6 --repeats 5 --output results.json
```

The `.npz` archive contains:

| Array | Shape | Meaning |
|---|---|---|
| `vectors` | N × D | Unit-normalized reference embeddings |
| `queries` | Q × D | Unit-normalized scene embeddings from the same model and space |
| `hashes` | N | Unique image identifiers, NumPy Unicode strings, aligned with `vectors` |
| `judgments` (optional) | Q × N | Human relevance grades from 0 (irrelevant) to 3 (strong match) |

Use `numpy.savez` to write the archive. Object arrays and pickle are not accepted.
Keep a companion manifest with the embedding model/version, source-board IDs,
exact scene files, and who supplied the grades. Array dimensions alone cannot
prove two embedding sets share a model. Do not mix embedding models.

Have raters grade references without seeing either algorithm's selections.
Use a complete grade matrix for each query; do not encode unjudged images as
irrelevant. Fractional grades can represent the mean of several raters. A grade
above zero counts as relevant for precision; nDCG uses the full grade.

The report includes ordered IDs for both arms, precision and nDCG at K, warm
ranking latency (median/p95), runtime versions, and the SHA-256 of the archive.
K is capped at the number of available images and both values are recorded.
A query with no relevant images has null nDCG. With no human labels, all quality
metrics are null. Model selection, embedding requests, database loading, and
network time are outside the timer. Repetitions measure timing, not independent
quality trials. Synthetic queries and image-as-query probes test the machinery;
they are not evidence about scene selection.

## Complete the generation experiment next

1. Freeze two boards (people and places), scene text files, and human picks.
2. Compare Setwall, a relevance-only baseline, and a human-selected control
   on the **same model, duration, aspect ratio, reference count, and seeds**.
   Record actual inputs and any substitutions or fallbacks.
3. Generate three seeds per condition. Repeat with the reference order reversed.
   Provider seeds do not necessarily have comparable meaning across vendors.
4. Record every attempted render, refusal, fallback, billed cost, elapsed time,
   accepted/rejected result, and human rating. Include failed attempts in cost
   per accepted clip. When none are accepted, report that explicitly.
5. Extract output keyframes for reference similarity, and have humans judge
   scene fit and consistency blind to the arm. Similarity alone is not quality.
6. Try the broader products as a separate workflow comparison. Keep their
   model differences visible instead of attributing every difference to selection.

This harness does not submit renders, manage paid accounts, or claim to have
completed the generation experiment. Keep experimental records separate from
production propensity logs: benchmark traffic is not real user feedback.

## Reproduce the optimization comparison

```bash
PYTHONPATH=src python scripts/compare_ranking.py --baseline <revision> --output timing.json
```

`<revision>` is any commit whose `selection/ranking.py` you want to compare
against the working tree. This runs 15 alternating before/after samples at 2,000 and 100,000 references,
with K=6 and K=30, 1,536 dimensions, and a fixed random seed. It verifies the
ordered picks match before timing. The largest matrix needs about 600 MB;
creating it temporarily uses more memory. Results depend on hardware, NumPy,
BLAS, and background load. No performance threshold is imposed on CI.

### Recorded run, 2026-09-08

The comparison above, run once for the change that made MMR incremental.
Synthetic normalized vectors, 1,536 dimensions, fixed seed 20260908, 15
alternating before/after samples on one development machine. These measure
ranking only. They are not generation-quality or end-to-end service
benchmarks.

| References | Selected | Before, median | After, median | Ratio |
|---|---:|---:|---:|---:|
| 2,000 | 6 | 0.678 ms | 0.339 ms | 2.00× |
| 100,000 | 6 | 23.051 ms | 22.817 ms | 1.01× |
| 2,000 | 30 | 14.837 ms | 1.525 ms | 9.73× |
| 100,000 | 30 | 36.116 ms | 23.101 ms | 1.56× |

The ordered selections matched in all four cases. The harness also ran on
249 saved reference embeddings, using 12 image embeddings as queries. That
is a real-data latency smoke test, not a scene-relevance evaluation; it has
no human labels and therefore no quality result.
