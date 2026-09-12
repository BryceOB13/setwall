"""Offline retrieval evaluation over saved embeddings; no provider calls.

Run ``python -m setwall.benchmark corpus.npz --output results.json``.
See docs/BENCHMARKING.md for the archive format and interpretation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from .selection.ranking import select_references


def evaluate(path: Path, *, k: int = 6, repeats: int = 5) -> dict[str, Any]:
    """Compare relevance-only and diversified selection on identical queries.

    Judgments are optional human relevance grades, never embedding scores.
    Missing labels yield null quality metrics, not an inferred verdict.
    """
    if k < 1 or repeats < 1:
        raise ValueError("k and repeats must be positive")
    with np.load(path, allow_pickle=False) as archive:
        vectors = np.asarray(archive["vectors"], dtype=np.float32)
        queries = np.asarray(archive["queries"], dtype=np.float32)
        raw_hashes = archive["hashes"]
        if raw_hashes.ndim != 1 or raw_hashes.dtype.kind != "U":
            raise ValueError("hashes must be a one-dimensional Unicode array")
        hashes = raw_hashes.tolist()
        judgments = (
            np.asarray(archive["judgments"], dtype=float) if "judgments" in archive else None
        )
    if vectors.ndim != 2 or queries.ndim != 2 or vectors.shape[1] != queries.shape[1]:
        raise ValueError("vectors and queries must be matrices with the same dimensions")
    if not len(vectors) or not len(queries) or vectors.shape[1] == 0:
        raise ValueError("vectors and queries must not be empty")
    if len(hashes) != len(vectors) or len(set(hashes)) != len(hashes) or not all(hashes):
        raise ValueError("hashes must be nonempty, unique and aligned with vectors")
    for name, matrix in (("vectors", vectors), ("queries", queries)):
        if not np.isfinite(matrix).all():
            raise ValueError(f"{name} contains non-finite values")
        if not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-4):
            raise ValueError(f"{name} must contain unit-normalized embeddings")
    if judgments is not None and (
        judgments.shape != (len(queries), len(vectors))
        or not np.isfinite(judgments).all()
        or np.any(judgments < 0)
        or np.any(judgments > 3)
    ):
        raise ValueError("judgments must have shape (queries, vectors), with grades in [0, 3]")

    index = {value: i for i, value in enumerate(hashes)}
    arms: dict[str, Any] = {}
    for name, diversity in (("relevance_only", 1.0), ("setwall_mmr", 0.7)):
        rows = []
        durations = []
        for q, query in enumerate(queries):
            # Warm each query before timing. Report only ranking, not embedding/IO.
            selection = select_references(query, vectors, hashes, k=k, diversity=diversity)
            for _ in range(repeats):
                start = perf_counter()
                selection = select_references(query, vectors, hashes, k=k, diversity=diversity)
                durations.append((perf_counter() - start) * 1000)
            selected = [index[h] for h in selection.hashes]
            precision = ndcg = None
            if judgments is not None:
                grades = judgments[q, selected]
                precision = float(np.mean(grades > 0))
                discounts = np.log2(np.arange(len(selected)) + 2)
                ideal = np.sort(judgments[q])[::-1][: len(selected)]
                idcg = float(np.sum(np.expm1(ideal * np.log(2)) / discounts))
                if idcg > 0:
                    ndcg = float(np.sum(np.expm1(grades * np.log(2)) / discounts) / idcg)
            rows.append(
                {
                    "query_index": q,
                    "ordered_hashes": selection.hashes,
                    "precision_at_k": precision,
                    "ndcg_at_k": ndcg,
                }
            )
        arms[name] = {
            "latency_ms": {
                "median": float(np.median(durations)),
                "p95": float(np.percentile(durations, 95)),
                "samples": len(durations),
            },
            "queries": rows,
        }
    return {
        "schema_version": 1,
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "references": len(vectors),
        "queries": len(queries),
        "dimensions": vectors.shape[1],
        "requested_k": k,
        "actual_k": min(k, len(vectors)),
        "has_human_judgments": judgments is not None,
        "arms": arms,
        "scope": "Offline retrieval only; no rendering, costs, or output-fidelity verdict.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    try:
        result = evaluate(args.corpus, k=args.k, repeats=args.repeats)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
