"""Compare ranking latency with a Git revision on reproducible synthetic inputs.

Example: python scripts/compare_ranking.py --baseline <revision> --output timing.json
The baseline is Python code from the repository; use a trusted revision.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import types
from pathlib import Path
from time import perf_counter

import numpy as np

from setwall.selection import ranking


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{args.baseline}^{{commit}}"],
        text=True,
    ).strip()
    source = subprocess.check_output(
        ["git", "show", f"{revision}:src/setwall/selection/ranking.py"], text=True,
    )
    baseline = types.ModuleType("baseline_ranking")
    sys.modules[baseline.__name__] = baseline
    exec(compile(source, "baseline_ranking.py", "exec"), baseline.__dict__)
    rng = np.random.default_rng(20260908)
    rows = []
    for n, k in ((2000, 6), (100000, 6), (2000, 30), (100000, 30)):
        vectors = rng.normal(size=(n, 1536)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        query = rng.normal(size=1536).astype(np.float32)
        query /= np.linalg.norm(query)
        hashes = [str(i) for i in range(n)]
        modules = {"before": baseline, "after": ranking}
        selections = [m.select_references(query, vectors, hashes, k=k) for m in modules.values()]
        if selections[0].hashes != selections[1].hashes:
            raise RuntimeError(f"Selection changed for N={n}, K={k}")
        samples: dict[str, list[float]] = {name: [] for name in modules}
        for repeat in range(args.repeats):
            for name in (list(modules) if repeat % 2 else list(reversed(modules))):
                start = perf_counter()
                modules[name].select_references(query, vectors, hashes, k=k)
                samples[name].append((perf_counter() - start) * 1000)
        medians = {name: float(np.median(times)) for name, times in samples.items()}
        rows.append({"references": n, "k": k, "dimensions": 1536, "median_ms": medians,
                     "speedup": medians["before"] / medians["after"],
                     "same_ordered_selection": True})
    report = {
        "kind": "Synthetic ranking latency only; no scene-quality inference",
        "baseline_sha": revision, "seed": 20260908, "repeats": args.repeats,
        "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
