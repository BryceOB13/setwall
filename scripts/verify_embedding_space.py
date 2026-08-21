"""Prove that image and text embeddings really share one vector space.

The entire retrieval design rests on one property: a scene description must be
cosine-comparable to image vectors from the same model. Provider documentation
says so; this script checks it against real board images and real queries.

It is deliberately not a unit test. It spends money and needs a live key, so it
runs on demand rather than in CI:

    uv run python scripts/verify_embedding_space.py

Add ``--model <key>`` to check a different registered embedder before switching
to it — worth doing, because a provider whose spaces are not truly joint will
return confidently wrong pictures rather than an error.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from setwall.__main__ import _load_env_file
from setwall.embedding import (
    CohereEmbedder,
    get_embedder_registry,
)
from setwall.generation.transport import ImageRef

# Each probe is a query plus the substring of the pin title that should win.
PROBES: list[tuple[str, str]] = [
    ("warm 1970s living room with orange leather furniture", "70s Interior"),
    ("fresh produce at a market", "grocery store"),
    ("a wedding beside water", "bride and groom"),
    ("a figure walking away through sunlit trees", "walking through the woods"),
]


def load_pins(db_path: str, limit: int = 8) -> list[dict]:
    """Pick cached pins whose titles let us predict the right answer."""
    db = sqlite3.connect(db_path)
    db.row_factory = sqlite3.Row
    out: list[dict] = []
    for _, tag in PROBES:
        row = db.execute(
            "SELECT title, local_image_path FROM pins "
            "WHERE title LIKE ? AND local_image_path IS NOT NULL LIMIT 1",
            (f"%{tag}%",),
        ).fetchone()
        if not row:
            continue
        path = row["local_image_path"]
        if path and os.path.exists(path) and os.path.getsize(path) > 0:
            out.append({"tag": tag, "title": row["title"], "path": path})
    return out[:limit]


async def run(model_key: str) -> int:
    """Embed the pins, run each probe, and report. Returns a process exit code."""
    _load_env_file()
    profile = get_embedder_registry(reload=True).get(model_key)
    profile.require_shared_space()

    if profile.provider != "cohere":
        print(f"No adapter wired for provider {profile.provider!r} yet.")
        return 2

    pins = load_pins(os.environ.get("DATABASE_PATH", "./data/setwall.sqlite"))
    if len(pins) < 2:
        print("Need at least two cached pins matching the probes. Scrape a board first.")
        return 2

    embedder = CohereEmbedder(profile)
    refs = [ImageRef(local_path=p["path"], mime="image/jpeg", origin=p["tag"]) for p in pins]
    print(f"Embedding {len(refs)} images via {profile.key} ...")
    images = await embedder.embed_images(refs)

    unit = np.allclose(np.linalg.norm(images, axis=1), 1.0, atol=1e-3)
    print(f"  {images.shape}, unit-normalized: {unit}\n")

    tags = [p["tag"] for p in pins]
    width = max(len(t) for t in tags)
    passed = 0
    margins: list[float] = []

    for query, expected in PROBES:
        if expected not in tags:
            continue
        qv = await embedder.embed_text(query)
        sims = images @ qv
        order = np.argsort(-sims)
        winner = tags[order[0]]
        margin = float(sims[order[0]] - sims[order[1]]) if len(order) > 1 else float("inf")
        margins.append(margin)
        ok = winner == expected
        passed += ok

        print(f'"{query}"')
        for rank, i in enumerate(order):
            print(f"    {sims[i]:+.4f}  {tags[i]:{width}s}{'   <-- top' if rank == 0 else ''}")
        print(f"    want {expected!r}: {'PASS' if ok else 'FAIL'}  (margin {margin:+.4f})\n")

    total = sum(1 for _, e in PROBES if e in tags)
    print("=" * 64)
    print(f"{passed}/{total} probes retrieved the expected image")
    if margins:
        median = sorted(margins)[len(margins) // 2]
        print(f"margin over runner-up: min {min(margins):+.4f}, median {median:+.4f}")
    if passed == total:
        print(f"\nShared image-text space CONFIRMED for {profile.key}.")
        return 0
    print(
        f"\n{profile.key} did NOT retrieve reliably. Before blaming the model, check the "
        f"probe labels by looking at the images — an unexpected winner is often a better "
        f"match than the one you assumed."
    )
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="cohere/embed-v4", help="registered embedder key")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run(args.model)))


if __name__ == "__main__":
    main()
