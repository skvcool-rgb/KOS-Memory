"""
Sprint 3: kos-query CLI.

Usage:
    python cli/query.py --project <path> --query "..." [--mode deep|hook|midsession|peek]
                        [--top-k N] [--format json|pretty]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path

# Force UTF-8 on Windows
try:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
        )
    if hasattr(sys.stderr, "buffer"):
        sys.stderr = io.TextIOWrapper(
            sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True
        )
except Exception:
    pass

# Path surgery so we can run this as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kos_memory import config  # noqa: E402
from kos_memory.retrievers import Retriever  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=os.getcwd(),
                    help="Project root (or .kos-memory parent)")
    ap.add_argument("--query", required=True)
    ap.add_argument("--mode",
                    choices=["hook", "midsession", "deep", "peek"],
                    default="deep")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--format", choices=["json", "pretty"], default="json")
    args = ap.parse_args()

    cache_dir = config.project_cache_dir(args.project)
    if not cache_dir.exists():
        print(json.dumps({
            "error": "no_memory",
            "project": str(cache_dir.parent),
            "results": [],
        }))
        return 0

    retr = Retriever(cache_dir)
    try:
        hits = retr.search(args.query, mode=args.mode, top_k=args.top_k)
    finally:
        retr.close()

    if args.format == "json":
        print(json.dumps({
            "query": args.query,
            "mode": args.mode,
            "project": str(cache_dir.parent),
            "count": len(hits),
            "results": [h.to_dict() for h in hits],
        }, ensure_ascii=False))
    else:
        print(f"Query: {args.query}")
        print(f"Mode: {args.mode}  |  Results: {len(hits)}")
        for i, h in enumerate(hits):
            print(f"\n[{i + 1}] score={h.score:.4f}  chunk_id={h.chunk_id[:8]}...")
            print(f"    retrievers: {h.retrievers}")
            print(f"    text: {h.text[:200]}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
