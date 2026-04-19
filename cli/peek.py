"""
Sprint 5: kos-peek CLI.

Read-only query into another project's memory. No writes anywhere.

Usage:
    python cli/peek.py --target <name_or_path> --query "..."
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

try:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
        )
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kos_memory import config, registry  # noqa: E402
from kos_memory.retrievers import Retriever  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True,
                    help="Target project name, id, or absolute path")
    ap.add_argument("--query", required=True)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--format", choices=["json", "pretty"], default="json")
    args = ap.parse_args()

    # Resolve target
    target_root: Path | None = None
    entry = registry.resolve(args.target)
    if entry:
        target_root = Path(entry.root_path)
    else:
        # Try as a direct path
        candidate = Path(args.target)
        if candidate.exists() and (candidate / config.KOS_MEMORY_DIRNAME).exists():
            target_root = candidate

    if target_root is None:
        print(json.dumps({
            "error": "project_not_found",
            "target": args.target,
            "known_projects": [
                {"id": p.id, "display_name": p.display_name}
                for p in registry.list_projects()
            ],
        }))
        return 1

    cache_dir = target_root / config.KOS_MEMORY_DIRNAME
    if not cache_dir.exists():
        print(json.dumps({
            "error": "no_memory_at_target",
            "target_root": str(target_root),
        }))
        return 1

    retr = Retriever(cache_dir)
    try:
        hits = retr.search(args.query, mode="peek", top_k=args.top_k)
    finally:
        retr.close()

    if args.format == "json":
        print(json.dumps({
            "query": args.query,
            "target_project": entry.display_name if entry else str(target_root),
            "count": len(hits),
            "results": [h.to_dict() for h in hits],
            "note": "read_only_peek_no_writes",
        }, ensure_ascii=False))
    else:
        print(f"PEEK into {entry.display_name if entry else target_root}")
        print(f"Query: {args.query}  |  Results: {len(hits)}")
        for i, h in enumerate(hits):
            print(f"\n[{i+1}] score={h.score:.4f}")
            print(f"    {h.text[:250]}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
