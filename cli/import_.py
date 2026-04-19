"""
Sprint 5: kos-import CLI.

Peek into another project's memory, then write the results into the
CURRENT project with source_project provenance metadata.

Usage:
    python cli/import_.py --project <here> --from <target> --query "..."
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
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
from kos_memory.ingest_pipeline import IngestPipeline  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=os.getcwd(),
                    help="Current project (writes land here)")
    ap.add_argument("--from", dest="source", required=True,
                    help="Source project name, id, or absolute path")
    ap.add_argument("--query", required=True)
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    # Resolve source
    source_entry = registry.resolve(args.source)
    source_root: Path | None = None
    if source_entry:
        source_root = Path(source_entry.root_path)
    else:
        candidate = Path(args.source)
        if candidate.exists() and (candidate / config.KOS_MEMORY_DIRNAME).exists():
            source_root = candidate

    if source_root is None:
        print(json.dumps({
            "error": "source_not_found",
            "source": args.source,
        }))
        return 1

    # Peek
    source_cache = source_root / config.KOS_MEMORY_DIRNAME
    retr = Retriever(source_cache)
    try:
        hits = retr.search(args.query, mode="peek", top_k=args.top_k)
    finally:
        retr.close()

    if not hits:
        print(json.dumps({
            "imported": 0, "source": str(source_root), "query": args.query,
            "note": "no_matches",
        }))
        return 0

    # Ingest each hit into current project with provenance
    pipe = IngestPipeline(args.project)
    imported = 0
    try:
        source_name = source_entry.display_name if source_entry else str(source_root)
        for h in hits:
            annotated = (
                f"[Imported from project: {source_name} | Query: {args.query}]\n"
                + h.text
            )
            result = pipe.ingest(
                annotated,
                file_path=None,
                session_id=f"import-{int(time.time())}",
            )
            imported += result.chunks_added
    finally:
        pipe.close()

    print(json.dumps({
        "imported": imported,
        "source": source_name,
        "query": args.query,
        "peeked": len(hits),
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
