"""
Sprint 4: kos-ingest CLI.

Reads text from stdin or --text-file, invokes ingest pipeline.
Optional JSONL bulk mode for importing session archives.

Usage:
    echo "some text" | python cli/ingest.py --project . --file my.py
    python cli/ingest.py --project . --from-jsonl archive.jsonl
"""
from __future__ import annotations

import argparse
import io
import json
import os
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

from kos_memory.ingest_pipeline import IngestPipeline  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=os.getcwd())
    ap.add_argument("--file", default=None,
                    help="Source file path (used as metadata + summary input)")
    ap.add_argument("--session-id", default=None)
    ap.add_argument("--text-file", default=None,
                    help="Read content from file instead of stdin")
    ap.add_argument("--from-jsonl", default=None,
                    help="Bulk import from JSONL (each line: {text, file_path?, session_id?})")
    ap.add_argument("--kind", default=None, help="Override kind (prose/code)")
    args = ap.parse_args()

    pipe = IngestPipeline(args.project)

    try:
        if args.from_jsonl:
            # Bulk mode
            total_added = 0
            total_removed = 0
            failed = 0
            with Path(args.from_jsonl).open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        text = rec.get("text")
                        if not text:
                            continue
                        result = pipe.ingest(
                            text,
                            file_path=rec.get("file_path"),
                            session_id=rec.get("session_id"),
                        )
                        total_added += result.chunks_added
                        total_removed += result.chunks_removed
                    except Exception as e:
                        failed += 1
                        print(f"  [ERR] {e}", file=sys.stderr)
            print(json.dumps({
                "mode": "bulk",
                "source": args.from_jsonl,
                "chunks_added": total_added,
                "chunks_removed": total_removed,
                "failed": failed,
            }))
        else:
            # Single payload mode
            if args.text_file:
                text = Path(args.text_file).read_text(
                    encoding="utf-8", errors="replace"
                )
            else:
                text = sys.stdin.read()
            if not text.strip():
                print(json.dumps({"error": "empty_input"}))
                return 1

            result = pipe.ingest(
                text, file_path=args.file, session_id=args.session_id,
                kind_hint=args.kind,
            )
            print(json.dumps(result.to_dict()))

    finally:
        pipe.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
