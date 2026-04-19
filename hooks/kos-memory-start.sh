#!/usr/bin/env bash
# SessionStart hook — BACKUP mode.
#
# Does NOT inject chunk content. Instead prints a one-line availability marker:
#   "kos-memory: <N> chunks for this project (last activity: <timestamp>)"
#
# Claude's native context (MEMORY.md, session summaries) remains the PRIMARY
# source. When Claude encounters a question it cannot answer from primary
# context, it can fall back to kos-memory via:
#
#     python cli/query.py --project <dir> --query "..." --mode midsession
#
# Fails silently (2s timeout) if the daemon is down — never blocks session start.

set +e
PROJECT="${CLAUDE_PROJECT_DIR:-$PWD}"
KOS_MEMORY_ROOT="${KOS_MEMORY_ROOT:-/path/to/kos-memory}"

# Is kos-memory set up for THIS project?
KOS_DIR="$PROJECT/.kos-memory"
if [ ! -d "$KOS_DIR" ]; then
  exit 0  # silent — project has no kos-memory yet
fi

# Fast metadata lookup (no retrieval, no ML calls)
python -c "
import sqlite3, os, sys, json, time
from pathlib import Path

kos = Path(r'$KOS_DIR')
db = kos / 'chunks.db'
if not db.exists():
    sys.exit(0)

try:
    conn = sqlite3.connect(str(db), timeout=1.0)
    cur = conn.execute('SELECT COUNT(*), MAX(created_at) FROM chunks')
    n, last = cur.fetchone()
    conn.close()
except Exception:
    sys.exit(0)

if not n or n == 0:
    sys.exit(0)

# Compact one-line marker Claude can reference
print(f'[kos-memory] BACKUP available: {n} chunks for this project (last ingest: {last or \"never\"}). Fallback with: python $KOS_MEMORY_ROOT_FS/cli/query.py --project \"$PROJECT_FS\" --query \"<question>\" --mode midsession'.replace('$KOS_MEMORY_ROOT_FS', r'$KOS_MEMORY_ROOT').replace('\$PROJECT_FS', r'$PROJECT'))
" 2>/dev/null

exit 0
