#!/usr/bin/env bash
# Stop hook — ingest session summary into current project's memory.
# Uses async WAL pattern: append to log, return fast; indexing catches up later.
#
# NOT installed automatically.

set +e
PROJECT="${CLAUDE_PROJECT_DIR:-$PWD}"
TRANSCRIPT="${CLAUDE_TRANSCRIPT_PATH:-}"
SESSION_ID="${CLAUDE_SESSION_ID:-$(date +%s)}"
KOS_MEMORY_ROOT="${KOS_MEMORY_ROOT:-/path/to/kos-memory}"

# Fallback transcript discovery
if [ -z "$TRANSCRIPT" ] || [ ! -f "$TRANSCRIPT" ]; then
  TRANSCRIPT=$(ls -t "$HOME/.claude/projects"/*/*.jsonl 2>/dev/null | head -1)
fi

if [ -z "$TRANSCRIPT" ] || [ ! -f "$TRANSCRIPT" ]; then
  exit 0
fi

# Extract last 6KB of transcript as session payload
SUMMARY=$(tail -c 6000 "$TRANSCRIPT" 2>/dev/null | tr -d '\r' | head -c 4000)
if [ -z "$SUMMARY" ]; then
  exit 0
fi

# Ingest (stdin) — ingest pipeline is async-WAL so this returns fast
echo "$SUMMARY" | python "$KOS_MEMORY_ROOT/cli/ingest.py" \
  --project "$PROJECT" \
  --session-id "$SESSION_ID" \
  >/dev/null 2>&1

exit 0
