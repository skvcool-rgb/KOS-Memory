# KOS-Memory

**Persistent, isolated, hybrid-retrieval memory layer for Claude Code and similar agentic LLM workflows.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Status: v3.0 Beta](https://img.shields.io/badge/status-v3.0%20beta-orange.svg)](#)

---

## What it is

A per-project memory backend that runs **as a backup layer** behind your agent's
native context (not as a replacement). Every project folder becomes its own
isolated brain. No cross-contamination, no global graph, no cloud dependency.

Retrieval fuses **three** signals via Reciprocal Rank Fusion:

1. **BM25** (lexical, exact terms)
2. **Dense SBERT** (semantic paraphrase)
3. **Graph spreading-activation** (relational, multi-hop, learns with use)

Optional cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`) for precision@1
on user-invoked deep searches.

## Why it's different

| Concern | Most memory tools | kos-memory |
|---------|-----------|-----------|
| Cross-project contamination | Silent — shared vector DB | **Impossible** — per-project filesystem |
| Memory becomes primary context | Floods context window | **Backup only** — prints ≤50-token availability marker |
| Setup | Run a vector DB, configure auth, API keys | **Zero setup** per project — `.kos-memory/` auto-created on first ingest |
| Retrieval quality | BM25 OR Dense | **Both + Graph activation**, fused via RRF |
| Crash safety | "Usually fine" | **WAL + atomic file writes + idempotent replay** |
| Cross-project access | Global search or nothing | **User-consented bridges** (peek / import with provenance) |
| ML dependency | Usually cloud API | **One local stateless daemon** shared across all projects |

## Architecture in 6 lines

```
           ┌──────────────────────────────────────────────────┐
           │ kos-ml-service (one global daemon :8999)          │
           │ SBERT + cross-encoder, stateless, ~700 MB RAM     │
           └───────────────────┬──────────────────────────────┘
                               │ HTTP (localhost)
       ┌──────────────┐  ┌─────┴─────┐  ┌──────────────┐
       │ CLI: query   │  │ ingest    │  │ peek / import│ ← spawned on demand
       └──────┬───────┘  └─────┬─────┘  └──────┬───────┘
              │                 │               │
              └──────────┬──────┴───────────────┘
                         ▼ filesystem only
    <project>/.kos-memory/  ← chunks.db · bm25.pkl · vectors.faiss · kos_brain.kos · WAL
```

One ML daemon, many per-project brains. Inspired by how LSPs, Docker, and
GitHub Copilot decouple global compute from local state.

## Key properties

- **Per-project isolation** — `<project>/.kos-memory/` is the project's entire memory. Copy the folder, back up the folder, delete the folder. Done.
- **Backup, not primary** — Your agent sees MEMORY.md / CLAUDE.md as usual; kos-memory only prints a 1-line availability marker and is queried on demand.
- **3-way RRF retrieval** — BM25 + dense embeddings + biological spreading-activation graph, fused with reciprocal-rank fusion (k=60).
- **Optional L2 reranking** — Cross-encoder on top-15 candidates; skipped when L1 confidence is already high. ~2× precision@1 when enabled.
- **Crash-safe by design** — Write-ahead log, atomic file replacements, idempotent replay, content-hash cache. Pull the power, restart, everything still works.
- **User-gated cross-project bridges** — `kos-peek` is read-only, `kos-import` writes with source_project provenance. Never ambient.
- **Dynamic myelination graph** — The graph retriever strengthens edges between co-occurring concepts on every ingest. Retrieval quality grows with use.

## Install (5 minutes)

```bash
git clone https://github.com/skvcool-rgb/KOS-Memory.git
cd KOS-Memory

# Dependencies
pip install fastapi uvicorn sentence-transformers faiss-cpu numpy

# Download ML models (one-time, ~400 MB total)
python -c "
from sentence_transformers import SentenceTransformer, CrossEncoder
SentenceTransformer('all-MiniLM-L6-v2')
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
"

# Run tests
python tests/test_chunker.py
python tests/test_index_manager.py
# ... etc — should be 83/83 passing

# Start the ML daemon
python -m uvicorn kos_memory.ml_service:app --host 127.0.0.1 --port 8999
```

## Quickstart

```bash
# 1. Ingest something
echo "Shipped v0.7.0 on April 19. Engine runs in us-east1." | \
  python cli/ingest.py --project /path/to/my-app --file README.md

# 2. Query it
python cli/query.py --project /path/to/my-app \
  --query "what region?" --mode midsession --format pretty

# 3. Peek from another project (read-only)
python cli/peek.py --target my-app --query "what region?"

# 4. Import a fact into current project (with provenance)
python cli/import_.py --project /path/to/current \
  --from my-app --query "what region?"
```

## Claude Code integration (backup mode)

Copy the hooks:

```bash
mkdir -p ~/.claude/hooks
cp hooks/kos-memory-start.sh hooks/kos-memory-stop.sh ~/.claude/hooks/
```

Merge into `~/.claude/settings.json`:

```json
{
  "hooks": {
    "SessionStart": [
      {"hooks": [{"type": "command",
        "command": "bash ~/.claude/hooks/kos-memory-start.sh",
        "timeout": 3}]}
    ],
    "Stop": [
      {"hooks": [{"type": "command",
        "command": "bash ~/.claude/hooks/kos-memory-stop.sh",
        "timeout": 10}]}
    ]
  }
}
```

On every session start, kos-memory prints a one-line availability marker. Claude's
native context stays primary; kos-memory is only consulted when needed.

## Benchmarks

Measured on the built-in 15-query scaffold benchmark with SBERT + cross-encoder + adaptive L2 gating:

| Metric | Value |
|--------|-------|
| Recall@50 | 0.867 |
| nDCG@5 | 0.722 |
| P@1 | 0.667 |
| Latency P50 (deep mode) | 3.9 s (CPU) |
| Latency P95 (deep mode) | 5.6 s (CPU) |
| Latency P95 (midsession) | 0.2 s |
| Hook latency | <50 ms (SQLite read only) |

Recall@3 on fact-recall queries: **100%** (10/10 on reference corpus).

Run the benchmark yourself:

```bash
python benchmark/run.py --project /path/to/your/project --mode deep
```

## Roadmap

- [ ] `pip install kos-memory` (currently git-clone only)
- [ ] ONNX-quantized cross-encoder (~3× latency improvement)
- [ ] HNSW index swap at >100k chunks
- [ ] Temporal sharding (220 MB brain cap with archival)
- [ ] MCP tool wrapper (alongside hook-based integration)
- [ ] Contextual summary via Claude Haiku (currently uses fallback)

## License

MIT — see `LICENSE`.

## Credits

Inspired by:
- [Anthropic Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) — contextual chunking pattern
- [Microsoft GraphRAG](https://github.com/microsoft/graphrag) — graph-augmented retrieval
- [Lovable](https://lovable.dev) — user-consented cross-project reference model
- Language Servers / Docker / GitHub Copilot — stateless compute + local state pattern

Graph retriever built on a spreading-activation kernel originally written for a
neurosymbolic reasoning project.
