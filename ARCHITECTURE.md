# kos-memory — Final Architecture

**Status:** Locked. Ready for implementation.
**Version:** 3.0 (post-review)
**Last updated:** 2026-04-18
**Author:** Suraj (product) + Claude (co-architect)

---

## 0. One-paragraph summary

A state-of-the-art personal memory system for Claude Code. Per-project isolated brains on the filesystem, one global stateless ML compute daemon, CLI-spawned read/write tools, user-consented cross-project bridging, 3-way RRF retrieval (BM25 + Dense + Graph) with cross-encoder reranking, and contextual chunking via Anthropic API. Targets Recall@50 ≥ 90%, nDCG@5 ≥ 80%, P@1 ≥ 70% on a 50-query benchmark. Hook latency <200ms, mid-session queries <500ms, deep search <2s.

---

## 1. Design principles

1. **Isolation by default, bridges by consent.** Each project owns its memory. Cross-project access only when the user explicitly invokes a peek or import tool.
2. **Global compute, local state.** ML model weights are shared across projects (one warm daemon); indexes and brains are per-project filesystem artifacts.
3. **Benchmark-first.** Quality is measured mathematically on a labeled query set before any claim of correctness.
4. **Crash-safe from day one.** Write-ahead log, atomic file replacements, idempotent replay. Retrofitting durability is painful.
5. **Async ingest.** Stop hooks return immediately after appending to the WAL. Index rebuilds happen in background.
6. **Graceful degradation.** Any single component (ML daemon, graph retriever, Anthropic API) can fail without taking down the system.

---

## 2. System architecture

```
┌──────────────────────────────────────────────────────────────┐
│ GLOBAL                                                        │
│                                                               │
│  kos-ml-service (always-on, port 8999)                       │
│    ├─ SBERT all-MiniLM-L6-v2     (~90 MB RAM, warm)          │
│    ├─ Cross-Encoder ms-marco-MiniLM-L-6-v2  (~90 MB, warm)  │
│    ├─ POST /encode    → embeddings                           │
│    ├─ POST /rerank    → query+chunk relevance scores         │
│    └─ GET  /health    → warm/ready status                    │
│                                                               │
│  ~/.kos-memory/registry.json                                 │
│    └─ project_id → {display_name, root_path, last_active}    │
└──────────────────────────────────────────────────────────────┘
                             ▲ HTTP (localhost only, no auth)
                             │
┌────────────────────────────┴─────────────────────────────────┐
│ PER-INVOCATION (CLI tools, spawned on demand)                 │
│                                                               │
│  kos-query     → read path (3-way RRF + optional L2 rerank)  │
│  kos-ingest    → write path (async, WAL, background index)   │
│  kos-peek      → cross-project read-only                     │
│  kos-import    → cross-project read-then-write-to-current    │
│  kos-rebuild   → disaster recovery + periodic index refresh  │
│  kos-benchmark → run labeled queries, report metrics         │
└────────────────────────────┬─────────────────────────────────┘
                             │ filesystem
                             ▼
┌──────────────────────────────────────────────────────────────┐
│ PER-PROJECT                                                   │
│                                                               │
│  <project>/.kos-memory/                                      │
│    ├─ chunks.db          SQLite, chunks + embeddings (BLOB)   │
│    ├─ bm25.pkl           bm25s sparse index                   │
│    ├─ vectors.faiss      FAISS IndexIDMap(IndexFlatIP)        │
│    ├─ kos_brain.kos      Rust arena (spreading activation)    │
│    ├─ kos_brain.kos.meta Python pickle (lexicon)              │
│    ├─ summaries.json     content-hashed file summary cache    │
│    ├─ ingest_log.jsonl   write-ahead log (durability)         │
│    ├─ sessions.jsonl     structured episode records           │
│    ├─ embedding_cache.db SQLite, text_sha256 → vector         │
│    ├─ benchmark.jsonl    labeled query → expected chunk set   │
│    ├─ schema_version     "1" — bumped on migration            │
│    ├─ port               PID + port (lock file, if daemon)    │
│    └─ .backup/<ts>/      hourly snapshots (7-day retention)   │
└──────────────────────────────────────────────────────────────┘
```

---

## 3. The retrieval pipeline

### 3.1 Two-stage design

```
Query
 │
 ├─► L1: Hybrid fusion (high recall, top 50)
 │    ├─ BM25          (5 ms)
 │    ├─ Dense/SBERT   (15 ms)       ──► parallel via asyncio.gather
 │    └─ Graph activ.  (≤150 ms)
 │         ↓
 │    RRF fusion (k=60), confidence gate on graph
 │
 └─► L2: Cross-encoder reranking (high precision, top 5)
      └─ ms-marco-MiniLM-L-6-v2 over 50 candidates (~1 s)
          ↓
      Final ranked list
```

### 3.2 RRF fusion formula

```python
RRF_score(chunk_id) = Σᵢ  1 / (K + rankᵢ(chunk_id))
```

- `K = 60` (industry default, parameter-free)
- `rankᵢ` = 0-indexed position in retriever *i*'s top-50
- Missing chunks get rank = ∞ → score contribution = 0

### 3.3 Graph confidence gate

```python
if graph_results and graph_results[0].score >= 0.4:
    include_in_fusion()
else:
    skip_graph_this_query()
```

Threshold `0.4` is the **starting value**. Must be calibrated on labeled data (Sprint 8) by finding the F1-optimal point that separates "graph helped" from "graph hurt."

### 3.4 Path-aware latency budgets

| Path | Budget | L1 | L2 | Top-K |
|------|--------|----|----|-------|
| SessionStart hook | <200 ms | BM25 + Dense | ❌ skip | 3 |
| Mid-session implicit | <500 ms | BM25 + Dense + gated Graph | ❌ skip | 10 |
| User-invoked deep search | <2 s | 3-way RRF | ✅ cross-encoder | 3 |
| Cross-project PEEK | <1 s | 3-way RRF on target | ❌ skip | 5 |

Four code paths, one shared retrieval stack. Each path calls with different flags.

---

## 4. Contextual ingestion

### 4.1 Why it matters

Raw chunks like `def handle(req): return req * 2` are invisible to both BM25 (no meaningful terms) and Dense (embedding of abstract syntax is noise). Prepending context makes them findable.

### 4.2 Tiered strategy

| Tier | Source | Cost | Coverage boost |
|------|--------|------|---------------|
| T1 — metadata | filename, date, session_id, project | Free | ~10% |
| T2 — file summary | Claude Haiku API (1 call per file, cached) | ~$0.001/file | ~20% |
| T3 — query-answer pair | every successful retrieval re-ingested | Free | ~5%, compounds with use |

Combined lift matches Anthropic Contextual Retrieval paper (35% improvement).

### 4.3 Chunk format after contextualization

```
[File: backend/auth.py | Summary: Handles JWT validation and refresh token rotation | Date: 2026-04-18 | Session: s-2e4f]
def handle_auth(req):
    token = req.headers.get('Authorization')
    ...
```

One flat string. BM25 catches "JWT", dense catches "validation and refresh", graph catches structural relationships.

### 4.4 Summary cache schema

```json
{
  "/path/to/project/auth.py#sha256(content)[:16]": {
    "path_normalized": "/path/to/project/auth.py",
    "content_sha256": "a7f2c1d9e4b6...",
    "summary": "Handles JWT validation and refresh token rotation",
    "generated_at": "2026-04-18T10:23:00Z",
    "model": "claude-haiku-4-5"
  }
}
```

Key = `sha256(normalized_path + content)[:16]`. Edit the file → cache miss → fresh summary. Safe.

---

## 5. Isolation model

### 5.1 Filesystem-scoped tenancy

Each project's `.kos-memory/` directory is a complete, self-contained memory unit. Zero code paths read from another project's directory unless explicitly invoked via `kos-peek` or `kos-import`.

### 5.2 What prevents cross-contamination

1. **No shared process** — each CLI call loads only the current project's files
2. **No shared database** — SQLite per project, BM25 per project, FAISS per project
3. **No shared graph** — Rust arena per project
4. **ML daemon is stateless** — receives text, returns vector, forgets immediately
5. **Registry is metadata-only** — contains paths and names, not content

### 5.3 Provenance on imported content

When `kos-import` copies a fact from project A into project B, the chunk in B carries metadata:

```json
{
  "chunk_id": "uuid-...",
  "text": "[Imported from my-app] ...",
  "source_project": "my-app",
  "source_chunk_id": "...",
  "imported_at": "2026-04-18T11:30:00Z"
}
```

Auditable, reversible, explicit.

---

## 6. Cross-project bridging (Lovable model)

### 6.1 Two primitives only

**PEEK** — read-only, ephemeral
- Trigger: user prompt mentions another project by name
- Effect: calls target project's CLI, returns result, zero writes
- Claude sees the answer; doesn't persist it

**IMPORT** — explicit write to current project
- Trigger: user says "save this to memory" / "/remember"
- Effect: `kos-peek` + extract facts + ingest into current project with provenance

### 6.2 Prompt-intent detection

| User prompt pattern | Action |
|--------------------|--------|
| "in my X project..." / "like I did in X" | PEEK X |
| "save that / bring that in / /remember" (after a peek) | IMPORT |
| "how have I done this before" (no project named) | answer from current project only |
| "search across all my projects" | explicit `/kos-search-all` only |

Ambiguous prompts → Claude asks: "I can check my-app — just show the answer, or also save it here?"

### 6.3 Registry

`~/.kos-memory/registry.json`:

```json
{
  "schema_version": 1,
  "projects": [
    {
      "id": "a7f2c1d9e4b6",
      "display_name": "my-app",
      "root_path": "/path/to/my-app",
      "last_active": "2026-04-17T23:55:00Z"
    }
  ]
}
```

- Written by each project's tools on invocation
- Read by cross-project tools for name resolution
- Atomic writes via temp + `os.replace`
- Stale entries (>30 days inactive) auto-pruned on next write

---

## 7. Correctness guarantees

### 7.1 Write-ahead log pattern

Every ingest is a transaction across SQLite + FAISS + BM25 files. The WAL provides atomicity and crash recovery.

```
Ingest flow:
1. Append to ingest_log.jsonl:   {status: "pending", op: "ingest", payload: {...}}
2. fsync ingest_log.jsonl
3. SQLite transaction:           INSERT chunks, INSERT embeddings
4. FAISS incremental update:     index.add_with_ids([chunk_int_id], [vector])
5. BM25 rebuild (fast, bm25s):   ~1s at 100k chunks
6. Atomic file replace:          faiss.tmp → faiss, bm25.tmp → bm25
7. Mark WAL entry committed:     {status: "committed"} appended to log

Recovery on startup:
1. Scan ingest_log.jsonl for entries without matching "committed" marker
2. Replay them (idempotent via INSERT OR IGNORE + chunk_id UUID)
3. Resume normal operation
```

### 7.2 Atomic file writes

| File | Mechanism |
|------|-----------|
| summaries.json | write .tmp → `os.replace()` |
| bm25.pkl | write .tmp → `os.replace()` |
| vectors.faiss | `faiss.write_index(idx, path+'.tmp')` → `os.replace()` |
| registry.json | write .tmp → `os.replace()` |
| sessions.jsonl | append-only, line-buffered |
| ingest_log.jsonl | append-only, fsync after each entry |

### 7.3 Idempotency

- Chunk insertion: `INSERT OR IGNORE` on `chunk_id` (UUID v4, collision-free)
- FAISS add: check `index.ntotal` delta or maintain sidecar set of int_ids
- BM25 dedup: filter chunk_ids before pass to bm25s constructor
- Embedding cache: keyed by `sha256(text)`, skips re-encode on WAL replay

### 7.4 FAISS ID management

```python
base = faiss.IndexFlatIP(384)
index = faiss.IndexIDMap(base)

# Deterministic int64 id from UUID (stable across restarts):
def chunk_int_id(chunk_uuid: str) -> int:
    return int(hashlib.sha256(chunk_uuid.encode()).hexdigest()[:16], 16) & ((1<<63)-1)

# Add
index.add_with_ids(np.array([vec]), np.array([chunk_int_id(uuid)]))

# Remove (works because of IDMap wrapper)
index.remove_ids(np.array([chunk_int_id(uuid)]))
```

Required — plain `IndexFlatIP` shifts IDs on removal, silent correctness bug.

### 7.5 Path normalization

```python
def normalize_path(p: str) -> str:
    from pathlib import Path
    return Path(p).resolve(strict=False).as_posix().lower()
```

Windows paths, symlinks, relative, `\\?\` prefix — all collapse to one canonical form before hashing.

### 7.6 Schema versioning

```python
# At open:
with sqlite3.connect(db_path) as db:
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version == 0:
        apply_migrations(db, target_version=1)
    elif version > CURRENT_SCHEMA:
        raise RuntimeError("Newer schema — upgrade kos-memory binary")
    elif version < CURRENT_SCHEMA:
        apply_migrations(db, target_version=CURRENT_SCHEMA)
```

Catches the "run old CLI on new data" class of bugs before data corruption.

### 7.7 Async ingest for Stop hook

Stop hook latency budget is ~200 ms. Synchronous indexing blows this at scale.

```
Stop hook invocation:
1. Append {status: "pending", ...} to ingest_log.jsonl     (~5 ms)
2. fsync                                                     (~2 ms)
3. Return success                                            (total: ~10 ms)

Indexes catch up:
- On next kos-query invocation: check log for pending, process before querying
- OR: background kos-memory-catchup service (low priority, nice +19)
```

Durability: pending entry is on disk before return. If the process dies, the next CLI call replays.

---

## 8. Critical bug fixes catalog

Items marked 🔴 are **must-fix for correctness** — silent data corruption if skipped.
Items marked 🟡 are **must-fix for scale** — performance cliff at moderate usage.
Items marked 🟢 are **polish** — quality-of-life improvements.

### 8.1 Smart chunker

| ID | Severity | Bug | Fix |
|----|----------|-----|-----|
| C1 | 🔴 | Code block split loses opening fence on first chunk | Initialize `current_code = "```\n"`, guarantee both fences per append |
| C2 | 🟢 | Language hint (e.g., ```python) lost on continuation chunks | Parse first-line fence, reuse verbatim on continuations |
| C3 | 🟢 | Off-by-one in `word_len = len(word) + 1` for first word | Cosmetic; skip leading space when chunk is empty |

### 8.2 Contextual summary cache

| ID | Severity | Bug | Fix |
|----|----------|-----|-----|
| S1 | 🔴 | Cache keyed on file path only → stale summaries on file edit | Key on `sha256(normalized_path + content)[:16]` |
| S2 | 🔴 | Concurrent writes corrupt summaries.json | Write to .tmp then `os.replace()` |
| S3 | 🔴 | `client = anthropic.Anthropic()` at module top crashes on missing API key | Lazy-init inside function |
| S4 | 🟡 | No retry on 429/5xx → silent ingest failure | `tenacity` retry with exponential backoff + first-150-chars fallback |
| S5 | 🟢 | Hardcoded old Haiku model string | Use `claude-haiku-4-5` (latest verified at build time) |
| S6 | 🔴 | No path normalization before hashing | `Path(p).resolve().as_posix().lower()` |

### 8.3 Storage + indexes

| ID | Severity | Bug | Fix |
|----|----------|-----|-----|
| I1 | 🔴 | Cross-file transaction not atomic (SQLite commit + FAISS rebuild can desync) | Write-ahead log pattern |
| I2 | 🔴 | `faiss.write_index()` not atomic | Write to .tmp then `os.replace()` |
| I3 | 🔴 | `IndexFlatIP` shifts IDs on removal → wrong vector returned | Wrap in `IndexIDMap`, use deterministic int64 IDs |
| I4 | 🔴 | WAL replay not idempotent → duplicate chunks on crash recovery | `INSERT OR IGNORE`, dedup before BM25 rebuild |
| I5 | 🔴 | No SQLite schema version → silent corruption on upgrade | `PRAGMA user_version`, migration gate |
| I6 | 🟡 | Full rebuild on every ingest → 30s+ at 100k chunks | Swap rank_bm25 → bm25s (500× faster); FAISS incremental via add/remove |
| I7 | 🟡 | Stop hook blocks on rebuild | Async: append to WAL, return; indexes catch up on next query |
| I8 | 🟡 | Re-embed same text on replay wastes ML daemon calls | Embedding cache: `sha256(text) → vector` in SQLite |
| I9 | 🟢 | No dimension sanity check → model upgrade silently breaks index | Assert embedding.shape[-1] == EMBEDDING_DIM at load |

### 8.4 Runtime / ops

| ID | Severity | Bug | Fix |
|----|----------|-----|-----|
| R1 | 🟡 | ML daemon crash takes down retrieval for all projects | Task Scheduler watchdog + auto-restart |
| R2 | 🟡 | ML daemon cold-start on first boot ~5s | Warm-up call at startup (encode a dummy sentence) |
| R3 | 🟢 | No query latency logging | Per-query: bm25_ms, dense_ms, graph_ms, rerank_ms |
| R4 | 🟢 | No corpus growth monitoring | Log chunk count, index size on each ingest |

**Total:** 9 🔴 must-fix correctness, 8 🟡 must-fix scale, 7 🟢 polish

---

## 9. Sprint implementation sequence

### Sprint 0 — Benchmark scaffold (30 min) 🚨 NON-NEGOTIABLE FIRST

```
benchmark/
├── queries.json       15 hand-labeled queries
│                      (5 exact keyword + 5 semantic + 5 workflow/graph)
└── run.py             executes pipeline, reports Recall@50 / nDCG@5 / P@1
```

**Exit criteria:** script runs against a mock retriever, prints metrics.
`expected_chunk_id` starts empty; populated after Sprint 2 ingests real data.

### Sprint 1 — ML daemon (2-3 hrs)

```
kos-memory/
├── ml_service.py          FastAPI on :8999
│                          POST /encode, POST /rerank, GET /health
├── install-ml-service.bat Task Scheduler ONLOGON entry
└── models/                cached model weights (git-ignored)
```

**Exit criteria:**
- `curl localhost:8999/health` returns `{sbert: "warm", reranker: "warm"}`
- Warm encode latency <20 ms, warm rerank (50 pairs) <1.5 s
- Survives reboot (task re-fires at logon)

### Sprint 2 — Chunk store + indexes + ingest (8-10 hrs)

The meaty sprint. Must include ALL 🔴 and 🟡 must-fixes.

Files:
```
kos-memory/
├── chunk_store.py         SQLite + atomic ops + schema migration
├── chunker.py             smart chunking (prose + code, C1/C2/C3 fixes)
├── summarizer.py          Anthropic contextual summaries (S1-S6 fixes)
├── index_manager.py       BM25 + FAISS (I1-I9 fixes)
├── wal.py                 write-ahead log + replay
└── embedding_cache.py     sha256(text) → vector
```

**Exit criteria:**
- Ingest 500 chunks of past transcripts → all indexes consistent
- summaries.json has 1 entry per unique file
- `kill -9` mid-ingest → next CLI invocation replays WAL cleanly
- Idempotent re-ingest: same payload twice = same state
- Chunk count differs from raw text via dedup (expected)

### Sprint 3 — kos-query CLI (3-4 hrs)

```
kos-memory/cli/
└── query.py            args: --project, --query, --path, --top-k
                        L1 RRF + optional L2 cross-encoder
                        JSON output
```

**Exit criteria:**
- `kos-query --path hook` returns in <200 ms warm
- `kos-query --path deep` returns in <1.5 s warm
- All three retrievers parallel via `asyncio.gather`
- Graph confidence-gated, never poisons results below threshold
- `--path peek` runs against a target project's directory

### Sprint 4 — kos-ingest CLI (2-3 hrs)

```
kos-memory/cli/
└── ingest.py           args: --project, stdin payload
                        Async WAL append, returns immediately
                        Background process picks up indexes later
```

**Exit criteria:**
- Stop hook latency <50 ms
- Re-ingesting an edited file deletes old chunks first (stale-removal pass)
- Summary cache hits prevent redundant API calls
- WAL replay on startup handles partial writes

### Sprint 5 — Cross-project (kos-peek, kos-import) (2-3 hrs)

```
kos-memory/cli/
├── peek.py             read-only query against another project
└── import_.py          peek + extract + ingest-to-current with provenance
```

```
~/.kos-memory/registry.json      atomic writes, path normalization
```

**Exit criteria:**
- `kos-peek --target <project> --query Y` returns without writing
- `kos-import --from <project>` creates chunks with `source_project` metadata
- Fuzzy project-name resolution (user types partial name)
- Registry stays consistent across concurrent CLI calls

### Sprint 6 — Hooks + Claude Code integration (1-2 hrs)

```
~/.claude/hooks/
├── kos-memory-start.sh     SessionStart: kos-query --path hook --top 3
└── kos-memory-stop.sh      Stop: kos-ingest with session payload
```

```
~/.claude/settings.json     proper JSON merge, graceful fallback
```

**Exit criteria:**
- New Claude Code session → hook prints ≤3 lines in <200 ms
- Session end → background indexing kicks off, no user-visible delay
- ML daemon offline → fallback message, no session blocking

### Sprint 7 — Benchmark expansion + calibration (1-2 hrs)

- Expand 15 queries → 50
- Split train/test 60/40 (30 train, 20 test)
- Fill `expected_chunk_id` against real ingested data
- Run `benchmark/run.py` end-to-end
- Gate: Recall@50 ≥ 90% on test set, nDCG@5 ≥ 80%, P@1 ≥ 70%
- If fails: diagnose per-query, tune chunk size or RRF parameters

### Sprint 8 — Calibration + observability + polish (3-4 hrs)

- Calibrate graph confidence gate (train set) — find F1-optimal threshold
- Add query logging (latencies, retriever contributions, chosen chunk)
- Hourly backup daemon
- Periodic rebuild CLI (`kos-memory rebuild --project X`) for disaster recovery
- `ARCHITECTURE.md` + `README.md` + setup script
- Run benchmark on test set — report final numbers

---

## 10. Benchmark methodology

### 10.1 Labeled query set (50 queries)

Stratified across failure modes:

| Stratum | Count | Example |
|---------|-------|---------|
| Exact keyword | 10 | `"auth middleware error 401"` |
| Semantic paraphrase | 10 | `"how do we handle user login"` → JWT chunk |
| Multi-hop causal | 10 | `"why did the last deploy fail"` → chain through 3 nodes |
| Workflow pattern | 10 | `"what do I run after tests pass"` → personal habit |
| Rare/OOV terms | 5 | `"perovskite efficiency"` (for research projects) |
| Cross-project | 5 | `"rate limiting from my-app"` → peek target |

Each entry:
```json
{
  "query": "how do we handle user login",
  "query_type": "semantic",
  "expected_chunk_ids": ["chunk_9482", "chunk_1022"],
  "project_id": "ddedeea7bc00",
  "difficulty": "medium"
}
```

### 10.2 Metrics

- **Recall@50** (L1 quality): did expected chunk appear anywhere in top 50?
- **nDCG@5** (L2 quality): how high did expected chunk rank after reranking?
- **Precision@1**: was expected chunk at position 1?
- **Latency P50/P95**: across all paths

### 10.3 Train/test split

- 30 queries for calibration (confidence gate, chunk size, etc.)
- 20 queries held out for final evaluation
- Never touch test set during tuning — prevents overfitting to 15 queries

### 10.4 Acceptance gates

| Metric | Day 1 gate | 30-day target |
|--------|-----------|---------------|
| Recall@50 | ≥ 85% | ≥ 95% |
| nDCG@5 | ≥ 70% | ≥ 85% |
| Precision@1 | ≥ 55% | ≥ 75% |
| Hook latency P95 | ≤ 200 ms | unchanged |
| Deep query P95 | ≤ 2 s | unchanged |

30-day targets assume myelination compounds — graph retriever contribution should grow with use.

---

## 11. Time estimates

### 11.1 Continuous-coding estimate (no context switching)

| Sprint | Optimistic | Realistic | Pessimistic |
|--------|-----------|-----------|-------------|
| S0 — benchmark scaffold | 30 min | 45 min | 1 hr |
| S1 — ML daemon | 2 hr | 3 hr | 4 hr |
| S2 — storage + indexes + ingest + bug fixes | 8 hr | 10 hr | 14 hr |
| S3 — query CLI | 3 hr | 4 hr | 5 hr |
| S4 — ingest CLI | 2 hr | 3 hr | 4 hr |
| S5 — cross-project | 2 hr | 3 hr | 4 hr |
| S6 — hooks + settings | 1 hr | 2 hr | 3 hr |
| S7 — benchmark expansion | 1 hr | 2 hr | 3 hr |
| S8 — calibration + observability | 3 hr | 4 hr | 6 hr |
| **Sum** | **22.5 hr** | **31.75 hr** | **44 hr** |

### 11.2 With testing, debugging, and real-world iteration

Multiply by 1.3× for bug fixes discovered during integration testing:

| Scenario | Hours |
|----------|-------|
| Continuous pair coding, no distractions | **28-35 hr** |
| Solo focused coding with test iteration | **35-45 hr** |
| Normal work rhythm with some setbacks | **45-60 hr** |

### 11.3 Calendar time translation

| Work pattern | Completion time |
|-------------|-----------------|
| Full-time continuous (10 hr/day) | **3-4 calendar days** |
| Focused 6 hr/day | **5-8 calendar days** |
| Part-time (2-3 hr/evening) | **2-3 calendar weeks** |
| Weekend-only warrior | **3-4 weekends** |

### 11.4 Shipping milestones

The sprint order is designed to be ship-at-any-stop:

- After S0+S1: you have a benchmark and a warm ML service. Not useful alone but foundations are real.
- After S0-S3: you have a working **read-only** personal memory. Can ingest manually, can query. ~60% of value.
- After S0-S6: you have the **full single-project** system. ~90% of value. **This is the minimum viable ship.**
- After S0-S8: production-grade, calibrated, with cross-project bridging. 100%.

### 11.5 Honest recommendation

For the first working version: **target S0-S6 in 20-25 continuous hours.** That gets you usable memory with cross-project bridging. S7-S8 can be a separate week for calibration once you have real usage data.

---

## 12. Dependencies

### 12.1 Python

```
sentence-transformers>=2.7.0     # SBERT + cross-encoder
faiss-cpu>=1.7.4                 # vector index
bm25s>=0.2.0                     # fast BM25 (replaces rank_bm25)
fastapi>=0.100.0                 # ML daemon
uvicorn>=0.20.0                  # ASGI server
anthropic>=0.40.0                # Haiku contextual summaries
tenacity>=8.0.0                  # retry with backoff
python-dotenv>=1.0.0             # .env for ANTHROPIC_API_KEY
numpy>=1.24.0
```

### 12.2 Rust

- `kos_rust` (already built via `maturin develop --release`)
- Rebuild on Python version bump: `maturin develop --release` from `kos-engine/kos_rust/`

### 12.3 External

- **Claude Haiku API access** — `ANTHROPIC_API_KEY` in `kos-memory/.env`
- **Windows Task Scheduler** — pre-installed
- **~700 MB disk** — model weights
- **~700 MB RAM** — ML daemon idle

---

## 13. Operational runbook

### 13.1 First-time install

```cmd
cd /path/to/kos-memory

# 1. Deps
pip install -r requirements.txt

# 2. Build Rust (if not done)
cd ..\kos-engine\kos_rust
set PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1
python -m maturin build --release
pip install --force-reinstall target\wheels\kos_rust-*.whl
cd ..\..\kos-memory

# 3. Download models (one-time)
python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

# 4. Put API key
echo ANTHROPIC_API_KEY=sk-ant-... > .env

# 5. Register ML service at logon
install-ml-service.bat

# 6. Start service now (without waiting for reboot)
schtasks /Run /TN kos-ml-service

# 7. Wire Claude Code hooks
copy hooks\kos-memory-start.sh %USERPROFILE%\.claude\hooks\
copy hooks\kos-memory-stop.sh %USERPROFILE%\.claude\hooks\
# (merge settings.json manually — see SETUP.md)

# 8. Verify
curl -s --noproxy * http://127.0.0.1:8999/health
kos-query --help
```

### 13.2 Per-project initialization (automatic)

First `kos-ingest` in a new directory creates `./.kos-memory/` with fresh state. No user action needed.

### 13.3 Disaster recovery

```cmd
# Rebuild indexes from ingest_log.jsonl (after corruption)
kos-memory rebuild --project C:\path\to\project

# Restore from backup
copy .backup\20260418-23\ddedeea7bc00\* .cache\projects\ddedeea7bc00\

# Reset entirely (nuclear)
rmdir /S .kos-memory
```

### 13.4 Monitoring

- `kos-memory health --project X` — chunk count, index size, last ingest, stale entries
- `kos-memory benchmark --project X` — run labeled queries, print metrics
- `tail -f ~/.claude/logs/kos-memory.log` — query latency, retriever contributions

---

## 14. Security & privacy

1. **All processes bind to 127.0.0.1 only** — no network exposure
2. **No auth on ML daemon** — fine for localhost-only
3. **Contextual summaries sent to Anthropic** — one per file, summary only (not chunks). Project-identifying strings are sanitized before API call
4. **`.env` is git-ignored** — never commit API keys
5. **Embeddings are local** — SBERT runs on CPU, never sent anywhere
6. **Cross-project peek requires explicit user intent** — Claude never auto-references

---

## 15. Future roadmap (later builds, not in initial scope)

### 15.1 Phase 2 — Quality enhancements (weeks 2-4 post-ship)

- **HyDE (Hypothetical Document Embeddings)** — LLM generates a fake ideal answer, embed that, use for retrieval. +5-8% on hard queries.
- **Query expansion via LLM** — rewrite user query 3 ways, retrieve all, fuse.
- **Late interaction (ColBERT-style)** — token-level matching for tail queries. Expensive but very accurate.
- **Typed edges in graph retrieval** — bias by edge type based on query intent (is-a / causes / part-of).

### 15.2 Phase 3 — Scale (months 2-6)

- **HNSW index** — swap FAISS flat when any project exceeds 100k chunks
- **Sharded graph** — split kos_brain.kos into temporal shards at 220 MB cap (the user's original proposal, deferred until actually needed)
- **Incremental bm25s updates** — track when bm25s library adds first-class incremental support
- **Distributed ML service** — if running on a workstation + laptop, one ML daemon serves both via tailscale

### 15.3 Phase 4 — Cognitive extensions (month 6+)

- **Episodic clustering** — group related sessions into "project phases" automatically
- **Pattern mining** — detect recurring workflows, surface as shortcuts ("you always run X after Y, want me to automate?")
- **Active forgetting UI** — user can mark memories as "delete" and have them purged + archived
- **Cross-project pattern discovery** — user-initiated: "show me patterns I reuse across projects"
- **Fine-tuned cross-encoder** — train on user's own labeled query-chunk pairs for personalized reranking

### 15.4 Phase 5 — KOS-Organism integration (research track)

- **Shared primitives** — kos-memory patterns → KOS-Organism synthesis candidates
- **Reverse direction** — KOS-Organism dream-discovered primitives become kos-memory concepts
- **Myelination as fitness signal** — heavily-myelinated concepts get promoted to genetic vocabulary in Organism
- This is the AGI-path direction discussed in the April 10-17 KOS-Organism sessions

---

## 16. Appendix — decision log

| Date | Decision | Rationale |
|------|----------|-----------|
| 2026-04-17 | Per-project isolation (not multi-tenant) | Product-grade correctness; no cross-contamination possible |
| 2026-04-17 | Shared stateless ML daemon | Avoids 700 MB per project; warm models beat cold CLI |
| 2026-04-17 | CLI-per-call for read/write | Simpler than per-project daemon; ML daemon handles the perf-sensitive part |
| 2026-04-17 | 3-way RRF (BM25 + Dense + Graph) | SOTA hybrid; each retriever has unique coverage |
| 2026-04-17 | Cross-encoder L2 reranking | Closes the 85% → 95% gap nDCG@1 |
| 2026-04-17 | Contextual chunking via Haiku API | Anthropic paper shows 35% improvement; cost trivial |
| 2026-04-17 | Write-ahead log for cross-system atomicity | Crash safety from day 1 |
| 2026-04-17 | Async Stop hook (log now, index later) | Decouples user latency from index rebuild |
| 2026-04-17 | Lovable-style peek/import (not ambient) | User consents to cross-project access explicitly |
| 2026-04-17 | Benchmark-first (50 queries, train/test) | Without it, "100% quality" is vibes |
| 2026-04-18 | bm25s over rank_bm25 | 500× faster; incremental-friendly |
| 2026-04-18 | IndexIDMap on FAISS | Prevents silent ID shift on remove |
| 2026-04-18 | Content-hash cache key for summaries | Prevents stale summary on file edit |
| 2026-04-18 | Haiku 4.5 for summaries | Current generation at build time |

---

**End of architecture document.**
Ready to execute Sprint 0 when approved.
