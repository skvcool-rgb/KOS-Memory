# Contributing to KOS-Memory

Thanks for your interest. This document describes how to contribute productively.

## Philosophy

KOS-Memory takes strong positions:

1. **Backup, not primary.** The tool augments native agent memory; it never replaces it.
2. **Per-project isolation.** Projects never share state. If you propose a feature that requires shared storage, it should be opt-in and user-gated.
3. **Correctness before features.** Every new code path needs a test. Atomic writes, WAL, idempotent replay, content-hash caches — these aren't optional.
4. **Graceful degradation.** If a subsystem (ML daemon, cross-encoder, graph kernel) is unavailable, the rest still works.

## Getting started

```bash
git clone https://github.com/skvcool-rgb/KOS-Memory.git
cd KOS-Memory
pip install -e .   # (once setup.py / pyproject lands)
# For now:
pip install fastapi uvicorn sentence-transformers faiss-cpu numpy

# Pre-download models
python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
           SentenceTransformer('all-MiniLM-L6-v2'); \
           CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

# Run tests
for t in tests/test_*.py; do python "$t"; done
# Expected: 83+ passing
```

## Running the ML service

```bash
python -m uvicorn kos_memory.ml_service:app --host 127.0.0.1 --port 8999
```

## Code style

- Python 3.10+ type hints on all public functions
- `ruff check` and `ruff format` (once adopted)
- Files under 800 lines; split modules when they grow
- Prefer `os.replace()` + `.tmp` pattern for any write that must not corrupt on crash

## Pull request checklist

- [ ] All tests pass locally (`python tests/test_*.py`)
- [ ] New code has tests in `tests/`
- [ ] Any new persistent state uses atomic writes
- [ ] No user-identifying paths or tokens in commits
- [ ] Documentation updated (`README.md`, `ARCHITECTURE.md`)
- [ ] Benchmark not regressed: `python benchmark/run.py --project <your-test-project>`

## Areas where contributions are especially welcome

- **`pyproject.toml`** — make `pip install kos-memory` work
- **ONNX cross-encoder** — 3× latency improvement for L2 rerank
- **MCP server wrapper** — alternative integration for Claude Desktop / Cursor
- **Linux / macOS hooks** — current hook scripts assume bash but paths are Windows-flavored
- **HNSW index swap** — for projects that grow past 100k chunks
- **Benchmark query sets** — contribute hand-labeled queries from your own workflow

## Reporting issues

Please include:
1. Python version
2. OS (Windows / macOS / Linux)
3. Output of `curl http://127.0.0.1:8999/health`
4. Whether the ML daemon is warm
5. Minimal reproduction steps

Security issues: email privately rather than filing an issue.
