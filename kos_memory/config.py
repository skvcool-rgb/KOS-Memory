"""Shared constants and path helpers."""
from __future__ import annotations

import os
from pathlib import Path

# ── ML service ─────────────────────────────────────────────
ML_SERVICE_HOST = os.environ.get("KOS_ML_HOST", "127.0.0.1")
ML_SERVICE_PORT = int(os.environ.get("KOS_ML_PORT", "8999"))
ML_SERVICE_URL = f"http://{ML_SERVICE_HOST}:{ML_SERVICE_PORT}"

SBERT_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
EMBEDDING_DIM = 384

# ── Per-project layout ─────────────────────────────────────
KOS_MEMORY_DIRNAME = ".kos-memory"

# Files inside <project>/.kos-memory/
FILE_CHUNKS_DB = "chunks.db"
FILE_BM25 = "bm25.pkl"
FILE_FAISS = "vectors.faiss"
FILE_BRAIN = "kos_brain.kos"
FILE_BRAIN_META = "kos_brain.kos.meta"
FILE_SUMMARIES = "summaries.json"
FILE_INGEST_LOG = "ingest_log.jsonl"
FILE_SESSIONS = "sessions.jsonl"
FILE_EMBEDDING_CACHE = "embedding_cache.db"
FILE_SCHEMA_VERSION = "schema_version"

# ── Registry (global) ──────────────────────────────────────
REGISTRY_PATH = Path.home() / ".kos-memory" / "registry.json"

# ── Retrieval parameters ───────────────────────────────────
RRF_K = 60
DEFAULT_TOP_K_L1 = 50
DEFAULT_TOP_K_L2 = 5
GRAPH_CONFIDENCE_GATE = 0.4  # calibrated in Sprint 8

# ── Chunking ───────────────────────────────────────────────
MAX_CHUNK_CHARS = 400
CHUNK_OVERLAP_CHARS = 50
MIN_CHUNK_CHARS = 50

# ── Schema version ─────────────────────────────────────────
CURRENT_SCHEMA_VERSION = 1


def project_cache_dir(project_root: str | Path) -> Path:
    """Return absolute path to <project>/.kos-memory/ (create if missing)."""
    p = Path(project_root).resolve() / KOS_MEMORY_DIRNAME
    p.mkdir(parents=True, exist_ok=True)
    return p


def normalize_path(p: str | Path) -> str:
    """Normalize a path to canonical form for hashing."""
    return Path(p).resolve(strict=False).as_posix().lower()
