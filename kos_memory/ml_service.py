"""
Sprint 1: ML daemon.

FastAPI service on port 8999 serving SBERT encode + cross-encoder rerank.
Loads both models once at startup and holds them warm.

Run:
    python -m uvicorn kos_memory.ml_service:app --host 127.0.0.1 --port 8999
"""
from __future__ import annotations

import io
import os
import sys
import time
from typing import Any

# Force UTF-8 stdout/stderr (Windows cp1252 compat)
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

# Offline/quiet mode for HuggingFace + NLTK
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from . import config  # noqa: E402

app = FastAPI(title="kos-memory ML service", version="3.0.0")

# ── Model holders (loaded on startup) ──────────────────────
_encoder = None
_reranker = None
_warm_ts: float | None = None


@app.on_event("startup")
def _load_models() -> None:
    """Load SBERT + cross-encoder. Runs once at process start."""
    global _encoder, _reranker, _warm_ts
    t0 = time.perf_counter()
    try:
        from sentence_transformers import SentenceTransformer, CrossEncoder
        print(f"[ML] Loading SBERT {config.SBERT_MODEL} …", flush=True)
        _encoder = SentenceTransformer(config.SBERT_MODEL, local_files_only=True)
        print(f"[ML] Loading reranker {config.RERANKER_MODEL} …", flush=True)
        _reranker = CrossEncoder(config.RERANKER_MODEL, max_length=512)
        # Warmup: run a tiny inference so first real call isn't cold
        _ = _encoder.encode(["warmup"], convert_to_numpy=True)
        _ = _reranker.predict([("warmup query", "warmup chunk")])
        _warm_ts = time.time()
        elapsed = time.perf_counter() - t0
        print(f"[ML] Models warm  ({elapsed:.1f}s)", flush=True)
    except Exception as e:
        print(f"[ML] Model load failed: {e}", flush=True)
        # Service stays up; /health reports degraded state


# ── Request/response models ────────────────────────────────
class EncodeRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=512)
    normalize: bool = True


class EncodeResponse(BaseModel):
    embeddings: list[list[float]]
    dim: int
    count: int
    latency_ms: float


class RerankRequest(BaseModel):
    query: str
    documents: list[str] = Field(..., min_length=1, max_length=256)


class RerankResponse(BaseModel):
    scores: list[float]
    count: int
    latency_ms: float


# ── Endpoints ──────────────────────────────────────────────
@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "service": "kos-memory ML",
        "version": "3.0.0",
        "sbert": "warm" if _encoder is not None else "not_loaded",
        "reranker": "warm" if _reranker is not None else "not_loaded",
        "warm_since_epoch": _warm_ts,
        "embedding_dim": config.EMBEDDING_DIM,
    }


@app.post("/encode", response_model=EncodeResponse)
def encode(req: EncodeRequest) -> EncodeResponse:
    if _encoder is None:
        raise HTTPException(503, "SBERT not loaded")
    t0 = time.perf_counter()
    vecs = _encoder.encode(
        req.texts,
        convert_to_numpy=True,
        normalize_embeddings=req.normalize,
        show_progress_bar=False,
    )
    latency = (time.perf_counter() - t0) * 1000
    # Shape assertion (I9): defensive dim check
    assert vecs.shape[-1] == config.EMBEDDING_DIM, (
        f"Model produced dim={vecs.shape[-1]}, expected {config.EMBEDDING_DIM}"
    )
    return EncodeResponse(
        embeddings=[v.tolist() for v in vecs],
        dim=int(vecs.shape[-1]),
        count=len(req.texts),
        latency_ms=round(latency, 2),
    )


@app.post("/rerank", response_model=RerankResponse)
def rerank(req: RerankRequest) -> RerankResponse:
    if _reranker is None:
        raise HTTPException(503, "reranker not loaded")
    t0 = time.perf_counter()
    pairs = [(req.query, doc) for doc in req.documents]
    scores = _reranker.predict(pairs, show_progress_bar=False)
    latency = (time.perf_counter() - t0) * 1000
    return RerankResponse(
        scores=[float(s) for s in scores],
        count=len(req.documents),
        latency_ms=round(latency, 2),
    )


@app.get("/")
def root() -> dict[str, Any]:
    return {"service": "kos-memory ML", "endpoints": ["/health", "/encode", "/rerank"]}
