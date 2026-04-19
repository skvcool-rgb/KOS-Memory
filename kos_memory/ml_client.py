"""
HTTP client for the ML service (kos-memory's stateless compute layer).

Graceful degradation: all calls catch network failures. Missing service
→ returns None, letting caller fall back (e.g., BM25-only retrieval).
"""
from __future__ import annotations

import json
import urllib.request
from typing import Any

import numpy as np

from . import config


class MLClient:
    def __init__(
        self, base_url: str | None = None, timeout: float = 10.0
    ):
        self.base_url = base_url or config.ML_SERVICE_URL
        self.timeout = timeout

    def _post(self, path: str, body: dict[str, Any]) -> dict | None:
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            # Bypass any corporate HTTP proxy — kos-memory is localhost-only
            handler = urllib.request.ProxyHandler({})
            opener = urllib.request.build_opener(handler)
            with opener.open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except Exception:
            return None

    def _get(self, path: str) -> dict | None:
        req = urllib.request.Request(self.base_url + path)
        try:
            handler = urllib.request.ProxyHandler({})
            opener = urllib.request.build_opener(handler)
            with opener.open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except Exception:
            return None

    def health(self) -> dict | None:
        return self._get("/health")

    def is_sbert_ready(self) -> bool:
        h = self.health()
        return bool(h and h.get("sbert") == "warm")

    def is_reranker_ready(self) -> bool:
        h = self.health()
        return bool(h and h.get("reranker") == "warm")

    def encode(
        self, texts: list[str], normalize: bool = True
    ) -> np.ndarray | None:
        if not texts:
            return np.zeros((0, config.EMBEDDING_DIM), dtype=np.float32)
        resp = self._post(
            "/encode", {"texts": texts, "normalize": normalize}
        )
        if resp is None:
            return None
        try:
            arr = np.array(resp["embeddings"], dtype=np.float32)
            if arr.shape[-1] != config.EMBEDDING_DIM:
                return None
            return arr
        except Exception:
            return None

    def rerank(
        self, query: str, documents: list[str]
    ) -> list[float] | None:
        if not documents:
            return []
        resp = self._post(
            "/rerank", {"query": query, "documents": documents}
        )
        if resp is None:
            return None
        return resp.get("scores", [])
