"""
Sprint 2g: Graph retriever (kos_rust spreading-activation wrapper).

Optional third retriever for the RRF stack. Falls back gracefully if
kos_rust isn't available — the system still works with BM25 + Dense.

Each project has its own kos_brain.kos Rust arena. Retrieval:
  1. Tokenize query → seed concept nodes
  2. Inject energy into seeds
  3. Tick spreading activation 15 times
  4. Read top-activated nodes
  5. Map each node → list of chunk_ids that contain that term

Chunks are scored by max activation of any term they contain.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    import kos_rust
    KOS_RUST_AVAILABLE = True
except ImportError:
    KOS_RUST_AVAILABLE = False
    kos_rust = None


_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class GraphRetriever:
    """
    Per-project graph retriever backed by kos_rust.

    Indexes chunks by their constituent terms. On query, spreads activation
    from query terms and returns chunks whose terms are highly activated.
    """

    def __init__(self, brain_path: str | Path):
        self.brain_path = Path(brain_path)
        self._kernel: Any | None = None
        # term → [chunk_ids] inverted index (kept in memory; rebuilt per CLI run)
        self._term_to_chunks: dict[str, set[str]] = defaultdict(set)
        # Track all nodes we added so we can strengthen edges among them
        self._node_names: set[str] = set()

        if KOS_RUST_AVAILABLE:
            try:
                self._kernel = kos_rust.RustKernel()
            except Exception:
                self._kernel = None

    @property
    def available(self) -> bool:
        return self._kernel is not None

    def add_chunk(self, chunk_id: str, text: str) -> None:
        """Add chunk's tokens as graph nodes + build inverted index."""
        if self._kernel is None:
            return
        toks = _tokens(text)
        if not toks:
            return
        unique = list(set(toks))

        # Add each term as a node (add_node is idempotent via has_node check)
        for t in unique:
            try:
                if not self._kernel.has_node(t):
                    self._kernel.add_node(t)
                self._node_names.add(t)
            except Exception:
                pass

        # Build inverted index
        for t in unique:
            self._term_to_chunks[t].add(chunk_id)

        # Strengthen co-occurrence edges between terms in this chunk (Hebbian)
        for i, t1 in enumerate(unique):
            for t2 in unique[i + 1 : i + 8]:  # limit to 8 neighbors per token
                try:
                    self._kernel.add_connection(t1, t2, 1.0)
                except Exception:
                    pass

    def search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
        """Spread activation, return top-k (chunk_id, score) pairs."""
        if self._kernel is None:
            return []
        q_terms = _tokens(query)
        if not q_terms:
            return []

        # Reset prior activations
        try:
            self._kernel.reset_activations()
        except Exception:
            pass

        # Inject energy into query terms that exist in graph
        seeded = 0
        for t in q_terms:
            if t in self._node_names:
                try:
                    self._kernel.inject_energy(t, 1.0)
                    seeded += 1
                except Exception:
                    pass

        if seeded == 0:
            return []

        # Tick spreading activation (kos_rust uses tick_continuous)
        try:
            self._kernel.tick_continuous(10)
        except Exception:
            pass

        # Read top activated nodes. kos_rust API: top_myelinated or
        # iterate node_names + get activation per node via get_degree/other.
        # Fallback: use seeded terms themselves as scored nodes if get_activations
        # isn't exposed.
        acts: list[tuple[str, float]] = []
        try:
            if hasattr(self._kernel, "get_activations"):
                acts = list(self._kernel.get_activations())
            elif hasattr(self._kernel, "top_myelinated"):
                top = self._kernel.top_myelinated(100)
                acts = [(name, float(score)) for name, score in top]
            else:
                # Minimal fallback: every seeded term gets baseline score,
                # their co-occurring terms get boosted via degree proxy
                acts = [(t, 1.0) for t in q_terms if t in self._node_names]
        except Exception:
            acts = [(t, 1.0) for t in q_terms if t in self._node_names]

        if not acts:
            # Last-resort: directly score chunks containing any query term
            acts = [(t, 1.0) for t in q_terms if t in self._node_names]
            if not acts:
                return []

        # Map term activations → chunk scores (max aggregation)
        chunk_scores: dict[str, float] = {}
        for term, activation in acts:
            if activation <= 0:
                continue
            for cid in self._term_to_chunks.get(term, []):
                if activation > chunk_scores.get(cid, 0.0):
                    chunk_scores[cid] = activation

        # Sort + top-k
        sorted_chunks = sorted(chunk_scores.items(), key=lambda x: -x[1])
        return sorted_chunks[:top_k]

    def save(self) -> None:
        """Persist the Rust arena to disk."""
        if self._kernel is None:
            return
        try:
            if hasattr(self._kernel, "save"):
                self._kernel.save(str(self.brain_path))
        except Exception:
            pass

    def load(self) -> None:
        """Restore Rust arena from disk if available."""
        if self._kernel is None:
            return
        if not self.brain_path.exists():
            return
        try:
            if hasattr(self._kernel, "load"):
                self._kernel.load(str(self.brain_path))
                # Re-populate node name set from what the kernel knows
                if hasattr(self._kernel, "node_names"):
                    try:
                        names = self._kernel.node_names()
                        self._node_names = set(names)
                    except Exception:
                        pass
        except Exception:
            pass

    def rebuild_inverted_index(self, chunks: list[tuple[str, str]]) -> None:
        """Rebuild term→chunk_id index from corpus (post-load from SQLite)."""
        self._term_to_chunks.clear()
        for cid, text in chunks:
            for t in set(_tokens(text)):
                self._term_to_chunks[t].add(cid)

    def stats(self) -> dict:
        node_count = 0
        edge_count = 0
        if self._kernel is not None:
            try:
                node_count = self._kernel.node_count()
                edge_count = self._kernel.edge_count()
            except Exception:
                pass
        return {
            "available": self.available,
            "nodes": node_count,
            "edges": edge_count,
            "indexed_terms": len(self._term_to_chunks),
        }
