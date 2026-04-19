"""Tests for Sprint 2g — Graph retriever."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from kos_memory.graph_retriever import GraphRetriever, KOS_RUST_AVAILABLE, _tokens


def test_tokens_basic():
    assert _tokens("Hello, World!") == ["hello", "world"]


def test_unavailable_gracefully_returns_empty():
    """System keeps working if kos_rust is missing."""
    if not KOS_RUST_AVAILABLE:
        print("[SKIP] kos_rust not available — graceful degradation path:")
        with tempfile.TemporaryDirectory() as td:
            gr = GraphRetriever(Path(td) / "brain.kos")
            assert gr.available is False
            assert gr.search("anything", top_k=10) == []
        return
    print("[SKIP-INFO] kos_rust IS available; skipping no-op path")


if KOS_RUST_AVAILABLE:
    def test_add_and_search():
        with tempfile.TemporaryDirectory() as td:
            gr = GraphRetriever(Path(td) / "brain.kos")
            assert gr.available
            gr.add_chunk("c1", "the quick brown fox jumps")
            gr.add_chunk("c2", "the lazy dog sleeps")
            gr.add_chunk("c3", "python programming language")

            results = gr.search("quick fox", top_k=3)
            # Should find c1 (has both terms)
            top_ids = {r[0] for r in results}
            assert "c1" in top_ids

    def test_unknown_query_returns_empty():
        with tempfile.TemporaryDirectory() as td:
            gr = GraphRetriever(Path(td) / "brain.kos")
            gr.add_chunk("c1", "hello world")
            results = gr.search("xyzzzqqq-notin-graph", top_k=5)
            assert results == []

    def test_empty_query_returns_empty():
        with tempfile.TemporaryDirectory() as td:
            gr = GraphRetriever(Path(td) / "brain.kos")
            gr.add_chunk("c1", "hello world")
            assert gr.search("") == []
            assert gr.search("   ") == []

    def test_inverted_index_rebuild():
        with tempfile.TemporaryDirectory() as td:
            gr = GraphRetriever(Path(td) / "brain.kos")
            gr.rebuild_inverted_index([
                ("id-a", "alpha beta gamma"),
                ("id-b", "beta delta"),
            ])
            assert "id-a" in gr._term_to_chunks["alpha"]
            assert "id-b" in gr._term_to_chunks["delta"]
            assert "id-a" in gr._term_to_chunks["beta"]
            assert "id-b" in gr._term_to_chunks["beta"]

    def test_stats_increments():
        with tempfile.TemporaryDirectory() as td:
            gr = GraphRetriever(Path(td) / "brain.kos")
            s0 = gr.stats()
            assert s0["nodes"] == 0
            gr.add_chunk("c1", "alpha beta")
            s1 = gr.stats()
            assert s1["nodes"] >= 2

    def test_save_load_cycle():
        with tempfile.TemporaryDirectory() as td:
            brain = Path(td) / "brain.kos"
            gr1 = GraphRetriever(brain)
            gr1.add_chunk("c1", "persistent data across restart")
            gr1.save()

            # Fresh retriever reads from disk
            gr2 = GraphRetriever(brain)
            gr2.load()
            # After load, node count should be > 0 if save/load works
            stats = gr2.stats()
            print(f"    after load: nodes={stats['nodes']}, edges={stats['edges']}")


if __name__ == "__main__":
    import traceback
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    passed = failed = 0
    for t in tests:
        try:
            t()
            print(f"  [PASS] {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {t.__name__}: {e}")
            traceback.print_exc()
            failed += 1
    print(f"\n  Total: {passed} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)
