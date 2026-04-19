"""Tests for Sprint 2e — EmbeddingCache."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from kos_memory.embedding_cache import EmbeddingCache
from kos_memory import config


def test_empty_cache_miss():
    with tempfile.TemporaryDirectory() as td:
        cache = EmbeddingCache(Path(td) / "c.db")
        assert cache.get("hello") is None
        cache.close()


def test_put_then_get_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        cache = EmbeddingCache(Path(td) / "c.db")
        vec = np.random.rand(config.EMBEDDING_DIM).astype(np.float32)
        cache.put("hello", vec)
        got = cache.get("hello")
        assert got is not None
        np.testing.assert_array_almost_equal(got, vec, decimal=6)
        cache.close()


def test_different_text_different_vector():
    with tempfile.TemporaryDirectory() as td:
        cache = EmbeddingCache(Path(td) / "c.db")
        v1 = np.random.rand(config.EMBEDDING_DIM).astype(np.float32)
        v2 = np.random.rand(config.EMBEDDING_DIM).astype(np.float32)
        cache.put("text A", v1)
        cache.put("text B", v2)
        np.testing.assert_array_almost_equal(cache.get("text A"), v1, decimal=6)
        np.testing.assert_array_almost_equal(cache.get("text B"), v2, decimal=6)
        cache.close()


def test_reject_wrong_dim():
    with tempfile.TemporaryDirectory() as td:
        cache = EmbeddingCache(Path(td) / "c.db")
        bad = np.random.rand(100).astype(np.float32)
        try:
            cache.put("x", bad)
            assert False, "should reject wrong dim"
        except ValueError:
            pass
        cache.close()


def test_upsert_overwrites():
    with tempfile.TemporaryDirectory() as td:
        cache = EmbeddingCache(Path(td) / "c.db")
        v1 = np.ones(config.EMBEDDING_DIM, dtype=np.float32)
        v2 = np.zeros(config.EMBEDDING_DIM, dtype=np.float32)
        cache.put("x", v1)
        cache.put("x", v2)
        got = cache.get("x")
        np.testing.assert_array_almost_equal(got, v2, decimal=6)
        cache.close()


def test_get_or_compute_cache_miss_calls_fn():
    with tempfile.TemporaryDirectory() as td:
        cache = EmbeddingCache(Path(td) / "c.db")
        call_count = [0]

        def fake_encode(text: str) -> np.ndarray:
            call_count[0] += 1
            return np.ones(config.EMBEDDING_DIM, dtype=np.float32) * len(text)

        v1 = cache.get_or_compute("hello", fake_encode)
        assert call_count[0] == 1

        v2 = cache.get_or_compute("hello", fake_encode)
        assert call_count[0] == 1, "second call should hit cache"
        np.testing.assert_array_equal(v1, v2)

        cache.get_or_compute("different", fake_encode)
        assert call_count[0] == 2
        cache.close()


def test_count_grows():
    with tempfile.TemporaryDirectory() as td:
        cache = EmbeddingCache(Path(td) / "c.db")
        assert cache.count() == 0
        v = np.random.rand(config.EMBEDDING_DIM).astype(np.float32)
        cache.put("a", v)
        cache.put("b", v)
        assert cache.count() == 2
        cache.put("a", v)  # upsert, count unchanged
        assert cache.count() == 2
        cache.close()


def test_persist_across_reopen():
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "c.db"
        c1 = EmbeddingCache(db)
        v = np.random.rand(config.EMBEDDING_DIM).astype(np.float32)
        c1.put("x", v)
        c1.close()

        c2 = EmbeddingCache(db)
        got = c2.get("x")
        np.testing.assert_array_almost_equal(got, v, decimal=6)
        c2.close()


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
