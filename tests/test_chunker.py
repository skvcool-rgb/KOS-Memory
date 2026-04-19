"""Tests for Sprint 2a — smart chunker."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from kos_memory.chunker import chunk_text, _split_code_block, _split_prose, Chunk


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_short_prose_single_chunk():
    text = "This is a short sentence."
    chunks = chunk_text(text, max_chars=400)
    assert len(chunks) == 1
    assert chunks[0].kind == "prose"
    assert chunks[0].text == text


def test_long_prose_split_with_overlap():
    # Generate 10 sentences, each 50 chars
    sents = [f"Sentence number {i} with filler text here so long." for i in range(20)]
    text = " ".join(sents)
    chunks = chunk_text(text, max_chars=200, overlap=30)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text) <= 200, f"chunk too large: {len(c.text)}"
        assert c.kind == "prose"


def test_code_block_preserves_both_fences():
    """C1 fix: every chunk has opening AND closing fence."""
    code = "```python\n" + "print('x')\n" * 30 + "```"
    chunks = _split_code_block(code, max_chars=80)
    assert len(chunks) > 1, "should split"
    for c in chunks:
        assert c.text.startswith("```"), f"missing opening fence: {c.text[:20]}"
        assert c.text.rstrip().endswith("```"), f"missing closing fence"
        assert c.kind == "code"


def test_code_block_preserves_language_hint():
    """C2 fix: language hint on first fence preserved across continuations."""
    code = "```python\n" + "x = 1\n" * 30 + "```"
    chunks = _split_code_block(code, max_chars=80)
    assert len(chunks) > 1
    # Every chunk must open with ```python (not bare ```)
    for c in chunks:
        assert c.text.startswith("```python\n"), (
            f"language hint lost: {c.text[:30]!r}"
        )
        assert c.language == "python"


def test_code_no_language_hint():
    code = "```\n" + "line\n" * 30 + "```"
    chunks = _split_code_block(code, max_chars=80)
    assert len(chunks) > 1
    for c in chunks:
        assert c.language is None
        # Opens with ```\n (no language)
        assert c.text.startswith("```\n")


def test_mixed_prose_and_code():
    text = (
        "Here is some prose about code.\n\n"
        "```python\nprint('x')\nprint('y')\n```\n\n"
        "More prose after the block."
    )
    chunks = chunk_text(text, max_chars=400)
    kinds = [c.kind for c in chunks]
    assert "prose" in kinds
    assert "code" in kinds


def test_short_code_single_chunk():
    code = "```python\nx = 1\n```"
    chunks = _split_code_block(code, max_chars=400)
    assert len(chunks) == 1
    assert chunks[0].text == code
    assert chunks[0].language == "python"


def test_very_long_sentence_is_hard_wrapped():
    long_word = "x" * 1500
    chunks = _split_prose(long_word, max_chars=400, overlap=30)
    assert len(chunks) >= 3
    for c in chunks:
        assert len(c.text) <= 400


def test_chunk_respects_max_chars_boundary():
    text = "short. " * 200  # 1400 chars
    chunks = chunk_text(text, max_chars=100, overlap=10)
    for c in chunks:
        assert len(c.text) <= 100, f"overflow: {len(c.text)}"


def test_order_preserved():
    text = (
        "First prose.\n```python\ncode1\n```\nSecond prose.\n```js\ncode2\n```\nThird."
    )
    chunks = chunk_text(text, max_chars=400)
    texts = [c.text for c in chunks]
    assert any("First prose" in t for t in texts)
    idx_first = next(i for i, t in enumerate(texts) if "First prose" in t)
    idx_code1 = next(i for i, t in enumerate(texts) if "code1" in t)
    idx_second = next(i for i, t in enumerate(texts) if "Second prose" in t)
    idx_third = next(i for i, t in enumerate(texts) if "Third" in t)
    assert idx_first < idx_code1 < idx_second < idx_third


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
