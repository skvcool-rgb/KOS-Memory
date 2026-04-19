"""
Sprint 2a: Smart chunker (prose + code).

Applies all reviewer-flagged fixes:
  - C1 (MUST-FIX): code block split preserves opening AND closing fence every chunk
  - C2 (polish): language hint on first fence preserved across continuations
  - C3 (cosmetic): no leading-space off-by-one (chunks hit full max_chars)

Documented limitation:
  - Does not handle nested markdown fences (```` inside ```). Rare in practice.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import config


@dataclass(frozen=True)
class Chunk:
    text: str
    kind: str  # "prose" or "code"
    language: str | None = None


_FENCE_RE = re.compile(r"(```[^\n]*\n.*?```)", re.DOTALL)


def _parse_fence(code_block: str) -> tuple[str, str, str]:
    """
    Parse a fenced code block into (header_line, body, footer).
    header_line is "```python\n" or "```\n" etc. Footer is "```".
    """
    lines = code_block.split("\n", 1)
    if not lines:
        return "```\n", "", "```"
    header = lines[0] + "\n"  # "```python" + newline
    rest = lines[1] if len(lines) > 1 else ""
    # Strip trailing close fence if present
    if rest.rstrip("\n").endswith("```"):
        body = rest.rstrip("\n")[:-3].rstrip("\n")
    else:
        body = rest.rstrip("\n")
    return header, body, "```"


def _split_code_block(
    code_block: str, max_chars: int = config.MAX_CHUNK_CHARS
) -> list[Chunk]:
    """
    Split a fenced code block into size-bounded chunks.

    Each returned chunk:
      - Opens with the ORIGINAL fence (including language hint) — C2 fix
      - Closes with ``` — C1 fix (both fences guaranteed per chunk)
      - Has `language` attribute populated from the fence
    """
    header, body, footer = _parse_fence(code_block)
    # Extract language from header ("```python\n" -> "python")
    lang_match = re.match(r"```([A-Za-z0-9_+\-]*)\s*\n", header)
    language = lang_match.group(1) if lang_match and lang_match.group(1) else None

    # If whole thing fits, return single chunk
    full = header + body + "\n" + footer
    if len(full) <= max_chars:
        return [Chunk(text=full, kind="code", language=language)]

    # Budget for body within each chunk:
    budget = max_chars - len(header) - len(footer) - 1
    if budget < 40:
        # fence overhead too large for tiny max_chars; return single chunk as-is
        return [Chunk(text=full, kind="code", language=language)]

    chunks: list[Chunk] = []
    body_lines = body.split("\n")
    current_lines: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current_lines, current_len
        if current_lines:
            block = header + "\n".join(current_lines) + "\n" + footer
            chunks.append(Chunk(text=block, kind="code", language=language))
            current_lines = []
            current_len = 0

    for line in body_lines:
        line_len = len(line) + 1  # +1 for newline
        if current_len + line_len > budget and current_lines:
            flush()
        current_lines.append(line)
        current_len += line_len
    flush()
    return chunks


def _split_prose(
    text: str,
    max_chars: int = config.MAX_CHUNK_CHARS,
    overlap: int = config.CHUNK_OVERLAP_CHARS,
) -> list[Chunk]:
    """
    Split prose into ≤max_chars chunks with `overlap`-char overlap.

    Prefers sentence boundaries (end on . ! ?). Falls back to char boundaries
    for very long lines. No leading-space off-by-one (C3).
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [Chunk(text=text, kind="prose")]

    # Sentence-tokenize lazily
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[Chunk] = []
    current = ""

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if not current:
            if len(sent) <= max_chars:
                current = sent
            else:
                # Sentence is longer than budget — hard-wrap it
                for i in range(0, len(sent), max_chars - overlap):
                    segment = sent[i : i + max_chars]
                    chunks.append(Chunk(text=segment, kind="prose"))
                current = ""
            continue

        candidate_len = len(current) + 1 + len(sent)
        if candidate_len <= max_chars:
            current = current + " " + sent
        else:
            chunks.append(Chunk(text=current, kind="prose"))
            # Overlap: carry the tail of `current` forward
            if overlap > 0 and len(current) > overlap:
                tail = current[-overlap:]
                # Break tail at first whitespace to avoid mid-word cut
                space_idx = tail.find(" ")
                if space_idx > 0:
                    tail = tail[space_idx + 1 :]
                if len(tail) + 1 + len(sent) <= max_chars:
                    current = tail + " " + sent
                else:
                    current = sent
            else:
                current = sent

    if current:
        chunks.append(Chunk(text=current, kind="prose"))
    return chunks


def chunk_text(
    text: str,
    max_chars: int = config.MAX_CHUNK_CHARS,
    overlap: int = config.CHUNK_OVERLAP_CHARS,
) -> list[Chunk]:
    """
    Split mixed prose + code text into chunks.

    Algorithm:
      1. Find all fenced code blocks
      2. Split each code block into ≤max_chars chunks (preserving fences)
      3. Split each prose section into ≤max_chars chunks (with overlap)
      4. Return in original order
    """
    if not text or not text.strip():
        return []

    parts: list[Chunk] = []
    pos = 0
    for match in _FENCE_RE.finditer(text):
        prose = text[pos : match.start()]
        if prose.strip():
            parts.extend(_split_prose(prose, max_chars, overlap))
        parts.extend(_split_code_block(match.group(0), max_chars))
        pos = match.end()
    # Trailing prose
    tail = text[pos:]
    if tail.strip():
        parts.extend(_split_prose(tail, max_chars, overlap))
    return parts
