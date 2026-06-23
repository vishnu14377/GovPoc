"""
tools/chunking.py -- Paragraph-Aware Char-Window Chunking
===========================================================
Pack consecutive paragraphs into chunks of approximately ``chunk_size`` raw
characters with ``overlap`` characters of carry-over between adjacent chunks.

Paragraph boundaries (blank lines) are preferred join points, but any single
paragraph longer than ``chunk_size`` is split into hard char-windows so we
never produce one giant chunk.

The character budget is RAW characters (not stop-word-filtered) so the count
matches what a user-side check (e.g. "2500 chars with 400 overlap") would
produce.  Set ``use_content_length=True`` for the old stop-word-excluded
budget if needed for back-compat.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict


PARA_CHUNK_SIZE = 2_500
PARA_CHUNK_OVERLAP = 400

_STOP_WORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "that", "this",
    "these", "those", "it", "its", "their", "they", "he", "she", "we",
    "i", "you", "not", "no", "nor", "so", "yet", "both", "either",
    "neither", "whether", "if", "while", "when", "where", "which", "who",
    "whom", "whose", "what", "how", "all", "any", "each", "every", "few",
    "more", "most", "other", "some", "such", "than", "then", "there",
    "thus", "under", "upon", "after", "before", "between", "into",
    "through", "during", "within", "about", "against", "above", "below",
    "also", "per", "ref", "ibid", "para", "pp", "et", "al",
})


def _content_length(text: str) -> int:
    """Character length of text excluding stop words."""
    tokens = re.findall(r"\S+", text.lower())
    return sum(
        len(t) for t in tokens
        if t.strip(".,;:!?()[]{}\"'") not in _STOP_WORDS
    )


@dataclass
class ChunkRecord:
    chunk_id: str
    text: str
    chunk_index: int = 0
    char_start: int = 0
    char_end: int = 0
    ai_summary: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _hard_split(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Char-window split for paragraphs longer than ``chunk_size``."""
    pieces: list[str] = []
    if not text:
        return pieces
    stride = max(chunk_size - overlap, 1)
    i = 0
    while i < len(text):
        pieces.append(text[i: i + chunk_size])
        if i + chunk_size >= len(text):
            break
        i += stride
    return pieces


def chunk_text(
    text: str,
    doc_id: str,
    chunk_size: int = PARA_CHUNK_SIZE,
    overlap: int = PARA_CHUNK_OVERLAP,
    use_content_length: bool = False,
) -> list[ChunkRecord]:
    """
    Split ``text`` into overlapping paragraph-window chunks of about
    ``chunk_size`` characters with ``overlap`` characters of overlap.

    Paragraph splits happen on blank lines (``\\n{2,}``); paragraphs longer
    than ``chunk_size`` are hard-windowed.
    """
    if not text:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if not paragraphs:
        return []

    length_fn = _content_length if use_content_length else len

    chunks: list[ChunkRecord] = []
    current_parts: list[str] = []
    current_len = 0

    def _emit(parts: list[str]) -> None:
        chunk_str = "\n\n".join(parts)
        search_from = max(0, chunks[-1].char_end - 50) if chunks else 0
        start = text.find(parts[0], search_from)
        if start == -1:
            start = chunks[-1].char_end if chunks else 0
        chunks.append(
            ChunkRecord(
                chunk_id=f"{doc_id}_{len(chunks)}",
                text=chunk_str,
                chunk_index=len(chunks),
                char_start=start,
                char_end=start + len(chunk_str),
            )
        )

    def _take_overlap(parts: list[str]) -> tuple[list[str], int]:
        carry: list[str] = []
        carry_len = 0
        for part in reversed(parts):
            part_len = length_fn(part)
            if carry_len + part_len <= overlap:
                carry.insert(0, part)
                carry_len += part_len
            else:
                break
        return carry, carry_len

    for para in paragraphs:
        para_len = length_fn(para)

        # Paragraph alone exceeds the budget -- emit any pending chunk and
        # hard-window the long paragraph so we never produce a giant chunk.
        if para_len > chunk_size:
            if current_parts:
                _emit(current_parts)
                current_parts, current_len = [], 0
            for piece in _hard_split(para, chunk_size, overlap):
                _emit([piece])
            continue

        if current_len + para_len > chunk_size and current_parts:
            _emit(current_parts)
            current_parts, current_len = _take_overlap(current_parts)

        current_parts.append(para)
        current_len += para_len

    if current_parts:
        _emit(current_parts)

    return chunks
