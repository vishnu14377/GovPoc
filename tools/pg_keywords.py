"""
tools/pg_keywords.py -- Runtime PG-keyword extractor
======================================================
Per the Iteration-2 spec, PG keywords are NOT pre-stored in Qdrant.  At L2 of
the cascade, an "agent" parses keywords from each candidate doc's chunks on
the fly and uses them as the BM25 corpus for that alert.

This module:
  * Scrolls ``pg_chunks`` for a given ``doc_id`` and concatenates the chunk
    text fields (``text`` if present, falling back to ``text_preview``).
  * Tokenises with the same legal-aware kw_tokenize used elsewhere.
  * Caches results per process keyed by ``doc_id`` so repeated alerts in the
    same run don't pay for re-extraction.

Design notes:
  * We intentionally extract per-doc keyword *bags* rather than a single
    document-level summary, so BM25 sees the underlying section text rather
    than a thin LLM-derived sketch.
  * ``build_pg_bm25`` builds a BM25Okapi over a chosen subset of doc_ids
    (typically the L1 survivors), so the BM25 score is *relative to the
    candidate set* per spec ("BM25 search ... whole case keywords against
    whole PG doc keywords" -- where "whole" here = the surviving 100).

tools/pg_keywords.py -- Runtime PG-keyword extractor
======================================================
Per the Iteration-2 spec, PG keywords are NOT pre-stored in Qdrant.  At L2 of
the cascade, an "agent" parses keywords from each candidate doc's chunks on
the fly and uses them as the BM25 corpus for that alert.

This module:
  * Scrolls ``pg_chunks`` for a given ``doc_id`` and concatenates the chunk
    text fields (``text`` if present, falling back to ``text_preview``).
  * Tokenises with the same legal-aware kw_tokenize used elsewhere.
  * Caches results per process keyed by ``doc_id`` so repeated alerts in the
    same run don't pay for re-extraction.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Optional

from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

from tools.logging_setup import get_logger
from tools.retrieval import kw_tokenize, keyword_weight 
log = get_logger("pg_keywords")

PG_CHUNK_COLL = "pg_chunks"

# Import only the shared helpers you now use
 # noqa: E402


# ---------------------------------------------------------------------------
# Process-wide cache: doc_id -> (text_concat, keyword_bag)
# ---------------------------------------------------------------------------
_DOC_TEXT_CACHE: dict[str, str] = {}
_DOC_KEYWORDS_CACHE: dict[str, list[str]] = {}


def _scroll_doc_chunks(
    qdrant: QdrantClient,
    doc_id: str,
    page_size: int = 64,
) -> list[dict]:
    """Pull all chunk payloads for a single PG doc_id.  Returns [] on error."""
    out: list[dict] = []
    offset = None
    while True:
        try:
            points, next_offset = qdrant.scroll(
                collection_name=PG_CHUNK_COLL,
                scroll_filter=Filter(
                    must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
                ),
                limit=page_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            log.error(
                "scroll failed doc_id=%s: %s",
                doc_id,
                exc,
                extra={"step": "pg_kw_scroll"},
            )
            return out

        for p in points:
            pl = p.payload or {}
            out.append(pl)

        offset = next_offset
        if offset is None:
            break

    return out


def _doc_text(qdrant: QdrantClient, doc_id: str) -> str:
    """Concat of ``text`` (preferred) or ``text_preview`` over a doc's chunks."""
    cached = _DOC_TEXT_CACHE.get(doc_id)
    if cached is not None:
        return cached

    chunks = _scroll_doc_chunks(qdrant, doc_id)

    # Sort by chunk_index so the concat is deterministic across runs.
    chunks.sort(key=lambda c: c.get("chunk_index", 0))

    pieces: list[str] = []

    title = next((c.get("doc_title", "") for c in chunks if c.get("doc_title")), "")
    if title:
        pieces.append(title)

    for c in chunks:
        body = c.get("text") or c.get("text_preview") or ""
        if body:
            pieces.append(body)

        heading = c.get("heading") or ""
        if heading:
            pieces.append(heading)

    text = " ".join(pieces)
    _DOC_TEXT_CACHE[doc_id] = text
    return text


def keywords_for(
    qdrant: QdrantClient,
    doc_id: str,
    top_n: int = 200,
) -> list[str]:
    """
    Frequency-ranked keyword bag for a single PG doc, extracted at runtime
    from its ``pg_chunks`` payloads.  Cached per process by doc_id.
    """
    cached = _DOC_KEYWORDS_CACHE.get(doc_id)
    if cached is not None:
        return cached

    text = _doc_text(qdrant, doc_id)
    tokens = kw_tokenize(text)

    if not tokens:
        _DOC_KEYWORDS_CACHE[doc_id] = []
        return []

    freq = Counter(tokens)
    weighted = {k: v * keyword_weight(k) for k, v in freq.items()}
    bag = [k for k, _ in sorted(weighted.items(), key=lambda x: -x[1])[:top_n]]

    _DOC_KEYWORDS_CACHE[doc_id] = bag
    return bag


def keyword_tokens_for(
    qdrant: QdrantClient,
    doc_id: str,
) -> list[str]:
    """
    Return the raw tokenised stream for a doc, suitable for BM25Okapi as a document.
    """
    text = _doc_text(qdrant, doc_id)
    return kw_tokenize(text)


def build_candidate_bm25(
    qdrant: QdrantClient,
    candidate_doc_ids: Iterable[str],
) -> tuple[Optional[BM25Okapi], list[str]]:
    """
    Build a BM25Okapi index over the supplied candidate set.
    Returns ``(bm25, doc_id_order)``.
    """
    doc_ids = list(candidate_doc_ids)
    if not doc_ids:
        return None, []

    corpus: list[list[str]] = []
    kept: list[str] = []

    for did in doc_ids:
        toks = keyword_tokens_for(qdrant, did)
        if toks:
            corpus.append(toks)
            kept.append(did)

    if not corpus:
        return None, []

    log.info(
        "candidate BM25 built docs=%d/%d avg_tokens=%.1f",
        len(kept),
        len(doc_ids),
        sum(len(c) for c in corpus) / max(len(corpus), 1),
        extra={"step": "pg_kw_bm25"},
    )
    return BM25Okapi(corpus), kept


def reset_cache() -> None:
    """Drop all in-process keyword caches. Useful for tests / long jobs."""
    _DOC_TEXT_CACHE.clear()
    _DOC_KEYWORDS_CACHE.clear()