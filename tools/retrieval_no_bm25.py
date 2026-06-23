"""
tools/retrieval_no_bm25.py -- Semantic-only retrieval (NO BM25)
=================================================================
ONE function: :func:`semantic_retrieve`.

What it does:
    Single-pass cosine search of the case summary embedding against the
    section-level ``pg_chunks`` Qdrant collection.  Hits are grouped by parent
    ``doc_id`` (best chunk per doc wins) and the top-K docs are returned.

What it does NOT do (compare with ``tools.retrieval_with_bm25``):
    * No BM25 / keyword scoring at all
    * No L2 re-scoring stage
    * No L3 per-chunk fan-out
    * No reliance on case keywords or chunk embeddings

Inputs accepted but unused (kept so the agent layer signature stays uniform
across both retrieval modules):
    chunk_metadata, case_full_doc_embedding, chunk_embeddings, keywords

Tunable env vars:
    RETRIEVAL_TOP_K        max PG docs returned                    (50)
    L1_CHUNK_LIMIT         raw chunk hits before grouping          (500)
    L1_MIN_COSINE          optional cosine floor                   (0.0)
    CITATION_PROMOTE       recall safety net (1=on, 0=off)         (1)
"""

from __future__ import annotations

import os
import time
from typing import Optional

from qdrant_client import QdrantClient

from tools.logging_setup import get_logger
from tools.retrieval import (
    PG_CHUNK_COLL,
    _DEFAULT_CITE_PROMOTE,
    _DEFAULT_L1_CHUNK_LIMIT,
    _DEFAULT_L1_MIN_COSINE,
    _DEFAULT_TOP_K,
    _collection_exists,
    _normalise_cite_set,
    _qdrant_query,
    _rank_index,
    _scroll_cite_promotions,
)

log = get_logger("retrieval_no_bm25")


def semantic_retrieve(
    qdrant: QdrantClient,
    case_summary_embedding: Optional[list[float]],
    chunk_metadata: list[dict] = None,
    case_cite_refs: list[str] = None,
    case_cite_defs: list[str] = None,
    alert_cite_refs: list[str] = None,
    alert_cite_defs: list[str] = None,
) -> list[dict]:
    """Single-pass semantic search.  See module docstring for full spec."""
    case_cite_refs = case_cite_refs or []
    case_cite_defs = case_cite_defs or []
    alert_cite_refs = alert_cite_refs or []
    alert_cite_defs = alert_cite_defs or []

    top_k = int(os.getenv("RETRIEVAL_TOP_K", str(_DEFAULT_TOP_K)))
    chunk_limit = int(os.getenv("L1_CHUNK_LIMIT", str(_DEFAULT_L1_CHUNK_LIMIT)))
    min_cos = float(os.getenv("L1_MIN_COSINE", str(_DEFAULT_L1_MIN_COSINE)))
    cite_promote = os.getenv(
        "CITATION_PROMOTE", "1" if _DEFAULT_CITE_PROMOTE else "0",
    ).strip().lower() in ("1", "true", "yes", "on")

    log.info(
        "semantic-only (no BM25) config top_k=%d chunk_limit=%d "
        "min_cos=%.2f cite_promote=%s",
        top_k, chunk_limit, min_cos, cite_promote,
        extra={"step": "semantic_config"},
    )

    if not _collection_exists(qdrant, PG_CHUNK_COLL):
        log.error(
            "Collection '%s' not found -- run `python3 ingest.py <pg.xml>` first.",
            PG_CHUNK_COLL, extra={"step": "semantic_config"},
        )
        return []

    if not case_summary_embedding:
        log.warning("no case_summary_embedding -- semantic search empty",
                    extra={"step": "semantic"})
        return []

    t0 = time.perf_counter()
    hits = _qdrant_query(
        qdrant, PG_CHUNK_COLL, case_summary_embedding,
        limit=chunk_limit,
        score_threshold=min_cos,
    )
    log.info("semantic raw chunk hits=%d", len(hits),
             extra={"step": "semantic"})

    # Best chunk per doc.
    doc_score: dict[str, float] = {}
    doc_payload: dict[str, dict] = {}
    doc_best_hit: dict[str, dict] = {}
    for h in hits:
        did = h["doc_id"]
        cur = doc_score.get(did, -1.0)
        if h["cosine_score"] > cur:
            doc_score[did] = h["cosine_score"]
            doc_payload[did] = h
            doc_best_hit[did] = h

    # Citation safety net (recall-positive only).
    case_cites = (
        _normalise_cite_set(case_cite_refs)
        | _normalise_cite_set(case_cite_defs)
        | _normalise_cite_set(alert_cite_refs)
        | _normalise_cite_set(alert_cite_defs)
    )
    via_citation: set[str] = set()
    if cite_promote and case_cites:
        promoted = _scroll_cite_promotions(qdrant, case_cites)
        for did, payload in promoted.items():
            if did not in doc_score:
                doc_score[did] = 0.0
                doc_payload[did] = payload
                doc_best_hit[did] = {}
                via_citation.add(did)
        log.info("citation promote: %d docs added (case cites=%d)",
                 len(via_citation), len(case_cites),
                 extra={"step": "semantic"})

    if not doc_score:
        log.warning("semantic search returned 0 docs",
                    extra={"step": "semantic"})
        return []

    ordered = sorted(doc_score.items(), key=lambda kv: -kv[1])
    rank = _rank_index([did for did, _ in ordered])
    final_ids = [did for did, _ in ordered[:top_k]]

    results: list[dict] = []
    for did in final_ids:
        payload = doc_payload.get(did, {})
        best = doc_best_hit.get(did) or {}
        score = doc_score.get(did, 0.0)
        evidence: list[dict] = []
        if best:
            evidence.append({
                "chunk_index": -1,
                "cosine_score": round(float(best.get("cosine_score", score)), 4),
                "text_preview": "",
                "pg_section_id": best.get("section_id", ""),
                "pg_heading": best.get("heading", ""),
                "pg_text_preview": (best.get("text_preview", "") or "")[:400],
            })
        stage_scores = {
            "l1_cosine": round(score, 4),
            "l2_sem": 0.0,
            "l2_bm25": 0.0,
            "l2_combined": round(score, 4),
            "l3_score": round(score, 4),
        }
        stage_ranks = {
            "l1": rank.get(did),
            "l2": rank.get(did),
            "bm25": None,  # BM25 disabled in this module
            "l3": rank.get(did),
        }
        results.append({
            "doc_id": did,
            "doc_title": payload.get("doc_title", ""),
            "cite_ids": payload.get("cite_ids", []),
            "jurisdiction": payload.get("jurisdiction", ""),
            "source_file": payload.get("source_file", ""),
            "score": round(score, 4),
            "matched_paragraphs": evidence,
            "para_match_count": len(evidence),
            "stage_scores": stage_scores,
            "stage_ranks": stage_ranks,
            "via_citation": did in via_citation,
        })

    log.info(
        "semantic results=%d (top_k=%d) elapsed_ms=%.1f",
        len(results), top_k, (time.perf_counter() - t0) * 1000.0,
        extra={"step": "semantic_done"},
    )
    log.info("=== PG documents retrieved (semantic, %d total) ===",
             len(results), extra={"step": "semantic_done"})
    for i, r in enumerate(results):
        cite_tag = " (cite)" if r.get("via_citation") else ""
        log.info(
            "  #%d %s cos=%.4f%s | %s",
            i + 1, r["doc_id"], r["score"], cite_tag,
            (r.get("doc_title") or "")[:80],
            extra={"step": "semantic_done"},
        )
    return results
