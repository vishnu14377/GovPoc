"""
tools/retrieval_with_bm25.py -- Cascade retrieval WITH BM25 at Level 2
=======================================================================
ONE function: :func:`cascade_retrieve`.

The cascade has three levels.  **BM25 lives at LEVEL 2, not Level 3.**

    +-----+-------------------------------------------------------------+
    | L1  | case_summary_embedding  vs  pg_chunks                       |
    |     | Group hits by parent doc_id; best chunk score per doc.      |
    |     | Top L1_LIMIT docs survive.                                  |
    +-----+-------------------------------------------------------------+
    | L2  | For each L1 survivor, compute TWO signals and combine them: |
    |     |                                                             |
    |     |   * Semantic: case_full_doc_embedding vs pg_chunks          |
    |     |               (filtered to this doc).                       |
    |     |   * BM25    : case_keywords vs PG keywords extracted at     |
    |     |               runtime from this doc's chunk payloads.       |
    |     |                                                             |
    |     | Both signals min-max normalised across the candidate set,   |
    |     | then combined with weights L2_W_SEM / L2_W_BM25.            |
    |     | Top L2_LIMIT docs survive.                                  |
    +-----+-------------------------------------------------------------+
    | L3  | For each L2 survivor, for each case chunk:                  |
    |     |   case_chunk_embedding vs pg_chunks (filtered to doc_id).   |
    |     | Best chunk hit per (case_chunk, pg_doc); keep only those    |
    |     | above L3_MIN_COSINE.  L3 score = sum of kept chunk scores.  |
    |     | NO BM25 at L3 -- BM25 only runs at L2.                      |
    +-----+-------------------------------------------------------------+

Citation safety net runs before L1 (recall-positive only): any PG doc whose
``cite_ids`` overlap the alert / case citations is auto-injected into the
L1 survivor set.  It still has to clear L2 and L3 like everyone else.

Tunable env vars:
    L1_LIMIT                  PG docs surviving L1                 (100)
    L2_LIMIT                  PG docs surviving L2                 (50)
    L3_PER_CHUNK_LIMIT        chunks queried per case chunk in L3  (10)
    RETRIEVAL_TOP_K           max PG docs returned                 (50)
    L1_CHUNK_LIMIT            raw L1 chunk hits before grouping    (500)
    L2_PER_DOC_CHUNK_LIMIT    L2 sem chunks scanned per candidate  (8)
    L1_MIN_COSINE             optional L1 cosine floor             (0.0)
    L3_MIN_COSINE             "strong match" threshold at L3       (0.55)
    L2_W_SEM                  L2 semantic weight                   (0.06)
    L2_W_BM25                 L2 BM25 weight                       (0.08)
    L3_MAX_CASE_CHUNK_QUERIES cap on case chunks driven through L3 (30)
    CITATION_PROMOTE          recall safety net (1=on, 0=off)      (1)
"""

from __future__ import annotations

import os
import time
from collections import defaultdict
from typing import Optional

from qdrant_client import QdrantClient

from tools.logging_setup import get_logger
from tools.retrieval import (
    PG_CHUNK_COLL,
    _DEFAULT_CITE_PROMOTE,
    _DEFAULT_L1_CHUNK_LIMIT,
    _DEFAULT_L1_LIMIT,
    _DEFAULT_L1_MIN_COSINE,
    _DEFAULT_L2_LIMIT,
    _DEFAULT_L2_PER_DOC_CHUNK_LIMIT,
    _DEFAULT_L2_W_BM25,
    _DEFAULT_L2_W_SEM,
    _DEFAULT_L3_MIN_COSINE,
    _DEFAULT_L3_PER_CHUNK,
    _DEFAULT_MAX_CASE_CHUNK_QUERIES,
    _DEFAULT_TOP_K,
    _collection_exists,
    _minmax,
    _normalise_cite_set,
    _qdrant_query,
    _rank_index,
    _scroll_cite_promotions,
    _single_doc_filter,
)

log = get_logger("retrieval_with_bm25")


def cascade_retrieve(
    qdrant: QdrantClient,
    case_summary_embedding: Optional[list[float]],
    case_full_doc_embedding: Optional[list[float]],
    chunk_embeddings: list[list[float]],
    chunk_metadata: list[dict],
    keywords: list[str],
    case_cite_refs: list[str] = None,
    case_cite_defs: list[str] = None,
    alert_cite_refs: list[str] = None,
    alert_cite_defs: list[str] = None,
) -> list[dict]:
    """L1 -> L2 (semantic + BM25) -> L3 cascade.  BM25 is applied at L2."""
    case_cite_refs = case_cite_refs or []
    case_cite_defs = case_cite_defs or []
    alert_cite_refs = alert_cite_refs or []
    alert_cite_defs = alert_cite_defs or []

    # -- Config --------------------------------------------------------------
    l1_limit = int(os.getenv("L1_LIMIT", str(_DEFAULT_L1_LIMIT)))
    l2_limit = int(os.getenv("L2_LIMIT", str(_DEFAULT_L2_LIMIT)))
    l3_per_chunk = int(os.getenv("L3_PER_CHUNK_LIMIT", str(_DEFAULT_L3_PER_CHUNK)))
    top_k = int(os.getenv("RETRIEVAL_TOP_K", str(_DEFAULT_TOP_K)))

    l1_chunk_limit = int(os.getenv("L1_CHUNK_LIMIT", str(_DEFAULT_L1_CHUNK_LIMIT)))
    l2_per_doc_chunks = int(os.getenv(
        "L2_PER_DOC_CHUNK_LIMIT", str(_DEFAULT_L2_PER_DOC_CHUNK_LIMIT),
    ))
    l1_min_cos = float(os.getenv("L1_MIN_COSINE", str(_DEFAULT_L1_MIN_COSINE)))
    l3_min_cos = float(os.getenv("L3_MIN_COSINE", str(_DEFAULT_L3_MIN_COSINE)))

    w_sem = float(os.getenv("L2_W_SEM", str(_DEFAULT_L2_W_SEM)))
    w_bm25 = float(os.getenv("L2_W_BM25", str(_DEFAULT_L2_W_BM25)))

    cite_promote = os.getenv(
        "CITATION_PROMOTE", "1" if _DEFAULT_CITE_PROMOTE else "0",
    ).strip().lower() in ("1", "true", "yes", "on")

    max_chunk_queries = int(os.getenv(
        "L3_MAX_CASE_CHUNK_QUERIES", str(_DEFAULT_MAX_CASE_CHUNK_QUERIES),
    ))

    log.info(
        "cascade config L1=%d L2=%d L3_per_chunk=%d top_k=%d | "
        "l1_chunk_limit=%d l2_per_doc_chunks=%d | "
        "l3_min_cos=%.2f l1_min_cos=%.2f | "
        "L2 weights sem=%.3f bm25=%.3f (BM25 IS AT L2) | "
        "cite_promote=%s",
        l1_limit, l2_limit, l3_per_chunk, top_k,
        l1_chunk_limit, l2_per_doc_chunks,
        l3_min_cos, l1_min_cos, w_sem, w_bm25, cite_promote,
        extra={"step": "cascade_config"},
    )

    if not _collection_exists(qdrant, PG_CHUNK_COLL):
        log.error(
            "Collection '%s' not found -- run `python3 ingest.py <pg.xml>` first.",
            PG_CHUNK_COLL, extra={"step": "cascade_config"},
        )
        return []

    if not case_summary_embedding:
        log.warning("no case_summary_embedding -- L1 will be empty",
                    extra={"step": "cascade_l1"})

    # ----------------------------------------------------------------- L1
    t1 = time.perf_counter()
    log.info("=== LEVEL 1: case_summary_embedding vs pg_chunks ===",
             extra={"step": "cascade_l1"})

    l1_best_score: dict[str, float] = {}
    l1_doc_payload: dict[str, dict] = {}

    if case_summary_embedding:
        hits = _qdrant_query(
            qdrant, PG_CHUNK_COLL, case_summary_embedding,
            limit=l1_chunk_limit,
            score_threshold=l1_min_cos,
        )
        log.info("L1 raw chunk hits=%d (limit=%d, min_cos=%.2f)",
                 len(hits), l1_chunk_limit, l1_min_cos,
                 extra={"step": "cascade_l1"})
        for h in hits:
            did = h["doc_id"]
            cur = l1_best_score.get(did, -1.0)
            if h["cosine_score"] > cur:
                l1_best_score[did] = h["cosine_score"]
                l1_doc_payload[did] = h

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
            if did not in l1_best_score:
                l1_best_score[did] = 0.0
                l1_doc_payload[did] = payload
                via_citation.add(did)
        log.info("citation promote: %d docs added (case cites=%d)",
                 len(via_citation), len(case_cites),
                 extra={"step": "cascade_l1"})

    if not l1_best_score:
        log.warning("L1 produced 0 docs", extra={"step": "cascade_l1"})
        return []

    l1_ranked = sorted(l1_best_score.items(), key=lambda kv: -kv[1])
    l1_ordered_ids = [did for did, _ in l1_ranked]
    l1_rank = _rank_index(l1_ordered_ids)
    l1_survivors = [did for did, _ in l1_ranked[:l1_limit]]

    log.info("L1 survivors=%d (of %d distinct docs) elapsed_ms=%.1f",
             len(l1_survivors), len(l1_best_score),
             (time.perf_counter() - t1) * 1000.0,
             extra={"step": "cascade_l1"})
    log.info("=== L1 docs (top %d) ===",
             min(len(l1_survivors), 40), extra={"step": "cascade_l1"})
    for i, did in enumerate(l1_survivors[:40]):
        title = (l1_doc_payload[did].get("doc_title") or "")[:60]
        tag = " (cite)" if did in via_citation else ""
        log.info("  L1#%d %s cos=%.4f%s | %s", i + 1, did,
                 l1_best_score[did], tag, title,
                 extra={"step": "cascade_l1"})

    # ----------------------------------------------------------------- L2
    # ** BM25 LIVES HERE -- not at L3. **
    t2 = time.perf_counter()
    log.info("=== LEVEL 2 (semantic + BM25): %d candidates ===",
             len(l1_survivors), extra={"step": "cascade_l2"})

    # L2 semantic: full-doc embedding vs pg_chunks (filtered per candidate doc)
    l2_sem_score: dict[str, float] = {did: 0.0 for did in l1_survivors}
    if case_full_doc_embedding and l1_survivors:
        for did in l1_survivors:
            sem_hits = _qdrant_query(
                qdrant, PG_CHUNK_COLL, case_full_doc_embedding,
                limit=l2_per_doc_chunks,
                qfilter=_single_doc_filter(did),
            )
            if sem_hits:
                l2_sem_score[did] = max(h["cosine_score"] for h in sem_hits)
    else:
        log.warning("no case_full_doc_embedding -- L2 semantic falls back to L1 score",
                    extra={"step": "cascade_l2"})
        for did in l1_survivors:
            l2_sem_score[did] = l1_best_score.get(did, 0.0)

    # L2 BM25: runtime PG-keyword extraction over the candidate set.
    from tools.pg_keywords import build_candidate_bm25  # local import to dodge cycle

    bm25_score: dict[str, float] = {did: 0.0 for did in l1_survivors}
    bm25_obj, bm25_doc_order = build_candidate_bm25(qdrant, l1_survivors)
    if bm25_obj is not None and keywords:
        raw = bm25_obj.get_scores(keywords[:200])
        for did, s in zip(bm25_doc_order, raw):
            bm25_score[did] = float(s)
    else:
        log.warning(
            "L2 BM25 skipped -- bm25_built=%s case_keywords=%d",
            bm25_obj is not None, len(keywords),
            extra={"step": "cascade_l2"},
        )

    # Min-max normalise both signals across the candidate set, then combine.
    sem_norm = _minmax(l2_sem_score)
    bm25_norm = _minmax(bm25_score)

    l2_combined: dict[str, float] = {}
    for did in l1_survivors:
        l2_combined[did] = (
            w_sem * sem_norm.get(did, 0.0)
            + w_bm25 * bm25_norm.get(did, 0.0)
        )

    l2_ordered = sorted(l2_combined.items(), key=lambda kv: -kv[1])
    l2_ordered_ids = [did for did, _ in l2_ordered]
    l2_rank = _rank_index(l2_ordered_ids)
    l2_survivors = [did for did, _ in l2_ordered[:l2_limit]]

    bm25_ordered = sorted(bm25_score.items(), key=lambda kv: -kv[1])
    bm25_rank = _rank_index([did for did, _ in bm25_ordered])

    log.info("L2 survivors=%d / %d  elapsed_ms=%.1f  weights sem=%.3f bm25=%.3f",
             len(l2_survivors), len(l1_survivors),
             (time.perf_counter() - t2) * 1000.0, w_sem, w_bm25,
             extra={"step": "cascade_l2"})
    log.info("=== L2 docs (top %d, BM25 ranks shown alongside) ===",
             min(len(l2_survivors), 20), extra={"step": "cascade_l2"})
    for i, did in enumerate(l2_survivors[:20]):
        log.info(
            "  L2#%d %s combined=%.4f sem=%.3f sem_norm=%.3f "
            "bm25(L2)=%.3f bm25_norm=%.3f bm25_rank=%s | %s",
            i + 1, did, l2_combined[did], l2_sem_score[did],
            sem_norm.get(did, 0.0), bm25_score[did], bm25_norm.get(did, 0.0),
            bm25_rank.get(did),
            (l1_doc_payload[did].get("doc_title") or "")[:60],
            extra={"step": "cascade_l2"},
        )

    # ----------------------------------------------------------------- L3
    # L3 is per-chunk semantic only.  BM25 does NOT run at L3.
    t3 = time.perf_counter()
    log.info("=== LEVEL 3 (semantic, per-case-chunk): %d candidates ===",
             len(l2_survivors), extra={"step": "cascade_l3"})

    if not chunk_embeddings:
        log.warning("no case chunk embeddings -- L3 cannot run; "
                    "returning L2 survivors as-is",
                    extra={"step": "cascade_l3"})
        l3_score: dict[str, float] = {did: l2_combined[did] for did in l2_survivors}
        l3_evidence: dict[str, list[dict]] = {did: [] for did in l2_survivors}
    else:
        chunk_indices = list(range(len(chunk_embeddings)))
        if len(chunk_indices) > max_chunk_queries:
            step = len(chunk_indices) / max_chunk_queries
            chunk_indices = [chunk_indices[int(i * step)]
                             for i in range(max_chunk_queries)]
            log.info("L3 sampling %d/%d case chunks (cap=%d)",
                     len(chunk_indices), len(chunk_embeddings), max_chunk_queries,
                     extra={"step": "cascade_l3"})

        l3_score = defaultdict(float)
        l3_evidence_raw: dict[str, dict[int, dict]] = defaultdict(dict)

        for did in l2_survivors:
            doc_filter = _single_doc_filter(did)
            for ci in chunk_indices:
                emb = chunk_embeddings[ci]
                hits = _qdrant_query(
                    qdrant, PG_CHUNK_COLL, emb,
                    limit=l3_per_chunk,
                    qfilter=doc_filter,
                )
                if not hits:
                    continue
                best = max(hits, key=lambda h: h["cosine_score"])
                if best["cosine_score"] < l3_min_cos:
                    continue

                cm = chunk_metadata[ci] if ci < len(chunk_metadata) else {}
                evidence = {
                    "chunk_index": ci,
                    "cosine_score": best["cosine_score"],
                    "text_preview": (cm.get("text_preview", "") or "")[:400],
                    "pg_section_id": best.get("section_id", ""),
                    "pg_heading": best.get("heading", ""),
                    "pg_text_preview": best.get("text_preview", "")[:400],
                }
                prev = l3_evidence_raw[did].get(ci)
                if prev is None or best["cosine_score"] > prev["cosine_score"]:
                    l3_evidence_raw[did][ci] = evidence

        for did, ev_map in l3_evidence_raw.items():
            l3_score[did] = sum(e["cosine_score"] for e in ev_map.values())

        l3_evidence = {
            did: sorted(ev_map.values(), key=lambda e: -e["cosine_score"])
            for did, ev_map in l3_evidence_raw.items()
        }

    l3_kept = [did for did, s in l3_score.items() if s > 0]
    l3_ordered = sorted(l3_kept, key=lambda d: -l3_score[d])
    l3_rank = _rank_index(l3_ordered)

    log.info("L3 docs_with_strong_match=%d / %d elapsed_ms=%.1f",
             len(l3_kept), len(l2_survivors),
             (time.perf_counter() - t3) * 1000.0,
             extra={"step": "cascade_l3"})

    # ----------------------------------------------------------------- Assemble
    final_ids = l3_ordered[:top_k]

    results: list[dict] = []
    for did in final_ids:
        payload = l1_doc_payload.get(did, {})
        stage_scores = {
            "l1_cosine": round(l1_best_score.get(did, 0.0), 4),
            "l2_sem": round(l2_sem_score.get(did, 0.0), 4),
            "l2_bm25": round(bm25_score.get(did, 0.0), 4),
            "l2_combined": round(l2_combined.get(did, 0.0), 4),
            "l3_score": round(l3_score.get(did, 0.0), 4),
        }
        stage_ranks = {
            "l1": l1_rank.get(did),
            "l2": l2_rank.get(did),
            "bm25": bm25_rank.get(did),  # BM25 rank from L2
            "l3": l3_rank.get(did),
        }
        results.append({
            "doc_id": did,
            "doc_title": payload.get("doc_title", ""),
            "cite_ids": payload.get("cite_ids", []),
            "jurisdiction": payload.get("jurisdiction", ""),
            "source_file": payload.get("source_file", ""),
            "score": stage_scores["l3_score"],
            "matched_paragraphs": l3_evidence.get(did, []),
            "para_match_count": len(l3_evidence.get(did, [])),
            "stage_scores": stage_scores,
            "stage_ranks": stage_ranks,
            "via_citation": did in via_citation,
        })

    log.info("FINAL results=%d (top_k=%d)", len(results), top_k,
             extra={"step": "cascade_done"})
    log.info("=== L3 / FINAL docs (top %d) ===",
             min(len(results), 15), extra={"step": "cascade_done"})
    for i, r in enumerate(results[:15]):
        sr, ss = r["stage_ranks"], r["stage_scores"]
        log.info(
            "[#%d] %s score=%.4f | L1#%s/%.3f L2#%s/%.3f BM25(L2)#%s/%.3f L3#%s/%.3f | %s",
            i + 1, r["doc_id"], r["score"],
            sr["l1"], ss["l1_cosine"],
            sr["l2"], ss["l2_combined"],
            sr["bm25"], ss["l2_bm25"],
            sr["l3"], ss["l3_score"],
            (r["doc_title"] or "")[:60],
            extra={"step": "cascade_done"},
        )

    return results
