"""
tools/government_retrieval.py -- Government Alert Multi-Source Retrieval
=========================================================================
ONE function: :func:`government_retrieve`.

Iteration 2B -- Cap 100 (or uncap) + median-by-rank cutoffs (L1, L2)
              + L2 genuine RAG filter + L3 chunk search
              + normalized log format + true per-level ranks

Level 1: Multi-source RAG search
    Each Prompt 2 output embedding searched against all PG chunks
    Results combined + boosted when found by multiple sources
    Either hard cap at top 100 (RETRIEVAL_TOP_K), OR (2B) uncap and
    apply a median-by-rank cutoff (keep the top half, drop bottom half)

Level 2: Full document embedding RAG filter (genuine filter not re-rank)
    Full fetched document text embedded as ONE vector
    Searched against ONLY the Level 1 survivors
    Returns only docs that get a hit (natural filtering)
    Final score = (GOV_L1_WEIGHT * l1_score) + (GOV_L2_WEIGHT * l2_score)
    (2B) optional median-by-rank cutoff after the filter

Level 3: Source document chunk search
    Source document chunked into pieces with overlap
    Each chunk searched against ONLY L2 survivors
    PG docs matching any chunk are kept
    Best chunk score per PG doc kept
    Optional cosine floor (GOV_L3_MIN_COSINE) drops weak L3 matches

Tunable env vars:
    RETRIEVAL_TOP_K         L1 hard cap                          (100)
    L1_CHUNK_LIMIT          raw chunk hits per source search     (500)
    GOV_MIN_COSINE          optional cosine floor for L1         (0.0)
    GOV_BOOST_MULTIPLIER    repeated-source boost multiplier     (1.25)
    GOV_L1_MEDIAN_CUT       (2B) 1 = uncap L1 + keep top half     (0)
                            by rank; 0 = use the hard cap
    GOV_L2_MEDIAN_CUT       (2B) 1 = keep top half of L2          (0)
                            survivors by rank before L3
    GOV_L2_ENABLED          enable Level 2                       (1)
    GOV_L2_WEIGHT           Level 2 score weight                 (0.4)
    GOV_L1_WEIGHT           Level 1 score weight                 (0.6)
    L2_CHUNK_LIMIT          chunk hits per L2 search             (100)
    GOV_L3_ENABLED          enable Level 3 chunk search          (1)
    GOV_L3_CHUNK_SIZE       source doc chunk size chars          (2500)
    GOV_L3_CHUNK_OVERLAP    source doc chunk overlap chars       (400)
    GOV_L3_CHUNK_LIMIT      chunk hits per L3 search             (100)
    GOV_L3_MIN_COSINE       optional cosine floor for L3 keep    (0.0)
                            docs whose best L3 chunk score is
                            below this are dropped before matching
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Optional

from qdrant_client import QdrantClient

from tools.embeddings import get_qdrant, encode_texts_as_query
from tools.logging_setup import get_logger
from tools.retrieval import (
    PG_CHUNK_COLL,
    _collection_exists,
    _qdrant_query,
    _qdrant_query_batch,
    _rank_index,
    _doc_filter,
)
from tools.chunking import chunk_text

log = get_logger("government_retrieval")


@dataclass
class SourceSearchResult:
    source_url: str
    source_title: str
    candidates: list[dict]
    search_count: int
    elapsed_ms: float


@dataclass
class PGCandidate:
    doc_id: str
    doc_title: str
    best_score: float
    combined_score: float
    found_by: list[str]
    found_by_titles: list[str]
    hit_count: int
    boosted: bool
    chunk_scores: dict
    l2_score: float = 0.0
    l3_score: float = 0.0
    final_score: float = 0.0
    l2_searched: bool = False
    l3_searched: bool = False
    l3_best_chunk_idx: int = -1
    l1_rank: int = 0
    l2_rank: int = 0
    l3_rank: int = 0


@dataclass
class GovRetrievalResult:
    candidates: list[PGCandidate]
    total_sources: int
    accessible_sources: int
    total_raw_hits: int
    source_results: list[SourceSearchResult]
    elapsed_ms: float
    l2_enabled: bool = False
    l2_sources_used: int = 0
    l3_enabled: bool = False
    l3_chunks_used: int = 0
    l1_total: int = 0
    l2_total: int = 0
    l3_total: int = 0


def _valid_embedding(embedding: Optional[list[float]]) -> bool:
    return bool(embedding) and isinstance(embedding, list)


def _median_rank_cut(
    candidates: list[PGCandidate],
    level_name: str,
) -> list[PGCandidate]:
    """
    Median-by-rank cutoff (Iteration 2B).

    Keeps the top half of the list by rank, drops the bottom half.
    The list is assumed to be ALREADY SORTED best-first by the caller.

    For N candidates, keeps ranks 1..ceil(N/2). The ceiling means when N
    is odd we keep the extra one (recall-safer). With N <= 1 nothing is
    cut. Returns the kept slice (order preserved).
    """
    n = len(candidates)
    if n <= 1:
        log.info(
            "%s median cut skipped n=%d (nothing to cut)",
            level_name, n,
            extra={"step": "gov_median_cut"},
        )
        return candidates

    keep = math.ceil(n / 2)
    kept = candidates[:keep]
    log.info(
        "%s median cut input=%d keep_top=%d dropped=%d",
        level_name, n, keep, n - keep,
        extra={"step": "gov_median_cut"},
    )
    return kept


def _all_pg_docs_as_candidates(qdrant) -> list:
    """Return every PG doc in the collection as an unscored PGCandidate.
    Used when GOV_L1_ENABLED=0 so the next level searches the whole DB."""
    from qdrant_client import models as _qm
    seen: dict[str, dict] = {}
    offset = None
    while True:
        points, offset = qdrant.scroll(
            collection_name=PG_CHUNK_COLL,
            limit=1000, offset=offset,
            with_payload=True, with_vectors=False,
        )
        for p in points:
            pl = p.payload or {}
            did = pl.get("doc_id")
            if did and did not in seen:
                seen[did] = pl
        if offset is None:
            break
    candidates = []
    for did, pl in seen.items():
        c = PGCandidate(
            doc_id=did,
            doc_title=pl.get("doc_title", ""),
            best_score=0.0,
            combined_score=0.0,
            found_by=[],
            found_by_titles=[],
            hit_count=0,
            boosted=False,
            chunk_scores={},
        )
        candidates.append(c)
    return candidates


def _search_one_source(
    qdrant: QdrantClient,
    embedding: list[float],
    source_url: str,
    source_title: str,
    chunk_limit: int,
    min_cosine: float,
) -> SourceSearchResult:
    """Search one source summary embedding against all PG chunks."""
    t0 = time.perf_counter()
    try:
        log.info(
            "source search start source_title=%s chunk_limit=%d min_cosine=%.2f",
            source_title, chunk_limit, min_cosine,
            extra={"step": "gov_retrieval_source"},
        )

        hits = _qdrant_query(
            qdrant, PG_CHUNK_COLL, embedding,
            limit=chunk_limit,
            score_threshold=min_cosine,
        )

        doc_score: dict[str, float] = {}
        doc_payload: dict[str, dict] = {}

        for hit in hits:
            did = hit["doc_id"]
            if hit["cosine_score"] > doc_score.get(did, -1.0):
                doc_score[did] = hit["cosine_score"]
                doc_payload[did] = hit

        candidates = []
        for did, score in sorted(doc_score.items(), key=lambda kv: -kv[1]):
            payload = doc_payload.get(did, {})
            candidates.append({
                "doc_id": did,
                "doc_title": payload.get("doc_title", ""),
                "score": round(float(score), 4),
            })

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        log.info(
            "source search done source_title=%s raw_hits=%d docs=%d top_score=%.4f elapsed_ms=%.1f",
            source_title, len(hits), len(candidates),
            candidates[0]["score"] if candidates else 0.0, elapsed_ms,
            extra={"step": "gov_retrieval_source"},
        )

        return SourceSearchResult(
            source_url=source_url, source_title=source_title,
            candidates=candidates, search_count=len(hits), elapsed_ms=elapsed_ms,
        )

    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        log.error("source search failed source_title=%s error=%s", source_title, exc,
                  extra={"step": "gov_retrieval_source"})
        return SourceSearchResult(
            source_url=source_url, source_title=source_title,
            candidates=[], search_count=0, elapsed_ms=elapsed_ms,
        )


def _combine_and_boost(
    source_results: list[SourceSearchResult],
    top_k: int,
    boost_multiplier: float = 1.25,
    median_cut: bool = False,
) -> list[PGCandidate]:
    """
    Combine per-source results into one boosted candidate list.

    If median_cut is True (Iteration 2B): do NOT apply the hard top_k
    cap -- keep all grouped docs, then keep the top half by rank.
    Otherwise: hard cap at top_k (original behaviour).
    """
    grouped: dict[str, dict] = {}

    for source_result in source_results:
        for candidate in source_result.candidates:
            did = candidate.get("doc_id", "")
            if not did:
                continue
            score = float(candidate.get("score", 0.0))
            if did not in grouped:
                grouped[did] = {
                    "doc_id": did,
                    "doc_title": candidate.get("doc_title", ""),
                    "best_score": score,
                    "found_by": [],
                    "found_by_titles": [],
                    "chunk_scores": {},
                }
            grouped[did]["best_score"] = max(grouped[did]["best_score"], score)
            if source_result.source_url not in grouped[did]["found_by"]:
                grouped[did]["found_by"].append(source_result.source_url)
            if source_result.source_title not in grouped[did]["found_by_titles"]:
                grouped[did]["found_by_titles"].append(source_result.source_title)
            key = source_result.source_url or source_result.source_title
            grouped[did]["chunk_scores"][key] = max(
                grouped[did]["chunk_scores"].get(key, 0.0), score
            )

    combined: list[PGCandidate] = []
    boosted_count = 0

    for item in grouped.values():
        hit_count = len(item["found_by_titles"])
        boosted = hit_count > 1
        if boosted:
            boosted_count += 1
        best_score = float(item["best_score"])
        combined_score = best_score * (boost_multiplier ** max(hit_count - 1, 0))
        combined.append(PGCandidate(
            doc_id=item["doc_id"],
            doc_title=item["doc_title"],
            best_score=round(best_score, 4),
            combined_score=round(combined_score, 4),
            found_by=item["found_by"],
            found_by_titles=item["found_by_titles"],
            hit_count=hit_count,
            boosted=boosted,
            chunk_scores=item["chunk_scores"],
            l2_score=0.0,
            l3_score=0.0,
            final_score=round(combined_score, 4),
        ))

    combined.sort(key=lambda c: -c.combined_score)

    log.info(
        "combined candidates total=%d boosted=%d top_k=%d median_cut=%s",
        len(combined), boosted_count, top_k, median_cut,
        extra={"step": "gov_retrieval_combine"},
    )

    # ----------------------------------------------------------------
    # Iteration 2B: uncap + median-by-rank, OR original hard cap
    # ----------------------------------------------------------------
    if median_cut:
        # No hard cap -- keep all grouped docs, then keep the top half.
        capped = _median_rank_cut(combined, "L1")
    else:
        # Hard cap at top_k (0 means no cap -- return all)
        capped = combined[:top_k] if top_k > 0 else combined

    # --- record L1 rank + log Level 1 findings (normalized log format) ---
    log.info("=== L1 findings (top %d) ===", len(capped),
             extra={"step": "gov_l1_findings"})
    for i, c in enumerate(capped):
        c.l1_rank = i + 1
        log.info("L1#%d %s cos=%.4f", i + 1, c.doc_id, c.best_score,
                 extra={"step": "gov_l1_findings"})

    return capped


def _level2_rag_filter(
    qdrant: QdrantClient,
    l1_candidates: list[PGCandidate],
    full_doc_embeddings: list[list[float]],
    l1_weight: float,
    l2_weight: float,
    chunk_limit: int,
    median_cut: bool = False,
) -> list[PGCandidate]:
    """
    Level 2 -- Genuine RAG filter using full document embedding.

    Unlike re-ranking, this only keeps candidates that appear in the
    Qdrant hits. Candidates with no L2 hit are DROPPED.

    If median_cut is True (Iteration 2B): after the natural filter,
    also keep only the top half of survivors by rank.

    Final score = (l1_weight * l1_combined_score) + (l2_weight * l2_score)
    """
    t0 = time.perf_counter()

    if not l1_candidates or not full_doc_embeddings:
        log.info("level2 skipped", extra={"step": "gov_l2"})
        return l1_candidates

    candidate_doc_ids = [c.doc_id for c in l1_candidates]

    log.info(
        "level2 start l1_candidates=%d full_doc_embeddings=%d",
        len(candidate_doc_ids), len(full_doc_embeddings),
        extra={"step": "gov_l2"},
    )

    # Track best L2 score per candidate
    l2_scores: dict[str, float] = {}

    # BATCHED: all full-doc embeddings searched in ONE query_batch_points call
    # instead of one query_points call per embedding. Results identical -- same
    # vectors, same filter, same limit; only the round-trip count changes.
    candidate_id_set = set(candidate_doc_ids)
    doc_filter = _doc_filter(candidate_doc_ids)
    valid_full_embeddings = [e for e in full_doc_embeddings if _valid_embedding(e)]

    batched_hits = _qdrant_query_batch(
        qdrant, PG_CHUNK_COLL, valid_full_embeddings,
        limit=chunk_limit,
        score_threshold=0.0,          # no threshold -- see everything
        qfilter=doc_filter,
    )
    for idx, hits in enumerate(batched_hits):
        for hit in hits:
            did = hit.get("doc_id", "")
            if did in candidate_id_set:
                score = float(hit.get("cosine_score", 0.0))
                l2_scores[did] = max(l2_scores.get(did, 0.0), score)
        log.info(
            "level2 source_%d hits=%d unique_docs_scored=%d",
            idx + 1, len(hits), len(l2_scores),
            extra={"step": "gov_l2"},
        )

    # ----------------------------------------------------------------
    # KEY CHANGE: Only keep candidates that got an L2 hit
    # Candidates with no L2 hit are dropped (genuine filtering)
    # ----------------------------------------------------------------
    l2_survivors: list[PGCandidate] = []
    dropped = 0

    for candidate in l1_candidates:
        l2_score = l2_scores.get(candidate.doc_id, None)
        if l2_score is None:
            # No L2 hit -- drop this candidate
            dropped += 1
            continue
        candidate.l2_score = round(l2_score, 4)
        candidate.l2_searched = True
        candidate.final_score = round(
            (l1_weight * candidate.combined_score) + (l2_weight * l2_score), 4
        )
        l2_survivors.append(candidate)

    # Sort by final score
    l2_survivors.sort(key=lambda c: -c.final_score)

    # ----------------------------------------------------------------
    # Iteration 2B: optional median-by-rank cut after the filter
    # ----------------------------------------------------------------
    if median_cut:
        l2_survivors = _median_rank_cut(l2_survivors, "L2")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    log.info(
        "level2 done l1_input=%d l2_survivors=%d dropped=%d median_cut=%s elapsed_ms=%.1f",
        len(l1_candidates), len(l2_survivors), dropped, median_cut, elapsed_ms,
        extra={"step": "gov_l2"},
    )

    # --- record L2 rank + log Level 2 findings (normalized log format) ---
    log.info("=== L2 findings (top %d) ===", len(l2_survivors),
             extra={"step": "gov_l2_findings"})
    for i, c in enumerate(l2_survivors):
        c.l2_rank = i + 1
        log.info("L2#%d %s sem=%.4f", i + 1, c.doc_id, c.l2_score,
                 extra={"step": "gov_l2_findings"})

    return l2_survivors


def _level3_chunk_search(
    qdrant: QdrantClient,
    l2_candidates: list[PGCandidate],
    fetched_texts: list[str],
    chunk_size: int,
    chunk_overlap: int,
    chunk_limit: int,
    l3_min_cosine: float = 0.0,
) -> list[PGCandidate]:
    """
    Level 3 -- Source document chunk search.

    Chunks the fetched source documents into pieces.
    Each chunk is searched against ONLY the L2 survivors.
    PG docs that match ANY chunk are kept.
    Best chunk score per PG doc is kept.

    A doc is kept only if it got an L3 hit AND its best chunk score is
    >= l3_min_cosine. With l3_min_cosine=0.0 this floor is inactive
    (every doc with any hit survives -- original behaviour).
    """
    t0 = time.perf_counter()

    if not l2_candidates or not fetched_texts:
        log.info("level3 skipped no candidates or no fetched texts",
                 extra={"step": "gov_l3"})
        return l2_candidates

    candidate_doc_ids = [c.doc_id for c in l2_candidates]

    log.info(
        "level3 start l2_candidates=%d fetched_texts=%d chunk_size=%d l3_min_cosine=%.2f",
        len(candidate_doc_ids), len(fetched_texts), chunk_size, l3_min_cosine,
        extra={"step": "gov_l3"},
    )

    # Build all chunks from all fetched source documents
    all_chunk_texts: list[str] = []
    for text_idx, text in enumerate(fetched_texts):
        if not text or not text.strip():
            continue
        chunks = chunk_text(
            text=text,
            doc_id=f"gov_source_{text_idx}",
            chunk_size=chunk_size,
            overlap=chunk_overlap,
        )
        all_chunk_texts.extend([c.text for c in chunks])
        log.info(
            "level3 source_%d chunks=%d total_chars=%d",
            text_idx + 1, len(chunks), len(text),
            extra={"step": "gov_l3"},
        )

    if not all_chunk_texts:
        log.info("level3 no chunks produced", extra={"step": "gov_l3"})
        return l2_candidates

    log.info(
        "level3 total_chunks=%d embedding now",
        len(all_chunk_texts),
        extra={"step": "gov_l3"},
    )

    # Embed all chunks at once
    try:
        chunk_vectors = encode_texts_as_query(all_chunk_texts)
    except Exception as exc:
        log.error("level3 embedding failed: %s", exc, extra={"step": "gov_l3"})
        return l2_candidates

    # Track best L3 score per PG doc across all chunks
    l3_scores: dict[str, float] = {}
    l3_best_chunk: dict[str, int] = {}
    doc_filter = _doc_filter(candidate_doc_ids)

    # BATCHED: all chunk vectors searched in ONE query_batch_points call
    # instead of one query_points call per chunk. Results identical -- same
    # vectors, same filter, same limit; only the round-trip count changes.
    candidate_id_set = set(candidate_doc_ids)
    # chunk_vectors is a numpy array (from encode_texts_as_query); convert each
    # row to a plain list, exactly as the original per-vector .tolist() did.
    chunk_vector_lists = [cv.tolist() for cv in chunk_vectors]

    batched_hits = _qdrant_query_batch(
        qdrant, PG_CHUNK_COLL, chunk_vector_lists,
        limit=chunk_limit,
        score_threshold=0.0,          # no threshold -- see everything
        qfilter=doc_filter,
    )
    for chunk_idx, hits in enumerate(batched_hits):
        for hit in hits:
            did = hit.get("doc_id", "")
            if did in candidate_id_set:
                score = float(hit.get("cosine_score", 0.0))
                if score > l3_scores.get(did, 0.0):
                    l3_scores[did] = score
                    l3_best_chunk[did] = chunk_idx
        if (chunk_idx + 1) % 5 == 0:
            log.info(
                "level3 chunk_%d/%d hits=%d unique_docs_so_far=%d",
                chunk_idx + 1, len(all_chunk_texts), len(hits), len(l3_scores),
                extra={"step": "gov_l3"},
            )

    # ----------------------------------------------------------------
    # KEY: Only keep candidates that got an L3 hit AND clear the floor
    # Candidates with no L3 hit are dropped.
    # Candidates whose best L3 score < l3_min_cosine are dropped.
    # (l3_min_cosine=0.0 keeps the original "any hit survives" behaviour.)
    # ----------------------------------------------------------------
    l3_survivors: list[PGCandidate] = []
    dropped_no_hit = 0
    dropped_below_floor = 0

    # GOV_L3_KEEP_ALL=1 turns L3 into a pure re-ranker: L2 survivors with no
    # source-doc chunk hit are kept (score 0, ranked last) instead of dropped.
    # This recovers semantically-relevant docs (high L1/L2) that simply don't
    # appear in the fetched source text -- a major recall lever.
    l3_keep_all = os.getenv("GOV_L3_KEEP_ALL", "0") == "1"

    for candidate in l2_candidates:
        l3_score = l3_scores.get(candidate.doc_id, None)
        if l3_score is None:
            if l3_keep_all:
                l3_score = 0.0
            else:
                dropped_no_hit += 1
                continue
        if l3_score < l3_min_cosine:
            dropped_below_floor += 1
            continue
        candidate.l3_score = round(l3_score, 4)
        candidate.l3_searched = True
        candidate.l3_best_chunk_idx = l3_best_chunk.get(candidate.doc_id, -1)
        l3_survivors.append(candidate)

    # Sort by L3 score
    l3_survivors.sort(key=lambda c: -c.l3_score)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    log.info(
        "level3 done l2_input=%d l3_survivors=%d dropped_no_hit=%d "
        "dropped_below_floor=%d l3_min_cosine=%.2f chunks_used=%d elapsed_ms=%.1f",
        len(l2_candidates), len(l3_survivors), dropped_no_hit,
        dropped_below_floor, l3_min_cosine,
        len(all_chunk_texts), elapsed_ms,
        extra={"step": "gov_l3"},
    )

    # --- record L3 rank (list already sorted by l3_score) ---
    for i, c in enumerate(l3_survivors):
        c.l3_rank = i + 1

    return l3_survivors


def government_retrieve(
    source_summaries: list[dict],
    top_k: int = 100,
    min_score: float = 0.0,
    full_doc_embeddings: Optional[list[list[float]]] = None,
    fetched_texts: Optional[list[str]] = None,
) -> GovRetrievalResult:
    """
    Run Government multi-source retrieval.

    Flow:
        Level 1  -> top candidates (cap OR uncap+median, 2B)
        Level 2  -> genuine RAG filter (+ optional median cut, 2B)
        Level 3  -> chunk search (source doc chunks vs L2 survivors)
        Output   -> L3 survivors go to Matching Agent

    Args:
        source_summaries:      List of dicts with embedding, source_url, source_title
        top_k:                 Hard cap for L1 (default 100)
        min_score:             Minimum cosine floor for L1
        full_doc_embeddings:   Full document embeddings for L2
        fetched_texts:         Raw fetched document texts for L3 chunking
    """
    t0 = time.perf_counter()

    # L1 hard cap -- how many docs Level 1 returns
    # Uses GOV_L1_TOP_K first, falls back to RETRIEVAL_TOP_K, then default 100
    l1_cap = int(
        os.getenv("GOV_L1_TOP_K") or
        os.getenv("RETRIEVAL_TOP_K") or
        str(top_k or 100)
    )
    env_top_k = l1_cap  # alias for _combine_and_boost

    chunk_limit = int(os.getenv("L1_CHUNK_LIMIT", "500"))
    min_cosine = float(os.getenv("GOV_MIN_COSINE", str(min_score or 0.0)))
    boost_multiplier = float(os.getenv("GOV_BOOST_MULTIPLIER", "1.25"))

    # Iteration 2B median-by-rank cutoffs (default OFF)
    l1_median_cut = os.getenv("GOV_L1_MEDIAN_CUT", "0") == "1"
    l2_median_cut = os.getenv("GOV_L2_MEDIAN_CUT", "0") == "1"

    # Level 1 toggle. When OFF, L1 does not filter -- instead the FULL PG
    # corpus becomes the candidate set, so the next enabled level searches
    # the whole DB on its own. (L2/L3 OFF = passthrough; L1 OFF = whole-DB.)
    l1_enabled = os.getenv("GOV_L1_ENABLED", "1") == "1"

    # Level 2 config
    l2_enabled = os.getenv("GOV_L2_ENABLED", "1") == "1"
    l2_weight = float(os.getenv("GOV_L2_WEIGHT", "0.4"))
    l1_weight = float(os.getenv("GOV_L1_WEIGHT", "0.6"))
    l2_chunk_limit = int(os.getenv("L2_CHUNK_LIMIT", "100"))

    # Level 3 config
    l3_enabled = os.getenv("GOV_L3_ENABLED", "1") == "1"
    l3_chunk_size = int(os.getenv("GOV_L3_CHUNK_SIZE", "2500"))
    l3_chunk_overlap = int(os.getenv("GOV_L3_CHUNK_OVERLAP", "400"))
    l3_chunk_limit = int(os.getenv("GOV_L3_CHUNK_LIMIT", "100"))
    l3_min_cosine = float(os.getenv("GOV_L3_MIN_COSINE", "0.0"))
    l3_min_fetch_chars = int(os.getenv("GOV_L3_MIN_FETCH_CHARS", "800"))

    qdrant = get_qdrant()

    # When L1 median mode is on, the hard cap is bypassed -- show that in
    # the log so the cap value doesn't look like it's being applied.
    l1_cap_display = "uncapped(median)" if l1_median_cut else str(l1_cap)

    log.info(
        "government retrieval config l1_cap=%s chunk_limit=%d min_cosine=%.2f "
        "l1_enabled=%s l1_median_cut=%s l2_median_cut=%s "
        "sources=%d l2_enabled=%s l3_enabled=%s l3_min_cosine=%.2f "
        "full_doc_embeddings=%d fetched_texts=%d",
        l1_cap_display, chunk_limit, min_cosine,
        l1_enabled, l1_median_cut, l2_median_cut,
        len(source_summaries or []),
        l2_enabled, l3_enabled, l3_min_cosine,
        len(full_doc_embeddings or []),
        len(fetched_texts or []),
        extra={"step": "gov_retrieval_config"},
    )

    if not _collection_exists(qdrant, PG_CHUNK_COLL):
        log.error("Collection '%s' not found", PG_CHUNK_COLL,
                  extra={"step": "gov_retrieval_config"})
        return GovRetrievalResult(
            candidates=[], total_sources=len(source_summaries or []),
            accessible_sources=0, total_raw_hits=0, source_results=[],
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    valid_sources = [
        s for s in (source_summaries or [])
        if _valid_embedding(s.get("embedding"))
    ]

    # ----------------------------------------------------------------
    # LEVEL 1 -- Multi-source RAG search
    #   cap mode:    hard cap at top_k
    #   median mode: uncap + keep top half by rank (2B)
    # ----------------------------------------------------------------
    source_results: list[SourceSearchResult] = []
    if not l1_enabled:
        # L1 OFF -> the whole PG corpus becomes the candidate set, so the
        # next enabled level (L2 or L3) searches the entire DB on its own.
        candidates = _all_pg_docs_as_candidates(qdrant)
        log.info(
            "level1 DISABLED -- whole DB loaded as candidates count=%d",
            len(candidates), extra={"step": "gov_l1_done"},
        )
    else:
        for idx, source in enumerate(valid_sources, start=1):
            source_results.append(_search_one_source(
                qdrant=qdrant,
                embedding=source.get("embedding"),
                source_url=source.get("source_url", "") or "",
                source_title=source.get("source_title", "") or f"Source {idx}",
                chunk_limit=chunk_limit,
                min_cosine=min_cosine,
            ))

        candidates = _combine_and_boost(
            source_results, top_k=env_top_k, boost_multiplier=boost_multiplier,
            median_cut=l1_median_cut,
        )

    l1_total = len(candidates)
    log.info("level1 complete candidates=%d (cap=%s median_cut=%s l1_enabled=%s)",
             l1_total, l1_cap_display, l1_median_cut, l1_enabled,
             extra={"step": "gov_l1_done"})

    # ----------------------------------------------------------------
    # LEVEL 2 -- Genuine RAG filter with full document embedding
    # ----------------------------------------------------------------
    l2_sources_used = 0
    l2_actually_ran = False
    l2_total = l1_total

    if l2_enabled and candidates and full_doc_embeddings:
        valid_full_embeddings = [e for e in full_doc_embeddings if _valid_embedding(e)]
        l2_sources_used = len(valid_full_embeddings)
        if valid_full_embeddings:
            candidates = _level2_rag_filter(
                qdrant=qdrant,
                l1_candidates=candidates,
                full_doc_embeddings=valid_full_embeddings,
                l1_weight=l1_weight,
                l2_weight=l2_weight,
                chunk_limit=l2_chunk_limit,
                median_cut=l2_median_cut,
            )
            l2_actually_ran = True
            l2_total = len(candidates)
    else:
        log.info("level2 skipped", extra={"step": "gov_l2"})

    # ----------------------------------------------------------------
    # LEVEL 3 -- Source document chunk search
    # ----------------------------------------------------------------
    l3_actually_ran = False
    l3_chunks_used = 0
    l3_total = l2_total

    if l3_enabled and candidates and fetched_texts:
        valid_texts = [t for t in fetched_texts if t and t.strip()]
        total_fetch_chars = sum(len(t) for t in valid_texts)
        if not valid_texts:
            log.info("level3 skipped no valid fetched texts", extra={"step": "gov_l3"})
        elif l3_min_fetch_chars > 0 and total_fetch_chars < l3_min_fetch_chars:
            # THIN-FETCH GUARD: the fetched source is too small to filter
            # reliably (e.g. a 432-char stub or a paywall/login page). Running
            # L3 on it would drop good L2 candidates that don't chunk-match the
            # stub. Skip L3 and keep the L2 ordering instead (strictly safer).
            log.info(
                "level3 skipped thin fetched text chars=%d < min=%d (keeping L2 ordering)",
                total_fetch_chars, l3_min_fetch_chars,
                extra={"step": "gov_l3"},
            )
        else:
            candidates = _level3_chunk_search(
                qdrant=qdrant,
                l2_candidates=candidates,
                fetched_texts=valid_texts,
                chunk_size=l3_chunk_size,
                chunk_overlap=l3_chunk_overlap,
                chunk_limit=l3_chunk_limit,
                l3_min_cosine=l3_min_cosine,
            )
            l3_actually_ran = True
            l3_total = len(candidates)
    else:
        log.info(
            "level3 skipped l3_enabled=%s has_candidates=%s has_texts=%s",
            l3_enabled, bool(candidates), bool(fetched_texts),
            extra={"step": "gov_l3"},
        )

    # FINAL CAP: bound the matching candidate set to the top-N by combined
    # L1+L2 relevance (final_score). With GOV_L3_KEEP_ALL this keeps high-L1/L2
    # docs that L3 couldn't chunk-match (recall) while holding matching cost and
    # precision steady. 0 = no cap (legacy behaviour).
    final_top_n = int(os.getenv("GOV_FINAL_TOP_N", "0"))
    if final_top_n > 0 and len(candidates) > final_top_n:
        candidates = sorted(candidates, key=lambda c: -c.final_score)[:final_top_n]
        log.info(
            "final candidate cap applied top_n=%d", final_top_n,
            extra={"step": "gov_retrieval_done"},
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_raw_hits = sum(r.search_count for r in source_results)

    log.info(
        "government retrieval done results=%d total_raw_hits=%d "
        "l1=%d l2=%d l3=%d elapsed_ms=%.1f",
        len(candidates), total_raw_hits,
        l1_total, l2_total, l3_total, elapsed_ms,
        extra={"step": "gov_retrieval_done"},
    )

    # --- normalized log format: L3 / FINAL block with true per-level ranks ---
    log.info("=== L3 / FINAL docs (top 15) ===", extra={"step": "gov_retrieval_done"})
    for i, c in enumerate(candidates[:15]):
        log.info(
            "[#%d] %s score=%.4f | L1#%d/%.3f L2#%d/%.3f L3#%d/%.3f | %s",
            i + 1, c.doc_id, c.final_score,
            c.l1_rank, c.combined_score,
            c.l2_rank, c.l2_score,
            c.l3_rank, c.l3_score,
            (c.doc_title or "")[:80],
            extra={"step": "gov_retrieval_done"},
        )

    return GovRetrievalResult(
        candidates=candidates,
        total_sources=len(source_summaries or []),
        accessible_sources=len(valid_sources),
        total_raw_hits=total_raw_hits,
        source_results=source_results,
        elapsed_ms=elapsed_ms,
        l2_enabled=l2_actually_ran,
        l2_sources_used=l2_sources_used,
        l3_enabled=l3_actually_ran,
        l3_chunks_used=l3_chunks_used,
        l1_total=l1_total,
        l2_total=l2_total,
        l3_total=l3_total,
    )


def retrieval_result_to_state(result: GovRetrievalResult) -> list[dict]:
    """Convert retrieval output to flat state shape for MatchingAgent."""
    ordered_ids = [c.doc_id for c in result.candidates]
    ranks = _rank_index(ordered_ids)

    out: list[dict] = []
    for candidate in result.candidates:
        rank = ranks.get(candidate.doc_id)
        out.append({
            "doc_id": candidate.doc_id,
            "doc_title": candidate.doc_title,
            "score": candidate.final_score,
            "best_score": candidate.best_score,
            "combined_score": candidate.combined_score,
            "l2_score": candidate.l2_score,
            "l3_score": candidate.l3_score,
            "final_score": candidate.final_score,
            "hit_count": candidate.hit_count,
            "boosted": candidate.boosted,
            "found_by": candidate.found_by,
            "found_by_titles": candidate.found_by_titles,
            "stage_scores": {
                "gov_best_score": candidate.best_score,
                "gov_combined_score": candidate.combined_score,
                "gov_l2_score": candidate.l2_score,
                "gov_l3_score": candidate.l3_score,
                "gov_final_score": candidate.final_score,
            },
            "stage_ranks": {
                "l1": candidate.l1_rank or rank,
                "l2": candidate.l2_rank if candidate.l2_searched else None,
                "l3": candidate.l3_rank if candidate.l3_searched else None,
            },
            "via_citation": False,
            "matched_paragraphs": [],
            "para_match_count": 0,
        })
    return out