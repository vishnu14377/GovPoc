"""
tools/retrieval.py -- Shared retrieval helpers
=================================================
This module hosts the **shared** building blocks used by both retrieval
modes.  Each retrieval mode lives in its own file so callers can read one
file and know exactly which logic runs:

    tools/retrieval_no_bm25.py    -- semantic_retrieve()   (no BM25)
    tools/retrieval_with_bm25.py  -- cascade_retrieve()    (BM25 at L2)

What lives here:
    * Constants and default tuning values (env-var fallbacks).
    * Qdrant collection name.
    * Keyword tokenisation + frequency-based keyword extraction
      (``kw_tokenize``, ``extract_keywords``) -- used by ``case_processing``
      for case-side keywords and (indirectly) by the BM25 module for the
      candidate corpus.
    * Citation normalisation (``normalize_citation``) and the recall-positive
      safety net helpers (``_scroll_cite_promotions``, ``_normalise_cite_set``).
    * Qdrant query helpers and rank/min-max utilities.

Nothing in this file performs a retrieval pass.  To run retrieval, import
from one of the two files named above.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import defaultdict, Counter
from typing import Optional

from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, QueryRequest

from tools.logging_setup import get_logger

log = get_logger("retrieval")

# ---------------------------------------------------------------------------
# Collection names
# ---------------------------------------------------------------------------
PG_CHUNK_COLL = "pg_chunks"

# ---------------------------------------------------------------------------
# Default config (overridden by env)
# ---------------------------------------------------------------------------
_DEFAULT_L1_LIMIT = 100             # top PG docs after L1
_DEFAULT_L2_LIMIT = 50              # top PG docs after L2
_DEFAULT_L3_PER_CHUNK = 10          # top PG chunks per case chunk in L3
_DEFAULT_TOP_K = 50                 # max PG docs returned overall

# How wide we cast at L1 inside Qdrant (chunks).  We need enough chunk hits to
# cover at least L1_LIMIT distinct parent docs; ~5x is a comfortable margin.
_DEFAULT_L1_CHUNK_LIMIT = 500

# L2 semantic Qdrant per-doc chunk search limit.
_DEFAULT_L2_PER_DOC_CHUNK_LIMIT = 8
_DEFAULT_L3_MIN_COSINE = 0.55       # "strong" L3 match threshold
_DEFAULT_L1_MIN_COSINE = 0.0        # 0 disables; relax/strengthen via env

# Weights (weight ratio matches the spec; both signals are min-max normalised
# to [0, 1] over the candidate set before being combined).
_DEFAULT_L2_W_SEM = 0.06
_DEFAULT_L2_W_BM25 = 0.08

# Citation safety net
_DEFAULT_CITE_PROMOTE = True
_DEFAULT_MAX_CASE_CHUNK_QUERIES = 30  # cap L3 chunk fan-out for huge cases

# ---------------------------------------------------------------------------
# Text helpers (shared with chunking / keyword extraction)
# ---------------------------------------------------------------------------
_STOPWORDS = frozenset({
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

_BF_BOOST_STRONG = frozenset({
    "facility", "facilities", "loan", "loans", "lender", "lenders",
    "borrower", "borrowers", "guarantor", "guarantors", "guarantee",
    "security", "secured", "debenture", "charge", "charges", "mortgage",

    "facility_agreement", "loan_agreement", "security_agreement",
    "security_document", "security_documents", "intercreditor",
    "intercreditor_agreement", "intercreditor_deed", "deed_of_priority",
    "priority_deed", "subordination_deed", "security_trustee",
    "security_agent", "security_trust_deed",

    "subordination", "contractual_subordination", "structural_subordination",
    "ranking", "priority", "priority_of_claims", "priority_of_payments",
    "payment_waterfall", "distribution_waterfall", "waterfall",
    "turnover", "turnover_trust", "permitted_payments",
    "application_of_proceeds", "enforcement_proceeds",

    "security_enforcement", "enforcement_action",
    "restrictions_on_enforcement", "control_of_enforcement",
    "release_of_claims_on_enforcement", "distressed_disposal",
    "proceeds_of_sale", "realisation", "fixed_charge_realisation_costs",

    "fixed_charge", "floating_charge", "qualifying_floating_charge",
    "administrator", "administration", "administrator_remuneration",
    "administration_expenses", "liquidation", "insolvency",
    "restructuring", "schedule_b1",

    "real_estate_finance", "disposal_proceeds", "mandatory_prepayment",
    "rent_account", "pik_facility", "pik_commitment", "pik_loan",
    "event_of_default", "events_of_default", "drawdown", "utilisation",
    "prepayment",

    "senior_creditor", "junior_creditor", "senior_lender", "junior_lender",
    "creditor", "creditors", "pari_passu", "setoff", "assignment",
    "indemnity", "covenant", "undertaking", "agent", "trustee",

    "section_423", "transaction_at_an_undervalue", "undervalue",
    "equity_of_redemption", "grant_of_security", "legal_mortgage",
    "no_consideration", "prejudice_to_creditors"
})

_BF_BOOST_MEDIUM = frozenset({
    "agreement", "agreements", "clause", "clauses", "provision", "provisions",
    "obligation", "obligations", "rights", "payment", "payments",
    "default", "defaults", "breach", "breaches", "proceeds",
    "disposal", "notice", "notices", "jurisdiction", "governing_law",
    "consent", "threshold", "majority_lender", "instructing_group",
    "amendment", "waiver", "refinancing", "recapitalisation", "loan_notes",
    "senior_debt", "junior_debt", "mezzanine_debt", "unitranche",
    "second_lien", "trade_finance", "asset_finance", "project_finance",
    "acquisition_finance", "leveraged_finance", "syndicated_lending",
    "consumer_credit", "debt_capital_markets", "structured_products",
    "securitisation", "quasi_security", "receivables_finance",
    "islamic_finance", "project_document", "realisation_costs"
})

_PHRASE_NORMALISATIONS = {
    "intercreditor agreement": "intercreditor_agreement",
    "intercreditor deed": "intercreditor_deed",
    "deed of priority": "deed_of_priority",
    "priority deed": "priority_deed",
    "security agreement": "security_agreement",
    "security document": "security_document",
    "security documents": "security_documents",
    "security trustee": "security_trustee",
    "security trust deed": "security_trust_deed",
    "security agent": "security_agent",
    "payment waterfall": "payment_waterfall",
    "distribution waterfall": "distribution_waterfall",
    "priority of claims": "priority_of_claims",
    "priority of payments": "priority_of_payments",
    "application of proceeds": "application_of_proceeds",
    "enforcement proceeds": "enforcement_proceeds",
    "permitted payments": "permitted_payments",
    "turnover trust": "turnover_trust",
    "security enforcement": "security_enforcement",
    "enforcement action": "enforcement_action",
    "fixed charge": "fixed_charge",
    "floating charge": "floating_charge",
    "qualifying floating charge": "qualifying_floating_charge",
    "fixed charge realisation costs": "fixed_charge_realisation_costs",
    "administrator remuneration": "administrator_remuneration",
    "administration expenses": "administration_expenses",
    "real estate finance": "real_estate_finance",
    "disposal proceeds": "disposal_proceeds",
    "mandatory prepayment": "mandatory_prepayment",
    "rent account": "rent_account",
    "pik facility": "pik_facility",
    "pik commitment": "pik_commitment",
    "pik loan": "pik_loan",
    "event of default": "event_of_default",
    "events of default": "events_of_default",
    "pari passu": "pari_passu",
    "set-off": "setoff",
    "set off": "setoff",
    "transaction at an undervalue": "transaction_at_an_undervalue",
    "equity of redemption": "equity_of_redemption",
    "grant of security": "grant_of_security",
    "legal mortgage": "legal_mortgage",
    "no consideration": "no_consideration",
    "prejudice to creditors": "prejudice_to_creditors",
    "second lien": "second_lien",
    "loan notes": "loan_notes",
    "senior debt": "senior_debt",
    "junior debt": "junior_debt",
    "mezzanine debt": "mezzanine_debt",
    "trade finance": "trade_finance",
    "asset finance": "asset_finance",
    "project finance": "project_finance",
    "acquisition finance": "acquisition_finance",
    "leveraged finance": "leveraged_finance",
    "syndicated lending": "syndicated_lending",
    "consumer credit": "consumer_credit",
    "debt capital markets": "debt_capital_markets",
    "structured products": "structured_products",
    "receivables finance": "receivables_finance",
    "islamic finance": "islamic_finance",
}

def normalize_legal_phrases(text: str) -> str:
    text = (text or "").lower()
    for src, dst in _PHRASE_NORMALISATIONS.items():
        text = text.replace(src, dst)
    return text

def kw_tokenize(text: str) -> list[str]:
    text = normalize_legal_phrases(text)
    # allows phrase tokens like payment_waterfall and section_423
    tokens = re.findall(r"[a-zA-Z0-9_]{3,}", text)
    return [t for t in tokens if t not in _STOPWORDS]

def keyword_weight(token: str) -> float:
    if token in _BF_BOOST_STRONG:
        return 3.0
    elif token in _BF_BOOST_MEDIUM:
        return 1.75
    return 1.0

def extract_keywords(
    texts: list[str],
    ai_keywords: Optional[list[list[str]]] = None,
    top_n: int = 60,
) -> list[str]:
    """Frequency-based keyword extraction with Banking & Finance weighting."""
    all_tokens: list[str] = []

    for text in texts:
        all_tokens.extend(kw_tokenize(text))

    if ai_keywords:
        for kw_list in ai_keywords:
            for kw in kw_list:
                all_tokens.extend(kw_tokenize(kw))

    freq = Counter(all_tokens)
    weighted = {k: v * keyword_weight(k) for k, v in freq.items()}
    return [k for k, _ in sorted(weighted.items(), key=lambda x: -x[1])[:top_n]]



# ---------------------------------------------------------------------------
# Citation normalisation (kept -- still used by the safety net)
# ---------------------------------------------------------------------------
_CITATION_STRIP_RE = re.compile(r"[\[\]\(\)\.,;:]")
_CITATION_WS_RE = re.compile(r"\s+")


def normalize_citation(cite: str) -> str:
    """Aggressive citation normaliser to soak up formatting drift."""
    if not cite:
        return ""
    s = cite.strip().lower().replace("#", " ")
    s = _CITATION_STRIP_RE.sub(" ", s)
    s = _CITATION_WS_RE.sub(" ", s).strip()
    return s


def _normalise_cite_set(cites) -> set[str]:
    """Return a set of normalised citation strings, tolerating JSON/string input."""
    if isinstance(cites, str):
        try:
            cites = json.loads(cites)
        except (json.JSONDecodeError, TypeError):
            cites = [cites]
    out: set[str] = set()
    for c in cites or []:
        n = normalize_citation(c)
        if n:
            out.add(n)
    return out


# ---------------------------------------------------------------------------
# Qdrant helpers
# ---------------------------------------------------------------------------
def _collection_exists(qdrant: QdrantClient, name: str) -> bool:
    try:
        return name in [c.name for c in qdrant.get_collections().collections]
    except Exception as exc:
        log.error("get_collections failed: %s", exc, extra={"step": "qdrant"})
        return False


def _doc_filter(doc_ids: list[str]) -> Optional[Filter]:
    """Build a Qdrant ``must`` filter that keeps only points in ``doc_ids``."""
    if not doc_ids:
        return None
    return Filter(
        should=[
            FieldCondition(key="doc_id", match=MatchValue(value=did))
            for did in doc_ids
        ]
    )


def _single_doc_filter(doc_id: str) -> Filter:
    return Filter(
        must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
    )


def _qdrant_query(
    qdrant: QdrantClient,
    collection: str,
    vector: list[float],
    limit: int,
    score_threshold: float = 0.0,
    qfilter: Optional[Filter] = None,
) -> list[dict]:
    try:
        results_obj = qdrant.query_points(
            collection_name=collection,
            query=vector,
            limit=limit,
            score_threshold=score_threshold if score_threshold > 0 else None,
            with_payload=True,
            query_filter=qfilter,
        )
    except Exception as exc:
        log.error("Qdrant query error on '%s': %s", collection, exc,
                  extra={"step": "qdrant_search"})
        return []

    hits: list[dict] = []
    for h in results_obj.points:
        p = h.payload or {}
        hits.append({
            "point_id": str(h.id),
            "doc_id": p.get("doc_id", str(h.id)),
            "doc_title": p.get("doc_title", ""),
            "cite_ids": p.get("cite_ids", []),
            "jurisdiction": p.get("jurisdiction", ""),
            "source_file": p.get("source_file", ""),
            "section_id": p.get("section_id", ""),
            "heading": p.get("heading", ""),
            "chunk_index": p.get("chunk_index", -1),
            "text_preview": p.get("text_preview", ""),
            "cosine_score": round(float(h.score), 4),
        })
    return hits

def _qdrant_query_batch(
    qdrant: QdrantClient,
    collection: str,
    vectors: list[list[float]],
    limit: int,
    score_threshold: float = 0.0,
    qfilter: Optional[Filter] = None,
) -> list[list[dict]]:
    """
    Batched form of _qdrant_query.

    Sends every vector in ONE query_batch_points call and returns a list of
    hit-lists, aligned 1:1 with the input `vectors` order. Each inner list has
    the exact same dict shape that _qdrant_query returns, so callers can swap a
    per-vector loop for one batch call with no change to downstream logic.

    On failure, returns a list of empty lists of the right length so the caller
    degrades gracefully (same as _qdrant_query returning []).
    """
    if not vectors:
        return []

    threshold = score_threshold if score_threshold > 0 else None

    requests = [
        QueryRequest(
            query=vec,
            limit=limit,
            score_threshold=threshold,
            filter=qfilter,
            with_payload=True,
        )
        for vec in vectors
    ]

    try:
        responses = qdrant.query_batch_points(
            collection_name=collection,
            requests=requests,
        )
    except Exception as exc:
        log.error("Qdrant batch query error on '%s': %s", collection, exc,
                  extra={"step": "qdrant_search_batch"})
        return [[] for _ in vectors]

    out: list[list[dict]] = []
    for resp in responses:
        hits: list[dict] = []
        for h in resp.points:
            p = h.payload or {}
            hits.append({
                "point_id": str(h.id),
                "doc_id": p.get("doc_id", str(h.id)),
                "doc_title": p.get("doc_title", ""),
                "cite_ids": p.get("cite_ids", []),
                "jurisdiction": p.get("jurisdiction", ""),
                "source_file": p.get("source_file", ""),
                "section_id": p.get("section_id", ""),
                "heading": p.get("heading", ""),
                "chunk_index": p.get("chunk_index", -1),
                "text_preview": p.get("text_preview", ""),
                "cosine_score": round(float(h.score), 4),
            })
        out.append(hits)

    if len(out) != len(vectors):
        log.error(
            "batch query returned %d responses for %d vectors -- padding",
            len(out), len(vectors),
            extra={"step": "qdrant_search_batch"},
        )
        while len(out) < len(vectors):
            out.append([])
        out = out[:len(vectors)]

    return out


def _scroll_cite_promotions(
    qdrant: QdrantClient,
    case_cite_norm: set[str],
    page_size: int = 256,
    max_docs: int = 500,
) -> dict[str, dict]:
    """
    Scroll pg_chunks to find docs whose ``cite_ids`` overlap the case/alert
    citations.  Returns ``{doc_id -> sample_payload}``.

    This is the recall safety-net implementation -- it deliberately avoids
    Qdrant filters because cite_ids is a list field whose match semantics
    differ across server versions.  Worst case it scrolls the whole corpus,
    but only when the case has citations to look up.
    """
    if not case_cite_norm or not _collection_exists(qdrant, PG_CHUNK_COLL):
        return {}

    out: dict[str, dict] = {}
    seen_docs: set[str] = set()
    offset = None

    while True:
        try:
            points, next_offset = qdrant.scroll(
                collection_name=PG_CHUNK_COLL,
                limit=page_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            log.error("citation scroll failed: %s", exc,
                      extra={"step": "cite_promote"})
            break

        for p in points:
            pl = p.payload or {}
            did = pl.get("doc_id")
            if not did or did in seen_docs:
                continue
            seen_docs.add(did)
            pg_cites = _normalise_cite_set(pl.get("cite_ids", []))
            if pg_cites & case_cite_norm:
                out[did] = pl
                if len(out) >= max_docs:
                    return out

        offset = next_offset
        if offset is None:
            break

    return out


# ---------------------------------------------------------------------------
# Min-max normalisation
# ---------------------------------------------------------------------------
def _minmax(values: dict[str, float]) -> dict[str, float]:
    """Rescale values to [0, 1].  Empty / all-equal inputs collapse to 0.5."""
    if not values:
        return {}
    vs = list(values.values())
    lo, hi = min(vs), max(vs)
    if hi - lo < 1e-9:
        return {k: 0.5 for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


# ---------------------------------------------------------------------------
# Stage tracking helpers
# ---------------------------------------------------------------------------
def _rank_index(ordered: list[str]) -> dict[str, int]:
    """Return ``{doc_id -> 1-based rank}`` (deduplicated)."""
    out: dict[str, int] = {}
    for i, did in enumerate(ordered):
        if did not in out:
            out[did] = i + 1
    return out
