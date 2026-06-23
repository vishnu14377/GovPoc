"""
agents/retrieval_with_bm25.py -- Retrieval Agent (WITH BM25 cascade)
=======================================================================
This agent runs ONE retrieval function:

    tools.retrieval_with_bm25.cascade_retrieve

Strict L1 -> L2 (semantic + BM25 HERE) -> L3.  BM25 is applied at LEVEL 2
only.  L3 is pure per-chunk semantic.

Used by ``run_with_bm25.py``.

Tunable env vars:
    L1_LIMIT                  PG docs surviving L1                 (100)
    L2_LIMIT                  PG docs surviving L2                 (50)
    L3_PER_CHUNK_LIMIT        chunks queried per case-chunk in L3  (10)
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
from typing import AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types

from tools.embeddings import get_qdrant
from tools.metadata_db import get_pg_source_file
from tools.logging_setup import get_logger, bind_alert
from tools.retrieval_with_bm25 import cascade_retrieve

_log = get_logger("agents.retrieval_with_bm25")


class RetrievalAgentWithBM25(BaseAgent):
    """Run cascade_retrieve (BM25 at L2) and stash survivors on session state."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        alert_meta = state.get("alert_metadata", {}) or {}
        alert_id = alert_meta.get("lni_id") or state.get("case_id") or "-"
        log = bind_alert(_log, alert_id, step="retrieval")

        log.info(
            "ACTIVE RETRIEVAL: module=tools.retrieval_with_bm25 "
            "fn=cascade_retrieve | L1 -> L2(semantic+BM25) -> L3 | BM25 IS AT L2"
        )

        case_summary_embedding = state.get("case_summary_embedding")
        case_full_doc_embedding = state.get("case_full_doc_embedding")
        chunk_embeddings = state.get("case_chunk_embeddings", []) or []
        keywords = state.get("case_keywords", []) or []
        chunk_metadata = state.get("case_chunk_metadata", []) or []

        case_cite_ref = state.get("case_cite_ref", "") or ""
        case_cite_refs = [case_cite_ref] if case_cite_ref else []
        alert_cite_defs = alert_meta.get("cite_defs", []) or []
        alert_cite_refs = alert_meta.get("cite_refs", []) or []

        log.info(
            "inputs: chunks=%d keywords=%d case_cite=%r alert_defs=%d alert_refs=%d "
            "summary_emb=%s full_doc_emb=%s",
            len(chunk_embeddings), len(keywords), case_cite_ref or "-",
            len(alert_cite_defs), len(alert_cite_refs),
            bool(case_summary_embedding), bool(case_full_doc_embedding),
        )
        if not keywords:
            log.warning(
                "case_keywords is empty -- BM25 at L2 will fall back to "
                "semantic-only scoring.  Check case_processing keyword "
                "extraction if you expected BM25 contribution."
            )

        if not chunk_embeddings and not case_summary_embedding:
            log.error("no case embeddings in state -- cannot retrieve")
            yield Event(
                author=self.name,
                content=types.Content(
                    parts=[types.Part(text="ERROR: No case embeddings in state.")]
                ),
            )
            return

        # No args: the active embeddings module (qwen or voyage) decides the
        # Qdrant path so we never query the wrong provider's index.
        qdrant = get_qdrant()

        t0 = time.perf_counter()
        results = cascade_retrieve(
            qdrant=qdrant,
            case_summary_embedding=case_summary_embedding,
            case_full_doc_embedding=case_full_doc_embedding,
            chunk_embeddings=chunk_embeddings,
            chunk_metadata=chunk_metadata,
            keywords=keywords,
            case_cite_refs=case_cite_refs,
            case_cite_defs=[],
            alert_cite_refs=alert_cite_refs,
            alert_cite_defs=alert_cite_defs,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        log.info("cascade_retrieve finished candidates=%d elapsed_ms=%.1f",
                 len(results), dt_ms)

        for doc in results:
            if not doc.get("source_file"):
                doc["source_file"] = get_pg_source_file(doc["doc_id"])

        state["candidate_pg_docs"] = results

        summary_lines = [
            f"Cascade (L1 -> L2[+BM25] -> L3) retrieval: {len(results)} candidate PG documents",
            f"  case_cite_ref : {case_cite_ref or 'N/A'}",
            f"  alert_cite_refs: {len(alert_cite_refs)}  "
            f"alert_cite_defs: {len(alert_cite_defs)}",
            f"  case_keywords  : {len(keywords)} (BM25 input)",
        ]
        if results:
            summary_lines.append(
                f"  Score range    : {results[-1]['score']:.4f} -- {results[0]['score']:.4f}"
            )
        summary_lines.append("")
        for i, doc in enumerate(results):
            sr = doc.get("stage_ranks") or {}
            ss = doc.get("stage_scores") or {}
            cite_tag = " (cite-promoted)" if doc.get("via_citation") else ""
            summary_lines.append(
                f"  [{i + 1}] {doc['doc_id']} | "
                f"score={doc['score']:.4f} paras={doc.get('para_match_count', 0)} "
                f"| L1#{sr.get('l1')}/{ss.get('l1_cosine', 0):.3f} "
                f"L2#{sr.get('l2')}/{ss.get('l2_combined', 0):.3f} "
                f"BM25(L2)#{sr.get('bm25')}/{ss.get('l2_bm25', 0):.3f} "
                f"L3#{sr.get('l3')}/{ss.get('l3_score', 0):.3f}"
                f"{cite_tag} | "
                f"{(doc.get('doc_title', '') or '')[:55]}"
            )

        yield Event(
            author=self.name,
            content=types.Content(parts=[types.Part(text="\n".join(summary_lines))]),
            actions=EventActions(state_delta={"candidate_pg_docs": results}),
        )


retrieval_agent_with_bm25 = RetrievalAgentWithBM25(
    name="RetrievalAgentWithBM25",
    description=(
        "L1 -> L2 (semantic + BM25) -> L3 cascade against pg_chunks via "
        "tools/retrieval_with_bm25.py.  BM25 is applied at L2."
    ),
)
