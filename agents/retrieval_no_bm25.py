"""
agents/retrieval_no_bm25.py -- Retrieval Agent (NO BM25)
============================================================
This agent runs ONE retrieval function:

    tools.retrieval_no_bm25.semantic_retrieve

A single-pass cosine search of the case summary embedding against
``pg_chunks``.  No keywords, no BM25, no L2/L3 cascade.

Used by ``run_no_bm25.py``.

Tunable env vars:
    RETRIEVAL_TOP_K        max PG docs returned                 (50)
    L1_CHUNK_LIMIT         raw chunk hits before grouping       (500)
    L1_MIN_COSINE          optional cosine floor                (0.0)
    CITATION_PROMOTE       recall safety net (1=on, 0=off)      (1)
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
from tools.retrieval_no_bm25 import semantic_retrieve

_log = get_logger("agents.retrieval_no_bm25")


class RetrievalAgentNoBM25(BaseAgent):
    """Run semantic_retrieve (no BM25) and stash survivors on session state."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        alert_meta = state.get("alert_metadata", {}) or {}
        alert_id = alert_meta.get("lni_id") or state.get("case_id") or "-"
        log = bind_alert(_log, alert_id, step="retrieval")

        log.info(
            "ACTIVE RETRIEVAL: module=tools.retrieval_no_bm25 "
            "fn=semantic_retrieve | NO BM25, single-pass semantic search"
        )

        case_summary_embedding = state.get("case_summary_embedding")
        chunk_metadata = state.get("case_chunk_metadata", []) or []

        case_cite_ref = state.get("case_cite_ref", "") or ""
        case_cite_refs = [case_cite_ref] if case_cite_ref else []
        alert_cite_defs = alert_meta.get("cite_defs", []) or []
        alert_cite_refs = alert_meta.get("cite_refs", []) or []

        log.info(
            "inputs: case_cite=%r alert_defs=%d alert_refs=%d summary_emb=%s",
            case_cite_ref or "-",
            len(alert_cite_defs), len(alert_cite_refs),
            bool(case_summary_embedding),
        )

        if not case_summary_embedding:
            log.error("no case_summary_embedding in state -- cannot retrieve")
            yield Event(
                author=self.name,
                content=types.Content(
                    parts=[types.Part(text="ERROR: No case_summary_embedding in state.")]
                ),
            )
            return

        # No args: the active embeddings module (qwen or voyage) decides the
        # Qdrant path so we never query the wrong provider's index.
        qdrant = get_qdrant()

        t0 = time.perf_counter()
        results = semantic_retrieve(
            qdrant=qdrant,
            case_summary_embedding=case_summary_embedding,
            chunk_metadata=chunk_metadata,
            case_cite_refs=case_cite_refs,
            case_cite_defs=[],
            alert_cite_refs=alert_cite_refs,
            alert_cite_defs=alert_cite_defs,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        log.info("semantic_retrieve finished candidates=%d elapsed_ms=%.1f",
                 len(results), dt_ms)

        for doc in results:
            if not doc.get("source_file"):
                doc["source_file"] = get_pg_source_file(doc["doc_id"])

        state["candidate_pg_docs"] = results

        summary_lines = [
            f"Semantic-only (NO BM25) retrieval: {len(results)} candidate PG documents",
            f"  case_cite_ref : {case_cite_ref or 'N/A'}",
            f"  alert_cite_refs: {len(alert_cite_refs)}  "
            f"alert_cite_defs: {len(alert_cite_defs)}",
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
                f"score={doc['score']:.4f} "
                f"| #{sr.get('l1')}/{ss.get('l1_cosine', 0):.3f}"
                f"{cite_tag} | "
                f"{(doc.get('doc_title', '') or '')[:55]}"
            )

        yield Event(
            author=self.name,
            content=types.Content(parts=[types.Part(text="\n".join(summary_lines))]),
            actions=EventActions(state_delta={"candidate_pg_docs": results}),
        )


retrieval_agent_no_bm25 = RetrievalAgentNoBM25(
    name="RetrievalAgentNoBM25",
    description=(
        "Single-pass semantic search against pg_chunks via "
        "tools/retrieval_no_bm25.py.  No BM25, no cascade."
    ),
)
