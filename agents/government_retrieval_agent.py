# agents/government_retrieval_agent.py
"""
agents/government_retrieval_agent.py -- Government Retrieval Agent
==================================================================

Iteration 2 -- L1 cap 100 + L2 genuine RAG filter + L3 chunk search
              + normalized log format

Flow:
    Level 1  → top 100 candidates (summary embeddings, hard cap)
    Level 2  → genuine RAG filter (full doc embedding vs L1 survivors)
               only docs with L2 hit survive
    Level 3  → chunk search (source doc chunks vs L2 survivors)
               only docs matching a chunk survive
    Output   → L3 survivors go to MatchingAgent
"""

from __future__ import annotations

import time
from typing import AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types

from tools.government_retrieval import (
    government_retrieve,
    retrieval_result_to_state,
)
from tools.logging_setup import get_logger, bind_alert

_log = get_logger("agents.government_retrieval_agent")


class GovernmentRetrievalAgent(BaseAgent):
    """Run government_retrieve L1+L2+L3 and stash candidates on state."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        alert_meta = state.get("alert_metadata", {}) or {}
        alert_id = alert_meta.get("news_lni") or state.get("case_id") or "-"
        log = bind_alert(_log, alert_id, step="government_retrieval")

        # --- normalized log format: start-of-alert marker ---
        log.info(" alert_id=%s", alert_id, extra={"step": "start"})

        log.info(
            "ACTIVE RETRIEVAL: L1 cap=100 + L2 RAG filter + L3 chunk search"
        )

        gov_source_summaries = state.get("gov_source_summaries", []) or []
        accessible_links = state.get("gov_accessible_links", []) or []
        inaccessible_links = state.get("gov_inaccessible_links", []) or []
        gov_full_doc_embeddings = state.get("gov_full_doc_embeddings", []) or []

        # ---- Get fetched texts for L3 chunking ----
        gov_prompt2_outputs = state.get("gov_prompt2_outputs", []) or []
        fetched_texts = [
            str(output.get("fetched_text", "") or "").strip()
            for output in gov_prompt2_outputs
            if str(output.get("fetched_text", "") or "").strip()
        ]

        log.info(
            "inputs: gov_source_summaries=%d accessible_links=%d "
            "inaccessible_links=%d full_doc_embeddings=%d fetched_texts=%d",
            len(gov_source_summaries),
            len(accessible_links),
            len(inaccessible_links),
            len(gov_full_doc_embeddings),
            len(fetched_texts),
        )

        if not gov_source_summaries:
            log.error("no gov_source_summaries in state -- cannot retrieve")
            yield Event(
                author=self.name,
                content=types.Content(
                    parts=[types.Part(text="ERROR: No gov_source_summaries in state.")]
                ),
            )
            return

        t0 = time.perf_counter()

        retrieval_result = government_retrieve(
            source_summaries=gov_source_summaries,
            full_doc_embeddings=gov_full_doc_embeddings,
            fetched_texts=fetched_texts,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0

        cascade_candidates = retrieval_result_to_state(retrieval_result)

        # Populate source_file for MatchingAgent
        from tools.metadata_db import get_pg_source_file
        for doc in cascade_candidates:
            if not doc.get("source_file"):
                doc["source_file"] = get_pg_source_file(doc["doc_id"])

        log.info(
            "retrieval done l1=%d l2=%d l3=%d final=%d "
            "l2_ran=%s l3_ran=%s elapsed_ms=%.1f",
            retrieval_result.l1_total,
            retrieval_result.l2_total,
            retrieval_result.l3_total,
            len(cascade_candidates),
            retrieval_result.l2_enabled,
            retrieval_result.l3_enabled,
            dt_ms,
        )

        for i, doc in enumerate(cascade_candidates[:15]):
            sr = doc.get("stage_ranks", {}) or {}
            log.info(
                "[#%d] %s score=%.4f | L1#%s/%.3f L2#%s/%.3f L3#%s/%.3f hits=%d | %s",
                i + 1,
                doc.get("doc_id", ""),
                float(doc.get("final_score", 0.0) or 0.0),
                sr.get("l1") if sr.get("l1") is not None else "-",
                float(doc.get("combined_score", 0.0) or 0.0),
                sr.get("l2") if sr.get("l2") is not None else "-",
                float(doc.get("l2_score", 0.0) or 0.0),
                sr.get("l3") if sr.get("l3") is not None else "-",
                float(doc.get("l3_score", 0.0) or 0.0),
                int(doc.get("hit_count", 0) or 0),
                (doc.get("doc_title", "") or "")[:80],
            )

        state_delta = {
            "cascade_candidates": cascade_candidates,
            "candidate_pg_docs": cascade_candidates,
            "gov_l1_total": retrieval_result.l1_total,
            "gov_l2_total": retrieval_result.l2_total,
            "gov_l3_total": retrieval_result.l3_total,
            "gov_retrieval_elapsed_ms": dt_ms,
            "gov_retrieval_total_sources": retrieval_result.total_sources,
            "gov_retrieval_accessible_sources": retrieval_result.accessible_sources,
            "gov_retrieval_total_raw_hits": retrieval_result.total_raw_hits,
            "gov_l2_enabled": retrieval_result.l2_enabled,
            "gov_l2_sources_used": retrieval_result.l2_sources_used,
            "gov_l3_enabled": retrieval_result.l3_enabled,
            "gov_l3_chunks_used": retrieval_result.l3_chunks_used,
        }
        state.update(state_delta)

        boosted_count = sum(1 for d in cascade_candidates if d.get("boosted"))

        summary_lines = [
            f"Government retrieval L1+L2+L3: {len(cascade_candidates)} candidates",
            f"  Level 1 (cap={retrieval_result.l1_total})  : {retrieval_result.l1_total} docs",
            f"  Level 2 (RAG filter)           : {retrieval_result.l2_total} docs  "
            f"(dropped {retrieval_result.l1_total - retrieval_result.l2_total})",
            f"  Level 3 (chunk search)         : {retrieval_result.l3_total} docs  "
            f"(dropped {retrieval_result.l2_total - retrieval_result.l3_total})",
            f"  → To Matching                  : {len(cascade_candidates)}",
            f"  Sources searched : {retrieval_result.accessible_sources} / {retrieval_result.total_sources}",
            f"  Fetched texts    : {len(fetched_texts)}",
            f"  Boosted          : {boosted_count}",
            f"  L2 ran           : {retrieval_result.l2_enabled}",
            f"  L3 ran           : {retrieval_result.l3_enabled}",
        ]

        if cascade_candidates:
            summary_lines.append(
                f"  Score range      : "
                f"{cascade_candidates[-1]['score']:.4f} -- "
                f"{cascade_candidates[0]['score']:.4f}"
            )

        summary_lines.append("")
        for i, doc in enumerate(cascade_candidates[:10]):
            summary_lines.append(
                f"  [{i+1}] {doc['doc_id']} | "
                f"l1={doc.get('combined_score', 0.0):.4f} "
                f"l2={doc.get('l2_score', 0.0):.4f} "
                f"l3={doc.get('l3_score', 0.0):.4f} "
                f"final={doc.get('final_score', 0.0):.4f} | "
                f"{(doc.get('doc_title', '') or '')[:60]}"
            )

        yield Event(
            author=self.name,
            content=types.Content(parts=[types.Part(text="\n".join(summary_lines))]),
            actions=EventActions(state_delta=state_delta),
        )


government_retrieval_agent = GovernmentRetrievalAgent(
    name="GovernmentRetrievalAgent",
    description=(
        "Iteration 2: L1 cap=100 + L2 genuine RAG filter + L3 chunk search. "
        "Each level genuinely filters candidates. No re-ranking."
    ),
)