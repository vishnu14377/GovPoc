"""
agents/matching.py -- Matching Agent (Grounded)
=================================================
For each candidate PG document, parses it into sections/subsections and uses
an LLM to determine which sections are impacted.

MULTI-PRACTICE-AREA:
  The matching prompt is selected per alert by practice area via
  prompts.matching.select_matching(pa).  The PA is resolved from the alert ID
  with tools.pa_resolver.resolve_pa (explicit GOV_PA env -> GDS lookup ->
  default B&F), so matching, reasoning, Prompt-2, and the per-PA log folder all
  agree on the PA for a given alert.

Iteration 2:
  * Inputs are the L3 survivors from :mod:`tools.retrieval.cascade_retrieve`.
    Every survivor has section-level evidence (``matched_paragraphs``) by
    construction -- if a doc didn't match any case chunk at L3 it would have
    been filtered out -- so we no longer need the doc-summary fallback path.
  * Citation-promoted docs that survive L3 also carry evidence (they had to
    pass L3 like everyone else); only the (rare) edge case where L3 sampling
    drops a candidate falls through to the cosine fallback below.
  * Structured logging (tools/logging_setup) replaces scattered prints.  Every
    log line carries ``alert_id`` so operators can trace one alert end-to-end.
  * Normalized log format: per-doc and per-result lines use the
    ``step=matching ...`` shape so the shared results program can parse them.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import AsyncGenerator

import numpy as np

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types

from tools.xml_parsers import parse_pgdoc_sections
from tools.llm_helper import call_llm_json
from tools.embeddings import encode_texts_as_query
from tools.logging_setup import get_logger, bind_alert
from prompts.matching import select_matching
from tools.pa_resolver import resolve_pa

_log = get_logger("agents.matching")

_FALLBACK_TOP_CHUNKS = 3

# Precision levers (env-tunable).
# GOV_MATCH_MIN_STRENGTH=HIGH counts only HIGH-strength sections as a match
# (drops the looser MEDIUM matches). GOV_MATCH_TOP_K caps how many matched PG
# docs an alert may suggest, keeping the strongest (most HIGH sections first).
_MATCH_STRENGTHS = (
    ("HIGH",) if os.getenv("GOV_MATCH_MIN_STRENGTH", "MEDIUM").upper() == "HIGH"
    else ("HIGH", "MEDIUM")
)
_MATCH_TOP_K = int(os.getenv("GOV_MATCH_TOP_K", "0"))  # 0 = no per-alert cap

# PG source-document XML lookup.
# At ingest, each PG doc's `source_file` was stored as an ABSOLUTE path on the
# indexing machine (e.g. C:\Users\<dev>\...\Golden Data Set\...\<id>—<title>—vNN.xml).
# Those paths don't exist on any other machine, so parse_pgdoc_sections() fails
# and every section comes back unmatched.  PG_DOCS_DIR lets each environment
# point at its own copy of the PG XMLs; we rebase the stored path onto it by
# filename (works for both flat and nested layouts via a one-time index).
# ponytail: env override + basename rebase; recursive index built once and cached.
_PG_DOCS_DIR = os.getenv("PG_DOCS_DIR", "").strip()
_pg_index: "dict[str, str] | None" = None       # basename -> path
_pg_echo_index: "dict[str, str] | None" = None  # echo id -> path


def _echo_of(name: str) -> str:
    """Echo id from a PG filename: 'PREFIX_PN_123.xml' or '123-title-v4.xml'."""
    m = re.search(r"_PN_(\d+)", name) or re.match(r"\s*(\d+)", name)
    return m.group(1) if m else ""


def _build_pg_index() -> "dict[str, str]":
    """Index every *.xml under PG_DOCS_DIR by basename AND echo id (built once).

    The echo index lets matching find a doc regardless of filename convention
    (the index stores `<echo>-<title>-vNN.xml` while the Clean Corpus uses
    `PREFIX_PN_<echo>.xml`) -- both resolve to the same echo.
    """
    global _pg_index, _pg_echo_index
    if _pg_index is not None:
        return _pg_index
    index: dict[str, str] = {}
    echo_index: dict[str, str] = {}
    if _PG_DOCS_DIR and os.path.isdir(_PG_DOCS_DIR):
        for root, _dirs, files in os.walk(_PG_DOCS_DIR):
            for name in files:
                if name.lower().endswith(".xml"):
                    path = os.path.join(root, name)
                    index.setdefault(name, path)
                    e = _echo_of(name)
                    if e:
                        echo_index.setdefault(e, path)
    _pg_index = index
    _pg_echo_index = echo_index
    return index


def _resolve_pg_source_file(source_file: str) -> str:
    """
    Resolve a stored PG `source_file` to a path that exists on THIS machine.

    1. Stored path exists as-is   -> use it.
    2. PG_DOCS_DIR set            -> match by filename, then by echo id.
    3. Otherwise                  -> return the original (matching then falls
                                     back to L3-evidence synthesis).
    """
    if not source_file:
        return source_file
    if os.path.isfile(source_file):
        return source_file
    if _PG_DOCS_DIR:
        _build_pg_index()
        base = os.path.basename(source_file.replace("\\", "/"))
        hit = (_pg_index or {}).get(base)
        if hit:
            return hit
        e = _echo_of(base)
        if e and _pg_echo_index:
            hit = _pg_echo_index.get(e)
            if hit:
                return hit
    return source_file


def _format_matched_paragraphs(
    matched: list[dict], case_chunks: list[dict], label: str = "Case Para",
) -> str:
    """Render matched case paragraphs into the prompt block."""
    if not matched:
        return "(No matched paragraphs available)"

    lines: list[str] = []
    for mp in matched[:10]:
        chunk_idx = mp.get("chunk_index", -1)
        score = mp.get("cosine_score", 0)
        preview = mp.get("text_preview", "")

        full_text = preview
        if 0 <= chunk_idx < len(case_chunks):
            chunk = case_chunks[chunk_idx]
            full_text = chunk.get("text", preview) if isinstance(chunk, dict) else preview

        lines.append(f"[{label} {chunk_idx + 1}] (relevance: {score:.2f})\n{full_text}")

    return "\n\n".join(lines)


def _fallback_chunks_for_pg_doc(
    pg_doc: dict,
    case_chunks: list[dict],
    case_chunk_embeddings: list[list[float]],
) -> list[dict]:
    """
    Edge-case fallback: if a doc somehow reached MatchingAgent without
    paragraph-level evidence (e.g. L3 sampling dropped its case chunk),
    pick the top-N case chunks by cosine similarity against the PG doc title
    so MatchingAgent still has something concrete to reason over.

    Returns a list of dicts in the same shape as ``matched_paragraphs``.
    """
    if not case_chunks or not case_chunk_embeddings:
        return []

    title = (pg_doc.get("doc_title") or "").strip()
    seed = title[:4_000]
    if not seed:
        return []

    try:
        q_vec = encode_texts_as_query([seed])[0]
    except Exception:
        return []

    case_arr = np.asarray(case_chunk_embeddings, dtype=np.float32)
    if case_arr.size == 0:
        return []

    q = np.asarray(q_vec, dtype=np.float32)
    # Cosine: both sides are (near) unit-norm from Qwen3; still normalise to be safe
    q_n = np.linalg.norm(q) or 1.0
    case_norms = np.linalg.norm(case_arr, axis=1)
    case_norms[case_norms == 0] = 1.0
    sims = (case_arr @ q) / (case_norms * q_n)

    top_idx = np.argsort(-sims)[:_FALLBACK_TOP_CHUNKS]

    evidence: list[dict] = []
    for idx in top_idx:
        i = int(idx)
        if sims[i] <= 0:
            continue
        chunk = case_chunks[i] if i < len(case_chunks) else {}
        preview = chunk.get("text", "") if isinstance(chunk, dict) else ""
        evidence.append({
            "chunk_index": i,
            "cosine_score": float(sims[i]),
            "text_preview": preview[:400],
            "fallback": True,
        })
    return evidence


def _build_government_evidence(
    gov_source_summaries: list[dict],
    gov_prompt2_outputs: list[dict],
    alert_meta: dict,
) -> list[dict]:
    """
    Build matching evidence for Government alerts.
    Uses Prompt 2 dense paragraphs as the evidence source
    instead of case chunks.
    """
    evidence: list[dict] = []

    for i, output in enumerate(gov_prompt2_outputs[:3]):
        dense = str(output.get("dense_retrieval_paragraph", "") or "").strip()
        if not dense:
            continue
        evidence.append({
            "chunk_index": i,
            "cosine_score": 0.8,
            "text_preview": dense[:800],
            "source_url": output.get("source_url", ""),
            "fallback": False,
            "gov_evidence": True,
        })

    if not evidence:
        summary = str(alert_meta.get("summary_text", "") or "").strip()
        if summary:
            evidence.append({
                "chunk_index": 0,
                "cosine_score": 0.5,
                "text_preview": summary[:800],
                "source_url": "alert_text",
                "fallback": True,
                "gov_evidence": True,
            })

    return evidence


def _format_government_evidence(matched: list[dict]) -> str:
    """
    Format Government evidence for the matching prompt.
    Replaces _format_matched_paragraphs for Government alerts.
    """
    if not matched:
        return "(No Government source evidence available)"

    lines: list[str] = []
    for i, item in enumerate(matched[:5]):
        source = item.get("source_url", "")
        text = item.get("text_preview", "")
        score = item.get("cosine_score", 0)
        lines.append(
            f"[Government Source {i + 1}]"
            f" (relevance: {score:.2f})"
            f" source={source}\n{text}"
        )

    return "\n\n".join(lines)


class MatchingAgent(BaseAgent):
    """Grounded section-level impact matching with fallback evidence."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        state = ctx.session.state

        candidates = state.get("candidate_pg_docs", []) or []
        case_chunks = state.get("case_chunks", []) or []
        case_chunk_embeddings = state.get("case_chunk_embeddings", []) or []
        case_keywords = state.get("case_keywords", []) or []
        case_citation = (state.get("case_citation", "")
                         or state.get("case_cite_ref", ""))
        alert_meta = state.get("alert_metadata", {}) or {}
        alert_id = alert_meta.get("lni_id") or state.get("case_id") or "-"

        gov_source_summaries = state.get("gov_source_summaries", []) or []
        gov_prompt2_outputs = state.get("gov_prompt2_outputs", []) or []
        is_government = bool(gov_source_summaries)

        log = bind_alert(_log, alert_id, step="matching")

        # Pick the matching prompt for THIS alert's practice area.
        # resolve_pa priority: explicit GOV_PA env -> GDS lookup by LNI -> B&F.
        # news_lni is the GDS key set by government_processing; fall back to
        # alert_id for non-Government paths.
        news_lni = alert_meta.get("news_lni", "") or alert_id
        pa, pa_src = resolve_pa(news_lni)
        MATCHING_SYSTEM, MATCHING_USER_TEMPLATE = select_matching(pa)
        log.info("matching prompt selected pa=%s via=%s", pa, pa_src)

        if not candidates:
            log.warning("no candidate PG docs -- nothing to match")
            yield Event(
                author=self.name,
                content=types.Content(
                    parts=[types.Part(text="No candidate PG documents to match against.")]
                ),
            )
            return

        log.info("starting matching over %d candidates", len(candidates))

        match_reports: list[dict] = []
        total_matches = 0
        fallback_used = 0

        if is_government:
            case_kw_str = ", ".join(filter(None, [
                alert_meta.get("news_title", ""),
                alert_meta.get("issuing_body", ""),
                alert_meta.get("issuing_body_category", ""),
            ]))
            case_citation = (
                alert_meta.get("news_lni", "")
                or alert_meta.get("gov_news_lni", "")
                or "N/A"
            )
        else:
            case_kw_str = ", ".join(case_keywords[:80]) if case_keywords else "N/A"

        for doc_idx, pg_doc in enumerate(candidates):
            pg_doc_id = pg_doc["doc_id"]
            pg_doc_title = pg_doc.get("doc_title", "")
            source_file = pg_doc.get("source_file", "")
            para_count = pg_doc.get("para_match_count", 0)

            # --- normalized log format: per-doc matching line ---
            log.info(
                "step=matching [%d/%d] matching doc=%s score=%.4f title=%r",
                doc_idx + 1, len(candidates), pg_doc_id,
                pg_doc.get("score", 0.0), pg_doc_title[:80],
            )

            matched = pg_doc.get("matched_paragraphs") or []
            if not matched:
                if is_government:
                    matched = _build_government_evidence(
                        gov_source_summaries,
                        gov_prompt2_outputs,
                        alert_meta,
                    )
                    if matched:
                        fallback_used += 1
                        log.info(
                            "  government evidence built: %d items",
                            len(matched),
                        )
                    else:
                        log.warning("  government evidence empty -- skipping")
                        log.info("step=matching no sections matched")
                        continue
                else:
                    fb = _fallback_chunks_for_pg_doc(
                        pg_doc, case_chunks, case_chunk_embeddings,
                    )
                    if fb:
                        fallback_used += 1
                        matched = fb
                        log.info("  fallback evidence built: %d case chunks (no L2 hits)",
                                 len(fb))
                    else:
                        log.warning("  no matched paragraphs AND fallback failed -- skipping")
                        log.info("step=matching no sections matched")
                        continue

            if is_government:
                matched_para_text = _format_government_evidence(matched)
            else:
                matched_para_text = _format_matched_paragraphs(matched, case_chunks)

            sections: list[dict] = []
            resolved_source = _resolve_pg_source_file(source_file)
            if resolved_source:
                try:
                    sections = parse_pgdoc_sections(resolved_source)
                except Exception as exc:
                    log.error(
                        "  parse_pgdoc_sections error: %s%s",
                        exc,
                        "" if _PG_DOCS_DIR else "  (set PG_DOCS_DIR to your PG XML folder)",
                    )

            if not sections:
                # Last-ditch: synthesise a single "section" from whatever
                # PG-side text we already have on hand (the L3 evidence
                # carries pg_text_preview from each matched chunk).
                synth_text = "\n\n".join(
                    (mp.get("pg_text_preview") or "") for mp in matched
                ).strip()
                if synth_text:
                    sections = [{
                        "section_id": "synth_from_l3_evidence",
                        "heading": pg_doc_title,
                        "text": synth_text,
                        "subsections": [],
                    }]
                else:
                    log.warning("  no sections parseable from PG doc -- skipping")
                    log.info("step=matching no sections matched")
                    continue

            log.info("  parsed PG doc into %d sections", len(sections))

            matched_sections: list[dict] = []
            t_llm_total = 0.0
            llm_calls = 0

            # Build the list of sections worth scoring (skip tiny ones)
            sections_to_score = [
                s for s in sections
                if len(s["text"][:5_000]) >= 30
            ]

            def _score_section(section: dict) -> tuple[dict, dict | None, float]:
                """Run one section's matching LLM call. Returns (section, result_or_None, elapsed_ms)."""
                section_text = section["text"][:5_000]
                user_msg = MATCHING_USER_TEMPLATE.format(
                    matched_case_paragraphs=matched_para_text,
                    case_keywords=case_kw_str,
                    case_citation=case_citation or "N/A",
                    pg_doc_title=pg_doc_title,
                    pg_doc_id=pg_doc_id,
                    section_id=section["section_id"],
                    section_heading=section.get("heading", "(no heading)"),
                    section_text=section_text,
                )
                t0 = time.perf_counter()
                try:
                    raw = call_llm_json(
                        system=MATCHING_SYSTEM,
                        user=user_msg,
                        model_type="strong",
                    )
                    dt = (time.perf_counter() - t0) * 1000.0
                    return section, json.loads(raw), dt
                except (json.JSONDecodeError, Exception) as exc:
                    dt = (time.perf_counter() - t0) * 1000.0
                    log.error("    LLM error on section=%s: %s",
                              section["section_id"], exc)
                    return section, None, dt

            # Run the section calls concurrently. The calls are independent and
            # I/O-bound (waiting on the LLM gateway), so a thread pool gives a
            # big wall-clock speedup without touching Qdrant or the results.
            # Tunable via MATCHING_CONCURRENCY (default 5). Set to 1 to revert
            # to fully sequential behaviour.
            concurrency = max(1, int(os.getenv("MATCHING_CONCURRENCY", "5")))
            t_batch0 = time.perf_counter()

            if concurrency == 1 or len(sections_to_score) <= 1:
                results_iter = (_score_section(s) for s in sections_to_score)
            else:
                from concurrent.futures import ThreadPoolExecutor
                workers = min(concurrency, len(sections_to_score))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    results_iter = list(pool.map(_score_section, sections_to_score))

            for section, result, dt in results_iter:
                t_llm_total += dt
                llm_calls += 1
                if result is None:
                    continue
                strength = result.get("match_strength", "NONE")
                if result.get("is_impacted") and strength in _MATCH_STRENGTHS:
                    matched_sections.append({
                        "section_id": section["section_id"],
                        "section_heading": section.get("heading", ""),
                        "section_text": section["text"][:5_000],
                        "match_strength": strength,
                        "match_reason": result.get("match_reason", ""),
                        "relevant_case_aspects": result.get("relevant_case_aspects", []),
                        "affected_concepts": result.get("affected_concepts", []),
                    })
                    log.debug("    section=%s strength=%s elapsed_ms=%.1f",
                              section["section_id"], strength, dt)

            t_batch_wall = (time.perf_counter() - t_batch0) * 1000.0

            if matched_sections:
                total_matches += len(matched_sections)
                match_reports.append({
                    "pg_doc_id": pg_doc_id,
                    "pg_doc_title": pg_doc_title,
                    "source_file": source_file,
                    "score": pg_doc.get("score", 0),
                    "matched_paragraphs": matched,
                    "matched_sections": matched_sections,
                    "fallback_evidence": bool(pg_doc.get("matched_paragraphs") is None
                                              or not pg_doc.get("matched_paragraphs")),
                })
                # --- normalized log format: result line (+ timing on debug) ---
                log.info(
                    "step=matching matched %d/%d sections",
                    len(matched_sections), len(sections_to_score),
                )
                log.debug(
                    "  (llm_calls=%d llm_sum_ms=%.1f wall_ms=%.1f concurrency=%d)",
                    llm_calls, t_llm_total, t_batch_wall, concurrency,
                )
            else:
                # --- normalized log format: result line (+ timing on debug) ---
                log.info("step=matching no sections matched")
                log.debug(
                    "  (llm_calls=%d llm_sum_ms=%.1f wall_ms=%.1f concurrency=%d)",
                    llm_calls, t_llm_total, t_batch_wall, concurrency,
                )

        # Precision cap: keep only the strongest top-K matched docs for this
        # alert (rank by HIGH-section count, then total matched sections, then
        # retrieval score). 0 = keep all (legacy behaviour).
        if _MATCH_TOP_K > 0 and len(match_reports) > _MATCH_TOP_K:
            def _strength_rank(rep):
                secs = rep.get("matched_sections", [])
                highs = sum(1 for s in secs if s.get("match_strength") == "HIGH")
                return (highs, len(secs), rep.get("score", 0) or 0)
            match_reports = sorted(match_reports, key=_strength_rank, reverse=True)[:_MATCH_TOP_K]
            log.info("match top-k cap applied k=%d kept=%d", _MATCH_TOP_K, len(match_reports))

        state["match_reports"] = match_reports

        log.info(
            "matching done docs_with_matches=%d total_sections=%d fallback_used=%d",
            len(match_reports), total_matches, fallback_used,
        )

        summary = (
            f"Matching complete: {len(match_reports)} PG docs with matches, "
            f"{total_matches} total matched sections "
            f"({fallback_used} used fallback evidence)"
        )

        yield Event(
            author=self.name,
            content=types.Content(parts=[types.Part(text=summary)]),
            actions=EventActions(state_delta={"match_reports": match_reports}),
        )


matching_agent = MatchingAgent(
    name="MatchingAgent",
    description=(
        "Grounded section-level impact matching. Uses matched case paragraphs "
        "from retrieval when available, and falls back to top-N case chunks "
        "scored against the PG doc summary when no paragraph evidence exists."
    ),
)