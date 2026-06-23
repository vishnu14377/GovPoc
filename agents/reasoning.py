"""
agents/reasoning.py -- Reasoning Agent (Grounded)
===================================================
For each matched PG document section, generates specific change suggestions
grounded in the actual case paragraphs that matched, not a broad summary.

MULTI-PRACTICE-AREA:
  The reasoning prompt is selected per alert by practice area via
  prompts.reasoning.select_reasoning(pa).  The PA is resolved from the alert
  LNI with tools.pa_resolver.resolve_pa (same priority as everywhere else:
  explicit GOV_PA env -> GDS lookup -> default B&F), so the reasoning prompt,
  the Prompt-2 prompt, and the per-PA log folder all agree on the PA for a
  given alert.

GOVERNMENT EVIDENCE PATH:
  Government alerts have no case_chunks. Their matching evidence is built by
  MatchingAgent (_build_government_evidence) and stored on each match report's
  ``matched_paragraphs`` as dicts carrying ``text_preview`` + ``source_url``.
  When the alert is a government alert (gov_source_summaries present in state),
  reasoning formats evidence from those dicts via
  _format_government_evidence_for_reasoning, instead of the case-chunk path.
  This prevents government docs from being skipped at the evidence guard
  (which previously produced suggestions=0 for every government alert).

OUTPUT SCHEMA NORMALIZATION (the FS/B&F suggestions=0 fix):
  The reasoning PROMPTS are not uniform in output shape:
    - FINANCIALSERVICES and BANKINGANDFINANCE emit ``"suggestions": [ {...} ]``
      (a LIST, possibly with more than one distinct suggestion per section).
    - DISPUTERESOLUTION emits ``"suggestion": {...}`` or ``null`` (SINGULAR).
  The previous parser only read the singular ``result.get("suggestion")`` key,
  so every FS and B&F section was silently logged as "no substantive
  suggestion" even when the model returned a fully-populated ``suggestions``
  list -- reasoning had never produced a suggestion for FS or B&F government
  alerts; only DR worked, by accident of its singular schema matching the
  parser.
  _extract_suggestions() now accepts BOTH shapes, normalises to a list, and the
  agent iterates over EVERY suggestion in a section (not just the first), so
  the multi-suggestion capability the FS/B&F prompts were written for is
  preserved. DR behaviour is byte-identical: its singular object becomes a
  one-element list.

  change_type is validated against the vocabulary the PROMPTS actually emit
  (UPDATE / ADD / REMOVE). The previous code forced change_type into
  UPDATE/NEW/REMOVE, silently rewriting the prompts' ADD -> UPDATE. ADD is now
  preserved; legacy "NEW" is accepted as an alias for ADD.
"""

from __future__ import annotations

import json
from typing import AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types

from tools.llm_helper import call_llm_json
from tools.logging_setup import get_logger, bind_alert
from prompts.reasoning import select_reasoning
from tools.pa_resolver import resolve_pa

_log = get_logger("agents.reasoning")


# change_type values the prompts are allowed to emit.  "NEW" is tolerated as a
# legacy alias for "ADD" so older prompt revisions don't get silently dropped.
_VALID_CHANGE_TYPES = ("UPDATE", "ADD", "REMOVE")
_CHANGE_TYPE_ALIASES = {"NEW": "ADD"}


def _extract_suggestions(result: dict) -> list[dict]:
    """
    Normalise the reasoning LLM output into a list of suggestion dicts,
    accepting BOTH prompt schemas:

      * FS / B&F:  {"suggestions": [ {...}, ... ]}   (plural list)
      * DR:        {"suggestion": {...}} or {"suggestion": null}  (singular)

    Returns a (possibly empty) list of dicts.  Non-dict / null entries are
    dropped.  DR's singular object becomes a one-element list, so its
    downstream behaviour is unchanged.
    """
    raw = result.get("suggestions")
    if raw is None:
        # Singular DR schema (or absent).
        single = result.get("suggestion")
        raw = [single] if single else []
    elif isinstance(raw, dict):
        # Defensive: a model returned a single object under the plural key.
        raw = [raw]
    elif not isinstance(raw, list):
        raw = []

    return [s for s in raw if isinstance(s, dict)]


def _normalise_change_type(suggestion: dict) -> str:
    """
    Validate / normalise change_type against the prompt vocabulary
    (UPDATE / ADD / REMOVE), preserving ADD.  Unknown values default to
    UPDATE (the conservative, most common case).  Returns the normalised
    value and also writes it back onto the suggestion dict.
    """
    ct = (suggestion.get("change_type", "") or "").strip().upper()
    ct = _CHANGE_TYPE_ALIASES.get(ct, ct)
    if ct not in _VALID_CHANGE_TYPES:
        ct = "UPDATE"
    suggestion["change_type"] = ct
    return ct


def _format_evidence_for_reasoning(
    report: dict, case_chunks: list[dict]
) -> str:
    """Build case excerpt text from the matched paragraphs for this PG doc."""
    matched = report.get("matched_paragraphs", [])
    if not matched:
        return "(No specific paragraph evidence available)"

    lines: list[str] = []
    for mp in matched[:10]:
        chunk_idx = mp.get("chunk_index", -1)
        score = mp.get("cosine_score", 0)
        preview = mp.get("text_preview", "")

        full_text = preview
        if 0 <= chunk_idx < len(case_chunks):
            chunk = case_chunks[chunk_idx]
            full_text = chunk.get("text", preview) if isinstance(chunk, dict) else preview

        lines.append(
            f"[Case Para {chunk_idx + 1}] (relevance: {score:.2f})\n{full_text}"
        )

    return "\n\n".join(lines) if lines else "(No matched paragraphs available)"


def _format_government_evidence_for_reasoning(report: dict) -> str:
    """
    Government reasoning evidence.

    Government alerts have no case_chunks. MatchingAgent builds their evidence
    via _build_government_evidence and stores it on report["matched_paragraphs"]
    as dicts with ``text_preview`` + ``source_url`` (gov_evidence=True). Read
    those directly here -- no case_chunks lookup needed.
    """
    matched = report.get("matched_paragraphs", []) or []
    lines: list[str] = []
    for i, item in enumerate(matched[:5]):
        if not isinstance(item, dict):
            continue
        text = (item.get("text_preview") or "").strip()
        if not text:
            continue
        source = item.get("source_url", "")
        score = item.get("cosine_score", 0)
        lines.append(
            f"[Government Source {i + 1}] (relevance: {score:.2f}) source={source}\n{text}"
        )
    return "\n\n".join(lines) if lines else "(No Government source evidence available)"


class ReasoningAgent(BaseAgent):
    """
    Generates grounded WHERE/WHAT/WHY change suggestions using matched case
    paragraphs as evidence instead of the broad case summary.
    """

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        state = ctx.session.state

        match_reports = state.get("match_reports", []) or []
        case_chunks = state.get("case_chunks", []) or []
        is_government = bool(state.get("gov_source_summaries"))
        case_summary = state.get("case_doc_summary", "")
        case_citation = (state.get("case_citation", "")
                         or state.get("case_cite_ref", ""))
        alert_meta = state.get("alert_metadata", {}) or {}
        alert_id = alert_meta.get("lni_id") or state.get("case_id") or "-"
        log = bind_alert(_log, alert_id, step="reasoning")

        # Pick the reasoning prompt for THIS alert's practice area.
        # resolve_pa uses the same priority as everything else:
        #   explicit GOV_PA env -> GDS lookup by LNI -> default (B&F).
        news_lni = alert_meta.get("news_lni", "") or alert_id
        pa, pa_src = resolve_pa(news_lni)
        REASONING_SYSTEM, REASONING_USER_TEMPLATE = select_reasoning(pa)
        log.info("reasoning prompt selected pa=%s via=%s", pa, pa_src)

        if not match_reports:
            log.warning("no matched sections to reason over")
            yield Event(
                author=self.name,
                content=types.Content(
                    parts=[types.Part(text="No matched sections to generate suggestions for.")]
                ),
            )
            return

        all_suggestions: list[dict] = []
        total_suggestions = 0

        log.info("starting reasoning over %d match reports", len(match_reports))

        for report_idx, report in enumerate(match_reports):
            pg_doc_id = report["pg_doc_id"]
            pg_doc_title = report.get("pg_doc_title", "")
            matched_sections = report.get("matched_sections", [])

            log.info("[%d/%d] doc=%s sections=%d",
                     report_idx + 1, len(match_reports),
                     pg_doc_id, len(matched_sections))

            if is_government:
                evidence_text = _format_government_evidence_for_reasoning(report)
            else:
                evidence_text = _format_evidence_for_reasoning(report, case_chunks)

            if (evidence_text.startswith("(No specific")
                    or evidence_text.startswith("(No matched")
                    or evidence_text.startswith("(No Government")):
                log.warning("  no evidence -- skipping doc=%s", pg_doc_id)
                continue

            doc_suggestions: list[dict] = []

            for section in matched_sections:
                sec_heading = section.get("section_heading", "(no heading)")
                user_msg = REASONING_USER_TEMPLATE.format(
                    matched_alert_paragraphs=evidence_text,
                    case_citation=case_citation or "N/A",
                    match_reason=section.get("match_reason", ""),
                    pg_doc_title=pg_doc_title,
                    pg_doc_id=pg_doc_id,
                    section_id=section["section_id"],
                    section_heading=sec_heading,
                    section_text=section.get("section_text", "")[:5_000],
                )

                try:
                    raw = call_llm_json(
                        system=REASONING_SYSTEM,
                        user=user_msg,
                        model_type="strong",
                    )
                    result = json.loads(raw)

                    # --- BOTH-SCHEMA NORMALISATION ---------------------------
                    # FS/B&F -> "suggestions": [...]  ;  DR -> "suggestion": {}
                    suggestions = _extract_suggestions(result)
                    sec_text_lower = section.get("section_text", "").lower()
                    kept_in_section = 0

                    for suggestion in suggestions:
                        ct = _normalise_change_type(suggestion)  # preserves ADD

                        # A suggestion is substantive iff it names what to
                        # change and is not a non-actionable NOTE.
                        if not (suggestion.get("what_to_change", "").strip()
                                and ct != "NOTE"):
                            continue

                        # Grounding: for UPDATE, the quoted "where" text must
                        # actually appear (or substantially overlap) in the PG
                        # section.  ADD uses "where" as an insertion anchor and
                        # may legitimately reference an insertion point, so the
                        # strict membership test only gates UPDATE -- unchanged
                        # from the original logic.
                        where_quote = (suggestion.get("where", "") or "").strip()
                        if where_quote and ct == "UPDATE":
                            if where_quote.lower() not in sec_text_lower:
                                words = where_quote.lower().split()
                                overlap = sum(1 for w in words if w in sec_text_lower)
                                if len(words) > 3 and overlap / len(words) < 0.5:
                                    log.warning(
                                        "  grounding failed section=%s -- quoted text not in PG section",
                                        section["section_id"],
                                    )
                                    continue

                        doc_suggestions.append({
                            "section_id": section["section_id"],
                            "section_heading": sec_heading,
                            "match_strength": section.get("match_strength", ""),
                            "suggestion": suggestion,
                            "priority": result.get("priority", "MEDIUM"),
                            "summary": result.get("summary", ""),
                        })
                        total_suggestions += 1
                        kept_in_section += 1

                    if kept_in_section == 0:
                        log.info("  section=%s no substantive suggestion",
                                 section["section_id"])
                    else:
                        log.info("  section=%s kept %d suggestion(s)",
                                 section["section_id"], kept_in_section)

                except (json.JSONDecodeError, Exception) as exc:
                    log.error("  LLM error on section=%s: %s",
                              section["section_id"], exc)

            if doc_suggestions:
                all_suggestions.append({
                    "pg_doc_id": pg_doc_id,
                    "pg_doc_title": pg_doc_title,
                    "source_file": report.get("source_file", ""),
                    "section_suggestions": doc_suggestions,
                })
                log.info("  kept %d sections with substantive suggestions",
                         len(doc_suggestions))
            else:
                log.info("  no substantive suggestions -- doc filtered out")

        state["suggestions"] = all_suggestions
        log.info(
            "reasoning done total_raw=%d docs_with_suggestions=%d",
            total_suggestions, len(all_suggestions),
        )

        summary = (
            f"Reasoning complete: {total_suggestions} raw suggestions, "
            f"{sum(len(s['section_suggestions']) for s in all_suggestions)} sections "
            f"with substantive changes across {len(all_suggestions)} PG documents"
        )

        yield Event(
            author=self.name,
            content=types.Content(parts=[types.Part(text=summary)]),
            actions=EventActions(state_delta={"suggestions": all_suggestions}),
        )


reasoning_agent = ReasoningAgent(
    name="ReasoningAgent",
    description="Generates grounded WHERE/WHAT/WHY suggestions using matched case paragraphs.",
)