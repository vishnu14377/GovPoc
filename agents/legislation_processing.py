"""
agents/legislation_processing.py -- Legislation Processing Agent
=================================================================

Processes legislation alerts without looking up a pre-indexed court case.

For legislation alerts:
  1. Read legislation alert metadata directly from pipeline state
  2. Build a retrieval summary from title, official title, summary/body text,
     citation references, affected legislation, enabling powers and holdings
  3. Create a summary embedding
  4. Store it as ``case_summary_embedding`` so the existing retrieval agent
     can run without modification
  5. Store legislation keywords as ``case_keywords`` for BM25/cascade support

This intentionally reuses case-* state keys because downstream retrieval was
originally written for case alerts.
"""

from __future__ import annotations

from typing import AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types

from tools.embeddings import (
    encode_single_as_query,
    encode_long_text_as_query,
)
from tools.retrieval import extract_keywords
from tools.logging_setup import get_logger, bind_alert, StepTimer

_log = get_logger("agents.legislation_processing")


def _as_list(value) -> list[str]:
    """Normalise state values into a clean list of strings."""
    if not value:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, tuple):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value).strip()] if str(value).strip() else []


def _first_non_empty(*values) -> str:
    """Return the first non-empty string value."""
    for value in values:
        if value and str(value).strip():
            return str(value).strip()
    return ""


def _join_list(label: str, values: list[str]) -> str:
    """Render a labelled list section for embedding text."""
    if not values:
        return ""
    return f"{label}: " + " | ".join(values)


def _build_legislation_summary_text(alert_meta: dict) -> str:
    """
    Build the compact legislation retrieval text.

    This is the text that becomes ``case_summary_embedding``.  It should carry
    enough legal signal for PG matching: title, citation, affected provisions,
    enabling powers, jurisdictions, practice areas and summary/body text.
    """
    news_title = _first_non_empty(
        alert_meta.get("news_title"),
        alert_meta.get("title"),
        alert_meta.get("alert_title"),
    )
    official_title = _first_non_empty(
        alert_meta.get("official_title"),
        alert_meta.get("legislation_title"),
        alert_meta.get("instrument_title"),
    )
    legislation_citation = _first_non_empty(
        alert_meta.get("legislation_citation"),
        alert_meta.get("citation"),
        alert_meta.get("case_citation"),
    )

    summary_text = _first_non_empty(
        alert_meta.get("summary_text"),
        alert_meta.get("news_summary"),
        alert_meta.get("body_text"),
        alert_meta.get("alert_text"),
    )
    body_text = _first_non_empty(
        alert_meta.get("body_text"),
        alert_meta.get("news_summary"),
        alert_meta.get("summary_text"),
    )

    cite_defs = _as_list(alert_meta.get("cite_defs"))
    cite_refs = _as_list(alert_meta.get("cite_refs"))
    all_citations = _as_list(alert_meta.get("all_citations"))
    affected_legislation = _as_list(alert_meta.get("affected_legislation"))
    enabling_powers = _as_list(alert_meta.get("enabling_powers"))
    jurisdictions = _as_list(alert_meta.get("jurisdictions"))
    practice_areas = _as_list(alert_meta.get("practice_areas"))
    xml_holdings = _as_list(alert_meta.get("xml_holdings"))

    parts = [
        f"NEWS TITLE: {news_title}" if news_title else "",
        f"OFFICIAL TITLE: {official_title}" if official_title else "",
        f"LEGISLATION CITATION: {legislation_citation}" if legislation_citation else "",
        _join_list("CITE DEFS", cite_defs),
        _join_list("CITE REFS", cite_refs),
        _join_list("ALL CITATIONS", all_citations),
        _join_list("AFFECTED LEGISLATION", affected_legislation),
        _join_list("ENABLING POWERS", enabling_powers),
        _join_list("JURISDICTIONS", jurisdictions),
        _join_list("PRACTICE AREAS", practice_areas),
        _join_list("KEY HOLDINGS", xml_holdings),
        "",
        "SUMMARY:",
        summary_text,
    ]

    # Include body text only when it adds extra signal.
    if body_text and body_text != summary_text:
        parts.extend(["", "BODY TEXT:", body_text[:40_000]])

    return "\n".join(p for p in parts if p).strip()


def _build_keyword_texts(alert_meta: dict, summary_text: str) -> list[str]:
    """Build source texts for frequency-based keyword extraction."""
    texts: list[str] = []

    for key in (
        "news_title",
        "title",
        "official_title",
        "legislation_title",
        "legislation_citation",
        "citation",
        "summary_text",
        "news_summary",
        "body_text",
    ):
        value = alert_meta.get(key)
        if value:
            texts.append(str(value))

    for key in (
        "cite_defs",
        "cite_refs",
        "all_citations",
        "affected_legislation",
        "enabling_powers",
        "jurisdictions",
        "practice_areas",
        "xml_holdings",
    ):
        values = _as_list(alert_meta.get(key))
        if values:
            texts.append(" ".join(values))

    if summary_text:
        texts.append(summary_text)

    return texts


class LegislationProcessingAgent(BaseAgent):
    """
    Processes legislation alert metadata already present in state.

    It deliberately writes case-compatible state keys:
      - case_summary_embedding
      - case_keywords
      - case_doc_summary
      - case_text
      - case_citation

    This lets the existing retrieval agent work without code changes.
    """

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        alert_meta = state.get("alert_metadata", {}) or {}

        lni_id = _first_non_empty(
            alert_meta.get("news_lni"),
            alert_meta.get("lni_id"),
            alert_meta.get("id"),
            "unknown",
        )

        log = bind_alert(_log, lni_id or "-", step="legislation_processing")

        with StepTimer(log, "build_legislation_summary_text"):
            legislation_summary_text = _build_legislation_summary_text(alert_meta)

        if not legislation_summary_text:
            log.error("no legislation alert text found in state")
            yield Event(
                author=self.name,
                content=types.Content(
                    parts=[types.Part(
                        text="ERROR: No legislation alert text found in state. "
                             "Expected alert_metadata with summary_text, "
                             "news_summary, body_text, title or citations."
                    )]
                ),
            )
            return

        news_title = _first_non_empty(
            alert_meta.get("news_title"),
            alert_meta.get("title"),
            alert_meta.get("alert_title"),
        )
        official_title = _first_non_empty(
            alert_meta.get("official_title"),
            alert_meta.get("legislation_title"),
            alert_meta.get("instrument_title"),
        )
        legislation_citation = _first_non_empty(
            alert_meta.get("legislation_citation"),
            alert_meta.get("citation"),
            alert_meta.get("case_citation"),
        )

        cite_refs = _as_list(alert_meta.get("cite_refs"))
        cite_defs = _as_list(alert_meta.get("cite_defs"))
        all_citations = _as_list(alert_meta.get("all_citations"))

        log.info(
            "legislation alert loaded lni=%s title=%r official=%r citation=%r chars=%d",
            lni_id,
            news_title[:80],
            official_title[:80],
            legislation_citation,
            len(legislation_summary_text),
        )

        # ---------------------- summary embedding ---------------------
        # ---------------------- summary embedding ---------------------
        case_summary_embedding = None
        try:
            with StepTimer(log, "summary_embedding"):
                case_summary_embedding = encode_single_as_query(
                    legislation_summary_text[:8_000]
                )
                log.info(
                    "summary embedding built dim=%d",
                    len(case_summary_embedding) if case_summary_embedding else 0,
                )
        except Exception as exc:
            log.warning("summary embedding failed: %s", exc)

        # ---------------------- pooled full-doc embedding --------------
        case_full_doc_embedding = None
        try:
            with StepTimer(log, "full_doc_embedding_pooled"):
                case_full_doc_embedding = encode_long_text_as_query(
                    legislation_summary_text[:40_000]
                )
                log.info(
                    "full-doc pooled embedding built over ~%d chars",
                    len(legislation_summary_text),
                )
        except Exception as exc:
            log.warning("full-doc embedding failed: %s", exc)
            
        # ---------------------- keywords ------------------------------
        keyword_texts = _build_keyword_texts(alert_meta, legislation_summary_text)
        keywords = extract_keywords(keyword_texts)
        log.info(
            "keywords extracted count=%d sample=%s",
            len(keywords), keywords[:15],
        )

        case_id = lni_id or "legislation_alert"
        case_title = official_title or news_title
        case_cite = legislation_citation or (
            cite_refs[0] if cite_refs else all_citations[0] if all_citations else ""
        )

        # These fields intentionally mirror the case pipeline state contract.
        state_delta = {
            "case_id": case_id,
            "case_title": case_title,
            "case_cite_ref": case_cite,
            "case_citation": case_cite,
            "case_text": legislation_summary_text[:80_000],
            "case_chunks": [],
            "case_chunk_metadata": [],
            "case_doc_summary": legislation_summary_text,
            "case_retrieval_profile": "",
            "case_summary_embedding": case_summary_embedding,
            "case_full_doc_embedding": case_full_doc_embedding,
            "case_chunk_embeddings": [],
            "case_doc_embeddings": {},
            "case_keywords": keywords,

            # Legislation-specific convenience keys for debugging/reporting.
            "legislation_id": case_id,
            "legislation_title": case_title,
            "legislation_citation": case_cite,
            "legislation_summary_text": legislation_summary_text,
            "legislation_keywords": keywords,
        }
        state.update(state_delta)

        summary = (
            f"Legislation alert '{case_id}' processed:\n"
            f"  Title: {case_title}\n"
            f"  Citation: {case_cite}\n"
            f"  cite_defs: {len(cite_defs)}\n"
            f"  cite_refs: {len(cite_refs)}\n"
            f"  all_citations: {len(all_citations)}\n"
            f"  Summary chars: {len(legislation_summary_text)}\n"
            f"  case_summary_embedding: {'ready' if case_summary_embedding else 'none'}\n"
            f"  case_full_doc_embedding: {'ready' if case_full_doc_embedding else 'none'}\n"
            f"  Keywords: {len(keywords)}"
        )

        yield Event(
            author=self.name,
            content=types.Content(parts=[types.Part(text=summary)]),
            actions=EventActions(state_delta=state_delta),
        )


legislation_processing_agent = LegislationProcessingAgent(
    name="LegislationProcessingAgent",
    description=(
        "Processes legislation alert text directly from state, creates a "
        "case-compatible summary embedding and keywords so the existing "
        "retrieval agent can run without modification."
    ),
)