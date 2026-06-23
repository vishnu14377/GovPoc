# agents/government_alert_parsing.py
"""
agents/government_alert_parsing.py -- Government Alert Parsing Agent
====================================================================

Parses Government news alert XML and enriches ``alert_metadata`` with
Government-specific fields required by the downstream Government processing
pipeline.

This agent runs after the shared alert ingestion / processing stages when the
state already contains:

    - alert_xml_path
    - alert_metadata

It performs one job only:

  1. Read ``alert_xml_path`` from pipeline state
  2. Parse the Government alert XML via ``tools.government_xml_parsers``
  3. Merge parsed Government metadata into existing ``alert_metadata``
  4. Store convenience Government fields on state for debugging/reporting

The enriched ``alert_metadata`` then contains fields such as issuing body,
external links, PDF links, landing page links, all_text, practice areas and
Government source classification.
"""

from __future__ import annotations

from typing import AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types

from tools.government_xml_parsers import parse_government_alert
from tools.logging_setup import get_logger, bind_alert, StepTimer

_log = get_logger("agents.government_alert_parsing")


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


class GovernmentAlertParsingAgent(BaseAgent):
    """
    Parses Government alert XML and enriches alert metadata.

    It deliberately updates ``alert_metadata`` in-place via state_delta so
    downstream Government agents can read a single merged metadata object.
    """

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        existing_meta = state.get("alert_metadata", {}) or {}

        xml_path = _first_non_empty(state.get("alert_xml_path", ""))

        alert_id = _first_non_empty(
            existing_meta.get("news_lni"),
            existing_meta.get("lni_id"),
            existing_meta.get("id"),
            "unknown",
        )

        log = bind_alert(_log, alert_id or "-", step="government_alert_parsing")

        if not xml_path:
            log.error("no alert_xml_path found in state")
            yield Event(
                author=self.name,
                content=types.Content(
                    parts=[types.Part(
                        text="ERROR: No alert_xml_path found in state. "
                             "Expected state['alert_xml_path'] to point to a "
                             "Government alert XML file."
                    )]
                ),
            )
            return

        gov_parsed = {}
        try:
            with StepTimer(log, "parse_government_alert_xml"):
                gov_parsed = parse_government_alert(xml_path)
        except Exception as exc:
            log.error("parse_government_alert failed: %s", exc)
            yield Event(
                author=self.name,
                content=types.Content(
                    parts=[types.Part(
                        text=f"ERROR: Government alert XML parsing failed: {exc}"
                    )]
                ),
            )
            return

        if not gov_parsed:
            log.error("parse_government_alert returned empty metadata")
            yield Event(
                author=self.name,
                content=types.Content(
                    parts=[types.Part(
                        text="ERROR: Government alert XML parsing returned no metadata."
                    )]
                ),
            )
            return

        merged_meta = {**existing_meta, **gov_parsed}

        news_lni = _first_non_empty(
            gov_parsed.get("news_lni"),
            merged_meta.get("news_lni"),
            merged_meta.get("lni_id"),
            "unknown",
        )
        news_title = _first_non_empty(gov_parsed.get("news_title"))
        issuing_body = _first_non_empty(gov_parsed.get("issuing_body"))
        issuing_body_category = _first_non_empty(
            gov_parsed.get("issuing_body_category"),
            "Unknown",
        )

        external_links = _as_list(gov_parsed.get("external_links"))
        pdf_links = _as_list(gov_parsed.get("pdf_links"))
        landing_page_links = _as_list(gov_parsed.get("landing_page_links"))
        practice_areas = _as_list(gov_parsed.get("practice_areas"))

        link_count = gov_parsed.get("link_count", len(external_links)) or 0

        log.info(
            "government alert parsed lni=%s title=%r issuing_body=%r "
            "category=%r links=%d pdf_links=%d landing_pages=%d",
            news_lni,
            news_title[:80],
            issuing_body[:80],
            issuing_body_category,
            link_count,
            len(pdf_links),
            len(landing_page_links),
        )

        state_delta = {
            "alert_metadata": merged_meta,
            "gov_news_lni": gov_parsed.get("news_lni"),
            "gov_news_title": gov_parsed.get("news_title"),
            "gov_issuing_body": gov_parsed.get("issuing_body"),
            "gov_issuing_body_category": gov_parsed.get("issuing_body_category"),
            "gov_external_links": gov_parsed.get("external_links", []),
            "gov_link_count": gov_parsed.get("link_count", 0),
        }
        state.update(state_delta)

        summary = (
            "Government alert parsed:\n"
            f"  LNI: {news_lni}\n"
            f"  Title: {news_title}\n"
            f"  Issuing body: {issuing_body}\n"
            f"  Category: {issuing_body_category}\n"
            f"  External links: {link_count}\n"
            f"  PDF links: {len(pdf_links)}\n"
            f"  Landing pages: {len(landing_page_links)}\n"
            f"  Practice areas: {practice_areas}"
        )

        yield Event(
            author=self.name,
            content=types.Content(parts=[types.Part(text=summary)]),
            actions=EventActions(state_delta=state_delta),
        )


government_alert_parsing_agent = GovernmentAlertParsingAgent(
    name="GovernmentAlertParsingAgent",
    description=(
        "Parses Government alert XML and enriches alert_metadata with issuing "
        "body, external links and all Government-specific fields."
    ),
)