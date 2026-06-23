"""
agents/alert_processing.py -- Alert Processing Agent
======================================================
Parses alert XML to extract metadata including:
  - cite_defs and cite_refs for case alerts
  - legislation metadata for legislation alerts
  - practice area
  - key holdings from XML structure + LLM fallback
"""

from __future__ import annotations

import json
import re
from typing import AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types

from tools.xml_parsers import parse_alert, detect_doc_type
from tools.legislation_xml_parsers import parse_legislation_alert
from tools.logging_setup import get_logger, bind_alert

_log = get_logger("agents.alert_processing")

_KEY_HOLDINGS_SYSTEM = """\
You are a legal analyst. Given the text of a case news alert or legislation alert, extract:
1. key_holdings: A list of the key legal holdings, changes, obligations, amendments, commencement points, or legal effects mentioned.
2. summary: A concise summary (3-5 sentences) of what the alert says and why it matters.
3. key_phrases: Important legal phrases or terms from the alert.

Return ONLY a JSON object with these three fields. No markdown, no code fences.\
"""


def _try_parse_json(raw: str) -> dict:
    """Parse JSON from LLM response, handling code fences and partial JSON."""
    cleaned = raw.strip()
    cleaned = re.sub(r"```(?:json)?", "", cleaned).strip().strip("`")
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return {}


def _join(values: list[str]) -> str:
    """Join list values for display/report fields."""
    return ", ".join(v for v in values if v)


class AlertProcessingAgent(BaseAgent):
    """
    Parses alert XML and extracts structured metadata.

    For case alerts:
      - Uses parse_alert()

    For legislation alerts:
      - Uses parse_legislation_alert()
      - Normalises fields into the same alert_metadata shape expected by
        downstream agents.
    """

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        xml_path = state.get("alert_xml_path", "")
        log = bind_alert(_log, "-", step="alert_processing")

        if not xml_path:
            log.error("no alert_xml_path in state")
            yield Event(
                author=self.name,
                content=types.Content(
                    parts=[types.Part(text="ERROR: No alert_xml_path in state.")]
                ),
            )
            return

        doc_type = detect_doc_type(xml_path)

        if doc_type == "legislation_alert":
            leg = parse_legislation_alert(xml_path)

            alert_metadata = {
                "alert_type": "legislation_alert",

                "lni_id": leg.get("news_lni", ""),
                "news_lni": leg.get("news_lni", ""),

                "news_title": leg.get("news_title", ""),
                "official_title": leg.get("official_title", ""),
                "legislation_citation": leg.get("legislation_citation", ""),

                "cite_defs": [],
                "cite_refs": leg.get("all_citations", []),
                "all_citations": leg.get("all_citations", []),

                "date_of_decision": None,
                "court_name": None,

                "jurisdiction": _join(leg.get("jurisdictions", [])),
                "jurisdictions": leg.get("jurisdictions", []),

                "practice_area": _join(leg.get("practice_areas", [])),
                "practice_areas": leg.get("practice_areas", []),

                "news_summary": (
                    leg.get("summary_text", "")
                    or leg.get("body_text", "")
                ),
                "summary_text": leg.get("summary_text", ""),
                "body_text": leg.get("body_text", ""),

                "affected_legislation": leg.get("affected_legislation", []),
                "enabling_powers": leg.get("enabling_powers", []),

                "source_file": str(xml_path),
                "key_holdings": [],
                "xml_holdings": [],
                "key_phrases": [],
            }

        else:
            alert_data = parse_alert(xml_path)

            alert_metadata = {
                "alert_type": "case_alert",

                "lni_id": alert_data.get("lni_id"),
                "cite_defs": alert_data.get("cite_defs", []),
                "cite_refs": alert_data.get("cite_refs", []),
                "date_of_decision": alert_data.get("date_of_decision"),
                "court_name": alert_data.get("court_name"),
                "jurisdiction": alert_data.get("jurisdiction"),
                "practice_area": alert_data.get("practice_area"),
                "news_summary": alert_data.get("news_summary", ""),
                "source_file": alert_data.get("source_file", ""),
                "key_holdings": alert_data.get("xml_holdings", []),
                "xml_holdings": alert_data.get("xml_holdings", []),
                "key_phrases": [],
            }

        # Rebind logger with alert_id now that we know it.
        alert_id = alert_metadata.get("lni_id") or "-"
        log = bind_alert(_log, alert_id, step="alert_processing")

        log.info(
            "alert parsed type=%s lni=%s cite_defs=%d cite_refs=%d "
            "practice_area=%r news_summary_chars=%d xml_holdings=%d",
            alert_metadata.get("alert_type"),
            alert_metadata.get("lni_id"),
            len(alert_metadata.get("cite_defs", [])),
            len(alert_metadata.get("cite_refs", [])),
            alert_metadata.get("practice_area"),
            len(alert_metadata.get("news_summary", "")),
            len(alert_metadata.get("key_holdings", [])),
        )
        log.debug(
            "cite_defs=%s cite_refs=%s",
            alert_metadata.get("cite_defs", []),
            alert_metadata.get("cite_refs", []),
        )

        # Enrich with LLM-based key holdings extraction.
        news_summary = alert_metadata.get("news_summary", "")
        if news_summary and len(news_summary) > 50:
            try:
                from tools.llm_helper import call_llm
                result = call_llm(
                    system=_KEY_HOLDINGS_SYSTEM,
                    user=f"ALERT TEXT:\n{news_summary[:4_000]}",
                    model_type="fast",
                )
                parsed = _try_parse_json(result)
                if parsed:
                    llm_holdings = parsed.get("key_holdings", [])
                    if llm_holdings:
                        existing = set(alert_metadata["key_holdings"])
                        for h in llm_holdings:
                            if h and h not in existing:
                                alert_metadata["key_holdings"].append(h)
                                existing.add(h)

                    alert_metadata["key_phrases"] = parsed.get("key_phrases", [])
                    if parsed.get("summary"):
                        alert_metadata["llm_summary"] = parsed["summary"]
                    log.info(
                        "LLM extracted holdings=%d phrases=%d",
                        len(llm_holdings),
                        len(alert_metadata["key_phrases"]),
                    )
            except Exception as exc:
                log.warning(
                    "LLM extraction failed: %s (xml_holdings still available: %d)",
                    exc,
                    len(alert_metadata["key_holdings"]),
                )
        else:
            log.info(
                "news summary too short (%d chars) -- xml holdings only",
                len(news_summary),
            )

        state["alert_metadata"] = alert_metadata

        summary_lines = [
            f"Type: {alert_metadata.get('alert_type')}",
            f"LNI: {alert_metadata.get('lni_id')}",
            f"Title: {alert_metadata.get('news_title', '')}",
            f"Official Title: {alert_metadata.get('official_title', '')}",
            f"Legislation Citation: {alert_metadata.get('legislation_citation', '')}",
            f"Court: {alert_metadata.get('court_name')}",
            f"Jurisdiction: {alert_metadata.get('jurisdiction')}",
            f"Practice Area: {alert_metadata.get('practice_area')}",
            f"cite_defs (normcite): {alert_metadata.get('cite_defs', [])}",
            f"cite_refs: {alert_metadata.get('cite_refs', [])}",
            f"News summary: {len(news_summary)} chars",
            f"Key holdings: {len(alert_metadata.get('key_holdings', []))} extracted",
        ]

        yield Event(
            author=self.name,
            content=types.Content(
                parts=[types.Part(
                    text="Alert metadata extracted:\n" + "\n".join(summary_lines)
                )]
            ),
            actions=EventActions(state_delta={"alert_metadata": alert_metadata}),
        )


alert_processing_agent = AlertProcessingAgent(
    name="AlertProcessingAgent",
    description=(
        "Parses case or legislation alert XML, extracts citations, "
        "practice area, summary text, and key holdings."
    ),
)