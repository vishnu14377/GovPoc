"""
agents/filter_agent.py -- Filter Agent (passthrough)
======================================================
Iteration 2 dropped the practice-area filter (PA is no longer stored in PG
metadata).  This agent is now a true no-op that always sets
``state['should_process'] = True`` and emits a single log line.  Kept in the
pipeline for back-compat -- if/when a jurisdiction or recency filter becomes
necessary, this is the natural place to plug it in.
"""

from __future__ import annotations

from typing import AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types

from tools.logging_setup import get_logger, bind_alert

_log = get_logger("agents.filter")


class FilterAgent(BaseAgent):
    """Passthrough -- always allows the alert to proceed."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        alert_meta = state.get("alert_metadata", {}) or {}
        alert_id = alert_meta.get("lni_id") or "-"
        log = bind_alert(_log, alert_id, step="filter")

        should_process = True
        reason = "passthrough (no practice-area filter in Iteration 2)"
        log.info("decision should_process=%s reason=%s", should_process, reason)

        state["should_process"] = should_process

        yield Event(
            author=self.name,
            content=types.Content(
                parts=[types.Part(text=f"Filter: {reason}. should_process={should_process}")]
            ),
            actions=EventActions(state_delta={"should_process": should_process}),
        )


filter_agent = FilterAgent(
    name="FilterAgent",
    description=(
        "Passthrough filter (Iteration 2 -- practice-area filtering removed)."
    ),
)
