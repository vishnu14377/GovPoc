"""
run_with_bm25.py -- Run the pipeline WITH BM25 (cascade)
============================================================
SELF-CONTAINED entry point.  No env-var dispatch, no shared retrieval agent.

This script builds its OWN root pipeline with the BM25 cascade retrieval
agent imported directly from ``agents/retrieval_with_bm25.py``.  Reading
just this file tells you exactly which retrieval module runs.

Pipeline:
    L1 -> top docs by case_summary cosine
    L2 -> semantic + BM25 over runtime-extracted PG keywords  <-- BM25 IS HERE
    L3 -> per-case-chunk semantic re-rank (NO BM25 at L3)

Usage:
    python3 run_with_bm25.py <path_to_alert_xml>

Example:
    python3 run_with_bm25.py docs/CaseNewsAlert_<id>.xml
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from tools.logging_setup import setup_logging, get_logger  # noqa: E402
setup_logging()
_log = get_logger("run_with_bm25")

# ---- Pipeline wiring -------------------------------------------------------
# Every agent except retrieval is shared between the two run scripts; only
# the retrieval agent differs.  The line below is the single point where the
# "with BM25" choice is made.
from google.adk.agents.sequential_agent import SequentialAgent  # noqa: E402

from agents.alert_ingestion import alert_ingestion_agent  # noqa: E402
from agents.filter_agent import filter_agent  # noqa: E402
from agents.alert_processing import alert_processing_agent  # noqa: E402
from agents.case_processing import case_processing_agent  # noqa: E402
from agents.retrieval_with_bm25 import retrieval_agent_with_bm25  # <-- WITH BM25
from agents.matching import matching_agent  # noqa: E402
from agents.reasoning import reasoning_agent  # noqa: E402
from agents.report import report_agent  # noqa: E402

root_agent = SequentialAgent(
    name="POC1_Pipeline_WithBM25",
    description="POC-1 pipeline with the L1 -> L2(+BM25) -> L3 cascade.",
    sub_agents=[
        alert_ingestion_agent,
        filter_agent,
        alert_processing_agent,
        case_processing_agent,
        retrieval_agent_with_bm25,  # tools/retrieval_with_bm25.cascade_retrieve
        matching_agent,
        reasoning_agent,
        report_agent,
    ],
)

# ---- Runner ----------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent / "data"
GT_PATH = DATA_DIR / "ground_truth.json"


def _load_ground_truth() -> list[dict]:
    if not GT_PATH.exists():
        return []
    with open(GT_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else data.get("cases", [])


def _print_retrieval_metrics(final_report: dict) -> None:
    gt_list = _load_ground_truth()
    if not gt_list:
        return

    case_id = final_report.get("case", {}).get("case_id", "")
    lni_id = final_report.get("alert", {}).get("lni_id", "")

    gt_entry = None
    for entry in gt_list:
        if entry.get("case_id") == case_id:
            gt_entry = entry
            break
        if entry.get("alert_xml") and case_id in entry["alert_xml"]:
            gt_entry = entry
            break
        if entry.get("lni_id") and entry["lni_id"] == lni_id:
            gt_entry = entry
            break

    if not gt_entry:
        return

    expected_docs = set(gt_entry.get("expected_pg_docs", []))
    predicted_docs = set(
        d["pg_doc_id"] for d in final_report.get("impacted_documents", [])
    )

    n_correct = len(predicted_docs & expected_docs)
    n_retrieved = len(predicted_docs)
    n_expected = len(expected_docs)

    precision = n_correct / n_retrieved * 100 if n_retrieved else 0.0
    recall = n_correct / n_expected * 100 if n_expected else 0.0

    print()
    print("=" * 60)
    print("  RETRIEVAL ACCURACY (with BM25 at L2)")
    print("=" * 60)
    print(
        f"  Precision : {precision:.1f}%  "
        f"({n_correct} correct out of {n_retrieved} retrieved)"
    )
    print(
        f"  Recall    : {recall:.1f}%  "
        f"({n_correct} correct out of {n_expected} expected)"
    )
    print("=" * 60)


async def run_pipeline(alert_xml_path: str) -> dict:
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    session_service = InMemorySessionService()
    runner = Runner(
        agent=root_agent,
        app_name="poc1_with_bm25",
        session_service=session_service,
    )

    session = await session_service.create_session(
        app_name="poc1_with_bm25",
        user_id="cli_user",
        state={"alert_xml_path": alert_xml_path},
    )

    print(f"\nStarting POC-1 pipeline (WITH BM25 at L2) for: {alert_xml_path}")
    print("Retrieval module: tools/retrieval_with_bm25.py (cascade_retrieve)")
    print("=" * 60)
    _log.info("pipeline start alert=%s mode=with_bm25", alert_xml_path,
              extra={"alert_id": Path(alert_xml_path).stem, "step": "pipeline"})

    content = types.Content(
        role="user",
        parts=[types.Part(text=f"Process alert: {alert_xml_path}")],
    )

    final_report = {}
    async for event in runner.run_async(
        user_id="cli_user",
        session_id=session.id,
        new_message=content,
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if hasattr(part, "text") and part.text:
                    print(f"\n[{event.author}]")
                    print(part.text)

        if event.actions and event.actions.state_delta:
            if "final_report" in event.actions.state_delta:
                final_report = event.actions.state_delta["final_report"]

    if final_report:
        report_path = Path("data") / "reports"
        report_path.mkdir(parents=True, exist_ok=True)
        lni = final_report.get("alert", {}).get("lni_id", "unknown")
        out_file = report_path / f"report_{lni}.with_bm25.json"
        out_file.write_text(json.dumps(final_report, indent=2, default=str))
        print(f"\nReport saved to: {out_file}")

        _print_retrieval_metrics(final_report)

    return final_report


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 run_with_bm25.py <path_to_alert_xml>")
        sys.exit(1)
    alert_path = sys.argv[1]
    if not Path(alert_path).is_file():
        print(f"ERROR: File not found -- {alert_path}")
        sys.exit(1)
    asyncio.run(run_pipeline(alert_path))


if __name__ == "__main__":
    main()
