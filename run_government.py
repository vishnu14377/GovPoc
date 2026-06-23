# run_government.py
"""
run_government.py -- Run the Government news alert pipeline
===========================================================

SELF-CONTAINED entry point for Government news alerts.

Two modes controlled by GOV_RETRIEVAL_ONLY in .env:

    GOV_RETRIEVAL_ONLY=0 (default) -- Full pipeline:
        ingestion -> filter -> alert processing -> gov processing ->
        gov retrieval -> matching -> reasoning -> report

    GOV_RETRIEVAL_ONLY=1 -- Retrieval only (fast ~25 secs):
        ingestion -> filter -> alert processing -> gov processing ->
        gov retrieval -> retrieval report

GOLDEN DATA SET (retrieval-only recall check):
    Expected PG documents per alert come from the user-supplied GDS file
    (tools/gds.py): --gds PATH, else GDS_PATH, else data/gds.json. Each
    entry carries its practice-area code, so B&F, DR and FS alerts share the
    same lookup. Without a GDS file the run still completes and the recall
    check is skipped; a GDS path set explicitly but missing or invalid stops
    the run with an error before any API call.

Usage:
    python3 run_government.py <path_to_gov_alert_xml> [--gds PATH]

Example:
    python3 run_government.py "data/Government alerts/GOVNewsAlert_<id>.xml"
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from tools.logging_setup import setup_logging, get_logger  # noqa: E402
from tools.gds import (  # noqa: E402
    GDS_ENV_VAR, GDSError, GDSNotFoundError,
    group_by_alert, load_gds, resolve_gds_path,
)
setup_logging()
_log = get_logger("run_government")

# ---- Check retrieval only mode BEFORE importing agents ----
_RETRIEVAL_ONLY = os.getenv("GOV_RETRIEVAL_ONLY", "0") == "1"

from google.adk.agents.sequential_agent import SequentialAgent  # noqa: E402

from agents.alert_ingestion import alert_ingestion_agent        # noqa: E402
from agents.filter_agent import filter_agent                    # noqa: E402
from agents.alert_processing import alert_processing_agent      # noqa: E402
from agents.government_alert_parsing import government_alert_parsing_agent  # noqa: E402
from agents.government_processing import government_processing_agent        # noqa: E402
from agents.government_retrieval_agent import government_retrieval_agent    # noqa: E402

if not _RETRIEVAL_ONLY:
    from agents.matching import matching_agent      # noqa: E402
    from agents.reasoning import reasoning_agent    # noqa: E402
    from agents.report import report_agent          # noqa: E402

# ---- Build pipeline based on mode ----
if _RETRIEVAL_ONLY:
    _sub_agents = [
        alert_ingestion_agent,
        filter_agent,
        alert_processing_agent,
        government_alert_parsing_agent,
        government_processing_agent,
        government_retrieval_agent,
    ]
    _pipeline_name = "POC1_Government_Retrieval_Only"
    _pipeline_desc = "Government retrieval only -- no matching or suggestions."
else:
    _sub_agents = [
        alert_ingestion_agent,
        filter_agent,
        alert_processing_agent,
        government_alert_parsing_agent,
        government_processing_agent,
        government_retrieval_agent,
        matching_agent,
        reasoning_agent,
        report_agent,
    ]
    _pipeline_name = "POC1_Government_Pipeline"
    _pipeline_desc = "POC-1 Government news alert pipeline with multi-source retrieval."

root_agent = SequentialAgent(
    name=_pipeline_name,
    description=_pipeline_desc,
    sub_agents=_sub_agents,
)

# ---- GDS data for retrieval-only recall measurement ----
DATA_DIR = Path(__file__).resolve().parent / "data"


def configure_gds(cli_path: str | None = None) -> bool:
    """Check the GDS before a run; return True when it loaded.

    ``--gds`` is exported as GDS_PATH so the practice-area lookup in
    tools/pa_resolver.py reads the same file. An explicitly configured GDS
    that is missing or invalid exits with status 2 and a clear message. A
    missing file at the default location is not an error: the pipeline runs
    and the retrieval-only recall check is skipped.
    """
    if cli_path:
        os.environ[GDS_ENV_VAR] = cli_path
    path, explicit = resolve_gds_path()
    try:
        load_gds(path)
    except GDSNotFoundError as exc:
        if explicit:
            print(f"ERROR: {exc}", file=sys.stderr)
            sys.exit(2)
        if _RETRIEVAL_ONLY:
            print(f"  Note: {exc} The recall check will be skipped.")
        return False
    except GDSError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
    _expected_by_alert.cache_clear()
    return True


@functools.lru_cache(maxsize=1)
def _expected_by_alert() -> dict[str, dict]:
    """Evaluated GDS entries grouped by alert ID; {} when no GDS is available."""
    try:
        return group_by_alert(load_gds())
    except GDSError:
        return {}


def _get_expected_docs(lni_id: str) -> list[str]:
    """Get expected doc_ids for this alert from the GDS (PA-aware prefix)."""
    group = _expected_by_alert().get(lni_id)
    return list(group["expected_doc_ids"]) if group else []


def _echo_from_doc_id(doc_id: str) -> str:
    """Strip any <PA>_PN_ prefix to show the bare echo id."""
    if "_PN_" in doc_id:
        return doc_id.split("_PN_", 1)[1]
    return doc_id


def _print_retrieval_only_report(
    lni_id: str,
    cascade_candidates: list[dict],
) -> None:
    """
    Print recall metrics for retrieval-only mode.
    Shows where expected docs ranked after Level 1 -> Cutoff 1 -> Level 2 -> Cutoff 2.
    """
    expected_doc_ids = _get_expected_docs(lni_id)
    if not expected_doc_ids:
        print(f"\n  No GDS entry for LNI {lni_id} -- skipping recall check")
        return

    retrieved_ids = {d.get("doc_id") for d in cascade_candidates if d.get("doc_id")}
    found = [d for d in expected_doc_ids if d in retrieved_ids]
    missed = [d for d in expected_doc_ids if d not in retrieved_ids]

    recall = len(found) / len(expected_doc_ids) * 100 if expected_doc_ids else 0.0

    print()
    print("=" * 60)
    print("  RETRIEVAL ONLY RECALL")
    print("=" * 60)
    print(f"  Expected docs  : {len(expected_doc_ids)}")
    print(f"  Found in result: {len(found)}")
    print(f"  Missed         : {len(missed)}")
    print(f"  Recall         : {recall:.1f}%")
    print(f"  Candidates     : {len(cascade_candidates)}")
    print()

    # Show where expected docs ranked
    rank_map = {d.get("doc_id"): i + 1 for i, d in enumerate(cascade_candidates)}

    print("  Expected doc rankings:")
    for doc_id in expected_doc_ids:
        rank = rank_map.get(doc_id, "NOT FOUND")
        echo_id = _echo_from_doc_id(doc_id)
        status = "[OK]" if doc_id in retrieved_ids else "[--]"
        print(f"    {status} ECHO {echo_id:<12} rank={rank}")

    if missed:
        print()
        print("  MISSED docs:")
        for doc_id in missed:
            echo_id = _echo_from_doc_id(doc_id)
            print(f"    [--] ECHO {echo_id} -- not in retrieval results")

    print("=" * 60)


def _save_retrieval_only_report(
    lni_id: str,
    alert_title: str,
    cascade_candidates: list[dict],
    state: dict,
) -> None:
    """Save a lightweight retrieval-only report JSON."""
    expected_doc_ids = _get_expected_docs(lni_id)
    retrieved_ids = {d.get("doc_id") for d in cascade_candidates}

    report = {
        "mode": "retrieval_only",
        "alert": {
            "lni_id": lni_id,
            "title": alert_title,
        },
        "retrieval": {
            "l1_total": state.get("gov_l1_total", 0),
            "after_cutoff1": state.get("gov_cutoff1_count", 0),
            "after_cutoff2": state.get("gov_cutoff2_count", 0),
            "cutoff1_median": state.get("gov_cutoff1_median", 0.0),
            "cutoff2_median": state.get("gov_cutoff2_median", 0.0),
            "final_candidates": len(cascade_candidates),
            "cascade_candidates": cascade_candidates,
        },
        "evaluation": {
            "expected_docs": expected_doc_ids,
            "found_docs": [d for d in expected_doc_ids if d in retrieved_ids],
            "missed_docs": [d for d in expected_doc_ids if d not in retrieved_ids],
            "recall_pct": round(
                len([d for d in expected_doc_ids if d in retrieved_ids])
                / len(expected_doc_ids) * 100, 1
            ) if expected_doc_ids else 0.0,
        },
    }

    report_path = DATA_DIR / "reports"
    report_path.mkdir(parents=True, exist_ok=True)
    out_file = report_path / f"retrieval_{lni_id}.gov.json"
    out_file.write_text(json.dumps(report, indent=2, default=str))
    print(f"\n  Retrieval report saved to: {out_file}")


async def run_pipeline(alert_xml_path: str) -> dict:
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    retrieval_only = os.getenv("GOV_RETRIEVAL_ONLY", "0") == "1"

    session_service = InMemorySessionService()
    runner = Runner(
        agent=root_agent,
        app_name="poc1_government",
        session_service=session_service,
    )

    session = await session_service.create_session(
        app_name="poc1_government",
        user_id="cli_user",
        state={"alert_xml_path": alert_xml_path},
    )

    stem = Path(alert_xml_path).stem
    alert_id = stem.replace("GOVNewsAlert_", "")
    setup_logging(alert_id=alert_id, force=True)

    mode_label = "RETRIEVAL ONLY" if retrieval_only else "FULL PIPELINE"
    print(f"\nStarting POC-1 Government pipeline [{mode_label}] for: {alert_xml_path}")
    print("Processing module: agents/government_processing.py")
    print("Retrieval module:  tools/government_retrieval.py")
    if retrieval_only:
        print("Mode: RETRIEVAL ONLY -- matching and suggestions skipped")
        print("Set GOV_RETRIEVAL_ONLY=0 in .env to run full pipeline")
    print("=" * 60)

    _log.info(
        "pipeline start alert=%s mode=%s",
        alert_xml_path,
        "retrieval_only" if retrieval_only else "full",
        extra={"alert_id": alert_id, "step": "pipeline"},
    )

    content = types.Content(
        role="user",
        parts=[types.Part(text=f"Process Government alert: {alert_xml_path}")],
    )

    final_report = {}
    final_state = {}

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
            final_state.update(event.actions.state_delta)
            if "final_report" in event.actions.state_delta:
                final_report = event.actions.state_delta["final_report"]

    if retrieval_only:
        # Save lightweight retrieval report
        cascade_candidates = final_state.get("cascade_candidates", [])
        alert_meta = final_state.get("alert_metadata", {}) or {}
        lni_id = alert_meta.get("news_lni", alert_id)
        alert_title = alert_meta.get("news_title", "")

        # Print funnel summary
        print()
        print("=" * 60)
        print("  RETRIEVAL FUNNEL SUMMARY")
        print("=" * 60)
        print(f"  Level 1 total    : {final_state.get('gov_l1_total', '?')}")
        print(f"  After Cutoff 1   : {final_state.get('gov_cutoff1_count', '?')}  "
              f"(median={final_state.get('gov_cutoff1_median', 0.0):.4f})")
        print(f"  After Level 2    : {final_state.get('gov_cutoff1_count', '?')}  "
              f"(re-ranked)")
        print(f"  After Cutoff 2   : {final_state.get('gov_cutoff2_count', '?')}  "
              f"(median={final_state.get('gov_cutoff2_median', 0.0):.4f})")
        print(f"  Final candidates : {len(cascade_candidates)}")
        print("=" * 60)

        _print_retrieval_only_report(lni_id, cascade_candidates)
        _save_retrieval_only_report(lni_id, alert_title, cascade_candidates, final_state)

    elif final_report:
        # Full pipeline -- save normal report
        report_path = DATA_DIR / "reports"
        report_path.mkdir(parents=True, exist_ok=True)
        lni = final_report.get("alert", {}).get("lni_id", "unknown")
        out_file = report_path / f"report_{lni}.gov.json"
        out_file.write_text(json.dumps(final_report, indent=2, default=str))
        print(f"\nReport saved to: {out_file}")

    _log.info(
        "pipeline end alert=%s mode=%s",
        alert_xml_path,
        "retrieval_only" if retrieval_only else "full",
        extra={"alert_id": alert_id, "step": "pipeline"},
    )

    return final_report or final_state


def main():
    ap = argparse.ArgumentParser(
        description="Run the Government news alert pipeline on one alert XML.",
    )
    ap.add_argument("alert_xml", help="Path to a Government alert XML file.")
    ap.add_argument(
        "--gds",
        help="Golden data set JSON for the retrieval-only recall check "
             "(default: $GDS_PATH, else data/gds.json).",
    )
    args = ap.parse_args()
    if not Path(args.alert_xml).is_file():
        print(f"ERROR: File not found -- {args.alert_xml}", file=sys.stderr)
        sys.exit(1)
    configure_gds(args.gds)
    asyncio.run(run_pipeline(args.alert_xml))


if __name__ == "__main__":
    main()