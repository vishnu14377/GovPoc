# evaluate_gov.py
"""
evaluate_gov.py -- Evaluation Framework for Government news alert pipeline
==========================================================================

Compares Government pipeline reports against the Government GDS labels and
produces precision AND recall in the same sheet:

    Alert | Expected ECHO ID | Expected PG Title | In Retrieval |
    In Matching | L1 Position | Combined Score | Best Score |
    Boosted | Hit Count | Docs Returned | Correct Docs | Precision % | Recall %

GOLDEN DATA SET:
    Expected documents come from the user-supplied GDS JSON (tools/gds.py):
    --gds PATH, else GDS_PATH, else data/gds.json. The script exits with a
    clear error if the file is missing or invalid. Each entry carries a
    practice-area code, so the doc_id prefix is built per entry:
        BANKINGANDFINANCE -> BANKINGANDFINANCE_PN_<echo>
        DISPUTERESOLUTION -> DISPUTERESOLUTION_PN_<echo>
        FINANCIALSERVICES -> FINANCIALSERVICES_PN_<echo>
    This lets B&F, DR and FS be evaluated together in a single run. Entries
    marked "evaluate": false are not scored.

REPORT DISCOVERY:
    Reports are now written per practice area under
    data/reports/<PRACTICE_AREA>/<LNI>_<timestamp>.json
    so discovery uses a RECURSIVE glob (rglob("*.json")) to pick up every
    PA subfolder, and falls back to flat-level reports too. Reports are
    matched to the GDS by their internal alert.lni_id, so filename shape
    does not matter -- any report whose LNI is not in the GDS is skipped.

Usage:
    python evaluate_gov.py
    python evaluate_gov.py --all
    python evaluate_gov.py --all --gds path/to/gds.json
    python evaluate_gov.py --xlsx out.xlsx
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from tools.gds import group_by_alert, load_gds_or_exit

DATA_DIR = Path(__file__).resolve().parent / "data"
REPORTS_DIR = DATA_DIR / "reports"


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------
def _load_ground_truth(gds_path: Optional[str] = None) -> dict[str, dict]:
    """Expected docs per alert ID from the GDS file (exits if it is missing)."""
    gt_by_lni: dict[str, dict] = {}
    for lni, group in group_by_alert(load_gds_or_exit(gds_path)).items():
        gt_by_lni[lni] = {
            "lni": lni,
            "pa": group["practice_area"],
            "alert_title": group["alert_title"],
            "expected_echo_ids": group["expected_echo_ids"],
            "expected_pg_titles": group["expected_pg_titles"],
            "expected_doc_ids": group["expected_doc_ids"],
        }
    return gt_by_lni


def _load_report(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _discover_reports(report_dir: Optional[Path]) -> list[Path]:
    """
    Find report JSON files recursively.

    Reports are written under data/reports/<PRACTICE_AREA>/<LNI>_<ts>.json,
    so we recurse with rglob to pick up every PA subfolder (and any flat
    reports left at the top level). Reports are later matched to the GDS by
    their internal alert.lni_id, so a report whose LNI is not in the GDS is
    simply skipped -- discovery does not need to filter on filename shape.
    """
    base = report_dir if report_dir is not None else REPORTS_DIR
    return sorted(base.rglob("*.json"))


def _find_ground_truth(lni_id: str, gt_by_lni: dict[str, dict]) -> Optional[dict]:
    return gt_by_lni.get(lni_id)


# ---------------------------------------------------------------------------
# Recall + Precision metrics
# ---------------------------------------------------------------------------
def evaluate_government_metrics(
    retrieval_doc_ids: list[str],
    matching_doc_ids: list[str],
    expected_doc_ids: list[str],
) -> dict:
    retrieval_set = set(retrieval_doc_ids)
    matching_set = set(matching_doc_ids)
    expected_set = set(expected_doc_ids)

    retrieval_found = len(retrieval_set & expected_set)
    matching_found = len(matching_set & expected_set)
    expected = len(expected_set)
    total_returned = len(matching_set)

    retrieval_recall = retrieval_found / expected if expected else 0.0
    matching_recall = matching_found / expected if expected else 0.0
    precision = matching_found / total_returned if total_returned else 0.0

    return {
        "retrieval_recall_pct": round(retrieval_recall * 100, 1),
        "matching_recall_pct": round(matching_recall * 100, 1),
        "precision_pct": round(precision * 100, 1),
        "retrieval_found": retrieval_found,
        "matching_found": matching_found,
        "expected": expected,
        "total_returned": total_returned,
        "retrieval_docs": sorted(retrieval_doc_ids),
        "matching_docs": sorted(matching_doc_ids),
        "expected_docs": sorted(expected_doc_ids),
    }


# ---------------------------------------------------------------------------
# Per-stage row builder
# ---------------------------------------------------------------------------
def _format_pos(pos) -> str:
    if pos is None or pos == "":
        return "-"
    try:
        n = int(pos)
        return str(n) if n > 0 else "-"
    except (TypeError, ValueError):
        return "-"


def _format_score(score) -> str:
    if score is None or score == "":
        return "-"
    try:
        return f"{float(score):.4f}"
    except (TypeError, ValueError):
        return "-"


def _yn(found: bool) -> str:
    return "Y" if found else "N"


def build_stage_rows(
    alert_id: str,
    expected_echo_ids: list[str],
    expected_pg_titles: list[str],
    expected_doc_ids: list[str],
    cascade_candidates: list[dict],
    impacted_documents: list[dict],
) -> list[dict]:
    by_id: dict[str, dict] = {
        c.get("doc_id"): c for c in cascade_candidates if c.get("doc_id")
    }
    matched_ids = {
        d.get("pg_doc_id") for d in impacted_documents if d.get("pg_doc_id")
    }

    # Calculate per-alert precision and recall
    expected_set = set(expected_doc_ids)
    total_returned = len(matched_ids)
    total_correct = len(matched_ids & expected_set)
    total_expected = len(expected_set)

    alert_precision = round(total_correct / total_returned * 100, 1) if total_returned else 0.0
    alert_recall = round(total_correct / total_expected * 100, 1) if total_expected else 0.0

    rows: list[dict] = []
    for echo_id, pg_title, doc_id in zip(
        expected_echo_ids,
        expected_pg_titles,
        expected_doc_ids,
    ):
        cand = by_id.get(doc_id)

        if cand:
            sr = cand.get("stage_ranks") or {}
            ss = cand.get("stage_scores") or {}
            l1 = sr.get("l1")
            combined_score = ss.get("gov_combined_score", cand.get("combined_score"))
            best_score = ss.get("gov_best_score", cand.get("best_score"))
            boosted = cand.get("boosted", False)
            hit_count = cand.get("hit_count", "-")
        else:
            l1 = None
            combined_score = None
            best_score = None
            boosted = "-"
            hit_count = "-"

        rows.append({
            "Alert": alert_id,
            "Expected ECHO ID": echo_id,
            "Expected PG Title": pg_title,
            "In Retrieval": _yn(cand is not None),
            "In Matching": _yn(doc_id in matched_ids),
            "L1 Position": _format_pos(l1),
            "Combined Score": _format_score(combined_score),
            "Best Score": _format_score(best_score),
            "Boosted": boosted,
            "Hit Count": hit_count,
            "Docs Returned": total_returned,
            "Correct Docs": total_correct,
            "Precision %": f"{alert_precision}%",
            "Recall %": f"{alert_recall}%",
        })

    return rows


# ---------------------------------------------------------------------------
# Single-report evaluation
# ---------------------------------------------------------------------------
def evaluate_report(report: dict, ground_truth_entry: dict) -> dict:
    lni_id = report.get("alert", {}).get("lni_id", "unknown")
    expected_echo_ids = ground_truth_entry.get("expected_echo_ids", [])
    expected_pg_titles = ground_truth_entry.get("expected_pg_titles", [])
    expected_doc_ids = ground_truth_entry.get("expected_doc_ids", [])

    cascade_candidates = (
        report.get("retrieval", {}).get("cascade_candidates", []) or []
    )
    impacted_documents = report.get("impacted_documents", []) or []

    retrieval_doc_ids = [d["doc_id"] for d in cascade_candidates if d.get("doc_id")]
    matching_doc_ids = [d["pg_doc_id"] for d in impacted_documents if d.get("pg_doc_id")]

    metrics = evaluate_government_metrics(
        retrieval_doc_ids=retrieval_doc_ids,
        matching_doc_ids=matching_doc_ids,
        expected_doc_ids=expected_doc_ids,
    )

    stage_rows = build_stage_rows(
        alert_id=lni_id,
        expected_echo_ids=expected_echo_ids,
        expected_pg_titles=expected_pg_titles,
        expected_doc_ids=expected_doc_ids,
        cascade_candidates=cascade_candidates,
        impacted_documents=impacted_documents,
    )

    return {
        "lni_id": lni_id,
        "alert_title": ground_truth_entry.get("alert_title", ""),
        "government_recall": metrics,
        "stage_rows": stage_rows,
        "cascade_candidates_returned": len(cascade_candidates),
        "impacted_documents_returned": len(impacted_documents),
    }


# ---------------------------------------------------------------------------
# Pretty printing
# ---------------------------------------------------------------------------
_COL_ORDER = [
    "Alert",
    "Expected ECHO ID",
    "Expected PG Title",
    "In Retrieval",
    "In Matching",
    "L1 Position",
    "Combined Score",
    "Best Score",
    "Boosted",
    "Hit Count",
    "Docs Returned",
    "Correct Docs",
    "Precision %",
    "Recall %",
]


def _print_stage_table(rows: list[dict]) -> None:
    if not rows:
        print("  (no expected docs in Government GDS)")
        return

    widths = {
        c: max(len(c), max(len(str(r.get(c, ""))) for r in rows))
        for c in _COL_ORDER
    }
    sep = "  " + "-+-".join("-" * widths[c] for c in _COL_ORDER)
    header = "  " + " | ".join(c.ljust(widths[c]) for c in _COL_ORDER)
    print(header)
    print(sep)
    for r in rows:
        print("  " + " | ".join(str(r.get(c, "")).ljust(widths[c]) for c in _COL_ORDER))


def _print_results(results: dict) -> None:
    lni_id = results["lni_id"]
    metrics = results["government_recall"]

    print(f"\n{'=' * 78}")
    print(f"  GOVERNMENT EVALUATION: {lni_id}")
    print("=" * 78)
    print()
    print(f"  Alert title: {results.get('alert_title', '')}")
    print()
    print("  GOVERNMENT METRICS")
    print("  ------------------")
    print(
        f"  Retrieval recall : {metrics['retrieval_recall_pct']}%  "
        f"({metrics['retrieval_found']} found / {metrics['expected']} expected)"
    )
    print(
        f"  Matching recall  : {metrics['matching_recall_pct']}%  "
        f"({metrics['matching_found']} matched / {metrics['expected']} expected)"
    )
    print(
        f"  Precision        : {metrics['precision_pct']}%  "
        f"({metrics['matching_found']} correct / {metrics['total_returned']} returned)"
    )
    print(f"  Cascade candidates: {results['cascade_candidates_returned']}")
    print(f"  Impacted documents: {results['impacted_documents_returned']}")
    print()
    print("  GOVERNMENT STAGE TRACKING")
    print("  -------------------------")
    _print_stage_table(results["stage_rows"])
    print()
    print("=" * 78)


# ---------------------------------------------------------------------------
# Aggregate printing + xlsx export
# ---------------------------------------------------------------------------
def _print_aggregate(all_results: list[dict]) -> None:
    if len(all_results) <= 1:
        return

    total_retrieval_found = sum(r["government_recall"]["retrieval_found"] for r in all_results)
    total_matching_found = sum(r["government_recall"]["matching_found"] for r in all_results)
    total_expected = sum(r["government_recall"]["expected"] for r in all_results)
    total_returned = sum(r["government_recall"]["total_returned"] for r in all_results)

    retrieval_recall = total_retrieval_found / total_expected * 100 if total_expected else 0.0
    matching_recall = total_matching_found / total_expected * 100 if total_expected else 0.0
    precision = total_matching_found / total_returned * 100 if total_returned else 0.0

    print(f"\n{'=' * 78}")
    print(f"  AGGREGATE ACROSS {len(all_results)} GOVERNMENT ALERTS")
    print("=" * 78)
    print(f"  Retrieval recall : {retrieval_recall:.1f}%  ({total_retrieval_found} found / {total_expected} expected)")
    print(f"  Matching recall  : {matching_recall:.1f}%  ({total_matching_found} matched / {total_expected} expected)")
    print(f"  Precision        : {precision:.1f}%  ({total_matching_found} correct / {total_returned} returned)")
    print("=" * 78)


def _export_xlsx(all_results: list[dict], out_path: Path) -> None:
    try:
        import openpyxl
    except ImportError:
        print(f"  [Eval] openpyxl not installed (skipping xlsx: {out_path})")
        return

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Government Retrieval"

    ws["A1"] = "PG Document Retrieval [ Government Alerts ] — Precision + Recall"
    ws.append(_COL_ORDER)

    for r in all_results:
        for row in r["stage_rows"]:
            ws.append([row.get(c, "") for c in _COL_ORDER])

    ws.append([])
    ws.append(["AGGREGATE"])

    total_retrieval_found = sum(r["government_recall"]["retrieval_found"] for r in all_results)
    total_matching_found = sum(r["government_recall"]["matching_found"] for r in all_results)
    total_expected = sum(r["government_recall"]["expected"] for r in all_results)
    total_returned = sum(r["government_recall"]["total_returned"] for r in all_results)

    retrieval_recall = total_retrieval_found / total_expected * 100 if total_expected else 0.0
    matching_recall = total_matching_found / total_expected * 100 if total_expected else 0.0
    precision = total_matching_found / total_returned * 100 if total_returned else 0.0

    ws.append(["Retrieval Recall", f"{retrieval_recall:.1f}%", f"({total_retrieval_found}/{total_expected})"])
    ws.append(["Matching Recall",  f"{matching_recall:.1f}%",  f"({total_matching_found}/{total_expected})"])
    ws.append(["Precision",        f"{precision:.1f}%",        f"({total_matching_found}/{total_returned})"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    print(f"  [Eval] xlsx saved -> {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Government pipeline reports.")
    ap.add_argument("report_file", nargs="?", help="Path to a single report JSON file.")
    ap.add_argument("--report-dir", help="Evaluate all report JSONs under this directory (recursive).")
    ap.add_argument("--all", action="store_true", help="Evaluate all report JSONs under data/reports/ (recursive).")
    ap.add_argument("--output", help="Save results JSON to this path.")
    ap.add_argument("--xlsx", help="Save evaluation sheet. Requires openpyxl.")
    ap.add_argument("--gds", help="Golden data set JSON (default: $GDS_PATH, else data/gds.json).")
    args = ap.parse_args()

    gt_by_lni = _load_ground_truth(args.gds)
    if not gt_by_lni:
        print("  [Eval] No Government GDS entries found.")
        sys.exit(1)

    # Discover reports. Reports live under data/reports/<PA>/<LNI>_<ts>.json,
    # so discovery is recursive (rglob). A single explicit report_file wins;
    # otherwise we walk --report-dir, or fall back to data/reports/.
    report_paths: list[Path] = []
    if args.report_file:
        report_paths.append(Path(args.report_file))
    elif args.report_dir:
        report_paths.extend(_discover_reports(Path(args.report_dir)))
    else:
        report_paths.extend(_discover_reports(None))

    if not report_paths:
        print("  [Eval] No Government report files found.")
        sys.exit(1)

    all_results: list[dict] = []

    for rp in report_paths:
        if not rp.is_file():
            print(f"  [Eval] Skipping {rp} -- not found")
            continue

        try:
            report = _load_report(rp)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"  [Eval] Skipping {rp.name} -- could not read JSON ({exc})")
            continue

        # Only pipeline reports carry alert.lni_id. Anything else (e.g. a
        # saved --output results file that landed in the tree) is skipped.
        if not isinstance(report, dict) or "alert" not in report:
            print(f"  [Eval] Skipping {rp.name} -- not a pipeline report")
            continue

        lni_id = report.get("alert", {}).get("lni_id", "")

        gt = _find_ground_truth(lni_id, gt_by_lni)
        if not gt:
            print(f"  [Eval] No GDS entry for LNI '{lni_id}' -- skipping {rp.name}")
            continue

        results = evaluate_report(report, gt)
        results["report_file"] = str(rp)
        all_results.append(results)
        _print_results(results)

    _print_aggregate(all_results)

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"\n  [Eval] Results saved to {out}")

    if args.xlsx:
        _export_xlsx(all_results, Path(args.xlsx))


if __name__ == "__main__":
    main()