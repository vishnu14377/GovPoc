"""
generate_gov_excel.py
=====================
Generates a Government results Excel sheet in a fixed review-sheet layout.

Columns:
    A: Alert Title
    B: Alert LNI
    C: L1 Check (Y/N)
    D: L2 Check (Y/N)  -- same as L1 for Government (no separate L2 cascade)
    E: Doc_Id (ECHO ID only)
    F: L1 Rank
    G: L2 Score
    H: Final Score

Summary table:
    Total Candidate PG Documents
    Practice Area/Source Content
    True Positives, True Negatives, False Positives, False Negatives
    Accuracy, Recall, Precision

Expected documents come from the user-supplied golden data set (tools/gds.py):
--gds PATH, else GDS_PATH, else data/gds.json. The script exits with a clear
error if the file is missing or invalid.

Usage:
    python generate_gov_excel.py
    python generate_gov_excel.py --xlsx data/reports/gov_summary.xlsx
    python generate_gov_excel.py --pa BANKINGANDFINANCE --total-pg-docs 790
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from tools.gds import KNOWN_PRACTICE_AREAS, group_by_alert, load_gds_or_exit

DATA_DIR = Path(__file__).resolve().parent / "data"
REPORTS_DIR = DATA_DIR / "reports"
TOTAL_PG_DOCS = 790  # default corpus size for TN / accuracy; see --total-pg-docs

PA_LABELS = {
    "BANKINGANDFINANCE": "Banking & Finance",
    "FINANCIALSERVICES": "Financial Services",
    "DISPUTERESOLUTION": "Dispute Resolution",
}

def _load_ground_truth(gds_path: Optional[str] = None, pa: Optional[str] = None):
    """Expected docs per alert ID from the GDS file, optionally for one PA."""
    gt = {}
    for lni, group in group_by_alert(load_gds_or_exit(gds_path)).items():
        if pa and group["practice_area"] != pa:
            continue
        gt[lni] = {
            "alert_title": group["alert_title"],
            "practice_area": group["practice_area"],
            "expected": [
                {"echo_id": echo_id, "pg_title": pg_title, "doc_id": doc_id}
                for echo_id, pg_title, doc_id in zip(
                    group["expected_echo_ids"],
                    group["expected_pg_titles"],
                    group["expected_doc_ids"],
                )
            ],
        }
    return gt


def build_excel(
    out_path: Path,
    gds_path: Optional[str] = None,
    pa: Optional[str] = None,
    total_pg_docs: int = TOTAL_PG_DOCS,
    reports_dir: Path = REPORTS_DIR,
) -> None:
    try:
        import openpyxl
        from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
        from openpyxl.utils import get_column_letter
    except ImportError:
        print("openpyxl not installed. Run: pip install openpyxl")
        return

    # Review-sheet colours
    YELLOW = PatternFill("solid", fgColor="FFFF00")
    RED    = PatternFill("solid", fgColor="FF0000")
    GREEN  = PatternFill("solid", fgColor="92D050")
    BLUE_HEADER = PatternFill("solid", fgColor="4472C4")
    LIGHT_BLUE  = PatternFill("solid", fgColor="BDD7EE")
    ORANGE = PatternFill("solid", fgColor="F4B942")

    WHITE_FONT  = Font(color="FFFFFF", bold=True)
    BOLD        = Font(bold=True)

    gt = _load_ground_truth(gds_path, pa)
    pa_label = ", ".join(
        PA_LABELS.get(code, code)
        for code in sorted({g["practice_area"] for g in gt.values()})
    ) or "-"

    # Load all reports
    reports = {}
    for rp in Path(reports_dir).glob("*.gov.json"):
        try:
            r = json.load(open(rp, encoding="utf-8"))
            lni = r.get("alert", {}).get("lni_id", "")
            if lni:
                reports[lni] = r
        except Exception:
            continue

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Government Results"

    # ----------------------------------------------------------------
    # Header row
    # ----------------------------------------------------------------
    headers = [
        "Alert Title", "Alert LNI",
        "L1 Check", "L2 Check",
        "Doc_Id",
        "L1 Rank", "L2 Score", "Final Score",
    ]
    ws.append(headers)
    for col_idx, _ in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = BLUE_HEADER
        cell.font = WHITE_FONT
        cell.alignment = Alignment(horizontal="center")

    # ----------------------------------------------------------------
    # Data rows
    # ----------------------------------------------------------------
    data_rows = []

    for lni, gt_entry in sorted(gt.items()):
        alert_title = gt_entry["alert_title"]
        report = reports.get(lni)

        if not report:
            # No report for this alert
            for exp in gt_entry["expected"]:
                data_rows.append({
                    "alert_title": alert_title,
                    "lni": lni,
                    "l1_check": "N",
                    "l2_check": "N",
                    "echo_id": exp["echo_id"],
                    "l1_rank": "-",
                    "l2_score": "-",
                    "final_score": "-",
                    "found_l1": False,
                    "found_l2": False,
                })
            continue

        candidates = report.get("retrieval", {}).get("cascade_candidates", [])
        impacted = report.get("impacted_documents", [])

        cand_by_id = {c.get("doc_id"): c for c in candidates if c.get("doc_id")}
        matched_ids = {d.get("pg_doc_id") for d in impacted if d.get("pg_doc_id")}

        for exp in gt_entry["expected"]:
            doc_id = exp["doc_id"]
            cand = cand_by_id.get(doc_id)

            found_l1 = cand is not None
            found_l2 = doc_id in matched_ids

            if cand:
                sr = cand.get("stage_ranks", {}) or {}
                ss = cand.get("stage_scores", {}) or {}
                l1_rank = sr.get("l1", "-")
                l2_score = ss.get("gov_l2_score", cand.get("l2_score", "-"))
                final_score = ss.get("gov_final_score", cand.get("final_score", "-"))
                if l2_score != "-":
                    l2_score = f"{float(l2_score):.4f}"
                if final_score != "-":
                    final_score = f"{float(final_score):.4f}"
            else:
                l1_rank = "-"
                l2_score = "-"
                final_score = "-"

            data_rows.append({
                "alert_title": alert_title,
                "lni": lni,
                "l1_check": "Y" if found_l1 else "N",
                "l2_check": "Y" if found_l2 else "N",
                "echo_id": exp["echo_id"],
                "l1_rank": l1_rank if l1_rank != "-" else "-",
                "l2_score": l2_score,
                "final_score": final_score,
                "found_l1": found_l1,
                "found_l2": found_l2,
            })

    # Write data rows
    for row_data in data_rows:
        row_num = ws.max_row + 1
        ws.cell(row=row_num, column=1, value=row_data["alert_title"])
        ws.cell(row=row_num, column=2, value=row_data["lni"])

        # L1 Check
        l1_cell = ws.cell(row=row_num, column=3, value=row_data["l1_check"])
        l1_cell.alignment = Alignment(horizontal="center")
        if row_data["found_l1"]:
            l1_cell.fill = YELLOW
        else:
            l1_cell.fill = RED
            l1_cell.font = Font(color="FFFFFF", bold=True)

        # L2 Check (matching)
        l2_cell = ws.cell(row=row_num, column=4, value=row_data["l2_check"])
        l2_cell.alignment = Alignment(horizontal="center")
        if row_data["found_l2"]:
            l2_cell.fill = YELLOW
        else:
            l2_cell.fill = RED
            l2_cell.font = Font(color="FFFFFF", bold=True)

        ws.cell(row=row_num, column=5, value=row_data["echo_id"])
        ws.cell(row=row_num, column=6, value=row_data["l1_rank"])
        ws.cell(row=row_num, column=7, value=row_data["l2_score"])
        ws.cell(row=row_num, column=8, value=row_data["final_score"])

    # ----------------------------------------------------------------
    # Accuracy row
    # ----------------------------------------------------------------
    acc_row = ws.max_row + 1
    ws.cell(row=acc_row, column=2, value="Accuracy at Each Level").font = BOLD

    # Count totals
    total = len(data_rows)
    l1_found = sum(1 for r in data_rows if r["found_l1"])
    l2_found = sum(1 for r in data_rows if r["found_l2"])

    l1_acc_cell = ws.cell(row=acc_row, column=6, value=f"{round(l1_found/total*100)}%" if total else "0%")
    l1_acc_cell.font = BOLD
    l1_acc_cell.fill = LIGHT_BLUE

    l2_acc_cell = ws.cell(row=acc_row, column=7, value=f"{round(l2_found/total*100)}%" if total else "0%")
    l2_acc_cell.font = BOLD
    l2_acc_cell.fill = LIGHT_BLUE

    # ----------------------------------------------------------------
    # Summary table
    # ----------------------------------------------------------------
    sum_row = ws.max_row + 2

    # Calculate TP TN FP FN
    # TP = expected docs found in matching
    # FN = expected docs NOT found in matching
    # FP = returned docs that are NOT expected
    # TN = PG docs not returned and not expected

    all_returned_ids = set()
    all_expected_ids = set()

    for lni, gt_entry in gt.items():
        report = reports.get(lni)
        for exp in gt_entry["expected"]:
            all_expected_ids.add(exp["doc_id"])
        if report:
            for d in report.get("impacted_documents", []):
                if d.get("pg_doc_id"):
                    all_returned_ids.add(d["pg_doc_id"])

    TP = len(all_returned_ids & all_expected_ids)
    FP = len(all_returned_ids - all_expected_ids)
    FN = len(all_expected_ids - all_returned_ids)
    TN = total_pg_docs - TP - FP - FN

    precision = round(TP / (TP + FP) * 100) if (TP + FP) > 0 else 0
    recall    = round(TP / (TP + FN) * 100) if (TP + FN) > 0 else 0
    accuracy  = round((TP + TN) / total_pg_docs * 100) if total_pg_docs > 0 else 0

    # Headers
    summary_headers = [
        "Total Candidate PG Documents",
        "Practice Area/Source Content",
        "True Positives",
        "True Negatives",
        "False Positives",
        "False Negatives",
        "Accuracy",
        "Recall",
        "Precision",
    ]
    for col_idx, h in enumerate(summary_headers, 1):
        cell = ws.cell(row=sum_row, column=col_idx, value=h)
        cell.fill = ORANGE
        cell.font = BOLD
        cell.alignment = Alignment(horizontal="center")

    # Values
    summary_values = [
        total_pg_docs,
        f"{pa_label}/Government",
        TP,
        TN,
        FP,
        FN,
        f"{accuracy}%",
        f"{recall}%",
        f"{precision}%",
    ]
    for col_idx, v in enumerate(summary_values, 1):
        cell = ws.cell(row=sum_row + 1, column=col_idx, value=v)
        cell.alignment = Alignment(horizontal="center")
        cell.font = BOLD

    # ----------------------------------------------------------------
    # Column widths
    # ----------------------------------------------------------------
    ws.column_dimensions["A"].width = 55
    ws.column_dimensions["B"].width = 35
    ws.column_dimensions["C"].width = 10
    ws.column_dimensions["D"].width = 10
    ws.column_dimensions["E"].width = 12
    ws.column_dimensions["F"].width = 10
    ws.column_dimensions["G"].width = 12
    ws.column_dimensions["H"].width = 12

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    print(f"Excel saved -> {out_path}")
    print()
    print(f"Summary:")
    print(f"  Total PG docs:    {total_pg_docs}")
    print(f"  True Positives:   {TP}")
    print(f"  True Negatives:   {TN}")
    print(f"  False Positives:  {FP}")
    print(f"  False Negatives:  {FN}")
    print(f"  Accuracy:         {accuracy}%")
    print(f"  Recall:           {recall}%")
    print(f"  Precision:        {precision}%")


def main():
    ap = argparse.ArgumentParser(description="Build the Government results workbook.")
    ap.add_argument("--xlsx", default="data/reports/gov_summary.xlsx",
                    help="Output workbook (default: data/reports/gov_summary.xlsx).")
    ap.add_argument("--gds", help="Golden data set JSON (default: $GDS_PATH, else data/gds.json).")
    ap.add_argument("--pa", choices=KNOWN_PRACTICE_AREAS,
                    help="Only include alerts of this practice area (default: all).")
    ap.add_argument("--total-pg-docs", type=int, default=TOTAL_PG_DOCS,
                    help=f"PG documents in the indexed corpus, used for true negatives "
                         f"and accuracy (default: {TOTAL_PG_DOCS}).")
    ap.add_argument("--reports-dir", default=str(REPORTS_DIR),
                    help="Folder holding report_*.gov.json files (default: data/reports).")
    args = ap.parse_args()
    build_excel(Path(args.xlsx), args.gds, args.pa, args.total_pg_docs, Path(args.reports_dir))


if __name__ == "__main__":
    main()