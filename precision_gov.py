"""
precision_gov.py -- quick precision / recall tally over report_*.gov.json
=========================================================================
Compares the matched PG documents in each flat Government report
(data/reports/*.gov.json) with the expected documents in the user-supplied
golden data set (tools/gds.py). Exits with a clear error if the GDS file is
missing or invalid.

Only GDS entries with "evaluate": true (the default) are scored. Alerts whose
entries are all "evaluate": false are skipped, as in evaluate_gov.py and
generate_gov_excel.py. Earlier versions of this script hard-coded one such
alert and scored it, so totals can differ from runs made before the GDS moved
to a file.

Usage:
    python precision_gov.py
    python precision_gov.py --gds path/to/gds.json --reports-dir data/reports
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.gds import group_by_alert, load_gds_or_exit


def main() -> None:
    ap = argparse.ArgumentParser(description="Precision and recall per Government report.")
    ap.add_argument("--gds", help="Golden data set JSON (default: $GDS_PATH, else data/gds.json).")
    ap.add_argument("--reports-dir", default="data/reports",
                    help="Folder holding report_*.gov.json files (default: data/reports).")
    args = ap.parse_args()

    gds = {
        lni: group["expected_doc_ids"]
        for lni, group in group_by_alert(load_gds_or_exit(args.gds)).items()
    }
    reports = list(Path(args.reports_dir).glob('*.gov.json'))

    total_correct = 0
    total_returned = 0
    total_expected = 0

    print(f"{'Alert':<35} {'Returned':>8} {'Correct':>8} {'Expected':>9} {'Precision':>10} {'Recall':>8}")
    print('-' * 90)

    for rp in sorted(reports):
        with open(rp, encoding="utf-8") as f:
            r = json.load(f)
        lni = r.get('alert', {}).get('lni_id', '')
        if lni not in gds:
            continue

        expected = set(gds[lni])
        returned = set(d['pg_doc_id'] for d in r.get('impacted_documents', []))
        correct = expected & returned

        precision = len(correct) / len(returned) * 100 if returned else 0
        recall = len(correct) / len(expected) * 100 if expected else 0

        total_correct += len(correct)
        total_returned += len(returned)
        total_expected += len(expected)

        print(f"{lni:<35} {len(returned):>8} {len(correct):>8} {len(expected):>9} {precision:>9.1f}% {recall:>7.1f}%")

    agg_precision = total_correct / total_returned * 100 if total_returned else 0
    agg_recall = total_correct / total_expected * 100 if total_expected else 0

    print('-' * 90)
    print(f"{'AGGREGATE':<35} {total_returned:>8} {total_correct:>8} {total_expected:>9} {agg_precision:>9.1f}% {agg_recall:>7.1f}%")


if __name__ == "__main__":
    main()
