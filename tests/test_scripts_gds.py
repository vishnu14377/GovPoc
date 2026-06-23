"""The evaluation and corpus scripts read the GDS / exclude list from files.

Scripts are run as subprocesses, the way a user runs them.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from tests.conftest import REPO_ROOT, gds_entry

ALERT_A = "0AAA-1111-BBBB-2222-00000-00"
ALERT_B = "0BBB-2222-CCCC-3333-00000-00"


def _run(*args, env_extra=None, cwd=REPO_ROOT):
    env = {k: v for k, v in os.environ.items() if k not in ("GDS_PATH", "PG_EXCLUDE_PATH")}
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=300,
    )


@pytest.fixture
def gds_file(write_json):
    return write_json("gds.json", {"entries": [
        gds_entry(alert_id=ALERT_A, echo_id="1000001", alert_title="Alert A"),
        gds_entry(alert_id=ALERT_A, echo_id="1000002", alert_title="Alert A"),
        gds_entry(alert_id=ALERT_B, practice_area="FINANCIALSERVICES", echo_id="2000001",
                  alert_title="Alert B"),
        gds_entry(alert_id="0DDD-4444-EEEE-5555-00000-00", echo_id="1000003", evaluate=False),
    ]})


@pytest.fixture
def reports_dir(tmp_path):
    """Two flat reports: A matches one of two expected docs plus one wrong doc."""
    folder = tmp_path / "reports"
    folder.mkdir()
    report_a = {
        "alert": {"lni_id": ALERT_A},
        "retrieval": {"cascade_candidates": [
            {"doc_id": "BANKINGANDFINANCE_PN_1000001", "stage_ranks": {"l1": 1},
             "stage_scores": {"gov_l2_score": 0.5, "gov_final_score": 0.7}},
            {"doc_id": "BANKINGANDFINANCE_PN_1000002", "stage_ranks": {"l1": 4}},
            {"doc_id": "BANKINGANDFINANCE_PN_9999999", "stage_ranks": {"l1": 2}},
        ]},
        "impacted_documents": [
            {"pg_doc_id": "BANKINGANDFINANCE_PN_1000001"},
            {"pg_doc_id": "BANKINGANDFINANCE_PN_9999999"},
        ],
    }
    report_b = {
        "alert": {"lni_id": ALERT_B},
        "retrieval": {"cascade_candidates": [{"doc_id": "FINANCIALSERVICES_PN_2000001"}]},
        "impacted_documents": [{"pg_doc_id": "FINANCIALSERVICES_PN_2000001"}],
    }
    (folder / f"report_{ALERT_A}.gov.json").write_text(json.dumps(report_a))
    (folder / f"report_{ALERT_B}.gov.json").write_text(json.dumps(report_b))
    return folder


# ---------------------------------------------------------------------------
# evaluate_gov.py
# ---------------------------------------------------------------------------
def test_evaluate_gov_scores_reports_against_gds_file(gds_file, reports_dir, tmp_path):
    out = tmp_path / "results.json"
    result = _run("evaluate_gov.py", "--report-dir", str(reports_dir), "--gds", str(gds_file),
                  "--output", str(out))
    assert result.returncode == 0, result.stderr

    results = {r["lni_id"]: r["government_recall"] for r in json.loads(out.read_text())}
    assert results[ALERT_A]["retrieval_recall_pct"] == 100.0
    assert results[ALERT_A]["matching_recall_pct"] == 50.0
    assert results[ALERT_A]["precision_pct"] == 50.0
    assert results[ALERT_B]["matching_recall_pct"] == 100.0
    # Aggregate: A matched 1 of 2 expected (plus 1 wrong doc), B matched 1 of 1.
    assert "Matching recall  : 66.7%  (2 matched / 3 expected)" in result.stdout
    assert "Precision        : 66.7%  (2 correct / 3 returned)" in result.stdout


def test_evaluate_gov_reads_gds_path_env(gds_file, reports_dir):
    result = _run("evaluate_gov.py", "--report-dir", str(reports_dir),
                  env_extra={"GDS_PATH": str(gds_file)})
    assert result.returncode == 0, result.stderr
    assert "AGGREGATE ACROSS 2 GOVERNMENT ALERTS" in result.stdout


def test_evaluate_gov_fails_clearly_without_gds(reports_dir, tmp_path):
    result = _run("evaluate_gov.py", "--report-dir", str(reports_dir),
                  "--gds", str(tmp_path / "missing.json"))
    assert result.returncode == 2
    assert "Golden data set (GDS) not found" in result.stderr
    assert "gds.example.json" in result.stderr


# ---------------------------------------------------------------------------
# precision_gov.py
# ---------------------------------------------------------------------------
def test_precision_gov_uses_gds_file(gds_file, reports_dir):
    result = _run("precision_gov.py", "--gds", str(gds_file), "--reports-dir", str(reports_dir))
    assert result.returncode == 0, result.stderr
    aggregate = result.stdout.strip().splitlines()[-1].split()
    assert aggregate[:4] == ["AGGREGATE", "3", "2", "3"]


def test_precision_gov_skips_unevaluated_alerts(gds_file, reports_dir):
    unevaluated = "0DDD-4444-EEEE-5555-00000-00"
    report = {"alert": {"lni_id": unevaluated},
              "impacted_documents": [{"pg_doc_id": "BANKINGANDFINANCE_PN_1000003"}]}
    (reports_dir / f"report_{unevaluated}.gov.json").write_text(json.dumps(report))
    result = _run("precision_gov.py", "--gds", str(gds_file), "--reports-dir", str(reports_dir))
    assert result.returncode == 0, result.stderr
    assert unevaluated not in result.stdout
    aggregate = result.stdout.strip().splitlines()[-1].split()
    assert aggregate[:4] == ["AGGREGATE", "3", "2", "3"]


def test_precision_gov_fails_clearly_without_gds(reports_dir, tmp_path):
    result = _run("precision_gov.py", "--gds", str(tmp_path / "missing.json"),
                  "--reports-dir", str(reports_dir))
    assert result.returncode == 2
    assert "not found" in result.stderr


# ---------------------------------------------------------------------------
# generate_gov_excel.py
# ---------------------------------------------------------------------------
def test_generate_gov_excel_builds_workbook(gds_file, reports_dir, tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    xlsx = tmp_path / "summary.xlsx"
    result = _run("generate_gov_excel.py", "--gds", str(gds_file), "--reports-dir", str(reports_dir),
                  "--xlsx", str(xlsx), "--pa", "BANKINGANDFINANCE", "--total-pg-docs", "100")
    assert result.returncode == 0, result.stderr

    rows = list(openpyxl.load_workbook(xlsx).active.iter_rows(values_only=True))
    data = [r for r in rows[1:] if r[1] == ALERT_A]
    assert [(r[2], r[3], r[4]) for r in data] == [("Y", "Y", "1000001"), ("Y", "N", "1000002")]
    assert not any(r[1] == ALERT_B for r in rows), "--pa should drop other practice areas"
    summary = rows[-1]
    # total, label, TP, TN, FP, FN
    assert summary[:6] == (100, "Banking & Finance/Government", 1, 97, 1, 1)


def test_generate_gov_excel_fails_clearly_without_gds(reports_dir, tmp_path):
    pytest.importorskip("openpyxl")
    result = _run("generate_gov_excel.py", "--gds", str(tmp_path / "missing.json"),
                  "--reports-dir", str(reports_dir), "--xlsx", str(tmp_path / "x.xlsx"))
    assert result.returncode == 2
    assert "not found" in result.stderr


# ---------------------------------------------------------------------------
# run_government.py: an explicitly configured but missing GDS stops the run
# ---------------------------------------------------------------------------
def test_run_government_rejects_missing_explicit_gds(tmp_path):
    alert = tmp_path / "GOVNewsAlert_0AAA-1111.xml"
    alert.write_text("<alert/>")
    result = _run("run_government.py", str(alert), "--gds", str(tmp_path / "missing.json"),
                  env_extra={"LOG_DIR": str(tmp_path / "logs"), "GOV_RETRIEVAL_ONLY": "1"})
    assert result.returncode == 2, result.stdout + result.stderr
    assert "Golden data set (GDS) not found" in result.stderr


def test_run_government_rejects_invalid_gds(tmp_path, write_json):
    alert = tmp_path / "GOVNewsAlert_0AAA-1111.xml"
    alert.write_text("<alert/>")
    bad = write_json("bad.json", {"entries": [{"practice_area": "TAX"}]})
    result = _run("run_government.py", str(alert), "--gds", str(bad),
                  env_extra={"LOG_DIR": str(tmp_path / "logs")})
    assert result.returncode == 2, result.stdout + result.stderr
    assert "entries[0]" in result.stderr


# ---------------------------------------------------------------------------
# load_pg_corpus.py exclude list
# ---------------------------------------------------------------------------
def _corpus(tmp_path):
    folder = tmp_path / "corpus"
    folder.mkdir()
    for name in ("1000001—Note one—v2.xml", "1000001—Note one—v1.xml",
                 "1000002_v3.xml", "BANKINGANDFINANCE_PN_9000001.xml"):
        (folder / name).write_text("<doc/>")
    return folder


def test_build_plan_skips_excluded_ids(tmp_path):
    import load_pg_corpus

    plan, dupes, unparsed, n_files, _picks, _missing, excluded = load_pg_corpus.build_plan(
        str(_corpus(tmp_path)), "BANKINGANDFINANCE", exclude_ids=frozenset({"9000001"}),
    )
    assert n_files == 4 and not unparsed
    assert excluded == ["9000001"]
    assert sorted(plan) == ["BANKINGANDFINANCE_PN_1000001", "BANKINGANDFINANCE_PN_1000002"]
    assert plan["BANKINGANDFINANCE_PN_1000001"].name.endswith("v1.xml")
    assert dupes == {"1000001": [1, 2]}


def test_load_pg_corpus_dry_run_with_exclude_file(tmp_path, write_json):
    exclude = write_json("exclude.json", {"exclude_echo_ids": ["9000001"]})
    result = _run("load_pg_corpus.py", "--pa", "BANKINGANDFINANCE", "--folder", str(_corpus(tmp_path)),
                  "--exclude-file", str(exclude))
    assert result.returncode == 0, result.stderr
    assert "unique docs   : 2" in result.stdout
    assert "excluded (non-Practice-Note): 1  ['9000001']" in result.stdout
    assert "dry run" in result.stdout


def test_no_exclude_file_at_default_location_excludes_nothing(tmp_path, capsys):
    import load_pg_corpus

    assert load_pg_corpus.load_exclude_list(None) == frozenset()
    assert "no exclude list" in capsys.readouterr().out
    plan, *_rest = load_pg_corpus.build_plan(str(_corpus(tmp_path)), "BANKINGANDFINANCE")
    assert len(plan) == 3


def test_load_pg_corpus_fails_clearly_on_missing_explicit_exclude_file(tmp_path):
    result = _run("load_pg_corpus.py", "--pa", "BANKINGANDFINANCE", "--folder", str(_corpus(tmp_path)),
                  "--exclude-file", str(tmp_path / "missing.json"))
    assert result.returncode == 2
    assert "PG exclude list not found" in result.stderr


# ---------------------------------------------------------------------------
# load_pg_corpus.py --gds-workbook (separate .xlsx validation workbook)
# ---------------------------------------------------------------------------
def _workbook(tmp_path, rows, sheet="Banking and Finance Alerts", name="gds.xlsx"):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet
    for row in rows:
        ws.append(row)
    path = tmp_path / name
    wb.save(path)
    return path


_WORKBOOK_ROWS = [
    ("Alert title", "ECHO ID", "Version before update"),
    ("Example alert", "1000001", "v2"),
    ("Example alert", "1000002", "v9"),
    ("Example alert", "1000004", None),
]


def test_load_gds_expected_reads_echo_ids_and_versions(tmp_path):
    import load_pg_corpus

    expected = load_pg_corpus.load_gds_expected(
        _workbook(tmp_path, _WORKBOOK_ROWS), "Banking and Finance Alerts", "BANKINGANDFINANCE")
    assert expected == {
        "BANKINGANDFINANCE_PN_1000001": 2,
        "BANKINGANDFINANCE_PN_1000002": 9,
        "BANKINGANDFINANCE_PN_1000004": None,
    }


def test_load_pg_corpus_workbook_drives_version_choice(tmp_path):
    workbook = _workbook(tmp_path, _WORKBOOK_ROWS)
    result = _run("load_pg_corpus.py", "--pa", "BANKINGANDFINANCE", "--folder", str(_corpus(tmp_path)),
                  "--gds-workbook", str(workbook))
    assert result.returncode == 0, result.stderr
    assert "echo 1000001: versions [1, 2] -> kept 2  (GDS=2)" in result.stdout
    assert "BANKINGANDFINANCE_PN_1000002: GDS wants v9, folder has [3]" in result.stdout
    assert "BANKINGANDFINANCE_PN_1000004  (GDS before-ver None)" in result.stdout


def test_load_pg_corpus_workbook_sheet_override(tmp_path):
    workbook = _workbook(tmp_path, _WORKBOOK_ROWS, sheet="My sheet")
    result = _run("load_pg_corpus.py", "--pa", "BANKINGANDFINANCE", "--folder", str(_corpus(tmp_path)),
                  "--gds-workbook", str(workbook), "--gds-sheet", "My sheet")
    assert result.returncode == 0, result.stderr
    assert "kept 2  (GDS=2)" in result.stdout


def test_load_pg_corpus_rejects_json_gds_as_workbook(tmp_path):
    json_gds = REPO_ROOT / "data" / "gds.example.json"
    result = _run("load_pg_corpus.py", "--pa", "BANKINGANDFINANCE", "--folder", str(_corpus(tmp_path)),
                  "--gds-workbook", str(json_gds))
    assert result.returncode == 2
    assert "expects an Excel workbook (.xlsx or .xlsm)" in result.stderr
    assert "Traceback" not in result.stderr


def test_load_pg_corpus_old_gds_flag_is_rejected(tmp_path):
    json_gds = REPO_ROOT / "data" / "gds.example.json"
    result = _run("load_pg_corpus.py", "--pa", "BANKINGANDFINANCE", "--folder", str(_corpus(tmp_path)),
                  "--gds", str(json_gds))
    assert result.returncode == 2
    assert "ambiguous option" in result.stderr
    assert "could match --gds-workbook" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("rows, sheet_arg, message", [
    (_WORKBOOK_ROWS, "Missing sheet", "sheet 'Missing sheet' not found"),
    ([("Alert title", "Doc number"), ("Example alert", "1000001")], None, "no 'ECHO ID' column"),
    ([], None, "no 'ECHO ID' column"),
])
def test_load_pg_corpus_workbook_layout_errors(tmp_path, rows, sheet_arg, message):
    workbook = _workbook(tmp_path, rows)
    extra = ["--gds-sheet", sheet_arg] if sheet_arg else []
    result = _run("load_pg_corpus.py", "--pa", "BANKINGANDFINANCE", "--folder", str(_corpus(tmp_path)),
                  "--gds-workbook", str(workbook), *extra)
    assert result.returncode == 2
    assert message in result.stderr
    assert "Traceback" not in result.stderr


def test_load_pg_corpus_missing_or_corrupt_workbook(tmp_path):
    folder = str(_corpus(tmp_path))
    missing = _run("load_pg_corpus.py", "--pa", "BANKINGANDFINANCE", "--folder", folder,
                   "--gds-workbook", str(tmp_path / "missing.xlsx"))
    assert missing.returncode == 2
    assert "GDS workbook not found" in missing.stderr

    corrupt = tmp_path / "corrupt.xlsx"
    corrupt.write_text("not a zip file")
    bad = _run("load_pg_corpus.py", "--pa", "BANKINGANDFINANCE", "--folder", folder,
               "--gds-workbook", str(corrupt))
    assert bad.returncode == 2
    assert "could not open GDS workbook" in bad.stderr
    assert "Traceback" not in bad.stderr


# ---------------------------------------------------------------------------
# fix_securitisation_docids.py
# ---------------------------------------------------------------------------
def test_fix_docids_correct_id():
    import fix_securitisation_docids as fix

    assert fix.correct_doc_id("BANKINGANDFINANCE", "1000001") == "BANKINGANDFINANCE_PN_1000001"
    assert fix.correct_doc_id("FINANCIALSERVICES", "OTHER_PN_2000001") == "FINANCIALSERVICES_PN_2000001"


def test_fix_docids_requires_xml_path(tmp_path, capsys):
    import fix_securitisation_docids as fix

    with pytest.raises(SystemExit) as excinfo:
        fix.main([])
    assert excinfo.value.code == 2
    assert fix.main([str(tmp_path / "missing.xml")]) == 2
    assert "XML not found" in capsys.readouterr().err
