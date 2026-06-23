"""
load_pg_corpus.py
=====================================================================
Reusable PG corpus loader + de-duplicator + GDS validator.

WHAT IT DOES
  1. Scans a practice-area corpus folder of PG XML files.
  2. Handles the THREE filename formats seen in the data:
       A) 1000001—Title—v12.xml            (echo — title — vNN)
       B) 1000002_v3.xml                   (echo _ vNN)
       C) BANKINGANDFINANCE_PN_1000003.xml (PREFIX_PN_echo, no version)
  3. Normalises every doc to ONE doc_id:  <PREFIX>_PN_<echo>
  4. Groups by doc_id; when several versions exist keeps the EARLIEST
     (lowest vNN) -- the "version before update" rule.
  5. Skips PG document numbers listed in the exclude list (optional JSON
     file, see tools/gds.py): --exclude-file PATH, else PG_EXCLUDE_PATH,
     else data/pg_exclude.json. An explicitly set exclude file that is
     missing or invalid stops the script with an error.
  6. Optionally reads a GDS validation workbook (--gds-workbook, .xlsx).
     This is NOT the JSON GDS that the evaluation scripts read: it is an
     Excel file with one sheet per practice area (default sheet names in
     GDS_SHEETS, override with --gds-sheet). The header row needs an
     "ECHO ID" column and may have a "version before update" column (header
     matching is case-insensitive and by substring). Listed documents are
     checked against the folder, and their before-update version is loaded
     instead of the earliest one.
  7. Prints a clean plan; with --commit it ingests into Qdrant pg_chunks
     using ingest.py's own parser/chunker, FORCING the normalised doc_id.

USAGE (run from project root)
  # dry run - just show what WOULD load (no DB writes):
  python load_pg_corpus.py --pa BANKINGANDFINANCE --folder /path/to/pg_xmls

  # actually load:
  python load_pg_corpus.py --pa BANKINGANDFINANCE --folder /path/to/pg_xmls --commit

  # with an explicit exclude list:
  python load_pg_corpus.py --pa BANKINGANDFINANCE --folder /path/to/pg_xmls --exclude-file data/pg_exclude.json

  # check the folder against a GDS validation workbook:
  python load_pg_corpus.py --pa BANKINGANDFINANCE --folder /path/to/pg_xmls --gds-workbook /path/to/gds.xlsx

  # de-dup check on whole RAG (no folder needed):
  python load_pg_corpus.py --dupecheck
"""
from __future__ import annotations
import argparse, os, re, sys, uuid
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

PA_PREFIXES = {
    "BANKINGANDFINANCE": "BANKINGANDFINANCE",
    "DISPUTERESOLUTION": "DISPUTERESOLUTION",
    "FINANCIALSERVICES": "FINANCIALSERVICES",
}

# --------------------------------------------------------------------
# EXCLUDE LIST -- PG document numbers to skip (e.g. precedents and
# checklists when only Practice Notes should be loaded). Keyed by bare ECHO
# id; applies across all practice areas. Loaded at runtime from a JSON file
# (tools/gds.py load_exclude_ids); empty when no file is configured.
# --------------------------------------------------------------------
def load_exclude_list(cli_path: str | None = None) -> frozenset[str]:
    """Return the exclude list, or exit with a clear error if it is unusable."""
    from tools.gds import GDSError, GDSNotFoundError, load_exclude_ids, resolve_exclude_path

    path, explicit = resolve_exclude_path(cli_path)
    try:
        return load_exclude_ids(path)
    except GDSNotFoundError as exc:
        if explicit:
            print(f"ERROR: {exc}", file=sys.stderr)
            sys.exit(2)
        print(f"  (no exclude list at {path}; every document in the folder is eligible)")
        return frozenset()
    except GDSError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)

EMDASH = "\u2014"

# ----------------------------------------------------------------------
# Filename parsing: return (echo_id:str, version:int|None)
# ----------------------------------------------------------------------
def parse_filename(stem: str):
    s = stem.strip()

    # Format C: PREFIX_PN_<echo>  (no version)
    m = re.match(r'^[A-Z]+_PN_(\d+)$', s)
    if m:
        return m.group(1), None

    # Format A: <echo>—Title—vNN   (split on em-dash, first chunk is echo)
    if EMDASH in s:
        first = s.split(EMDASH)[0].strip()
        m = re.match(r'^(\d+)', first)
        if m:
            echo = m.group(1)
            vm = re.search(r'[vV]\s*(\d+)\s*$', s)
            return echo, (int(vm.group(1)) if vm else None)

    # Format B: <echo>_vNN
    m = re.match(r'^(\d+)_[vV]?\s*(\d+)$', s)
    if m:
        return m.group(1), int(m.group(2))

    # Format B-ish: <echo>_<something>  -> take leading number
    m = re.match(r'^(\d+)', s)
    if m:
        vm = re.search(r'[vV]\s*(\d+)\s*$', s)
        return m.group(1), (int(vm.group(1)) if vm else None)

    return None, None


def normalise_version(raw):
    """GDS versions look like 'v12' / 'v 90' / '78'.  Return int or None."""
    if raw is None:
        return None
    m = re.search(r'(\d+)', str(raw))
    return int(m.group(1)) if m else None


# ----------------------------------------------------------------------
# Build the load plan for a folder
# ----------------------------------------------------------------------
def build_plan(folder: str, prefix: str, gds_versions: dict | None = None,
               exclude_ids: frozenset[str] | set[str] = frozenset()):
    """
    gds_versions: optional {doc_id: before_version_int} from the GDS.
      When a doc is in the GDS, the GDS-specified before-version is the
      source of truth ("version before update" rule) -- e.g. a heavily
      updated tracker may need v750, NOT v1.
      Docs NOT in the GDS (haystack/filler) fall back to earliest version.
    exclude_ids: bare ECHO ids to skip (see load_exclude_list).
    """
    gds_versions = gds_versions or {}
    files = list(Path(folder).rglob("*.xml"))
    by_doc = defaultdict(list)   # echo -> [(version|None, path)]
    unparsed = []
    for p in files:
        echo, ver = parse_filename(p.stem)
        if echo is None:
            unparsed.append(p.name)
            continue
        by_doc[echo].append((ver, p))

    plan = {}        # doc_id -> chosen path
    dupes = {}       # echo -> list of versions (for reporting)
    gds_picks = []   # (doc_id, gds_ver, picked_ver)  -- where GDS drove the choice
    gds_ver_missing = []  # (doc_id, gds_ver, [available])  GDS ver not in folder
    excluded = []    # echo ids skipped as non-Practice-Note
    for echo, items in by_doc.items():
        if echo in exclude_ids:
            excluded.append(echo)
            continue
        doc_id = f"{prefix}_PN_{echo}"
        if len(items) > 1:
            dupes[echo] = sorted([(v if v is not None else -1) for v, _ in items])

        gds_ver = gds_versions.get(doc_id)
        chosen = None
        if gds_ver is not None:
            # prefer the exact GDS before-version
            exact = [it for it in items if it[0] == gds_ver]
            if exact:
                chosen = exact[0]
                gds_picks.append((doc_id, gds_ver, gds_ver))
            else:
                avail = sorted([v for v, _ in items if v is not None])
                gds_ver_missing.append((doc_id, gds_ver, avail))
        if chosen is None:
            # fall back to earliest (None treated as 0 = base/original)
            chosen = sorted(items, key=lambda it: (it[0] if it[0] is not None else 0))[0]
        plan[doc_id] = chosen[1]
    return plan, dupes, unparsed, len(files), gds_picks, gds_ver_missing, excluded


# ----------------------------------------------------------------------
# GDS expected docs (validation workbook, .xlsx)
# ----------------------------------------------------------------------
WORKBOOK_SUFFIXES = (".xlsx", ".xlsm")


class GDSWorkbookError(Exception):
    """The --gds-workbook file is missing, not a workbook, or has the wrong layout."""


def _read_sheet_rows(xlsx_path, sheet):
    """Return all rows of one sheet, or raise GDSWorkbookError."""
    path = Path(xlsx_path)
    if not path.is_file():
        raise GDSWorkbookError(f"GDS workbook not found: {path}")
    if path.suffix.lower() not in WORKBOOK_SUFFIXES:
        raise GDSWorkbookError(
            f"--gds-workbook expects an Excel workbook (.xlsx or .xlsm), got {path.name!r}. "
            "The JSON GDS (data/gds.json) is read by the evaluation scripts, not by this loader."
        )
    import openpyxl
    try:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    except Exception as exc:  # corrupt or non-Excel content behind an .xlsx name
        raise GDSWorkbookError(f"could not open GDS workbook {path}: {type(exc).__name__}") from exc
    try:
        if sheet not in wb.sheetnames:
            raise GDSWorkbookError(
                f"sheet {sheet!r} not found in {path.name} (sheets: {', '.join(wb.sheetnames)}); "
                "pass --gds-sheet to choose another"
            )
        return list(wb[sheet].iter_rows(values_only=True))
    finally:
        wb.close()


def load_gds_expected(xlsx_path, sheet, prefix):
    """{doc_id: before_version or None} from one sheet of the validation workbook."""
    rows = _read_sheet_rows(xlsx_path, sheet)
    header = rows[0] if rows else ()
    def ci(part):
        for i,h in enumerate(header):
            if h and part.lower() in str(h).lower():
                return i
        return None
    ci_echo, ci_ver = ci("ECHO ID"), ci("version before update")
    if ci_echo is None:
        raise GDSWorkbookError(f"sheet {sheet!r} has no 'ECHO ID' column in its header row")
    expected = {}
    for r in rows[1:]:
        if not r or ci_echo is None or len(r) <= ci_echo: continue
        echo = r[ci_echo]
        if not echo: continue
        ver = normalise_version(r[ci_ver]) if ci_ver is not None and len(r)>ci_ver else None
        echo = str(echo).strip()
        doc_id = f"{prefix}_PN_{echo}"
        # keep earliest GDS version if doc appears twice
        if doc_id not in expected or (ver is not None and (expected[doc_id] is None or ver < expected[doc_id])):
            expected[doc_id] = ver
    return expected


# ----------------------------------------------------------------------
# Qdrant helpers
# ----------------------------------------------------------------------
def get_qc():
    from qdrant_client import QdrantClient
    return QdrantClient(path=os.getenv("QDRANT_PATH", "data/qdrant_openai"))

PG_COLL = "pg_chunks"

def rag_doc_ids(qc):
    seen = {}
    offset = None
    while True:
        pts, offset = qc.scroll(collection_name=PG_COLL, with_payload=True,
                                with_vectors=False, limit=1000, offset=offset)
        for p in pts:
            did = str((p.payload or {}).get("doc_id",""))
            if did: seen[did] = (p.payload or {}).get("source_file","")
        if offset is None: break
    return seen

def dupecheck(qc):
    docs = rag_doc_ids(qc)
    by_echo = defaultdict(list)
    for did in docs:
        m = re.search(r'(\d{4,})', did)
        if m: by_echo[m.group(1)].append(did)
    dups = {e:ids for e,ids in by_echo.items() if len(ids)>1}
    print(f"Total unique doc_ids in RAG: {len(docs)}")
    if not dups:
        print("CLEAN - no duplicate echo numbers.")
    else:
        print("DUPLICATES FOUND:")
        for e,ids in sorted(dups.items()):
            print(f"  ECHO {e}:")
            for d in ids: print(f"     {d}  ({docs[d]})")
    return dups


# ----------------------------------------------------------------------
# COMMIT: ingest chosen files, FORCING normalised doc_id
# ----------------------------------------------------------------------
def commit_plan(plan, prefix, pa_label):
    """
    Ingest each chosen file using ingest.py's OWN pipeline so the chunks /
    embeddings / payload are identical to the rest of the corpus.

    We FORCE doc["doc_id"] to the normalised <PREFIX>_PN_<echo> before
    calling ingest's helpers, which bypasses filename-based id extraction.
    ingest.save_pg_chunk_embeddings already deletes existing points for the
    doc_id first, so re-runs are safe (replace semantics).
    """
    from tools.xml_parsers import parse_pgdoc
    from ingest import save_pg_chunk_embeddings, save_pg_metadata

    loaded, failed = 0, []
    for doc_id, path in sorted(plan.items()):
        try:
            source_file = str(Path(path).resolve())
            doc = parse_pgdoc(source_file)
            # FORCE normalised id (bypass filename-based id entirely)
            doc["doc_id"] = doc_id

            # metadata (replace on conflict so re-runs are clean)
            save_pg_metadata(doc, source_file, on_conflict="replace")
            # section/chunk embeddings -> pg_chunks (handles delete+upsert)
            n = save_pg_chunk_embeddings(doc, source_file)
            if n <= 0:
                failed.append((doc_id, "0 chunks"))
                print(f"  [WARN] {doc_id}: 0 chunks")
                continue
            loaded += 1
            print(f"  [OK] {doc_id}  ({n} chunks)  <- {Path(path).name}")
        except Exception as e:
            failed.append((doc_id, str(e)[:140]))
            print(f"  [FAIL] {doc_id}: {str(e)[:140]}")
    print(f"\nCommitted {loaded} docs, {len(failed)} failed.")
    if failed:
        print("FAILURES:")
        for d,e in failed: print(f"   {d}: {e}")
    return loaded, failed


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
GDS_SHEETS = {
    "BANKINGANDFINANCE": "Banking and Finance Alerts",
    "DISPUTERESOLUTION": "Dispute Resolution Alerts",
    "FINANCIALSERVICES": "Financial Services Alerts",
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pa", choices=list(PA_PREFIXES), help="practice area")
    ap.add_argument("--folder", help="corpus folder for this PA")
    ap.add_argument("--gds-workbook", default=None,
                    help="GDS validation workbook (.xlsx) with an 'ECHO ID' column and an optional "
                         "'version before update' column. Not the JSON GDS")
    ap.add_argument("--gds-sheet", default=None,
                    help="sheet to read from --gds-workbook (default: the practice area's sheet "
                         "name in GDS_SHEETS)")
    ap.add_argument("--exclude-file", default=None,
                    help="JSON exclude list of PG document numbers to skip "
                         "(default: $PG_EXCLUDE_PATH, else data/pg_exclude.json if present)")
    ap.add_argument("--commit", action="store_true", help="actually load into RAG")
    ap.add_argument("--dupecheck", action="store_true", help="check whole RAG for dup echo ids")
    ap.add_argument("--export-folder", default=None,
                    help="copy the chosen files into this folder (the exact set the plan selected)")
    args = ap.parse_args()

    if args.dupecheck:
        dupecheck(get_qc())
        return

    if not args.pa or not args.folder:
        ap.error("--pa and --folder required (unless --dupecheck)")

    prefix = PA_PREFIXES[args.pa]
    pa_label = args.pa

    exclude_ids = load_exclude_list(args.exclude_file)

    # Load GDS before-versions FIRST -- they are the source of truth for
    # which version to load ("version before update" rule). Falls back to
    # earliest only for docs not in the GDS.
    gds_versions = {}
    expected = {}
    if args.gds_workbook:
        sheet = args.gds_sheet or GDS_SHEETS[args.pa]
        try:
            expected = load_gds_expected(args.gds_workbook, sheet, prefix)
        except GDSWorkbookError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            sys.exit(2)
        gds_versions = {d: v for d, v in expected.items() if v is not None}

    plan, dupes, unparsed, n_files, gds_picks, gds_ver_missing, excluded = build_plan(
        args.folder, prefix, gds_versions, exclude_ids)
    print(f"=== PLAN for {args.pa} ===")
    print(f"  files scanned : {n_files}")
    print(f"  unique docs   : {len(plan)}")
    print(f"  excluded (non-Practice-Note): {len(excluded)}  {sorted(excluded) if excluded else ''}")
    print(f"  multi-version : {len(dupes)}")
    if dupes:
        for e,vs in list(dupes.items())[:25]:
            did = f"{prefix}_PN_{e}"
            gv = gds_versions.get(did)
            picked = parse_filename(Path(plan[did]).stem)[1]
            tag = f"GDS={gv}" if gv is not None else "earliest"
            print(f"     echo {e}: versions {vs} -> kept {picked}  ({tag})")
    if unparsed:
        print(f"  UNPARSED ({len(unparsed)}) -- these will NOT load:")
        for u in unparsed[:30]: print(f"     {u}")

    # GDS-driven picks + problems
    if args.gds_workbook:
        if gds_picks:
            print(f"\n  GDS drove version choice for {len(gds_picks)} doc(s) (e.g. heavily-updated trackers).")
        if gds_ver_missing:
            print(f"\n  *** GDS before-version NOT FOUND in folder ({len(gds_ver_missing)}): ***")
            for d,g,avail in gds_ver_missing:
                print(f"     {d}: GDS wants v{g}, folder has {avail} -> fell back to earliest")
        present = set(plan)
        missing = [d for d in expected if d not in present
                   and d.split("_PN_")[-1] not in exclude_ids]
        print(f"\n  GDS expected docs (Practice Notes): {len([d for d in expected if d.split('_PN_')[-1] not in exclude_ids])}")
        print(f"  GDS PN docs present in plan: {len([d for d in expected if d in present and d.split('_PN_')[-1] not in exclude_ids])}")
        if missing:
            print(f"  *** GDS Practice-Note docs MISSING from corpus folder ({len(missing)}): ***")
            for d in missing: print(f"     {d}  (GDS before-ver {expected[d]})")

    if args.export_folder:
        import shutil
        # Read the ACTUAL RAG to see which doc_ids really loaded. We only
        # export files whose doc_id is present in pg_chunks -- so the export
        # always matches the live RAG for ANY practice area, no hardcoding.
        try:
            in_rag = set(rag_doc_ids(get_qc()))
        except Exception as e:
            in_rag = set()
            print(f"  [warn] could not read RAG ({e}); exporting full plan instead")

        dest = Path(args.export_folder)
        dest.mkdir(parents=True, exist_ok=True)
        copied, skipped_not_in_rag, copy_err = 0, [], []
        for doc_id, path in sorted(plan.items()):
            # if we could read the RAG, only export docs actually present
            if in_rag and doc_id not in in_rag:
                skipped_not_in_rag.append(doc_id)
                continue
            out = dest / f"{doc_id}.xml"   # name copy by normalised doc_id
            try:
                shutil.copyfile(Path(path), out)
                copied += 1
            except Exception as e:
                copy_err.append(f"{doc_id} ({e})")
        print(f"\n--- EXPORT ({args.pa}) ---")
        print(f"  copied {copied} files -> {dest}")
        if in_rag:
            print(f"  (matched against {len(in_rag)} doc_ids live in RAG)")
        if skipped_not_in_rag:
            print(f"  skipped {len(skipped_not_in_rag)} not in RAG (failed to load / never ingested):")
            for d in skipped_not_in_rag: print(f"     {d}")
        if copy_err:
            print(f"  copy errors ({len(copy_err)}): {copy_err}")
        return

    if args.commit:
        print("\n--- COMMITTING ---")
        commit_plan(plan, prefix, pa_label)
    else:
        print("\n(dry run -- no DB writes. add --commit to load.)")


if __name__ == "__main__":
    main()