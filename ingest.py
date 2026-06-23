"""
ingest.py -- Document Pre-Indexing Pipeline (Cases + PG Docs)
==============================================================
Pre-indexes BOTH court case documents AND Practical Guidance (PG) documents.

ITERATION 2 -- section-wise chunking only.
    * Whole-PG-doc embeddings are NO LONGER produced (pg_doc_index is dead).
    * Practice area is no longer stored in chunk payloads / used downstream.
    * Each PG chunk payload now carries:
        doc_id, cite_id (list), doc_title, jurisdiction, source_file,
        time_uploaded, plus chunk-local fields (chunk_id, section_id, heading,
        text, text_preview).

For COURT CASES:
    1. Parse case XML
    2. Write .txt file
    3. Save metadata + full text to court_cases.db (SQLite)
    4. Embed whole document -> Qdrant 'case_doc_index' (one point per case)

For PG DOCUMENTS:
    1. Parse PG XML
    2. Write .txt file
    3. Save metadata to pg_docs.db (SQLite)
    4. Parse into leaf sections, sub-chunk oversize ones, embed each chunk
       -> Qdrant 'pg_chunks' (many points per PG doc).  This is the *only*
       PG embedding the runtime cascade reads.

Case-side paragraph chunking still happens at runtime in the CaseProcessingAgent.

Qdrant collections:
    case_doc_index -- one point per case document
    pg_chunks      -- many points per PG document (section / paragraph-level)
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import sqlite3
import sys
import uuid
from pathlib import Path
from typing import Optional


def _utc_now_iso() -> str:
    """ISO-8601 timestamp in UTC, second precision."""
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FilterSelector,
    FieldCondition,
    MatchValue,
)

from tools.xml_parsers import (
    parse_courtcase,
    parse_pgdoc,
    parse_pgdoc_sections,
    parse_pgdoc_top_sections,
    detect_doc_type,
)
from tools.legislation_xml_parsers import parse_legislation_alert
from tools.chunking import chunk_text
from tools.embeddings import (
    EMBED_DIM,
    EMBED_MODEL_NAME,
    EMBEDDING_PROVIDER,
    QDRANT_PATH as ACTIVE_QDRANT_PATH,
    encode_single,
    encode_texts,
    get_qdrant as _get_active_qdrant,
)
from tools.logging_setup import get_logger

load_dotenv()

log = get_logger("ingest")

# ---------------------------------------------------------------------------
# Paths & config
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CC_DB_PATH = DATA_DIR / "court_cases.db"
PG_DB_PATH = DATA_DIR / "pg_docs.db"
# Qdrant folder is provider-specific (data/qdrant_qwen, data/qdrant_voyage)
# so both indices coexist on disk and you can switch without re-ingesting.
LEG_ALERT_OUTPUT_DIR = DATA_DIR / "texts" / "legislation_alerts"
QDRANT_DIR = Path(ACTIVE_QDRANT_PATH)

PG_CHUNK_COLL = "pg_chunks"
CASE_DOC_COLL = "case_doc_index"

# Max chars for a single PG chunk.  Longer sections get subdivided with the
# same paragraph-window algorithm used for cases (tools/chunking.py).
PG_CHUNK_MAX_CHARS = 2_500
PG_CHUNK_MIN_CHARS = 80
PG_CHUNK_EMBED_BATCH = 32

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
_USE_AZURE = bool(AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT)

OPENAI_STRONG_MODEL = os.getenv(
    "AZURE_STRONG_MODEL" if _USE_AZURE else "OPENAI_STRONG_MODEL",
    "gpt-4o",
)

# ---------------------------------------------------------------------------
# OpenAI client (lazy singleton)
# ---------------------------------------------------------------------------
_openai_client = None


def _get_openai():
    global _openai_client
    if _openai_client is not None:
        return _openai_client

    if _USE_AZURE:
        try:
            from openai import AzureOpenAI
            _openai_client = AzureOpenAI(
                api_key=AZURE_OPENAI_API_KEY,
                azure_endpoint=AZURE_OPENAI_ENDPOINT,
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
            )
            print("  [OpenAI] Using Azure OpenAI endpoint")
            return _openai_client
        except Exception as exc:
            print(f"  [OpenAI] Could not initialise Azure client: {exc}")
            return None

    if not OPENAI_API_KEY:
        return None
    try:
        from openai import OpenAI
        kwargs: dict = {"api_key": OPENAI_API_KEY}
        if OPENAI_BASE_URL:
            kwargs["base_url"] = OPENAI_BASE_URL
        _openai_client = OpenAI(**kwargs)
        return _openai_client
    except Exception as exc:
        print(f"  [OpenAI] Could not initialise client: {exc}")
        return None


# ---------------------------------------------------------------------------
# Qdrant helpers (single client instance per run)
# ---------------------------------------------------------------------------
_qdrant_client: Optional[QdrantClient] = None


def _get_qdrant() -> QdrantClient:
    global _qdrant_client
    if _qdrant_client is not None:
        return _qdrant_client
    QDRANT_DIR.mkdir(parents=True, exist_ok=True)
    _qdrant_client = QdrantClient(path=str(QDRANT_DIR))
    return _qdrant_client


def _ensure_collection(qc: QdrantClient, name: str) -> None:
    existing = [c.name for c in qc.get_collections().collections]
    if name not in existing:
        qc.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
        )


def _point_exists(qc: QdrantClient, collection: str, key: str, value: str) -> bool:
    hits, _ = qc.scroll(
        collection_name=collection,
        scroll_filter=Filter(
            must=[FieldCondition(key=key, match=MatchValue(value=value))]
        ),
        limit=1,
    )
    return len(hits) > 0


def _delete_points(qc: QdrantClient, collection: str, key: str, value: str) -> None:
    qc.delete(
        collection_name=collection,
        points_selector=FilterSelector(
            filter=Filter(
                must=[FieldCondition(key=key, match=MatchValue(value=value))]
            )
        ),
    )


# ===========================================================================
# SQLite metadata
# ===========================================================================
def _init_cc_db(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS court_cases (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            lni_id           TEXT    UNIQUE NOT NULL,
            cite_ref         TEXT,
            case_title       TEXT,
            date_of_decision TEXT,
            jurisdiction     TEXT,
            source_file      TEXT,
            full_text        TEXT,
            timestamp        DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()


def _init_pg_db(conn: sqlite3.Connection) -> None:
    """
    Initialise the pg_docs schema.  practice_area is intentionally absent for
    fresh databases (Iteration 2 dropped PA).  Existing databases that still
    have the column are left untouched -- we just stop writing to it.
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS pg_docs (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id        TEXT    UNIQUE NOT NULL,
            cite_ids      TEXT,
            doc_title     TEXT,
            jurisdiction  TEXT,
            source_file   TEXT,
            timestamp     DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()


def _pg_db_has_practice_area(conn: sqlite3.Connection) -> bool:
    """True if the legacy practice_area column exists in pg_docs."""
    try:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(pg_docs)").fetchall()]
        return "practice_area" in cols
    except Exception:
        return False


def _prompt_on_duplicate(primary_id: str, id_label: str) -> str:
    print(f"\n  [!] DUPLICATE -- {id_label} '{primary_id}' already exists.")
    while True:
        choice = input("      [s]kip / [r]eplace: ").strip().lower()
        if choice in ("s", "skip"):
            return "skip"
        if choice in ("r", "replace"):
            return "replace"
        print("      Invalid -- enter s or r.")


def save_cc_metadata(doc: dict, source_file: str, on_conflict: str = "prompt") -> bool:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    primary_id = doc["lni_id"]
    conn = sqlite3.connect(str(CC_DB_PATH))
    _init_cc_db(conn)

    full_text = "\n".join(doc.get("text_lines", []))

    exists = conn.execute(
        "SELECT 1 FROM court_cases WHERE lni_id = ?", (primary_id,)
    ).fetchone() is not None

    if exists:
        choice = (
            on_conflict if on_conflict != "prompt"
            else _prompt_on_duplicate(primary_id, "LNI ID")
        )
        if choice == "skip":
            print("  [Metadata] Skipped -- existing record kept.")
            conn.close()
            return False
        conn.execute(
            "UPDATE court_cases SET cite_ref=?, case_title=?, date_of_decision=?, "
            "jurisdiction=?, source_file=?, full_text=?, timestamp=CURRENT_TIMESTAMP "
            "WHERE lni_id=?",
            (
                doc["cite_ref"], doc["case_title"], doc["date_of_decision"],
                doc["jurisdiction"], source_file, full_text, doc["lni_id"],
            ),
        )
        conn.commit()
        conn.close()
        print(f"  [Metadata] Updated -- LNI: {primary_id}")
        return True

    conn.execute(
        "INSERT INTO court_cases "
        "(lni_id, cite_ref, case_title, date_of_decision, jurisdiction, source_file, full_text) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            doc["lni_id"], doc["cite_ref"], doc["case_title"],
            doc["date_of_decision"], doc["jurisdiction"], source_file, full_text,
        ),
    )
    conn.commit()
    conn.close()
    print(f"  [Metadata] Saved to court_cases.db -- LNI: {primary_id}")
    return True


def save_pg_metadata(doc: dict, source_file: str, on_conflict: str = "prompt") -> bool:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    primary_id = doc["doc_id"]
    conn = sqlite3.connect(str(PG_DB_PATH))
    _init_pg_db(conn)

    exists = conn.execute(
        "SELECT 1 FROM pg_docs WHERE doc_id = ?", (primary_id,)
    ).fetchone() is not None

    has_pa = _pg_db_has_practice_area(conn)

    if exists:
        choice = (
            on_conflict if on_conflict != "prompt"
            else _prompt_on_duplicate(primary_id, "Doc ID")
        )
        if choice == "skip":
            print("  [Metadata] Skipped -- existing record kept.")
            conn.close()
            return False
        if has_pa:
            conn.execute(
                "UPDATE pg_docs SET cite_ids=?, doc_title=?, jurisdiction=?, "
                "practice_area=NULL, source_file=?, timestamp=CURRENT_TIMESTAMP "
                "WHERE doc_id=?",
                (
                    json.dumps(doc["cite_ids"]), doc["doc_title"],
                    doc["jurisdiction"], source_file, doc["doc_id"],
                ),
            )
        else:
            conn.execute(
                "UPDATE pg_docs SET cite_ids=?, doc_title=?, jurisdiction=?, "
                "source_file=?, timestamp=CURRENT_TIMESTAMP "
                "WHERE doc_id=?",
                (
                    json.dumps(doc["cite_ids"]), doc["doc_title"],
                    doc["jurisdiction"], source_file, doc["doc_id"],
                ),
            )
        conn.commit()
        conn.close()
        print(f"  [Metadata] Updated -- Doc ID: {primary_id}")
        return True

    if has_pa:
        conn.execute(
            "INSERT INTO pg_docs "
            "(doc_id, cite_ids, doc_title, jurisdiction, practice_area, source_file) "
            "VALUES (?, ?, ?, ?, NULL, ?)",
            (
                doc["doc_id"], json.dumps(doc["cite_ids"]), doc["doc_title"],
                doc["jurisdiction"], source_file,
            ),
        )
    else:
        conn.execute(
            "INSERT INTO pg_docs "
            "(doc_id, cite_ids, doc_title, jurisdiction, source_file) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                doc["doc_id"], json.dumps(doc["cite_ids"]), doc["doc_title"],
                doc["jurisdiction"], source_file,
            ),
        )
    conn.commit()
    conn.close()
    print(f"  [Metadata] Saved to pg_docs.db -- Doc ID: {primary_id}")
    return True


# ===========================================================================
# Qdrant: paragraph/section-level chunks for PG documents
# ===========================================================================
def _build_pg_chunks(doc: dict, source_file: str) -> list[dict]:
    """
    Section-level chunking for PG documents.

    Per spec (2026-05-11): one chunk per top-level ``<section>``, with the
    section's title/heading prepended to the body text.  No char-based
    splitting -- the whole section becomes one embedding so the section
    title and body stay together.

    If a section's text exceeds ``PG_SECTION_HARD_CAP`` characters (default
    32k -- a safety net for the embedder's context limit), it's hard-split
    into char windows; this is rare and a warning is logged.

    Fallback if the XML has no structural sections: emit a single chunk
    containing the joined paragraph body (so retrieval still works).
    """
    doc_id = doc["doc_id"]
    results: list[dict] = []

    try:
        sections = parse_pgdoc_top_sections(source_file)
    except Exception as exc:
        log.warning("parse_pgdoc_top_sections failed for %s: %s", doc_id, exc,
                    extra={"step": "pg_chunk_build"})
        sections = []

    hard_cap = int(os.getenv("PG_SECTION_HARD_CAP", "32000"))

    def _emit(text: str, section_id: str, heading: str) -> None:
        text = (text or "").strip()
        if len(text) < PG_CHUNK_MIN_CHARS:
            return
        results.append({
            "chunk_index": len(results),
            "chunk_id": f"{doc_id}::{section_id}::c{len(results)}",
            "section_id": section_id,
            "heading": heading,
            "text": text,
        })

    if sections:
        for sec in sections:
            sec_id = sec.get("section_id") or f"sec_{len(results)}"
            heading = sec.get("heading", "") or ""
            text = (sec.get("text") or "").strip()
            if not text:
                continue

            if len(text) <= hard_cap:
                _emit(text, sec_id, heading)
            else:
                log.warning(
                    "section %s exceeds hard cap (%d > %d) -- splitting",
                    sec_id, len(text), hard_cap,
                    extra={"step": "pg_chunk_build"},
                )
                stride = max(hard_cap - 400, 1)
                start = 0
                part_idx = 0
                while start < len(text):
                    piece = text[start: start + hard_cap]
                    _emit(piece, f"{sec_id}::p{part_idx}", heading)
                    part_idx += 1
                    if start + hard_cap >= len(text):
                        break
                    start += stride
    else:
        joined = "\n\n".join(p for p in (doc.get("paragraphs") or []) if p)
        if joined:
            _emit(joined[:hard_cap], "body", "")
            log.warning(
                "PG doc %s had no <section>/<clause>/<inclusion> -- "
                "fell back to single-chunk body",
                doc_id, extra={"step": "pg_chunk_build"},
            )

    log.info(
        "PG chunks built doc_id=%s top_sections=%d chunks=%d "
        "avg_chunk_chars=%.0f",
        doc_id, len(sections), len(results),
        (sum(len(r["text"]) for r in results) / max(len(results), 1)),
        extra={"step": "pg_chunk_build"},
    )
    return results


def save_pg_chunk_embeddings(
    doc: dict,
    source_file: str,
) -> int:
    """
    Embed PG doc at paragraph/section granularity and upsert into ``pg_chunks``.
    Returns the number of points written.  Replaces any existing points for the
    doc first so re-ingests stay consistent.

    Per Iteration-2 spec, the payload carries the full doc-level metadata
    (doc_id, cite_ids, doc_title, jurisdiction, source_file, time_uploaded) so
    retrieval can fetch everything it needs from a single chunk hit without
    going back to SQLite.  Practice area is intentionally NOT stored.
    """
    doc_id = doc["doc_id"]
    chunks = _build_pg_chunks(doc, source_file)
    if not chunks:
        log.warning("No chunks for PG doc %s -- skipping pg_chunks upsert",
                    doc_id, extra={"step": "pg_chunk_embed"})
        return 0

    qc = _get_qdrant()
    _ensure_collection(qc, PG_CHUNK_COLL)
    if _point_exists(qc, PG_CHUNK_COLL, "doc_id", doc_id):
        _delete_points(qc, PG_CHUNK_COLL, "doc_id", doc_id)

    texts = [c["text"][:4_000] for c in chunks]  # safety clip per chunk
    vectors = encode_texts(texts, batch_size=PG_CHUNK_EMBED_BATCH)

    time_uploaded = _utc_now_iso()
    points: list[PointStruct] = []
    for c, vec in zip(chunks, vectors):
        payload = {
            "doc_id": doc_id,
            "chunk_id": c["chunk_id"],
            "chunk_index": c["chunk_index"],
            "section_id": c["section_id"],
            "heading": c["heading"],
            "text_preview": c["text"][:400],
            "text": c["text"][:4_000],
            "doc_title": doc.get("doc_title", ""),
            "jurisdiction": doc.get("jurisdiction", ""),
            "cite_ids": doc.get("cite_ids", []),
            "source_file": source_file,
            "time_uploaded": time_uploaded,
        }
        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vec.tolist(),
                payload=payload,
            )
        )

    # Upsert in reasonable batches.
    BATCH = 128
    for i in range(0, len(points), BATCH):
        qc.upsert(collection_name=PG_CHUNK_COLL, points=points[i: i + BATCH])

    log.info(
        "pg_chunks upserted doc_id=%s points=%d",
        doc_id, len(points),
        extra={"step": "pg_chunk_embed"},
    )
    print(f"  [PGChunks] {len(points)} chunks -> Qdrant '{PG_CHUNK_COLL}'")
    return len(points)


# ===========================================================================
# Qdrant: court-case document-level embeddings (cases only -- PG dropped)
# ===========================================================================
def save_case_doc_embedding(doc: dict) -> None:
    """
    Embed a court case as a single doc-level vector in ``case_doc_index``.

    Iteration 2 dropped whole-PG-doc embeddings -- this helper now only handles
    court cases.  PG docs go through :func:`save_pg_chunk_embeddings`.
    """
    collection = "case_doc_index"
    doc_id_key = "lni_id"
    doc_id_val = doc["lni_id"]

    title = doc.get("case_title", "")
    cite = doc.get("cite_ref", "")
    jurisdiction = doc.get("jurisdiction", "")
    paragraphs = doc.get("paragraphs", [])
    embed_text = f"{title} {cite} {jurisdiction} " + " ".join(paragraphs)
    embed_text = embed_text[:16_000]

    payload = {
        "lni_id": doc["lni_id"],
        "case_title": title,
        "cite_ref": cite,
        "date_of_decision": doc.get("date_of_decision", ""),
        "jurisdiction": jurisdiction,
    }

    qc = _get_qdrant()
    _ensure_collection(qc, collection)

    if _point_exists(qc, collection, doc_id_key, doc_id_val):
        _delete_points(qc, collection, doc_id_key, doc_id_val)

    vector = encode_single(embed_text)
    point = PointStruct(
        id=str(uuid.uuid4()),
        vector=vector,
        payload=payload,
    )
    qc.upsert(collection_name=collection, points=[point])
    print(f"  [DocIndex] Case embedding -> Qdrant '{collection}'")


# ===========================================================================
# MAIN PIPELINE
# ===========================================================================
# ===========================================================================
# MAIN PIPELINE
# ===========================================================================
def _process_legislation_alert(xml_path: Path) -> None:
    """Legislation alert: parse XML and save parsed JSON output."""
    doc = parse_legislation_alert(str(xml_path))

    print(f"  News LNI    : {doc['news_lni']}")
    print(f"  News Title  : {doc['news_title']}")
    print(f"  Official    : {doc['official_title']}")
    print(f"  Citation    : {doc['legislation_citation']}")
    print(f"  Jurisdiction: {', '.join(doc['jurisdictions'])}")
    print(f"  Practice    : {', '.join(doc['practice_areas'])}")

    LEG_ALERT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    file_id = doc.get("news_lni") or xml_path.stem
    safe_id = re.sub(r"[^\w\-.]", "_", file_id).strip("_")

    out_path = LEG_ALERT_OUTPUT_DIR / f"{safe_id}.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)

    print(f"  [Legislation JSON] -> {out_path}")
    print(f"\n  Done -- legislation alert '{file_id}'")


def process(
    xml_path: Path,
    cc_output_dir: Path,
    pg_output_dir: Path,
    on_conflict: str = "prompt",
    skip_ai: bool = False,
    rebuild_chunks_only: bool = False,
) -> None:
    xml_path = Path(xml_path)
    print(f"\n{'=' * 60}")
    print(f"File: {xml_path.name}")
    print("=" * 60)

    doc_type = detect_doc_type(xml_path)

    if doc_type == "alert":
        print("  Type: ALERT -- alerts are processed at runtime via run.py.")
        return

    if doc_type == "legislation_alert":
        print("  Type: LEGISLATION ALERT")
        _process_legislation_alert(xml_path)
        return

    if doc_type == "unknown":
        print("  ERROR: Unknown XML type -- skipping.")
        return

    print(f"  Type: {doc_type.upper().replace('_', ' ')}")

    if doc_type == "court_case":
        if rebuild_chunks_only:
            print("  --rebuild-chunks ignored for court case")
            return
        _process_court_case(xml_path, cc_output_dir, on_conflict)
        return

    if doc_type == "pg_doc":
        _process_pg_doc(
            xml_path, pg_output_dir, on_conflict, skip_ai,
            rebuild_chunks_only=rebuild_chunks_only,
        )
        return


def _process_court_case(
    xml_path: Path, output_dir: Path, on_conflict: str,
) -> None:
    """Case: parse, store as-is in SQLite (full_text), embed whole doc."""
    doc = parse_courtcase(xml_path)
    primary_id = doc["lni_id"]
    print(f"  LNI ID      : {doc['lni_id']}")
    print(f"  Title       : {doc['case_title']}")
    print(f"  Citation    : {doc['cite_ref']}")
    print(f"  Date        : {doc['date_of_decision']}")
    print(f"  Jurisdiction: {doc['jurisdiction'][:65]}")
    print(f"  Paragraphs  : {len(doc['paragraphs'])}")

    if not primary_id:
        print("  ERROR: Could not determine LNI ID -- skipping.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    txt_path = output_dir / f"{primary_id}.txt"
    txt_path.write_text("\n".join(doc["text_lines"]), encoding="utf-8")
    print(f"  [Text] -> {txt_path}")

    inserted = save_cc_metadata(doc, str(xml_path.resolve()), on_conflict)
    if not inserted:
        return

    # Single doc-level embedding -- NO chunking at pre-index
    save_case_doc_embedding(doc)

    print(f"\n  Done -- '{primary_id}'")
    print(f"  SQLite -> {CC_DB_PATH} (metadata + full text)")
    print(f"  Qdrant -> {QDRANT_DIR}/  collection: case_doc_index (1 point)")


def _process_pg_doc(
    xml_path: Path, output_dir: Path, on_conflict: str, skip_ai: bool,
    rebuild_chunks_only: bool = False,
) -> None:
    """PG doc: parse, store metadata in SQLite, embed whole doc + chunks."""
    doc = parse_pgdoc(xml_path)
    primary_id = doc["doc_id"]
    print(f"  Doc ID      : {doc['doc_id']}")
    print(f"  Title       : {doc['doc_title']}")
    print(f"  Cite IDs    : {len(doc['cite_ids'])} entries")
    print(f"  Jurisdiction: {doc['jurisdiction']}")
    print(f"  Paragraphs  : {len(doc['paragraphs'])}")

    if not primary_id:
        print("  ERROR: Could not determine document ID -- skipping.")
        return

    source_file = str(xml_path.resolve())

    if rebuild_chunks_only:
        # Skip metadata + doc-level embedding; just rebuild pg_chunks.
        log.info("Rebuild chunks-only mode for %s", primary_id,
                 extra={"step": "pg_rebuild_chunks"})
        save_pg_chunk_embeddings(doc, source_file)
        print(f"\n  Done (chunks only) -- '{primary_id}'")
        print(f"  Qdrant -> {QDRANT_DIR}/  collection: {PG_CHUNK_COLL}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    txt_path = output_dir / f"{primary_id}.txt"
    txt_path.write_text("\n".join(doc["text_lines"]), encoding="utf-8")
    print(f"  [Text] -> {txt_path}")

    inserted = save_pg_metadata(doc, source_file, on_conflict)
    if not inserted:
        return

    # Iteration 2: section/chunk-level embeddings ONLY.  No whole-doc vector
    # and no LLM doc summary -- the section embeddings ARE the index.
    save_pg_chunk_embeddings(doc, source_file)

    print(f"\n  Done -- '{primary_id}'")
    print(f"  SQLite -> {PG_DB_PATH} (metadata)")
    print(f"  Qdrant -> {QDRANT_DIR}/  collection: {PG_CHUNK_COLL}")


def process_batch(
    batch_dir: Path,
    cc_output_dir: Path,
    pg_output_dir: Path,
    on_conflict: str = "replace",
    skip_ai: bool = False,
    rebuild_chunks_only: bool = False,
) -> dict:
    """Process all XML files in a directory. Returns stats dict."""
    xml_files = sorted(
        p for p in batch_dir.rglob("*.xml")
        if p.is_file() and not p.name.startswith(".")
    )

    if not xml_files:
        print(f"  No XML files found in {batch_dir}")
        return {"total": 0, "processed": 0, "skipped": 0, "errors": 0}

    print(f"\n{'=' * 60}")
    print(f"  BATCH INGESTION: {len(xml_files)} XML files from {batch_dir}")
    print(f"  Embedding provider: {EMBEDDING_PROVIDER} ({EMBED_MODEL_NAME}, dim={EMBED_DIM})")
    if rebuild_chunks_only:
        print("  MODE: --rebuild-chunks (pg_chunks only)")
    print("=" * 60)

    stats = {"total": len(xml_files), "processed": 0, "skipped": 0, "errors": 0}

    for i, xml_path in enumerate(xml_files):
        print(f"\n  [{i + 1}/{len(xml_files)}] {xml_path.name}")
        try:
            process(
                xml_path=xml_path,
                cc_output_dir=cc_output_dir,
                pg_output_dir=pg_output_dir,
                on_conflict=on_conflict,
                skip_ai=skip_ai,
                rebuild_chunks_only=rebuild_chunks_only,
            )
            stats["processed"] += 1
        except Exception as exc:
            print(f"  ERROR: {exc}")
            log.exception("batch error on %s", xml_path,
                          extra={"step": "batch"})
            stats["errors"] += 1

    print(f"\n{'=' * 60}")
    print(f"  BATCH COMPLETE: {stats['processed']} processed, "
          f"{stats['errors']} errors, {stats['skipped']} skipped "
          f"(of {stats['total']} total)")
    print("=" * 60)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Pre-index court case or PG document XMLs into the RAG pipeline."
    )
    ap.add_argument("xml_file", nargs="?", help="Path to a single XML file (court case or PG doc)")
    ap.add_argument(
        "--batch-dir",
        help="Process all XML files in this directory (recursively).",
    )
    ap.add_argument(
        "--cc-output-dir",
        default=os.getenv("CC_OUTPUT_DIR", str(DATA_DIR / "texts" / "court_cases")),
        help="Folder for court-case .txt files.",
    )
    ap.add_argument(
        "--pg-output-dir",
        default=os.getenv("PG_OUTPUT_DIR", str(DATA_DIR / "texts" / "pg_docs")),
        help="Folder for PG-doc .txt files.",
    )
    ap.add_argument(
        "--on-conflict",
        choices=["skip", "replace", "prompt"],
        default="prompt",
        help="Action when a duplicate doc ID is found (default: prompt).",
    )
    ap.add_argument(
        "--no-ai-summary",
        action="store_true",
        help="(deprecated, kept for back-compat) Iteration 2 no longer generates a PG doc summary.",
    )
    ap.add_argument(
        "--rebuild-chunks",
        action="store_true",
        help=("Only (re)build the pg_chunks collection for PG docs. "
              "Skips metadata + doc-level embedding. Useful when you want to "
              "roll paragraph-level embeddings out over an existing corpus."),
    )
    args = ap.parse_args()

    if args.batch_dir:
        batch_path = Path(args.batch_dir)
        if not batch_path.is_dir():
            print(f"Error: Directory not found -- {batch_path}")
            sys.exit(1)
        conflict = args.on_conflict if args.on_conflict != "prompt" else "replace"
        process_batch(
            batch_dir=batch_path,
            cc_output_dir=Path(args.cc_output_dir),
            pg_output_dir=Path(args.pg_output_dir),
            on_conflict=conflict,
            skip_ai=args.no_ai_summary,
            rebuild_chunks_only=args.rebuild_chunks,
        )
    elif args.xml_file:
        xml_path = Path(args.xml_file)
        if not xml_path.is_file():
            print(f"Error: File not found -- {xml_path}")
            sys.exit(1)
        process(
            xml_path=xml_path,
            cc_output_dir=Path(args.cc_output_dir),
            pg_output_dir=Path(args.pg_output_dir),
            on_conflict=args.on_conflict,
            skip_ai=args.no_ai_summary,
            rebuild_chunks_only=args.rebuild_chunks,
        )
    else:
        ap.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
