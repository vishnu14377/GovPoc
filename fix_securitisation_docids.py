"""
fix_securitisation_docids.py
=================================================================
One-off repair for a PG document that was ingested under the WRONG doc_id.
(First written for two EU Securitisation PG documents; it works for any PG
XML.)

Problem:
  - Every other PG doc in Qdrant uses doc_id = "<PA>_PN_<echo>"
  - A document whose XML carries only the bare echo id gets stored under
    that bare id, because ingest.py uses the parser's doc_id verbatim with
    no prefix.
  - Retrieval, which looks for "<PA>_PN_<echo>", can never find it.

This script:
  1. Parses the XML and works out the wrong id (the parser's doc_id, unless
     --wrong-id is given) and the correct id (<PA>_PN_<echo>, unless
     --correct-id is given).
  2. Deletes the wrong-id chunks from pg_chunks.
  3. Re-chunks the document using ingest.py's own functions.
  4. Forces the correct doc_id before embedding and upserts it.
  5. Verifies the correct id now has chunks and the wrong id has 0.

Run from the project root (needs embedding credentials, see .env.example):
    python fix_securitisation_docids.py /path/to/<echo>—<title>—vNN.xml
    python fix_securitisation_docids.py doc.xml --pa FINANCIALSERVICES
    python fix_securitisation_docids.py doc.xml --wrong-id 1000001 --correct-id BANKINGANDFINANCE_PN_1000001
"""

from __future__ import annotations

import argparse
import re
import sys
import uuid
from pathlib import Path

PRACTICE_AREAS = ("BANKINGANDFINANCE", "FINANCIALSERVICES", "DISPUTERESOLUTION")


def correct_doc_id(pa: str, wrong_id: str) -> str:
    """Return <PA>_PN_<echo> for a bare or already-prefixed id."""
    m = re.search(r"(\d+)$", wrong_id.strip())
    echo = m.group(1) if m else wrong_id.strip()
    return f"{pa}_PN_{echo}"


def _count(qc, coll, doc_id):
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    return qc.count(
        coll,
        count_filter=Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]),
    ).count


def _delete(qc, coll, doc_id):
    from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

    qc.delete(
        collection_name=coll,
        points_selector=FilterSelector(
            filter=Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])
        ),
    )


def fix_one(qc, xml_path, pa, wrong_id=None, correct_id=None):
    from qdrant_client.models import PointStruct

    from ingest import PG_CHUNK_COLL, _build_pg_chunks, _utc_now_iso, save_pg_metadata
    from tools.embeddings import encode_texts
    from tools.xml_parsers import parse_pgdoc

    p = Path(xml_path)
    doc = parse_pgdoc(p)
    wrong_id = wrong_id or doc["doc_id"]
    correct_id = correct_id or correct_doc_id(pa, wrong_id)
    print(f"\n{'='*60}\nFixing {correct_id}\n{'='*60}")
    print(f"  parsed doc_id from XML: {doc['doc_id']}  title: {doc['doc_title'][:60]}")
    if wrong_id == correct_id:
        print(f"  wrong id and correct id are both '{correct_id}'; nothing to re-key.")
        return

    # 1. delete wrong-id chunks
    before_wrong = _count(qc, PG_CHUNK_COLL, wrong_id)
    _delete(qc, PG_CHUNK_COLL, wrong_id)
    print(f"  deleted wrong-id '{wrong_id}' chunks: {before_wrong} -> {_count(qc, PG_CHUNK_COLL, wrong_id)}")

    # also clear any stale correct-id chunks so we don't double up
    _delete(qc, PG_CHUNK_COLL, correct_id)

    # 2. FORCE the correct doc_id
    doc["doc_id"] = correct_id
    source_file = str(p.resolve())

    # update SQLite metadata under the correct id too (replace if present)
    try:
        save_pg_metadata(doc, source_file, on_conflict="replace")
    except Exception as exc:
        print(f"  (metadata save warning: {exc})")

    # 3. chunk using ingest's own logic
    chunks = _build_pg_chunks(doc, source_file)
    if not chunks:
        print("  !! no chunks built -- aborting this doc")
        return

    texts = [c["text"][:4_000] for c in chunks]
    vectors = encode_texts(texts, batch_size=32)

    time_uploaded = _utc_now_iso()
    points = []
    for c, vec in zip(chunks, vectors):
        payload = {
            "doc_id": correct_id,                 # <-- correct id in payload
            "chunk_id": c["chunk_id"].replace(wrong_id, correct_id),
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
        points.append(PointStruct(id=str(uuid.uuid4()), vector=vec.tolist(), payload=payload))

    BATCH = 128
    for i in range(0, len(points), BATCH):
        qc.upsert(collection_name=PG_CHUNK_COLL, points=points[i:i+BATCH])

    # 4. verify
    print(f"  upserted under '{correct_id}': {len(points)} chunks")
    print(f"  VERIFY -> {correct_id}: {_count(qc, PG_CHUNK_COLL, correct_id)} chunks | "
          f"{wrong_id}: {_count(qc, PG_CHUNK_COLL, wrong_id)} chunks (should be 0)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Re-key a PG document that was ingested under the wrong doc_id.",
    )
    ap.add_argument("xml_path", help="Path to the PG document XML to re-ingest.")
    ap.add_argument("--pa", choices=PRACTICE_AREAS, default="BANKINGANDFINANCE",
                    help="Practice-area prefix for the correct id (default: BANKINGANDFINANCE).")
    ap.add_argument("--wrong-id", help="doc_id the document is stored under now "
                                       "(default: the doc_id parsed from the XML).")
    ap.add_argument("--correct-id", help="doc_id to store it under "
                                         "(default: <PA>_PN_<echo>).")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not Path(args.xml_path).is_file():
        print(f"ERROR: XML not found: {args.xml_path}", file=sys.stderr)
        return 2

    from dotenv import load_dotenv
    load_dotenv()
    from tools.embeddings import get_qdrant

    fix_one(get_qdrant(), args.xml_path, args.pa, args.wrong_id, args.correct_id)
    print(f"\n{'='*60}\nDONE.\n{'='*60}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
