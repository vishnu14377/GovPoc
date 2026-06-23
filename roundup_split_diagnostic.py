#!/usr/bin/env python3
"""
roundup_split_diagnostic.py -- STANDALONE round-up splitter (diagnostic only)
=============================================================================

PURPOSE
    Prove the per-item retrieval hypothesis for FS daily round-up alerts
    WITHOUT touching the pipeline. This script:
      1. reads a round-up alert XML,
      2. splits it into its individual items (leaf <section> blocks),
      3. shows the per-item query text each split would produce, and
      4. contrasts it with the single blended query the pipeline builds today.

    It imports NOTHING from the project. It does not call retrieval, embeddings,
    Qdrant, or any agent. It is read-only and side-effect free. Safe to run any
    time, including against the live alert folder.

WHY
    On round-ups, the pipeline builds one search from ~11 unrelated items
    blended together, so the expected doc gets buried (in one observed case it
    ranked 35 and was dropped at the L2 cut). This script demonstrates that each item,
    queried on its own, is a clean single-topic query -- the input condition
    under which retrieval already works well.

USAGE
    python roundup_split_diagnostic.py <alert.xml>
    python roundup_split_diagnostic.py <alert.xml> --json     # machine-readable

NOTE
    This is a DIAGNOSTIC. It does not change retrieval. The actual per-item
    retrieval integration is a separate, gated change to government_retrieval.py
    / government_processing.py, to be built once it is decided how a round-up
    GDS entry should map (whole digest vs specific item).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


# ---------------------------------------------------------------------------
# Minimal XML helpers (copied, not imported, to keep this standalone)
# ---------------------------------------------------------------------------
def local_name(tag: str) -> str:
    return tag.split("}", 1)[1] if "}" in tag else tag


def elem_text_recursive(elem) -> str:
    parts: list[str] = []
    if elem.text and elem.text.strip():
        parts.append(elem.text.strip())
    for child in elem:
        t = elem_text_recursive(child)
        if t:
            parts.append(t)
        if child.tail and child.tail.strip():
            parts.append(child.tail.strip())
    return " ".join(parts)


def clean_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


# ---------------------------------------------------------------------------
# Round-up detection + splitting
# ---------------------------------------------------------------------------
_ROUNDUP_TITLE_HINTS = ("round-up", "round up", "roundup", "daily round")


def get_title(root) -> str:
    for elem in root.iter():
        if local_name(elem.tag).lower() == "title":
            t = clean_spaces(elem_text_recursive(elem))
            if t:
                return t
    return ""


def get_abstract_summary(root) -> str:
    """Mirror of the pipeline's _extract_summary_text (first abstract bodytext)."""
    for elem in root.iter():
        if local_name(elem.tag).lower() == "abstract":
            for child in elem.iter():
                if local_name(child.tag).lower() == "bodytext":
                    t = clean_spaces(elem_text_recursive(child))
                    if t:
                        return t
            t = clean_spaces(elem_text_recursive(elem))
            if t:
                return t
    return ""


def get_full_body(root) -> str:
    """Mirror of the pipeline's _extract_body_text (all <body> text)."""
    parts: list[str] = []
    for elem in root.iter():
        if local_name(elem.tag).lower() == "body":
            t = clean_spaces(elem_text_recursive(elem))
            if t:
                parts.append(t)
    return clean_spaces(" ".join(parts))


def _has_nested_section(elem) -> bool:
    for c in elem.iter():
        if c is elem:
            continue
        if local_name(c.tag).lower() == "section":
            return True
    return False


def extract_leaf_sections(root) -> list[str]:
    """
    Return the text of each leaf <section> -- i.e. a section that does not
    itself contain another section. In FS round-ups these are the individual
    news items. Container sections (which wrap several items) are skipped to
    avoid double-counting.
    """
    items: list[str] = []
    for elem in root.iter():
        if local_name(elem.tag).lower() != "section":
            continue
        if _has_nested_section(elem):
            continue
        t = clean_spaces(elem_text_recursive(elem))
        if t:
            items.append(t)
    return items


def looks_like_roundup(title: str, summary: str, leaf_count: int) -> bool:
    """
    Round-up detector.

    Fires only when BOTH:
      - the title or summary carries the round-up signature, AND
      - the alert split into at least MIN_ITEMS real items.

    The title/summary signal is the strong discriminator: every observed FS
    round-up has "daily round-up" in its title, and no single-topic alert
    does. The item floor is set to 2 (not 4): a single-topic alert produces
    exactly 1 item so >=2 still excludes them cleanly, while a genuine
    round-up with as few as 3 items is no longer wrongly missed.
    Leading with the title signal means the count is only a backstop against
    a one-item alert that happens to mention "round-up".
    """
    title_l = (title or "").lower()
    summary_l = (summary or "").lower()
    title_hit = any(h in title_l for h in _ROUNDUP_TITLE_HINTS)
    summary_hit = any(h in summary_l for h in _ROUNDUP_TITLE_HINTS)
    MIN_ITEMS = 2
    enough_items = leaf_count >= MIN_ITEMS
    return (title_hit or summary_hit) and enough_items


def item_headline(item_text: str, n: int = 80) -> str:
    """Best-effort first-sentence-ish label for an item."""
    snippet = item_text[: n * 2]
    # cut at first period that ends a plausible headline, else hard clip
    m = re.search(r"[.;]", snippet)
    cut = snippet[: m.start()] if m and m.start() > 20 else snippet[:n]
    return clean_spaces(cut)[:n]


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def analyse(xml_path: Path) -> dict:
    root = ET.parse(str(xml_path)).getroot()

    title = get_title(root)
    summary = get_abstract_summary(root)
    full_body = get_full_body(root)
    leaf_items = extract_leaf_sections(root)

    # Drop the pure-title leaf (the digest header line) and the trailing
    # "Other developments" catch-all if present -- they are not real items.
    real_items = []
    for it in leaf_items:
        low = it.lower()
        if it.strip() == title.strip():
            continue
        if low.startswith("other developments"):
            continue
        real_items.append(it)

    is_roundup = looks_like_roundup(title, summary, len(real_items))

    # What the pipeline builds TODAY (blended): TITLE + SUMMARY + BODY(all items)
    blended_query = clean_spaces(
        f"TITLE: {title} SUMMARY: {summary} BODY: {full_body}"
    )

    # What per-item splitting would build: one focused query per item.
    per_item_queries = [
        {
            "item_index": i,
            "headline": item_headline(it),
            "query_text": clean_spaces(f"TITLE: {title} ITEM: {it}"),
            "item_chars": len(it),
        }
        for i, it in enumerate(real_items)
    ]

    return {
        "alert_file": str(xml_path),
        "title": title,
        "abstract_summary": summary,
        "is_roundup": is_roundup,
        "leaf_section_count": len(leaf_items),
        "real_item_count": len(real_items),
        "blended_query_chars": len(blended_query),
        "blended_query_preview": blended_query[:300],
        "per_item_queries": per_item_queries,
    }


def print_report(r: dict) -> None:
    print("=" * 78)
    print("  ROUND-UP SPLIT DIAGNOSTIC (read-only, no pipeline changes)")
    print("=" * 78)
    print(f"  Alert        : {Path(r['alert_file']).name}")
    print(f"  Title        : {r['title']}")
    print(f"  Abstract     : {r['abstract_summary']!r}")
    print(f"  Detected as round-up : {r['is_roundup']}")
    print(f"  Leaf sections        : {r['leaf_section_count']}")
    print(f"  Real items (split)   : {r['real_item_count']}")
    print()
    print("  ---------------------------------------------------------------")
    print("  TODAY (single blended query the pipeline builds):")
    print("  ---------------------------------------------------------------")
    print(f"    length: {r['blended_query_chars']} chars across ALL items")
    print(f"    preview: {r['blended_query_preview']}")
    print("    -> one search describing the whole digest; the expected item's")
    print("       doc competes against docs matching every OTHER item and gets")
    print("       buried (e.g. expected doc ranked 35, cut at L2).")
    print()
    print("  ---------------------------------------------------------------")
    print(f"  PROPOSED (one focused query per item -> {r['real_item_count']} searches):")
    print("  ---------------------------------------------------------------")
    for q in r["per_item_queries"]:
        print(f"    [item {q['item_index']}] ({q['item_chars']} chars) {q['headline']}")
    print()
    print("    Each item is a clean single-topic query -- the condition under")
    print("    which retrieval already works (single-topic FS alerts hit #1).")
    print("    Per-item splitting + union of results is expected to surface the")
    print("    expected doc near the top of ITS item's search, instead of #35")
    print("    in a blended one.")
    print("=" * 78)
    print("  NOTE: diagnostic only. Real integration is a separate gated change")
    print("  to government_retrieval.py, pending a decision on round-up GDS")
    print("  mapping (whole digest vs specific item).")
    print("=" * 78)


def main() -> None:
    ap = argparse.ArgumentParser(description="Round-up split diagnostic (read-only).")
    ap.add_argument("xml", help="Path to a government alert XML")
    ap.add_argument("--json", action="store_true", help="Emit JSON instead of a report")
    args = ap.parse_args()

    path = Path(args.xml)
    if not path.is_file():
        print(f"File not found: {path}", file=sys.stderr)
        sys.exit(1)

    result = analyse(path)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print_report(result)


if __name__ == "__main__":
    main()