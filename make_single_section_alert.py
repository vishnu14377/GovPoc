#!/usr/bin/env python3
"""
make_single_section_alert.py -- reduce a round-up alert to ONE item section
============================================================================

POC helper: a daily round-up bundles ~7-12
unrelated items into one alert, but the Golden Data Set records only ONE target
PG doc for it -- the item named in GDS column B. Running the whole round-up
produces false positives you cannot score (no ground truth for the other items)
and tanks precision. The approach: edit the alert down to the single relevant
section and run THAT through the pipeline, so recall AND precision are both
measurable against the one known target.

This utility does that edit, safely and repeatably, instead of hand-surgery on
XML. It is NOT pipeline code -- it is a prep tool that writes a new alert file.

WHAT IT DOES
  * Finds the round-up's item sections (the sibling <section> elements that share
    a common parent -- the individual news items).
  * Keeps exactly ONE of them (chosen by --item index or --match title substring).
  * Removes the other item sections.
  * Leaves EVERYTHING ELSE intact: the document header, the <identifier> LNI, all
    metadata/classcodes, and the kept item's own <...lnlink> Sources block.
  * Writes a new file with a tracking suffix on the FILENAME only.

WHAT IT DELIBERATELY DOES NOT DO
  * It does NOT change the <identifier> LNI inside the XML. The pipeline resolves
    practice area and matches to the GDS by the internal LNI, and evaluate_gov.py
    matches reports to GDS rows by that LNI. Changing it would make the run
    unscorable. The original LNI is preserved inside; only the filename carries
    the item suffix for human tracking.

USAGE
  # 1. See the item indices + headlines first (use the diagnostic):
  #    python roundup_split_diagnostic.py <alert.xml>
  #
  # 2. Produce the single-section file by index:
  python make_single_section_alert.py <alert.xml> --item 2
  #
  #    or by matching the GDS column-B title (substring, case-insensitive):
  python make_single_section_alert.py <alert.xml> --match "Overseas Prudential"
  #
  #    optional: control the output filename suffix (default = item index):
  python make_single_section_alert.py <alert.xml> --item 2 --suffix 01

OUTPUT
  Writes  GOVNewsAlert_<LNI>_<suffix>.xml  next to the input (or to --out).
  Prints the kept section's headline and confirms the internal LNI is unchanged.
"""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def local_name(tag: str) -> str:
    return tag.split("}", 1)[1] if "}" in tag else tag


def elem_text(elem) -> str:
    parts: list[str] = []
    if elem.text and elem.text.strip():
        parts.append(elem.text.strip())
    for child in elem:
        t = elem_text(child)
        if t:
            parts.append(t)
        if child.tail and child.tail.strip():
            parts.append(child.tail.strip())
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def _has_nested_section(elem) -> bool:
    for c in elem.iter():
        if c is elem:
            continue
        if local_name(c.tag).lower() == "section":
            return True
    return False


def _section_headline(sec, n: int = 90) -> str:
    """Best-effort headline: first <heading>/<title>, else leading text."""
    for d in sec.iter():
        if local_name(d.tag).lower() in ("title", "heading"):
            t = elem_text(d)
            if t:
                return t[:n]
    return elem_text(sec)[:n]


def _internal_lni(root) -> str | None:
    for elem in root.iter():
        if local_name(elem.tag).lower() != "identifier":
            continue
        scheme = ""
        for attr, val in elem.attrib.items():
            if local_name(attr) == "identifier-scheme":
                scheme = val
        if scheme == "LNI" and elem.text and elem.text.strip():
            return elem.text.strip()
    return None


_HEADER_HINTS = ("round-up", "round up", "roundup", "daily round")
_CATCHALL_HINTS = ("other developments",)


def _leaf_item_sections(root):
    """
    Return the ordered list of leaf item-sections -- the same set the diagnostic
    identifies. A leaf <section> contains no nested <section>. We drop:
      * the title-header leaf (headline carries a round-up hint), and
      * the trailing "Other developments" catch-all,
    so the remaining leaves are the real news items, in document order.
    """
    leaves = []
    for elem in root.iter():
        if local_name(elem.tag).lower() != "section":
            continue
        if _has_nested_section(elem):
            continue
        head = _section_headline(elem, 200).lower()
        body = elem_text(elem)[:200].lower()
        if any(h in head for h in _HEADER_HINTS) and len(elem_text(elem)) < 120:
            continue  # title-header leaf
        if any(c in head or c in body[:40] for c in _CATCHALL_HINTS):
            continue  # "Other developments" catch-all
        leaves.append(elem)
    return leaves


def _prune_empty_wrappers(root):
    """
    Remove wrapper <section> elements that, after item removal, contain no
    remaining leaf item-section and no own bodytext. Runs a few passes so that
    nesting collapses cleanly. Conservative: only removes <section> wrappers,
    never touches header/metadata/identifier.
    """
    for _ in range(5):
        parent_map = {c: p for p in root.iter() for c in p}
        removed_any = False
        for elem in list(root.iter()):
            if local_name(elem.tag).lower() != "section":
                continue
            p = parent_map.get(elem)
            if p is None:
                continue
            # a wrapper is empty if it has no descendant <section> and no real text
            has_sub_section = _has_nested_section(elem)
            has_text = len(elem_text(elem).strip()) > 0
            if not has_sub_section and not has_text:
                try:
                    p.remove(elem)
                    removed_any = True
                except ValueError:
                    pass
        if not removed_any:
            break


def reduce_to_single_section(
    xml_path: str,
    item_index: int | None,
    match_text: str | None,
):
    tree = ET.parse(str(xml_path))
    root = tree.getroot()

    lni = _internal_lni(root)
    items = _leaf_item_sections(root)

    if not items:
        raise SystemExit("No item sections found -- is this actually a round-up?")

    # Choose the section to keep.
    if match_text:
        ml = match_text.lower()
        matches = [(i, s) for i, s in enumerate(items)
                   if ml in _section_headline(s, 400).lower()]
        if not matches:
            print("No section matched --match text. Available items:", file=sys.stderr)
            for i, s in enumerate(items):
                print(f"  [{i}] {_section_headline(s)}", file=sys.stderr)
            raise SystemExit(1)
        if len(matches) > 1:
            print("WARNING: --match hit multiple sections; using the first:", file=sys.stderr)
            for i, s in matches:
                print(f"  [{i}] {_section_headline(s)}", file=sys.stderr)
        keep_idx, keep = matches[0]
    else:
        if item_index is None or not (0 <= item_index < len(items)):
            print(f"--item must be 0..{len(items)-1}. Available items:", file=sys.stderr)
            for i, s in enumerate(items):
                print(f"  [{i}] {_section_headline(s)}", file=sys.stderr)
            raise SystemExit(1)
        keep_idx, keep = item_index, items[item_index]

    # Remove EVERY other leaf item-section, wherever it sits in the tree.
    parent_map = {c: p for p in root.iter() for c in p}
    removed = 0
    for s in items:
        if s is keep:
            continue
        p = parent_map.get(s)
        if p is not None:
            try:
                p.remove(s)
                removed += 1
            except ValueError:
                pass

    # Also remove the "Other developments" catch-all leaf (and any other leaf
    # section that is NOT the kept item and NOT the title-header). These carry
    # unrelated topics + their own source links and would re-introduce the
    # dilution we are trying to eliminate. The title-header leaf is kept for
    # context (it has no sources and is short).
    parent_map = {c: p for p in root.iter() for c in p}
    for elem in list(root.iter()):
        if local_name(elem.tag).lower() != "section":
            continue
        if _has_nested_section(elem):
            continue
        if elem is keep:
            continue
        head = _section_headline(elem, 200).lower()
        is_header = (any(h in head for h in _HEADER_HINTS)
                     and len(elem_text(elem)) < 120)
        if is_header:
            continue  # keep the short title-header leaf for context
        p = parent_map.get(elem)
        if p is not None:
            try:
                p.remove(elem)
                removed += 1
            except ValueError:
                pass

    # Collapse any wrapper sections left empty by the removals.
    _prune_empty_wrappers(root)

    return tree, root, lni, keep_idx, _section_headline(keep), len(items), removed


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Reduce a round-up alert XML to a single item section (POC helper)."
    )
    ap.add_argument("xml", help="Path to the round-up alert XML")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--item", type=int, help="Item index to keep (see diagnostic)")
    g.add_argument("--match", type=str, help="Substring of the GDS column-B title to keep")
    ap.add_argument("--suffix", type=str, default=None,
                    help="Filename suffix (default = item index, zero-padded)")
    ap.add_argument("--out", type=str, default=None, help="Explicit output path")
    args = ap.parse_args()

    src = Path(args.xml)
    if not src.is_file():
        raise SystemExit(f"File not found: {src}")

    tree, root, lni, keep_idx, headline, n_items, removed = reduce_to_single_section(
        str(src), args.item, args.match
    )

    suffix = args.suffix if args.suffix is not None else f"{keep_idx:02d}"

    if args.out:
        out_path = Path(args.out)
    else:
        # Insert suffix before extension: ..._00000-00.xml -> ..._00000-00_<suffix>.xml
        out_path = src.with_name(f"{src.stem}_{suffix}{src.suffix}")

    tree.write(str(out_path), encoding="utf-8", xml_declaration=True)

    print("=" * 70)
    print("  SINGLE-SECTION ALERT CREATED")
    print("=" * 70)
    print(f"  Source round-up : {src.name}")
    print(f"  Internal LNI    : {lni}   (UNCHANGED -- preserved for GDS matching)")
    print(f"  Items in source : {n_items}")
    print(f"  Kept item       : [{keep_idx}] {headline}")
    print(f"  Removed items   : {removed}")
    print(f"  Output file     : {out_path.name}")
    print("=" * 70)
    print("  Note: the kept section's Sources (<lnlink>) block is preserved, so")
    print("  once the parser extracts <ref:lnlink> URLs, this file's single")
    print("  source can drive L3. The internal LNI is unchanged so the run still")
    print("  matches its GDS row; the filename suffix is for your tracking only.")


if __name__ == "__main__":
    main()