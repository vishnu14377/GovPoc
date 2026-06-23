"""
tools/government_xml_parsers.py -- XML Parser for Government News Alerts
========================================================================
"""

from __future__ import annotations

import json
import logging
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)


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



# GOVERNMENT ALERT PARSER


_SHORTLINK_DOMAINS = frozenset({
    "tinyurl.com",
    "bit.ly",
})

_BODY_TAGS = frozenset({
    "bodytext", "body", "newstext", "content",
    "description", "fulltext", "documentbody",
})

_ISSUING_BODY_CATEGORY_MAP = {
    "financial conduct authority": "FCA",
    "fca": "FCA",
    "prudential regulation authority": "PRA",
    "pra": "PRA",
    "hm treasury": "HM Treasury",
    "h.m. treasury": "HM Treasury",
    "international capital market association": "ICMA",
    "icma": "ICMA",
    "international swaps and derivatives association": "ISDA",
    "isda": "ISDA",
    "international securities lending association": "ISLA",
    "isla": "ISLA",
    "organisation for economic co-operation and development": "OECD",
    "organization for economic co-operation and development": "OECD",
    "oecd": "OECD",
    "companies house": "Companies House",
    "legal services board": "LSB",
    "lsb": "LSB",
    "ministry of housing, communities and local government": "MHCLG",
    "ministry of housing communities and local government": "MHCLG",
    "mhclg": "MHCLG",
    "cabinet office": "Cabinet Office",
    "bank of england": "Bank of England",
    "boe": "Bank of England",
}


def _append_unique(values: list[str], value: str) -> None:
    value = _clean_spaces(value)
    if value and value not in values:
        values.append(value)


def _clean_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _empty_result(xml_path: Path) -> dict:
    return {
        "news_lni": None,
        "news_title": None,
        "date": None,
        "issuing_body": None,
        "issuing_body_category": "Unknown",
        "summary_text": None,
        "body_text": None,
        "all_text": None,
        "external_links": [],
        "pdf_links": [],
        "landing_page_links": [],
        "word_links": [],
        "shortlinks": [],
        "link_count": 0,
        "practice_areas": [],
        "jurisdictions": [],
        "document_type": None,
        "lbu_subjects": [],
        "source_file": str(xml_path),
    }


def _log(alert_id: str, message: str, *args) -> None:
    logger.info("alert_id=%s step=gov_alert_parse " + message, alert_id, *args)


def _extract_news_lni(root) -> str | None:
    """Extract News LNI identifier from dc:identifier with LNI scheme."""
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


def _extract_news_title(root) -> str | None:
    """Extract alert title from dc:title."""
    for elem in root.iter():
        if local_name(elem.tag).lower() == "title":
            text = elem_text_recursive(elem).strip()
            if text:
                return _clean_spaces(text)

    return None


def _extract_date(root) -> str | None:
    """Extract pubinfo:pubdate as YYYY-MM-DD."""
    for elem in root.iter():
        if local_name(elem.tag).lower() != "pubdate":
            continue

        year = elem.get("year", "").strip()
        month = elem.get("month", "").strip()
        day = elem.get("day", "").strip()

        if year and month and day:
            return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"

    return None


def _extract_issuing_body(root) -> str | None:
    """Extract issuing body from pubinfo:publisher."""
    for elem in root.iter():
        if local_name(elem.tag).lower() == "publisher":
            text = elem_text_recursive(elem).strip()
            if text:
                return _clean_spaces(text)

    return None


def _normalise_issuing_body_category(issuing_body: str | None) -> str:
    if not issuing_body:
        return "Unknown"

    lower = issuing_body.lower()

    for key, category in _ISSUING_BODY_CATEGORY_MAP.items():
        if key in lower:
            return category

    return "Unknown"


def _extract_summary_text(root) -> str | None:
    """Extract text from the main abstract bodytext."""
    for elem in root.iter():
        if local_name(elem.tag).lower() == "abstract":
            for child in elem.iter():
                if local_name(child.tag).lower() == "bodytext":
                    text = elem_text_recursive(child).strip()
                    if text:
                        return _clean_spaces(text)

            text = elem_text_recursive(elem).strip()
            if text:
                return _clean_spaces(text)

    return None


def _extract_body_text(root) -> str | None:
    """Extract text from all sections in abstract:body."""
    parts: list[str] = []

    for elem in root.iter():
        if local_name(elem.tag).lower() != "body":
            continue

        text = elem_text_recursive(elem).strip()
        if text:
            parts.append(text)

    if parts:
        return _clean_spaces(" ".join(parts))

    for elem in root.iter():
        if local_name(elem.tag).lower() in _BODY_TAGS:
            text = elem_text_recursive(elem).strip()
            if text:
                parts.append(text)

    return _clean_spaces(" ".join(parts)) if parts else None


def _extract_url_normval_links(root) -> list[str]:
    """Extract all <url normval="..."> values (original behaviour)."""
    links: list[str] = []
    for elem in root.iter():
        if local_name(elem.tag).lower() != "url":
            continue
        normval = elem.get("normval", "").strip()
        if normval:
            _append_unique(links, normval)
    return links


def _extract_lnlink_urls(root) -> list[str]:
    """
    Extract external source URLs from <ref:lnlink> reference structures.

    Round-up (and many other) alerts carry their real source links inside a
    Sources block shaped like:

        <ref:lnlink service="URL">
          <ref:marker>...headline...</ref:marker>
          <ref:locator><ref:locator-key>
            <ref:key-name name="URL"/>
            <ref:key-value value="http://www.bankofengland.co.uk/..."/>
          </ref:locator-key></ref:locator>
        </ref:lnlink>

    The original extractor only read <url normval=...> elements, so these links
    were invisible (link_count=0) and Level 3 never ran on the real source docs.

    We read every <...key-value value="..."> whose value is an http(s) URL.
    Internal content IDs (non-URL locator keys) are NOT URLs
    and are skipped by the http(s) prefix test, so we never try to fetch them.
    """
    links: list[str] = []
    for elem in root.iter():
        if local_name(elem.tag).lower() != "key-value":
            continue
        value = (elem.get("value") or "").strip()
        if value.lower().startswith(("http://", "https://")):
            _append_unique(links, value)
    return links


def _extract_external_links(root) -> list[str]:
    """
    Extract all external links: <url normval> values AND <ref:lnlink> URLs.

    Additive: the original <url normval> extraction is unchanged; <ref:lnlink>
    http(s) URLs are appended (deduped). Alerts that only used <url normval>
    behave exactly as before; alerts whose sources live in <ref:lnlink>
    (round-ups, many government alerts) now expose those links so they can be
    fetched and drive Level 3.
    """
    links: list[str] = []
    for url in _extract_url_normval_links(root):
        _append_unique(links, url)
    for url in _extract_lnlink_urls(root):
        _append_unique(links, url)
    return links


def _is_pdf_link(url: str) -> bool:
    lower = url.lower()
    return lower.endswith(".pdf") or "/pdf" in lower


def _is_word_link(url: str) -> bool:
    lower = url.lower()
    return lower.endswith(".docx") or lower.endswith(".doc")


def _is_shortlink(url: str) -> bool:
    lower = url.lower()
    return any(domain in lower for domain in _SHORTLINK_DOMAINS)


def _split_links(external_links: list[str]) -> tuple[list[str], list[str], list[str], list[str]]:
    pdf_links: list[str] = []
    landing_page_links: list[str] = []
    word_links: list[str] = []
    shortlinks: list[str] = []

    for link in external_links:
        if _is_pdf_link(link):
            _append_unique(pdf_links, link)
        elif _is_word_link(link):
            _append_unique(word_links, link)
        else:
            _append_unique(landing_page_links, link)

        if _is_shortlink(link):
            _append_unique(shortlinks, link)

    return pdf_links, landing_page_links, word_links, shortlinks


def _extract_practice_areas(root) -> list[str]:
    """Extract classify:classcode normval values starting with #PA#."""
    practice_areas: list[str] = []

    for elem in root.iter():
        if local_name(elem.tag).lower() != "classcode":
            continue

        normval = elem.get("normval", "").strip()
        if normval.startswith("#PA#"):
            _append_unique(practice_areas, normval)

    return practice_areas


def _extract_jurisdictions(root) -> list[str]:
    """Extract classname values from jurisdictionAffected classifications."""
    jurisdictions: list[str] = []

    for elem in root.iter():
        if local_name(elem.tag).lower() != "classification":
            continue

        classscheme = (elem.get("classscheme") or "").strip()
        if classscheme != "jurisdictionAffected":
            continue

        for child in elem.iter():
            if local_name(child.tag).lower() == "classname":
                _append_unique(jurisdictions, elem_text_recursive(child))

    return jurisdictions


def _extract_document_type(root) -> str | None:
    """Extract legacy-metadata metaitem name=documentType value."""
    for elem in root.iter():
        if local_name(elem.tag).lower() != "metaitem":
            continue

        if elem.get("name", "").strip() == "documentType":
            value = elem.get("value", "").strip()
            if value:
                return _clean_spaces(value)

    return None


def _extract_lbu_subjects(root) -> list[str]:
    """Extract classcode normval values from lbu-subj classifications."""
    subjects: list[str] = []

    for elem in root.iter():
        if local_name(elem.tag).lower() != "classification":
            continue

        classscheme = (elem.get("classscheme") or "").strip()
        if classscheme != "lbu-subj":
            continue

        for child in elem.iter():
            if local_name(child.tag).lower() == "classcode":
                normval = child.get("normval", "").strip()
                if normval:
                    _append_unique(subjects, normval)

    return subjects


# Max body characters folded into all_text. Round-up alerts carry ~10k chars of
# real content in body_text while the <abstract> summary is a useless ~7-word
# header ("A round-up of financial services developments."); without this the
# query is built from the header alone and retrieval has nothing to match on.
# Clipped to keep the embedding input bounded.
_ALL_TEXT_BODY_CLIP = 8000


def _build_all_text(news_title, issuing_body, summary_text, body_text):
    parts = [
        f"TITLE: {news_title}" if news_title else "",
        f"ISSUING BODY: {issuing_body}" if issuing_body else "",
        f"SUMMARY: {summary_text}" if summary_text else "",
    ]

    # Fold in the body when it adds content beyond the summary. For round-up
    # alerts the summary is a generic header and the real topic text lives only
    # in body_text, so without this the query has nothing useful to retrieve on.
    if body_text:
        body_clean = _clean_spaces(body_text)
        summary_clean = _clean_spaces(summary_text or "")
        if body_clean and body_clean != summary_clean:
            parts.append(f"BODY: {body_clean[:_ALL_TEXT_BODY_CLIP]}")

    text = _clean_spaces(" ".join(part for part in parts if part))
    return text or None


# ---------------------------------------------------------------------------
# Round-up per-item splitting (additive -- used only by the gated round-up
# path in government_processing; parse_government_alert and all existing
# fields are unaffected).
# ---------------------------------------------------------------------------
_ROUNDUP_TITLE_HINTS = ("round-up", "round up", "roundup", "daily round")
_ROUNDUP_MIN_ITEM_CHARS = 120   # ignore section fragments shorter than this
_ROUNDUP_MIN_ITEMS = 2          # need >= this many real items to treat as a round-up


def _section_has_nested_section(elem) -> bool:
    for child in elem.iter():
        if child is elem:
            continue
        if local_name(child.tag).lower() == "section":
            return True
    return False


def split_alert_into_items(xml_path: str, title: str | None = None) -> list[str]:
    """
    Split a round-up alert into its individual item texts.

    Reads the alert XML and returns the text of each LEAF ``<section>`` -- a
    section that does not itself contain another section. In FS daily round-ups
    these leaf sections are the individual, unrelated news items. Container
    sections (which wrap several items) are skipped to avoid double-counting.

    The digest's own title line and any trailing generic "Other developments"
    catch-all are dropped, and fragments shorter than ``_ROUNDUP_MIN_ITEM_CHARS``
    are ignored.

    This is the SAME leaf-section logic verified by the standalone diagnostic
    (one observed round-up split into 7 clean items). It operates on the raw XML, not on the flattened
    ``all_text``, because the item boundaries only exist in the section
    structure -- they are lost once the text is flattened.

    Returns an ordered list of item strings. Returns ``[]`` on parse failure or
    when no leaf sections are found (caller must treat empty as "do not split").
    """
    try:
        root = ET.parse(str(xml_path)).getroot()
    except Exception as exc:  # pragma: no cover - defensive
        logger.info(
            "alert_id=%s step=roundup_split status=error error=%s",
            Path(xml_path).stem, str(exc),
        )
        return []

    title_clean = _clean_spaces(title or "")
    items: list[str] = []

    for elem in root.iter():
        if local_name(elem.tag).lower() != "section":
            continue
        if _section_has_nested_section(elem):
            continue
        text = _clean_spaces(elem_text_recursive(elem))
        if not text:
            continue
        low = text.lower()
        if title_clean and text == title_clean:
            continue
        if low.startswith("other developments"):
            continue
        if len(text) < _ROUNDUP_MIN_ITEM_CHARS:
            continue
        items.append(text)

    return items


def looks_like_roundup(title: str | None, summary: str | None, item_count: int) -> bool:
    """
    Round-up detector / gate for the per-item retrieval path.

    Fires only when BOTH:
      - the title or summary carries the round-up signature, AND
      - at least ``_ROUNDUP_MIN_ITEMS`` real items were found.

    The title/summary signal is the strong discriminator (every observed FS
    round-up has "daily round-up" in its title; no single-topic alert does).
    The item floor is 2: a single-topic alert yields 1 item so >=2 still
    excludes it, while a genuine round-up with as few as 3 items is not missed.
    """
    blob = f"{(title or '')} {(summary or '')}".lower()
    signal = any(hint in blob for hint in _ROUNDUP_TITLE_HINTS)
    return signal and item_count >= _ROUNDUP_MIN_ITEMS


def parse_government_alert(xml_path: str) -> dict:
    """Parse a Government news alert XML."""
    path = Path(xml_path)
    alert_id = path.stem

    result = _empty_result(path)
    _log(alert_id, "status=start source_file=%s", str(path))

    try:
        root = ET.parse(str(path)).getroot()
    except Exception as exc:
        _log(alert_id, "status=error error=%s", str(exc))
        return result

    news_lni = _extract_news_lni(root)
    news_title = _extract_news_title(root)
    date = _extract_date(root)
    issuing_body = _extract_issuing_body(root)
    summary_text = _extract_summary_text(root)
    body_text = _extract_body_text(root)
    external_links = _extract_external_links(root)
    pdf_links, landing_page_links, word_links, shortlinks = _split_links(external_links)

    result = {
        "news_lni": news_lni,
        "news_title": news_title,
        "date": date,
        "issuing_body": issuing_body,
        "issuing_body_category": _normalise_issuing_body_category(issuing_body),
        "summary_text": summary_text,
        "body_text": body_text,
        "all_text": _build_all_text(news_title, issuing_body, summary_text, body_text),
        "external_links": external_links,
        "pdf_links": pdf_links,
        "landing_page_links": landing_page_links,
        "word_links": word_links,
        "shortlinks": shortlinks,
        "link_count": len(external_links),
        "practice_areas": _extract_practice_areas(root),
        "jurisdictions": _extract_jurisdictions(root),
        "document_type": _extract_document_type(root),
        "lbu_subjects": _extract_lbu_subjects(root),
        "source_file": str(path),
    }

    _log(
        alert_id,
        "status=success news_lni=%s link_count=%s issuing_body_category=%s",
        result["news_lni"],
        result["link_count"],
        result["issuing_body_category"],
    )
    return result


def parse_government_alert_batch(alerts_dir: str) -> list[dict]:
    """Parse all GOV.xml files in a folder."""
    directory = Path(alerts_dir)
    results: list[dict] = []

    for xml_path in sorted(directory.glob("GOV*.xml")):
        results.append(parse_government_alert(str(xml_path)))

    return results



# Simple CLI test

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tools/government_xml_parsers.py <government_alert.xml>")
        sys.exit(1)

    parsed = parse_government_alert(sys.argv[1])
    print(json.dumps(parsed, indent=2, ensure_ascii=False))