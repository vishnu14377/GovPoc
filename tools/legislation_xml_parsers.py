"""
tools/legislation_xml_parsers.py -- XML Parser for Legislation News Alerts
==========================================================================
"""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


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


# ===========================================================================
# LEGISLATION ALERT PARSER
# ===========================================================================

_BODY_TAGS = frozenset({
    "bodytext", "body", "newstext", "content",
    "description", "fulltext", "documentbody",
})

_TITLE_TAGS = frozenset({
    "title", "heading", "h1", "alerttitle", "newstitle",
    "document-title", "newsheadline", "headline",
})

_OFFICIAL_TITLE_TAGS = frozenset({
    "officialtitle", "official-title", "legislationtitle",
    "legislation-title", "instrumenttitle", "instrument-title",
    "acttitle", "act-title", "regulationtitle", "regulation-title",
})

_COMMENCEMENT_TAGS = frozenset({
    "commencementdate", "commencement-date",
    "comingintoforcedate", "coming-into-force-date",
    "inforcedate", "in-force-date",
    "effectivedate", "effective-date",
    "enactdate",
})

_BAD_PRACTICE_VALUES = frozenset({
    "news", "legal news", "legislation", "legislation news",
    "alert", "alerts", "document", "documents", "digestdoc",
    "legal update", "functional-parameters",
})


def _append_unique(values: list[str], value: str) -> None:
    value = _clean_spaces(value)
    if value and value not in values:
        values.append(value)


def _clean_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _first_text_by_tags(root, tags: frozenset[str]) -> str:
    for elem in root.iter():
        if local_name(elem.tag).lower() in tags:
            text = elem_text_recursive(elem).strip()
            if text:
                return _clean_spaces(text)
    return ""


def _clean_domain_value(value: str) -> str:
    """
    Converts domain metadata values like:
        '000000::Banking & Finance'
    into:
        'Banking & Finance'
    """
    value = _clean_spaces(value)
    if "::" in value:
        value = value.split("::", 1)[1].strip()
    return value.replace("&amp;", "&").strip()


def _normalise_practice_area(value: str) -> str:
    """
    Convert raw LN metadata/classification/topic values into useful practice areas.
    Filters noisy values like numeric IDs, News, digestdoc, docinfo-domain, etc.
    """
    raw = _clean_domain_value(value)
    lower = raw.lower()

    if not raw:
        return ""

    if lower in _BAD_PRACTICE_VALUES:
        return ""

    if raw.isdigit():
        return ""

    if re.match(r"^\d+", raw):
        return ""

    if "docinfo-domain" in lower:
        return ""

    if "news" == lower or "digestdoc" == lower:
        return ""

    if "banking" in lower or "bank" in lower:
        return "Banking and Finance"

    if "financial services" in lower:
        return "Financial Services"

    if "financial" in lower:
        return "Financial Services"

    if "finance" in lower:
        return "Banking and Finance"

    if "corporate" in lower or "company" in lower:
        return "Corporate"

    if "capital markets" in lower:
        return "Financial Services"

    if "eu law" in lower:
        return "EU Law"

    if "local government" in lower:
        return "Local Government"

    if "property" in lower:
        return "Property"

    if "public law" in lower:
        return "Public Law"

    if "restructuring" in lower or "insolvency" in lower:
        return "Restructuring and Insolvency"

    if "employment" in lower:
        return "Employment"

    if "tax" in lower:
        return "Tax"

    if "commercial" in lower:
        return "Commercial"

    return raw if len(raw) > 2 else ""


def _extract_news_lni(root) -> str:
    """Extract News LNI identifier from identifier elements."""
    for elem in root.iter():
        if local_name(elem.tag).lower() != "identifier":
            continue

        scheme = ""
        for attr, val in elem.attrib.items():
            if local_name(attr) == "identifier-scheme":
                scheme = val

        if scheme == "LNI" and elem.text and elem.text.strip():
            return elem.text.strip()

    return ""


def _extract_news_title(root) -> str:
    """Extract alert/news title from title, heading, dc:title, or metadata."""
    title = _first_text_by_tags(root, _TITLE_TAGS)
    if title:
        return title

    for elem in root.iter():
        if local_name(elem.tag).lower() == "metaitem":
            name_attr = elem.get("name", "").lower()
            if name_attr in ("title", "newstitle", "headline", "alerttitle"):
                val = elem.get("value", "").strip()
                if val:
                    return _clean_spaces(val)

    return ""


def _extract_official_title(root) -> str:
    """
    Extract official legislation title.

    UK Acts often use <legisinfo:officialtitle>.
    EU alerts often only have the useful official title in <title>, <dc:title>,
    body text, or source URLs.
    """
    title = _first_text_by_tags(root, _OFFICIAL_TITLE_TAGS)
    if title:
        return title

    news_title = _extract_news_title(root)
    if news_title:
        return news_title

    # Fallback: find a long Regulation/Directive title in paragraph/url text.
    full_text = " ".join(root.itertext())
    eu_match = re.search(
        r"\b(Regulation|Directive)\s+\(EU\)\s+\d{4}/\d+[^.]{0,300}",
        full_text,
        re.IGNORECASE,
    )
    if eu_match:
        return _clean_spaces(eu_match.group(0))

    return ""


def _extract_legislation_citation(root) -> str:
    """
    Extract legislation citation.

    Handles:
    - UK SI: SI 2025/93
    - Scottish Acts: 2023 asp 3
    - UK Acts: 2023 c. 10
    - EU Regulations/Directives: Regulation (EU) 2024/2809
    """
    patterns = [
        re.compile(r"\bS\.?I\.?\s+\d{4}/\d+\b", re.IGNORECASE),
        re.compile(r"\b\d{4}\s+asp\s+\d+\b", re.IGNORECASE),
        re.compile(r"\b\d{4}\s+anaw\s+\d+\b", re.IGNORECASE),
        re.compile(r"\b\d{4}\s+c\.?\s*\d+\b", re.IGNORECASE),
        re.compile(r"\bRegulation\s+\(EU\)\s+\d{4}/\d+\b", re.IGNORECASE),
        re.compile(r"\bDirective\s+\(EU\)\s+\d{4}/\d+\b", re.IGNORECASE),
    ]

    # Prefer explicit legislation/bill/citation elements.
    for elem in root.iter():
        lname = local_name(elem.tag).lower()
        text = elem_text_recursive(elem).strip()

        if lname in (
            "citation", "legislationcitation", "legislation-citation",
            "sicitation", "bill", "number", "docnumber",
        ):
            for pattern in patterns:
                match = pattern.search(text)
                if match:
                    return _clean_spaces(match.group(0))
            if text and len(text) < 80:
                return _clean_spaces(text)

    # Then scan title + all text.
    scan_text = " ".join([
        _extract_news_title(root),
        _extract_official_title(root),
        " ".join(t.strip() for t in root.itertext() if t.strip()),
    ])

    for pattern in patterns:
        match = pattern.search(scan_text)
        if match:
            return _clean_spaces(match.group(0))

    return ""


def _extract_commencement_date(root) -> str:
    """Extract commencement / coming-into-force date."""
    for elem in root.iter():
        lname = local_name(elem.tag).lower()
        if lname in _COMMENCEMENT_TAGS:
            normdate = elem.get("normdate", "").strip()
            if normdate:
                return normdate

            text = elem_text_recursive(elem).strip()
            if text:
                return _clean_spaces(text)

    full_text = " ".join(root.itertext())
    match = re.search(
        r"(comes? into force|come into force|coming into force)[^.]{0,160}",
        full_text,
        re.IGNORECASE,
    )
    return _clean_spaces(match.group(0)) if match else ""


def _extract_jurisdictions(root) -> list[str]:
    """Extract jurisdictions from jurisdictionAffected classifications and text."""
    jurisdictions: list[str] = []

    for elem in root.iter():
        lname = local_name(elem.tag).lower()

        if lname == "classification":
            scheme = (elem.get("classscheme") or "").lower()
            if "jurisdiction" in scheme:
                for child in elem.iter():
                    if local_name(child.tag).lower() == "classname":
                        _append_unique(jurisdictions, child.text or "")

        if lname in ("jurisdiction", "system"):
            _append_unique(jurisdictions, elem_text_recursive(elem))

    if jurisdictions:
        return jurisdictions

    full_text = " ".join(root.itertext()).lower()
    for jur in ("European Union", "England", "Wales", "Scotland", "Northern Ireland", "UK"):
        if jur.lower() in full_text:
            _append_unique(jurisdictions, jur)

    return jurisdictions


def _extract_practice_areas(root) -> list[str]:
    """
    Extract clean practice areas.

    Main reliable locations:
    - <metaitem name="docinfo-domain" value="000000::Banking & Finance">
    - <classification classscheme="docinfo:topiccodes"> #PA#BKG#, #PA#FSS#
    - <classification classscheme="lbu-subj"> classcode normval values
    """
    practice_areas: list[str] = []

    pa_code_map = {
        "#PA#BKG#": "Banking and Finance",
        "#PA#FSS#": "Financial Services",
        "#PA#COR#": "Corporate",
        "#PA#EUT#": "EU Law",
        "#PA#PUB#": "Public Law",
        "#PA#PRO#": "Property",
        "#PA#PBS#": "Public Law",
        "#PA#RNI#": "Restructuring and Insolvency",
    }

    # Method 1: docinfo-domain metadata.
    for elem in root.iter():
        if local_name(elem.tag).lower() != "metaitem":
            continue

        name_attr = elem.get("name", "").lower()
        value_attr = elem.get("value", "")

        if name_attr == "docinfo-domain":
            area = _normalise_practice_area(value_attr)
            if area:
                _append_unique(practice_areas, area)

    # Method 2: PA topic codes.
    for elem in root.iter():
        for attr_val in elem.attrib.values():
            val = attr_val.strip()
            for code, area in pa_code_map.items():
                if code in val:
                    _append_unique(practice_areas, area)

    # Method 3: lbu-subj / classcode normval values.
    for elem in root.iter():
        lname = local_name(elem.tag).lower()
        if lname not in ("classcode", "classname"):
            continue

        text = elem_text_recursive(elem)
        normval = elem.get("normval", "")
        for candidate in (text, normval):
            area = _normalise_practice_area(candidate)
            if area:
                _append_unique(practice_areas, area)

    # Method 4: title/body fallback signals.
    if not practice_areas:
        full_text = " ".join(root.itertext()).lower()
        if "banking" in full_text or "finance" in full_text:
            _append_unique(practice_areas, "Banking and Finance")
        if "financial services" in full_text or "capital markets" in full_text:
            _append_unique(practice_areas, "Financial Services")

    return practice_areas


def _extract_affected_legislation(root) -> list[str]:
    """
    Extract legislation affected/amended/revoked/repealed by the alert.

    Reliable location in samples:
    <ref:relatedrefs referencetype="Legislation Affected">...</ref:relatedrefs>
    """
    affected: list[str] = []

    for elem in root.iter():
        lname = local_name(elem.tag).lower()
        ref_type = (elem.get("referencetype") or "").lower()

        if (
            lname in ("relatedrefs", "affectedlegislation", "legislationaffected")
            and any(token in ref_type for token in ("affected", "amended", "revoked", "repealed"))
        ):
            text = elem_text_recursive(elem)
            _append_unique(affected, text)

    # Fallback: paragraph text containing amendment/repeal language.
    if not affected:
        for elem in root.iter():
            text = elem_text_recursive(elem)
            lower = text.lower()
            if any(token in lower for token in (" amended", " revoked", " repealed")):
                if re.search(r"\b(Act|Regulation|Directive|Order)\b", text):
                    _append_unique(affected, text)

    return affected


def _extract_enabling_powers(root) -> list[str]:
    """
    Extract enabling power references.

    These usually appear near 'made under', 'powers conferred by',
    'enabling powers', or similar language.
    """
    powers: list[str] = []

    for elem in root.iter():
        lname = local_name(elem.tag).lower()
        text = elem_text_recursive(elem)
        lower = text.lower()

        if lname in (
            "enablingpower", "enabling-power", "enablingpowers",
            "enabling-powers", "power", "powers",
        ):
            _append_unique(powers, text)

        if any(token in lower for token in (
            "enabling power", "enabling powers",
            "powers conferred by", "made under", "under section",
        )):
            if re.search(r"\b(Act|Regulation|Order)\b", text):
                _append_unique(powers, text)

    return powers


def _extract_summary_text(root) -> str:
    """
    Extract alert summary.

    Prefer:
    1. The first useful <abstract><bodytext> paragraph block.
    2. Section with alternatetoccaption='Summary'.
    3. Paragraph fallback.
    """
    # First abstract/bodytext block with real alert prose.
    for elem in root.iter():
        if local_name(elem.tag).lower() == "abstract":
            text = elem_text_recursive(elem).strip()
            if len(text) > 80:
                return _clean_spaces(text)

    # Explicit summary section.
    for elem in root.iter():
        if local_name(elem.tag).lower() == "section":
            caption = (elem.get("alternatetoccaption") or "").lower()
            if "summary" in caption or "analysis" in caption:
                text = elem_text_recursive(elem).strip()
                if len(text) > 80:
                    return _clean_spaces(text)

    # Paragraph fallback.
    parts: list[str] = []
    for elem in root.iter():
        if local_name(elem.tag).lower() in ("p", "para", "pgrp"):
            text = elem_text_recursive(elem).strip()
            if len(text) > 30:
                parts.append(text)

    return _clean_spaces(" ".join(parts[:3])) if parts else ""


def _extract_body_text(root) -> str:
    """Extract main body text from body containers, paragraphs, or full text."""
    for elem in root.iter():
        if local_name(elem.tag).lower() in _BODY_TAGS:
            text = elem_text_recursive(elem).strip()
            if len(text) > 80:
                return _clean_spaces(text)

    parts: list[str] = []
    for elem in root.iter():
        if local_name(elem.tag).lower() in ("p", "para", "pgrp", "paragraph"):
            text = elem_text_recursive(elem).strip()
            if len(text) > 20:
                parts.append(text)

    if parts:
        return _clean_spaces(" ".join(parts))

    full = " ".join(t.strip() for t in root.itertext() if t.strip())
    return _clean_spaces(full[:4_000]) if full else ""


def _extract_all_citations(root) -> list[str]:
    """Extract all citation references from attributes, cite elements, and text."""
    citations: list[str] = []

    patterns = [
        re.compile(r"\bS\.?I\.?\s+\d{4}/\d+\b", re.IGNORECASE),
        re.compile(r"\b\d{4}\s+asp\s+\d+\b", re.IGNORECASE),
        re.compile(r"\b\d{4}\s+anaw\s+\d+\b", re.IGNORECASE),
        re.compile(r"\b\d{4}\s+c\.?\s*\d+\b", re.IGNORECASE),
        re.compile(r"\bRegulation\s+\(EU\)\s+\d{4}/\d+\b", re.IGNORECASE),
        re.compile(r"\bDirective\s+\(EU\)\s+\d{4}/\d+\b", re.IGNORECASE),
    ]

    for elem in root.iter():
        lname = local_name(elem.tag).lower()

        for key in ("normcite", "citeref", "citation", "refid", "normval"):
            val = elem.attrib.get(key, "").strip()
            if val:
                _append_unique(citations, val)

        if lname in ("cite", "citation", "legref", "legislationref", "legislation-ref"):
            text = elem_text_recursive(elem).strip()
            _append_unique(citations, text)

    full_text = " ".join(root.itertext())
    for pattern in patterns:
        for match in pattern.findall(full_text):
            _append_unique(citations, match)

    return citations


def parse_legislation_alert(xml_path: str) -> dict:
    """Parse a legislation news alert XML."""
    xml_path = Path(xml_path)

    empty = {
        "news_lni": "",
        "news_title": "",
        "official_title": "",
        "legislation_citation": "",
        "affected_legislation": [],
        "enabling_powers": [],
        "commencement_date": "",
        "jurisdictions": [],
        "practice_areas": [],
        "summary_text": "",
        "body_text": "",
        "all_citations": [],
    }

    try:
        root = ET.parse(str(xml_path)).getroot()
    except Exception:
        return empty

    return {
        "news_lni": _extract_news_lni(root),
        "news_title": _extract_news_title(root),
        "official_title": _extract_official_title(root),
        "legislation_citation": _extract_legislation_citation(root),
        "affected_legislation": _extract_affected_legislation(root),
        "enabling_powers": _extract_enabling_powers(root),
        "commencement_date": _extract_commencement_date(root),
        "jurisdictions": _extract_jurisdictions(root),
        "practice_areas": _extract_practice_areas(root),
        "summary_text": _extract_summary_text(root),
        "body_text": _extract_body_text(root),
        "all_citations": _extract_all_citations(root),
    }


# ---------------------------------------------------------------------------
# Simple CLI test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tools/legislation_xml_parsers.py <legislation_alert.xml>")
        sys.exit(1)

    parsed = parse_legislation_alert(sys.argv[1])

    for key, value in parsed.items():
        print(f"{key}: {value}")