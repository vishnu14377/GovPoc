"""
tools/document_fetcher.py -- External Document Fetcher for Government Alerts
============================================================================
Fetches source documents linked from Government news alerts.

Supports:
    - Direct PDF links
    - HTML landing pages
    - Word documents
    - Shortlinks
    - Known blocked domains
    - Known login-required domains

Required libraries:
    requests
    beautifulsoup4
    pdfplumber
    python-docx
"""

from __future__ import annotations

import io
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass
from urllib.parse import urljoin, urlparse

import pdfplumber
import requests
from bs4 import BeautifulSoup
from docx import Document


logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)


MAX_TEXT_CHARS = 50_000
REQUEST_TIMEOUT = 30
MAX_RETRIES = 2
RETRY_DELAY_SECONDS = 2
MAX_PDF_LINKS_ON_PAGE = 10

BLOCKED_DOMAINS = frozenset({
    "bbc.co.uk",
    "bbc.com",
    "www.bbc.co.uk",
    "www.bbc.com",
    "ft.com",
    "www.ft.com",
})

LOGIN_REQUIRED_DOMAINS = frozenset({
    "islaemea.org",
    "www.islaemea.org",
})

SHORTLINK_DOMAINS = frozenset({
    "tinyurl.com",
    "www.tinyurl.com",
    "bit.ly",
    "www.bit.ly",
})

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "application/pdf,application/msword,"
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document,"
        "*/*;q=0.8"
    ),
    "Accept-Language": "en-GB,en;q=0.9,en-US;q=0.8",
    "Connection": "keep-alive",
}


@dataclass
class FetchResult:
    url: str
    success: bool
    text: str
    doc_type: str
    final_url: str | None
    pdf_url: str | None
    char_count: int
    page_count: int | None
    error: str | None
    blocked: bool
    login_required: bool
    too_many_links: bool



# Helpers

def _clean_spaces(text: str) -> str:
    return " ".join((text or "").split()).strip()


def _clip_text(text: str) -> str:
    return (text or "")[:MAX_TEXT_CHARS]


def _domain(url: str) -> str:
    return urlparse(url or "").netloc.lower().strip()


def _make_result(
    url: str,
    success: bool = False,
    text: str = "",
    doc_type: str = "unknown",
    final_url: str | None = None,
    pdf_url: str | None = None,
    page_count: int | None = None,
    error: str | None = None,
    blocked: bool = False,
    login_required: bool = False,
    too_many_links: bool = False,
) -> FetchResult:
    text = _clip_text(text)
    return FetchResult(
        url=url,
        success=success,
        text=text,
        doc_type=doc_type,
        final_url=final_url,
        pdf_url=pdf_url,
        char_count=len(text),
        page_count=page_count,
        error=error,
        blocked=blocked,
        login_required=login_required,
        too_many_links=too_many_links,
    )


def classify_url(url: str) -> str:
    """Classify URL as pdf / word / html / shortlink / unknown."""
    if not url:
        return "unknown"

    parsed = urlparse(url)
    netloc = parsed.netloc.lower()
    path = parsed.path.lower()

    if netloc in SHORTLINK_DOMAINS:
        return "shortlink"

    if path.endswith(".pdf") or "/pdf" in path:
        return "pdf"

    if path.endswith(".docx") or path.endswith(".doc"):
        return "word"

    if parsed.scheme in ("http", "https") and netloc:
        return "html"

    return "unknown"


def _is_blocked_domain(url: str) -> bool:
    return _domain(url) in BLOCKED_DOMAINS


def _is_login_required_domain(url: str) -> bool:
    return _domain(url) in LOGIN_REQUIRED_DOMAINS


def _looks_like_pdf(response: requests.Response, url: str) -> bool:
    content_type = response.headers.get("content-type", "").lower()
    final_path = urlparse(response.url or "").path.lower()
    source_path = urlparse(url or "").path.lower()

    return (
        "application/pdf" in content_type
        or final_path.endswith(".pdf")
        or source_path.endswith(".pdf")
    )


def _looks_like_word(response: requests.Response, url: str) -> bool:
    content_type = response.headers.get("content-type", "").lower()
    final_path = urlparse(response.url or "").path.lower()
    source_path = urlparse(url or "").path.lower()

    return (
        "application/msword" in content_type
        or "application/vnd.openxmlformats-officedocument.wordprocessingml.document" in content_type
        or final_path.endswith(".doc")
        or final_path.endswith(".docx")
        or source_path.endswith(".doc")
        or source_path.endswith(".docx")
    )


def _request_get(url: str) -> requests.Response:
    last_error: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return requests.get(
                url,
                headers=REQUEST_HEADERS,
                timeout=REQUEST_TIMEOUT,
                allow_redirects=True,
            )
        except requests.Timeout as exc:
            last_error = exc
            logger.warning(
                "step=doc_fetch url=%s doc_type=%s status=timeout attempt=%s",
                url,
                classify_url(url),
                attempt,
            )
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS)
        except Exception as exc:
            last_error = exc
            break

    raise RuntimeError(str(last_error) if last_error else "request failed")


# Text extraction

def _extract_pdf_text(content: bytes) -> tuple[str, int | None]:
    parts: list[str] = []
    page_count: int | None = None

    with pdfplumber.open(io.BytesIO(content)) as pdf:
        page_count = len(pdf.pages)
        for page in pdf.pages:
            text = page.extract_text() or ""
            if text.strip():
                parts.append(text.strip())

    return _clip_text(_clean_spaces(" ".join(parts))), page_count


def _extract_word_text(content: bytes) -> str:
    document = Document(io.BytesIO(content))
    parts: list[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            parts.append(text)

    for table in document.tables:
        for row in table.rows:
            cells = [_clean_spaces(cell.text) for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    return _clip_text(_clean_spaces(" ".join(parts)))


def _extract_html_text(html: str) -> str:
    soup = BeautifulSoup(html or "", "html.parser")

    for tag in soup([
        "script",
        "style",
        "noscript",
        "nav",
        "footer",
        "header",
        "aside",
        "form",
        "svg",
    ]):
        tag.decompose()

    main = soup.find("main") or soup.find("article") or soup.find("body") or soup

    parts: list[str] = []
    for elem in main.find_all(["h1", "h2", "h3", "p", "li"], recursive=True):
        text = _clean_spaces(elem.get_text(" ", strip=True))
        if text:
            parts.append(text)

    if not parts:
        parts.append(_clean_spaces(main.get_text(" ", strip=True)))

    return _clip_text(_clean_spaces(" ".join(parts)))


def _find_pdf_links(html: str, base_url: str) -> list[str]:
    soup = BeautifulSoup(html or "", "html.parser")
    links: list[str] = []

    for anchor in soup.find_all("a", href=True):
        href = anchor.get("href", "").strip()
        label = _clean_spaces(anchor.get_text(" ", strip=True)).lower()
        full_url = urljoin(base_url, href)

        href_lower = href.lower()
        full_lower = full_url.lower()

        if (
            href_lower.endswith(".pdf")
            or ".pdf" in href_lower
            or full_lower.endswith(".pdf")
            or ".pdf" in full_lower
            or "pdf" in label
        ):
            if full_url not in links:
                links.append(full_url)

    return links



# Fetchers


def _fetch_pdf(url: str, doc_type: str = "pdf") -> FetchResult:
    response = _request_get(url)

    if response.status_code >= 400:
        return _make_result(
            url=url,
            doc_type=doc_type,
            final_url=response.url,
            error=f"HTTP {response.status_code}",
        )

    text, page_count = _extract_pdf_text(response.content)

    return _make_result(
        url=url,
        success=bool(text),
        text=text,
        doc_type="pdf",
        final_url=response.url,
        page_count=page_count,
        error=None if text else "no text extracted from PDF",
    )


def _fetch_word(url: str, doc_type: str = "word") -> FetchResult:
    response = _request_get(url)

    if response.status_code >= 400:
        return _make_result(
            url=url,
            doc_type=doc_type,
            final_url=response.url,
            error=f"HTTP {response.status_code}",
        )

    text = _extract_word_text(response.content)

    return _make_result(
        url=url,
        success=bool(text),
        text=text,
        doc_type="word",
        final_url=response.url,
        error=None if text else "no text extracted from Word document",
    )


def _fetch_html(url: str, doc_type: str = "html") -> FetchResult:
    response = _request_get(url)

    if response.status_code >= 400:
        return _make_result(
            url=url,
            doc_type=doc_type,
            final_url=response.url,
            error=f"HTTP {response.status_code}",
        )

    final_url = response.url

    if _looks_like_pdf(response, url):
        text, page_count = _extract_pdf_text(response.content)
        return _make_result(
            url=url,
            success=bool(text),
            text=text,
            doc_type="pdf",
            final_url=final_url,
            pdf_url=final_url,
            page_count=page_count,
            error=None if text else "no text extracted from redirected PDF",
        )

    if _looks_like_word(response, url):
        text = _extract_word_text(response.content)
        return _make_result(
            url=url,
            success=bool(text),
            text=text,
            doc_type="word",
            final_url=final_url,
            error=None if text else "no text extracted from redirected Word document",
        )

    html = response.text or ""
    pdf_links = _find_pdf_links(html, final_url)

    if len(pdf_links) > MAX_PDF_LINKS_ON_PAGE:
        html_text = _extract_html_text(html)
        return _make_result(
            url=url,
            success=bool(html_text),
            text=html_text,
            doc_type="html",
            final_url=final_url,
            error=f"too many PDF links found on landing page: {len(pdf_links)}",
            too_many_links=True,
        )

    if pdf_links:
        pdf_url = pdf_links[0]

        logger.info(
            "step=doc_fetch url=%s doc_type=%s status=pdf_found pdf_url=%s",
            url,
            doc_type,
            pdf_url,
        )

        pdf_result = _fetch_pdf(pdf_url, doc_type="pdf")

        return _make_result(
            url=url,
            success=pdf_result.success,
            text=pdf_result.text,
            doc_type="html",
            final_url=final_url,
            pdf_url=pdf_url,
            page_count=pdf_result.page_count,
            error=pdf_result.error,
            blocked=pdf_result.blocked,
            login_required=pdf_result.login_required,
        )

    text = _extract_html_text(html)

    return _make_result(
        url=url,
        success=bool(text),
        text=text,
        doc_type="html",
        final_url=final_url,
        error=None if text else "no text extracted from HTML page",
    )


def fetch_document(url: str) -> FetchResult:
    """Fetch one external source document and extract text."""
    doc_type = classify_url(url)

    logger.info(
        "step=doc_fetch url=%s doc_type=%s status=start",
        url,
        doc_type,
    )

    try:
        if not url:
            return _make_result(
                url=url,
                doc_type="unknown",
                error="missing URL",
            )

        if _is_blocked_domain(url):
            logger.info(
                "step=doc_fetch url=%s doc_type=%s status=blocked",
                url,
                doc_type,
            )
            return _make_result(
                url=url,
                doc_type=doc_type,
                error="blocked domain",
                blocked=True,
            )

        if _is_login_required_domain(url):
            logger.info(
                "step=doc_fetch url=%s doc_type=%s status=login_required",
                url,
                doc_type,
            )
            return _make_result(
                url=url,
                doc_type=doc_type,
                error="login required domain",
                login_required=True,
            )

        if doc_type == "pdf":
            result = _fetch_pdf(url, doc_type=doc_type)
        elif doc_type == "word":
            result = _fetch_word(url, doc_type=doc_type)
        elif doc_type in ("html", "shortlink"):
            result = _fetch_html(url, doc_type=doc_type)
        else:
            result = _fetch_html(url, doc_type=doc_type)

        logger.info(
            "step=doc_fetch url=%s doc_type=%s status=done success=%s chars=%s final_url=%s",
            url,
            doc_type,
            result.success,
            result.char_count,
            result.final_url,
        )

        return result

    except Exception as exc:
        logger.error(
            "step=doc_fetch url=%s doc_type=%s status=error error=%s",
            url,
            doc_type,
            str(exc),
        )
        return _make_result(
            url=url,
            doc_type=doc_type,
            error=str(exc),
        )


def fetch_documents(urls: list[str]) -> list[FetchResult]:
    """Fetch multiple URLs one by one, preserving order."""
    results: list[FetchResult] = []

    for url in urls:
        results.append(fetch_document(url))

    summary = summarise_fetch_results(results)

    logger.info(
        "step=doc_fetch url=%s doc_type=%s status=batch_summary total=%s succeeded=%s blocked=%s login_required=%s failed=%s",
        "batch",
        "batch",
        summary["total"],
        summary["accessible"],
        summary["blocked"],
        summary["login_required"],
        summary["failed"],
    )

    return results


def summarise_fetch_results(results: list[FetchResult]) -> dict:
    """Summarise fetch outcomes for reporting."""
    accessible = [result for result in results if result.success]
    blocked = [result for result in results if result.blocked]
    login_required = [result for result in results if result.login_required]
    failed = [
        result for result in results
        if not result.success and not result.blocked and not result.login_required
    ]

    return {
        "total": len(results),
        "accessible": len(accessible),
        "blocked": len(blocked),
        "login_required": len(login_required),
        "failed": len(failed),
        "accessible_urls": [result.url for result in accessible],
        "blocked_urls": [result.url for result in blocked],
        "login_required_urls": [result.url for result in login_required],
        "failed_urls": [result.url for result in failed],
        "total_chars": sum(result.char_count for result in results),
    }


# ---------------------------------------------------------------------------
# Simple CLI test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tools/document_fetcher.py <url1> [url2 ...]")
        sys.exit(1)

    fetched = fetch_documents(sys.argv[1:])
    print(json.dumps([asdict(result) for result in fetched], indent=2, ensure_ascii=False))