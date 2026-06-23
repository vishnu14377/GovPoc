"""
tools/embeddings.py -- OpenAI-compatible embeddings client
==========================================================
Single embedding backend (default model: text-embedding-3-large). Uses the
**synchronous** ``OpenAI`` client (NOT ``AsyncOpenAI``) because the
pipeline's encode calls are synchronous.

    *** DO NOT CHANGE ``OpenAI`` TO ``AsyncOpenAI`` IN THIS FILE. ***
    *** DO NOT MAKE ``_get_client`` ``async def``.                ***
The agents call ``encode_*`` directly without ``await``; an async client
would yield a coroutine that's never awaited, producing:
    AttributeError: 'coroutine' object has no attribute 'embeddings'

Works against the public OpenAI API or any OpenAI-compatible endpoint (for
example an API gateway or proxy). The base URL is used exactly as given;
nothing is appended to it.

Env vars:
    OPENAI_API_KEY              API key (required).
    OPENAI_BASE_URL             Optional OpenAI-compatible base URL, used as-is.
                                Default: https://api.openai.com/v1
    OPENAI_EMBED_MODEL          Default: text-embedding-3-large
    OPENAI_EMBED_DIM            Default: 3072
    EMBED_EXTRA_HEADERS         Optional JSON object of extra HTTP headers sent
                                with every embeddings request, for gateways that
                                need e.g. a routing header. No default.
    OPENAI_EMBED_MAX_CHARS      Default: 30000 (clip per input, ~7.5k tokens)
    OPENAI_EMBED_BATCH          Default: 64    (inputs per HTTP call)
    OPENAI_EMBED_TIMEOUT        Default: 600   (HTTP timeout in seconds)

Public API:
    EMBED_MODEL_NAME, EMBED_DIM, QDRANT_PATH, get_qdrant,
    encode_texts, encode_single,
    encode_texts_as_query, encode_single_as_query,
    encode_long_text_as_query
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Optional

import numpy as np
from qdrant_client import QdrantClient

EMBEDDING_PROVIDER = "openai"
DEFAULT_EMBED_MODEL = "text-embedding-3-large"
EMBED_MODEL_NAME = os.getenv("OPENAI_EMBED_MODEL", DEFAULT_EMBED_MODEL)
EMBED_DIM = int(os.getenv("OPENAI_EMBED_DIM", "3072"))

QDRANT_PATH = os.getenv("QDRANT_PATH", "data/qdrant_openai")

_MAX_INPUT_CHARS = int(os.getenv("OPENAI_EMBED_MAX_CHARS", "30000"))
_BATCH_SIZE = int(os.getenv("OPENAI_EMBED_BATCH", "64"))
_TIMEOUT = int(os.getenv("OPENAI_EMBED_TIMEOUT", "600"))

_client = None
_qdrant: Optional[QdrantClient] = None

# Guards lazy creation of the single embedded-Qdrant client so that two
# threads starting near-simultaneously can't BOTH try to open the same
# data folder (embedded Qdrant allows only one client instance per folder).

_qdrant_lock = threading.Lock()



DEFAULT_BASE_URL = "https://api.openai.com/v1"


def _base_url() -> str:
    """Return OPENAI_BASE_URL (trailing slash removed), or the public API URL.

    The default is passed explicitly because the SDK would otherwise read an
    empty OPENAI_BASE_URL from the environment and use "" as the base URL.
    """
    base = (os.getenv("OPENAI_BASE_URL", "") or "").strip().rstrip("/")
    return base or DEFAULT_BASE_URL


def _extra_headers() -> dict[str, str]:
    """Parse EMBED_EXTRA_HEADERS (a JSON object) into a header dict.

    Returns {} when the variable is unset or empty. Raises RuntimeError on
    malformed input. The error message never echoes the value, because
    headers can carry credentials.
    """
    raw = (os.getenv("EMBED_EXTRA_HEADERS", "") or "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "EMBED_EXTRA_HEADERS must be a JSON object, e.g. "
            '{"x-example-header": "value"} (JSON parse error at '
            f"position {exc.pos})."
        ) from None
    if not isinstance(parsed, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in parsed.items()
    ):
        raise RuntimeError(
            "EMBED_EXTRA_HEADERS must be a JSON object whose keys and values "
            "are all strings."
        )
    return parsed


def _get_client():
    """Sync OpenAI client for the configured OpenAI-compatible endpoint.

    Defined as ``def`` (NOT ``async def``).  See module docstring.
    """
    global _client
    if _client is None:
        from openai import OpenAI  # sync client -- NOT AsyncOpenAI
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set.  Embeddings require an API key "
                "for the OpenAI-compatible endpoint."
            )
        _client = OpenAI(
            base_url=_base_url(),
            api_key=api_key,
            timeout=_TIMEOUT,
            max_retries=0,
        )
    return _client


def get_qdrant(path: Optional[str] = None) -> QdrantClient:
    global _qdrant
    if _qdrant is None:
        with _qdrant_lock:
            if _qdrant is None:
                qdrant_path = path or QDRANT_PATH
                Path(qdrant_path).mkdir(parents=True, exist_ok=True)
                _qdrant = QdrantClient(path=qdrant_path)
    return _qdrant


def _truncate(t: str) -> str:
    return (t or "")[:_MAX_INPUT_CHARS]


def _embed_batch(texts: list[str]) -> np.ndarray:
    """Call the embeddings endpoint in batches; return (N, EMBED_DIM)."""
    if not texts:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)

    client = _get_client()
    headers = _extra_headers()
    extra: dict = {"extra_headers": headers} if headers else {}
    out: list[list[float]] = []

    for i in range(0, len(texts), _BATCH_SIZE):
        batch = [_truncate(t) for t in texts[i: i + _BATCH_SIZE]]
        # with_raw_response keeps the HTTP response available for debugging;
        # .parse() returns the typed CreateEmbeddingResponse.
        raw = client.with_raw_response.embeddings.create(
            model=EMBED_MODEL_NAME,
            input=batch,
            dimensions=EMBED_DIM,
            **extra,
        )
        resp = raw.parse()
        out.extend(d.embedding for d in resp.data)

    return np.asarray(out, dtype=np.float32)


# ---------------------------------------------------------------------------
# Document encoding (used at ingest for PG chunks / case docs).
# OpenAI text-embedding-3-large does not distinguish query / document, so
# encode_texts and encode_texts_as_query share an implementation.
# ---------------------------------------------------------------------------
def encode_texts(texts: list[str], batch_size: int = 64) -> np.ndarray:
    return _embed_batch(texts)


def encode_single(text: str) -> list[float]:
    return _embed_batch([text])[0].tolist()


def encode_texts_as_query(texts: list[str], batch_size: int = 64) -> np.ndarray:
    return _embed_batch(texts)


def encode_single_as_query(text: str) -> list[float]:
    return _embed_batch([text])[0].tolist()


def encode_long_text_as_query(
    text: str,
    window_chars: int = 8_000,
    overlap_chars: int = 1_000,
    max_windows: int = 12,
) -> list[float]:
    """
    Encode a long document as a single pooled vector.

    Splits into overlapping windows, embeds each, L2-normalises, mean-pools,
    then L2-normalises again so cosine search behaves well.
    """
    text = text or ""
    if not text:
        return [0.0] * EMBED_DIM

    if len(text) <= window_chars:
        return encode_single_as_query(text)

    stride = max(window_chars - overlap_chars, 1)
    windows: list[str] = []
    i = 0
    while i < len(text) and len(windows) < max_windows:
        windows.append(text[i: i + window_chars])
        i += stride

    vecs = encode_texts_as_query(windows)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    normed = vecs / norms
    pooled = normed.mean(axis=0)
    pooled_norm = np.linalg.norm(pooled)
    if pooled_norm == 0:
        return pooled.tolist()
    return (pooled / pooled_norm).tolist()


def get_embed_model():
    """Back-compat alias; returns the underlying OpenAI sync client."""
    return _get_client()


__all__ = [
    "EMBEDDING_PROVIDER",
    "EMBED_MODEL_NAME",
    "EMBED_DIM",
    "QDRANT_PATH",
    "get_qdrant",
    "get_embed_model",
    "encode_texts",
    "encode_single",
    "encode_texts_as_query",
    "encode_single_as_query",
    "encode_long_text_as_query",
]
