"""Embeddings client configuration: model, base URL and optional extra headers.

No test reaches a real API. One test runs the real OpenAI SDK against a local
HTTP stub on 127.0.0.1 to check what actually goes over the wire.
"""

from __future__ import annotations

import base64
import importlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

import tools.embeddings

STUB_PORTS = range(18180, 18185)


@pytest.fixture
def emb(monkeypatch):
    """A freshly imported tools.embeddings that reflects the test's env."""
    touched: set[str] = set()

    def _load(**env):
        for key, value in env.items():
            touched.add(key)
            monkeypatch.setenv(key, value)
        return importlib.reload(tools.embeddings)
    yield _load
    for key in touched:
        monkeypatch.delenv(key, raising=False)
    importlib.reload(tools.embeddings)


def test_default_model_is_public_model_name(emb):
    module = emb()
    assert module.EMBED_MODEL_NAME == "text-embedding-3-large"
    assert module.EMBED_DIM == 3072


def test_model_can_be_overridden(emb):
    assert emb(OPENAI_EMBED_MODEL="my-deployment").EMBED_MODEL_NAME == "my-deployment"


def test_base_url_defaults_to_public_api(emb):
    assert emb()._base_url() == "https://api.openai.com/v1"


def test_base_url_is_used_as_is(emb):
    module = emb(OPENAI_BASE_URL="https://gateway.example.com/openai/v1/")
    assert module._base_url() == "https://gateway.example.com/openai/v1"


def test_empty_base_url_falls_back_to_default(emb):
    assert emb(OPENAI_BASE_URL="  ")._base_url() == "https://api.openai.com/v1"


def test_client_uses_configured_base_url(emb):
    module = emb(OPENAI_API_KEY="test-key", OPENAI_BASE_URL="https://gateway.example.com/v1")
    client = module._get_client()
    assert str(client.base_url).rstrip("/") == "https://gateway.example.com/v1"


def test_client_requires_api_key(emb):
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY is not set"):
        emb()._get_client()


def test_no_extra_headers_by_default(emb):
    assert emb()._extra_headers() == {}


def test_extra_headers_parsed_from_json(emb):
    module = emb(EMBED_EXTRA_HEADERS='{"x-example-route": "abc", "x-trace": "1"}')
    assert module._extra_headers() == {"x-example-route": "abc", "x-trace": "1"}


@pytest.mark.parametrize(
    "raw",
    ['{"x-example-route": SECRET-VALUE', '["SECRET-VALUE"]', '{"x-example-route": 123}'],
)
def test_bad_extra_headers_fail_without_echoing_values(emb, raw):
    module = emb(EMBED_EXTRA_HEADERS=raw)
    with pytest.raises(RuntimeError, match="EMBED_EXTRA_HEADERS") as excinfo:
        module._extra_headers()
    assert "SECRET-VALUE" not in str(excinfo.value)
    assert "123" not in str(excinfo.value)


class _FakeClient:
    """Records embeddings.create calls made through with_raw_response."""

    def __init__(self, dim):
        self.calls = []
        self.dim = dim
        self.with_raw_response = self
        self.embeddings = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        data = [type("D", (), {"embedding": [float(i)] * self.dim})() for i in range(len(kwargs["input"]))]
        response = type("R", (), {"data": data})()
        return type("Raw", (), {"parse": lambda _self: response})()


def test_embed_batch_sends_headers_only_when_configured(emb, monkeypatch):
    module = emb(OPENAI_EMBED_DIM="4")
    fake = _FakeClient(4)
    monkeypatch.setattr(module, "_get_client", lambda: fake)
    monkeypatch.setattr(module, "_BATCH_SIZE", 2)

    vectors = module.encode_texts(["a", "b", "c"])

    assert vectors.shape == (3, 4)
    assert [len(c["input"]) for c in fake.calls] == [2, 1]
    assert all("extra_headers" not in c for c in fake.calls)
    assert all(c["model"] == "text-embedding-3-large" and c["dimensions"] == 4 for c in fake.calls)

    monkeypatch.setenv("EMBED_EXTRA_HEADERS", '{"x-example-route": "abc"}')
    module.encode_single("d")
    assert fake.calls[-1]["extra_headers"] == {"x-example-route": "abc"}


# ---------------------------------------------------------------------------
# Real SDK against a local stub
# ---------------------------------------------------------------------------
class _StubHandler(BaseHTTPRequestHandler):
    requests: list = []

    def do_POST(self):  # noqa: N802 (http.server API)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
        dim = body.get("dimensions") or 4
        items = []
        for index, _ in enumerate(body["input"]):
            vec = np.full(dim, index + 1, dtype="<f4")
            if body.get("encoding_format") == "base64":
                embedding = base64.b64encode(vec.tobytes()).decode()
            else:
                embedding = vec.tolist()
            items.append({"object": "embedding", "index": index, "embedding": embedding})
        payload = json.dumps({
            "object": "list", "data": items, "model": body["model"],
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture
def stub_server():
    server = None
    for port in STUB_PORTS:
        try:
            server = HTTPServer(("127.0.0.1", port), _StubHandler)
            break
        except OSError:
            continue
    if server is None:
        pytest.skip("no free port in 18180-18184 for the local stub")
    _StubHandler.requests = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_real_sdk_hits_base_url_as_is_with_extra_headers(emb, monkeypatch, stub_server):
    for proxy in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(proxy, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    module = emb(
        OPENAI_API_KEY="test-key",
        OPENAI_BASE_URL=f"{stub_server}/v1",
        OPENAI_EMBED_DIM="4",
        EMBED_EXTRA_HEADERS='{"x-example-route": "abc"}',
    )

    vector = module.encode_single_as_query("hello")

    assert vector == [1.0, 1.0, 1.0, 1.0]
    (request,) = _StubHandler.requests
    assert request["path"] == "/v1/embeddings"
    headers = {k.lower(): v for k, v in request["headers"].items()}
    assert headers["x-example-route"] == "abc"
    assert headers["authorization"] == "Bearer test-key"
    assert request["body"]["model"] == "text-embedding-3-large"
    assert request["body"]["dimensions"] == 4

