"""Shared fixtures: isolate every test from the developer's .env and data/."""

from __future__ import annotations

import json
from pathlib import Path

import dotenv
import pytest

# Tests must not read a developer's .env: modules that call load_dotenv() at
# import time get this no-op instead.
dotenv.load_dotenv = lambda *args, **kwargs: False

REPO_ROOT = Path(__file__).resolve().parent.parent

# Environment variables that change behaviour under test. Each test starts
# with all of them unset so a local .env or shell export cannot leak in.
_ISOLATED_ENV = (
    "GDS_PATH",
    "PG_EXCLUDE_PATH",
    "GOV_PA",
    "GOV_RETRIEVAL_ONLY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_EMBED_MODEL",
    "EMBED_EXTRA_HEADERS",
    "XML_NS_METADATA",
    "XML_NS_JURISINFO",
    "XML_NS_COURTCASE",
    "XML_NS_PG_PRECEDENT",
    "XML_NS_PG_KH",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    for name in _ISOLATED_ENV:
        monkeypatch.delenv(name, raising=False)
    # Point the default GDS / exclude locations at an empty temp folder so a
    # real data/gds.json in the working copy never affects a test.
    import tools.gds as gds
    monkeypatch.setattr(gds, "DEFAULT_GDS_PATH", tmp_path / "default-gds.json")
    monkeypatch.setattr(gds, "DEFAULT_EXCLUDE_PATH", tmp_path / "default-exclude.json")
    import tools.pa_resolver as pa_resolver
    pa_resolver.clear_cache()
    yield
    pa_resolver.clear_cache()


@pytest.fixture
def write_json(tmp_path):
    """Write a JSON document to a temp file and return its path."""
    def _write(name: str, data) -> Path:
        path = tmp_path / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path
    return _write


def gds_entry(**overrides) -> dict:
    entry = {
        "practice_area": "BANKINGANDFINANCE",
        "alert_id": "0AAA-1111-BBBB-2222-00000-00",
        "alert_title": "Example alert",
        "pg_title": "Example practice note",
        "echo_id": "1000001",
    }
    entry.update(overrides)
    return entry
