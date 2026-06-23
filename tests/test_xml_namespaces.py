"""XML namespace URIs come from tools/xml_namespaces.py, with env overrides."""

from __future__ import annotations

import importlib

import pytest

import tools.xml_namespaces as ns
import tools.xml_parsers as xml_parsers


@pytest.fixture
def reload_ns(monkeypatch):
    touched: set[str] = set()

    def _reload(**env):
        for key, value in env.items():
            touched.add(key)
            monkeypatch.setenv(key, value)
        importlib.reload(ns)
        importlib.reload(xml_parsers)
    yield _reload
    for key in touched:
        monkeypatch.delenv(key, raising=False)
    importlib.reload(ns)
    importlib.reload(xml_parsers)


def test_parsers_use_the_config_module():
    for name in ns.__all__:
        assert getattr(xml_parsers, name) == getattr(ns, name)
        assert getattr(ns, name).startswith("http://")


def test_env_override_changes_detection(reload_ns, tmp_path):
    reload_ns(XML_NS_COURTCASE="urn:example:courtcase", XML_NS_PG_KH="urn:example:pg")
    assert xml_parsers.NS_COURTCASE == "urn:example:courtcase"

    case_xml = tmp_path / "case.xml"
    case_xml.write_text('<courtcase xmlns="urn:example:courtcase"><p>x</p></courtcase>')
    pg_xml = tmp_path / "pg.xml"
    pg_xml.write_text('<doc xmlns="urn:example:pg"><p>x</p></doc>')

    assert xml_parsers.detect_doc_type(case_xml) == "court_case"
    assert xml_parsers.detect_doc_type(pg_xml) == "pg_doc"


def test_default_namespace_detection(tmp_path):
    case_xml = tmp_path / "case.xml"
    case_xml.write_text(f'<courtcase xmlns="{ns.NS_COURTCASE}"/>')
    assert xml_parsers.detect_doc_type(case_xml) == "court_case"


def test_blank_override_keeps_default(reload_ns):
    default = ns.NS_JURISINFO
    reload_ns(XML_NS_JURISINFO="   ")
    assert ns.NS_JURISINFO == default
