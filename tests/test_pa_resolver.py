"""Practice-area resolution reads its alert ID -> PA map from the GDS file."""

from __future__ import annotations

import logging

from tests.conftest import gds_entry
from tools import pa_resolver


def _gds(write_json):
    return write_json("gds.json", {"entries": [
        gds_entry(alert_id="0BBB-2222-CCCC-3333-00000-00", practice_area="FINANCIALSERVICES"),
        gds_entry(alert_id="0DDD-4444-EEEE-5555-00000-00", practice_area="DISPUTERESOLUTION",
                  evaluate=False),
    ]})


def test_gov_pa_env_var_wins(monkeypatch, write_json):
    monkeypatch.setenv("GDS_PATH", str(_gds(write_json)))
    monkeypatch.setenv("GOV_PA", "disputeresolution")
    assert pa_resolver.resolve_pa("0BBB-2222-CCCC-3333-00000-00") == ("DISPUTERESOLUTION", "explicit")


def test_lookup_uses_gds_file_including_routing_only_entries(monkeypatch, write_json):
    monkeypatch.setenv("GDS_PATH", str(_gds(write_json)))
    assert pa_resolver.resolve_pa(" 0BBB-2222-CCCC-3333-00000-00 ") == ("FINANCIALSERVICES", "gds")
    assert pa_resolver.resolve_pa("0DDD-4444-EEEE-5555-00000-00") == ("DISPUTERESOLUTION", "gds")


def test_unknown_alert_falls_back_to_default(monkeypatch, write_json):
    monkeypatch.setenv("GDS_PATH", str(_gds(write_json)))
    assert pa_resolver.resolve_pa("0ZZZ-9999-ZZZZ-9999-00000-00") == ("BANKINGANDFINANCE", "default")
    assert pa_resolver.resolve_pa(None) == ("BANKINGANDFINANCE", "default")


def test_no_gds_at_default_location_is_silent(caplog):
    with caplog.at_level(logging.WARNING, logger="tools.pa_resolver"):
        assert pa_resolver.resolve_pa("0BBB-2222-CCCC-3333-00000-00") == ("BANKINGANDFINANCE", "default")
    assert not caplog.records


def test_explicit_missing_gds_warns_and_falls_back(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("GDS_PATH", str(tmp_path / "missing.json"))
    with caplog.at_level(logging.WARNING, logger="tools.pa_resolver"):
        assert pa_resolver.resolve_pa("0BBB-2222-CCCC-3333-00000-00") == ("BANKINGANDFINANCE", "default")
    assert "PA lookup skipped" in caplog.text


def test_invalid_gds_warns_and_falls_back(monkeypatch, write_json, caplog):
    monkeypatch.setenv("GDS_PATH", str(write_json("gds.json", {"entries": "oops"})))
    with caplog.at_level(logging.WARNING, logger="tools.pa_resolver"):
        assert pa_resolver.resolve_pa("0BBB-2222-CCCC-3333-00000-00")[1] == "default"
    assert "invalid" in caplog.text
