"""Tests for the golden data set and exclude-list loaders (tools/gds.py)."""

from __future__ import annotations

import pytest

import tools.gds as gds
from tests.conftest import gds_entry


# ---------------------------------------------------------------------------
# Example files shipped with the repo
# ---------------------------------------------------------------------------
def test_example_gds_loads_and_shows_every_field():
    entries = gds.load_gds(gds.GDS_EXAMPLE_PATH)

    assert len(entries) >= 3
    assert {e.practice_area for e in entries} == set(gds.KNOWN_PRACTICE_AREAS)
    assert any(not e.evaluate for e in entries), "example should show evaluate: false"
    first = entries[0]
    assert first.doc_id == f"{first.practice_area}_PN_{first.echo_id}"


def test_example_exclude_list_loads():
    ids = gds.load_exclude_ids(gds.EXCLUDE_EXAMPLE_PATH)
    assert ids and all(isinstance(i, str) for i in ids)


# ---------------------------------------------------------------------------
# Path resolution: CLI flag > GDS_PATH > default
# ---------------------------------------------------------------------------
def test_cli_path_beats_env_var(monkeypatch, tmp_path):
    monkeypatch.setenv("GDS_PATH", str(tmp_path / "env.json"))
    path, explicit = gds.resolve_gds_path(str(tmp_path / "cli.json"))
    assert path == tmp_path / "cli.json"
    assert explicit is True


def test_env_var_used_without_cli_flag(monkeypatch, tmp_path):
    monkeypatch.setenv("GDS_PATH", str(tmp_path / "env.json"))
    assert gds.resolve_gds_path() == (tmp_path / "env.json", True)


def test_default_path_when_nothing_configured():
    path, explicit = gds.resolve_gds_path()
    assert path == gds.DEFAULT_GDS_PATH
    assert explicit is False


def test_load_gds_reads_env_var(monkeypatch, write_json):
    path = write_json("gds.json", {"entries": [gds_entry()]})
    monkeypatch.setenv("GDS_PATH", str(path))
    assert gds.load_gds()[0].alert_id == "0AAA-1111-BBBB-2222-00000-00"


# ---------------------------------------------------------------------------
# Missing and malformed files
# ---------------------------------------------------------------------------
def test_missing_gds_raises_clear_error(tmp_path):
    missing = tmp_path / "nope.json"
    with pytest.raises(gds.GDSNotFoundError) as excinfo:
        gds.load_gds(missing)
    message = str(excinfo.value)
    assert str(missing) in message
    assert "gds.example.json" in message
    assert "--gds" in message and "GDS_PATH" in message


def test_load_gds_or_exit_prints_error_and_exits_2(tmp_path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        gds.load_gds_or_exit(str(tmp_path / "nope.json"))
    assert excinfo.value.code == 2
    assert "Golden data set (GDS) not found" in capsys.readouterr().err


def test_invalid_json_raises_format_error(tmp_path):
    path = tmp_path / "gds.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(gds.GDSFormatError, match="not valid JSON"):
        gds.load_gds(path)


@pytest.mark.parametrize("data", [[], {"rows": []}, {"entries": {}}, {"entries": []}])
def test_wrong_top_level_shape_is_rejected(write_json, data):
    with pytest.raises(gds.GDSFormatError):
        gds.load_gds(write_json("gds.json", data))


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"practice_area": "TAX"}, "practice_area 'TAX'"),
        ({"alert_id": ""}, "non-empty string 'alert_id'"),
        ({"echo_id": None}, "non-empty string 'echo_id'"),
        ({"evaluate": "no"}, "'evaluate' must be true or false"),
        ({"pg_title": 5}, "'pg_title' must be a string"),
        ({"evalute": False}, "unknown field"),
    ],
)
def test_invalid_entries_are_rejected_with_index(write_json, override, match):
    path = write_json("gds.json", {"entries": [gds_entry(), gds_entry(**override)]})
    with pytest.raises(gds.GDSFormatError, match=match) as excinfo:
        gds.load_gds(path)
    assert "entries[1]" in str(excinfo.value)


def test_same_alert_under_two_practice_areas_is_rejected(write_json):
    path = write_json("gds.json", {"entries": [
        gds_entry(),
        gds_entry(practice_area="FINANCIALSERVICES", echo_id="2000001"),
    ]})
    with pytest.raises(gds.GDSFormatError, match="two practice areas"):
        gds.load_gds(path)


# ---------------------------------------------------------------------------
# Normalisation and grouping
# ---------------------------------------------------------------------------
def test_entry_normalisation(write_json):
    path = write_json("gds.json", {
        "_comment": "ignored",
        "entries": [gds_entry(practice_area="financialservices", echo_id=2000001,
                              _note="comment keys are ignored")],
    })
    (entry,) = gds.load_gds(path)
    assert entry.practice_area == "FINANCIALSERVICES"
    assert entry.echo_id == "2000001"
    assert entry.doc_id == "FINANCIALSERVICES_PN_2000001"
    assert entry.evaluate is True


def test_titles_are_optional(write_json):
    raw = gds_entry()
    del raw["alert_title"], raw["pg_title"]
    (entry,) = gds.load_gds(write_json("gds.json", {"entries": [raw]}))
    assert entry.alert_title == "" and entry.pg_title == ""


def test_group_by_alert_keeps_order_and_skips_unevaluated(write_json):
    path = write_json("gds.json", {"entries": [
        gds_entry(echo_id="1000002", pg_title="Second"),
        gds_entry(echo_id="1000001", pg_title="First"),
        gds_entry(alert_id="0BBB-2222-CCCC-3333-00000-00", practice_area="DISPUTERESOLUTION",
                  echo_id="3000001"),
        gds_entry(alert_id="0DDD-4444-EEEE-5555-00000-00", echo_id="1000003", evaluate=False),
    ]})
    entries = gds.load_gds(path)

    grouped = gds.group_by_alert(entries)
    assert list(grouped) == ["0AAA-1111-BBBB-2222-00000-00", "0BBB-2222-CCCC-3333-00000-00"]
    first = grouped["0AAA-1111-BBBB-2222-00000-00"]
    assert first["expected_echo_ids"] == ["1000002", "1000001"]
    assert first["expected_pg_titles"] == ["Second", "First"]
    assert first["expected_doc_ids"] == [
        "BANKINGANDFINANCE_PN_1000002", "BANKINGANDFINANCE_PN_1000001",
    ]
    assert grouped["0BBB-2222-CCCC-3333-00000-00"]["practice_area"] == "DISPUTERESOLUTION"

    everything = gds.group_by_alert(entries, evaluated_only=False)
    assert "0DDD-4444-EEEE-5555-00000-00" in everything

    routing = gds.alert_practice_areas(entries)
    assert routing["0DDD-4444-EEEE-5555-00000-00"] == "BANKINGANDFINANCE"
    assert routing["0BBB-2222-CCCC-3333-00000-00"] == "DISPUTERESOLUTION"


# ---------------------------------------------------------------------------
# Exclude list
# ---------------------------------------------------------------------------
def test_exclude_list_accepts_strings_and_ints(write_json):
    path = write_json("exclude.json", {"exclude_echo_ids": ["9000001", 9000002, " 9000003 "]})
    assert gds.load_exclude_ids(path) == frozenset({"9000001", "9000002", "9000003"})


def test_exclude_list_env_var(monkeypatch, write_json):
    path = write_json("exclude.json", {"exclude_echo_ids": ["9000001"]})
    monkeypatch.setenv("PG_EXCLUDE_PATH", str(path))
    assert gds.resolve_exclude_path() == (path, True)
    assert gds.load_exclude_ids() == frozenset({"9000001"})


def test_missing_exclude_list_raises_clear_error(tmp_path):
    with pytest.raises(gds.GDSNotFoundError) as excinfo:
        gds.load_exclude_ids(tmp_path / "nope.json")
    message = str(excinfo.value)
    assert "pg_exclude.example.json" in message and "--exclude-file" in message


@pytest.mark.parametrize("data", [["9000001"], {"exclude": []}, {"exclude_echo_ids": [""]}])
def test_malformed_exclude_list_is_rejected(write_json, data):
    with pytest.raises(gds.GDSFormatError):
        gds.load_exclude_ids(write_json("exclude.json", data))
