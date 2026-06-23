"""
tools/gds.py -- Golden data set (GDS) and corpus exclude-list loaders
=====================================================================
The GDS lists, for each evaluation alert, the PG documents an editor marked
as needing an update. It is user-supplied data and is not part of this
repository: copy ``data/gds.example.json`` to ``data/gds.json`` (gitignored)
and fill it in, or point the ``GDS_PATH`` environment variable or a script's
``--gds`` flag at your own file.

GDS file format (JSON)::

    {
      "entries": [
        {
          "practice_area": "BANKINGANDFINANCE",
          "alert_id": "<alert document ID, as written in the alert XML>",
          "alert_title": "<alert headline>",
          "pg_title": "<title of the expected PG document>",
          "echo_id": "<number of the expected PG document>",
          "evaluate": true
        }
      ]
    }

* One entry per (alert, expected PG document) pair. An alert with three
  expected documents has three entries.
* The expected doc_id is ``<practice_area>_PN_<echo_id>``, the same ID
  scheme load_pg_corpus.py writes into the index.
* ``evaluate`` is optional (default true). ``false`` keeps the alert in the
  practice-area routing map (tools/pa_resolver.py) but leaves it out of every
  score.
* ``alert_title`` and ``pg_title`` are optional display fields.
* Keys starting with ``_`` are treated as comments and ignored.

Exclude-list file format (JSON), used by load_pg_corpus.py::

    {"exclude_echo_ids": ["<PG document number>", "..."]}

It names PG documents to skip when loading a corpus folder, for example
precedents and checklists when only practice notes should be indexed.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

KNOWN_PRACTICE_AREAS = ("BANKINGANDFINANCE", "FINANCIALSERVICES", "DISPUTERESOLUTION")

REPO_ROOT = Path(__file__).resolve().parent.parent

GDS_ENV_VAR = "GDS_PATH"
DEFAULT_GDS_PATH = REPO_ROOT / "data" / "gds.json"
GDS_EXAMPLE_PATH = REPO_ROOT / "data" / "gds.example.json"

EXCLUDE_ENV_VAR = "PG_EXCLUDE_PATH"
DEFAULT_EXCLUDE_PATH = REPO_ROOT / "data" / "pg_exclude.json"
EXCLUDE_EXAMPLE_PATH = REPO_ROOT / "data" / "pg_exclude.example.json"

_REQUIRED_FIELDS = ("practice_area", "alert_id", "echo_id")
_OPTIONAL_TEXT_FIELDS = ("alert_title", "pg_title")
_ALLOWED_FIELDS = set(_REQUIRED_FIELDS) | set(_OPTIONAL_TEXT_FIELDS) | {"evaluate"}


class GDSError(Exception):
    """Base class for GDS and exclude-list loading errors."""


class GDSNotFoundError(GDSError, FileNotFoundError):
    """The configured data file does not exist."""


class GDSFormatError(GDSError, ValueError):
    """The data file exists but does not match the documented schema."""


@dataclass(frozen=True)
class GDSEntry:
    """One (alert, expected PG document) pair from the GDS."""

    practice_area: str
    alert_id: str
    echo_id: str
    alert_title: str = ""
    pg_title: str = ""
    evaluate: bool = True

    @property
    def doc_id(self) -> str:
        return f"{self.practice_area}_PN_{self.echo_id}"


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------
def _resolve(cli_path: Optional[str], env_var: str, default: Path) -> tuple[Path, bool]:
    """Return (path, explicitly_configured). CLI flag beats env var beats default."""
    if cli_path:
        return Path(cli_path).expanduser(), True
    env_value = (os.getenv(env_var, "") or "").strip()
    if env_value:
        return Path(env_value).expanduser(), True
    return default, False


def resolve_gds_path(cli_path: Optional[str] = None) -> tuple[Path, bool]:
    """Return the GDS path to use and whether it was set explicitly."""
    return _resolve(cli_path, GDS_ENV_VAR, DEFAULT_GDS_PATH)


def resolve_exclude_path(cli_path: Optional[str] = None) -> tuple[Path, bool]:
    """Return the exclude-list path to use and whether it was set explicitly."""
    return _resolve(cli_path, EXCLUDE_ENV_VAR, DEFAULT_EXCLUDE_PATH)


def _read_json(path: Path, what: str, env_var: str, flag: str, example: Path) -> object:
    if not path.is_file():
        raise GDSNotFoundError(
            f"{what} not found at '{path}'. It is user-supplied data and is not "
            f"included in the repository. Create it from the template "
            f"'{example.relative_to(REPO_ROOT)}', then pass {flag} PATH or set "
            f"{env_var}."
        )
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise GDSFormatError(f"{what} '{path}' is not valid JSON: {exc}") from None


# ---------------------------------------------------------------------------
# GDS
# ---------------------------------------------------------------------------
def _parse_entry(raw: object, index: int, path: Path) -> GDSEntry:
    where = f"{path}: entries[{index}]"
    if not isinstance(raw, dict):
        raise GDSFormatError(f"{where} must be a JSON object")

    unknown = sorted(k for k in raw if k not in _ALLOWED_FIELDS and not str(k).startswith("_"))
    if unknown:
        raise GDSFormatError(f"{where} has unknown field(s): {', '.join(unknown)}")

    values: dict[str, object] = {}
    for field in _REQUIRED_FIELDS:
        value = raw.get(field)
        if isinstance(value, int) and not isinstance(value, bool):
            value = str(value)
        if not isinstance(value, str) or not value.strip():
            raise GDSFormatError(f"{where} needs a non-empty string '{field}'")
        values[field] = value.strip()

    for field in _OPTIONAL_TEXT_FIELDS:
        value = raw.get(field, "")
        if not isinstance(value, str):
            raise GDSFormatError(f"{where} field '{field}' must be a string")
        values[field] = value.strip()

    evaluate = raw.get("evaluate", True)
    if not isinstance(evaluate, bool):
        raise GDSFormatError(f"{where} field 'evaluate' must be true or false")

    practice_area = str(values["practice_area"]).upper()
    if practice_area not in KNOWN_PRACTICE_AREAS:
        raise GDSFormatError(
            f"{where} has practice_area '{values['practice_area']}'; expected one "
            f"of {', '.join(KNOWN_PRACTICE_AREAS)}"
        )

    return GDSEntry(
        practice_area=practice_area,
        alert_id=str(values["alert_id"]),
        echo_id=str(values["echo_id"]),
        alert_title=str(values["alert_title"]),
        pg_title=str(values["pg_title"]),
        evaluate=evaluate,
    )


def load_gds(path: Optional[str | Path] = None) -> tuple[GDSEntry, ...]:
    """Load and validate the GDS.

    ``path`` overrides GDS_PATH and the default location. Raises
    GDSNotFoundError when the file is missing and GDSFormatError when it does
    not match the schema in the module docstring.
    """
    gds_path, _explicit = resolve_gds_path(str(path) if path else None)
    data = _read_json(gds_path, "Golden data set (GDS)", GDS_ENV_VAR, "--gds", GDS_EXAMPLE_PATH)

    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise GDSFormatError(f"{gds_path}: expected a JSON object with an 'entries' list")

    entries = tuple(_parse_entry(raw, i, gds_path) for i, raw in enumerate(data["entries"]))
    if not entries:
        raise GDSFormatError(f"{gds_path}: 'entries' is empty")

    practice_by_alert: dict[str, str] = {}
    for entry in entries:
        seen = practice_by_alert.setdefault(entry.alert_id, entry.practice_area)
        if seen != entry.practice_area:
            raise GDSFormatError(
                f"{gds_path}: alert '{entry.alert_id}' is listed under two practice "
                f"areas ({seen} and {entry.practice_area})"
            )
    return entries


def load_gds_or_exit(cli_path: Optional[str] = None) -> tuple[GDSEntry, ...]:
    """CLI helper: load the GDS or print a clear error and exit with status 2."""
    try:
        return load_gds(cli_path)
    except GDSError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)


def group_by_alert(
    entries: Iterable[GDSEntry],
    evaluated_only: bool = True,
) -> dict[str, dict]:
    """Group entries per alert, keeping file order.

    Returns {alert_id: {"alert_id", "practice_area", "alert_title",
    "expected_echo_ids", "expected_pg_titles", "expected_doc_ids"}}.
    Entries with ``evaluate: false`` are skipped unless ``evaluated_only`` is
    False.
    """
    grouped: dict[str, dict] = {}
    for entry in entries:
        if evaluated_only and not entry.evaluate:
            continue
        group = grouped.setdefault(entry.alert_id, {
            "alert_id": entry.alert_id,
            "practice_area": entry.practice_area,
            "alert_title": entry.alert_title,
            "expected_echo_ids": [],
            "expected_pg_titles": [],
            "expected_doc_ids": [],
        })
        if not group["alert_title"] and entry.alert_title:
            group["alert_title"] = entry.alert_title
        group["expected_echo_ids"].append(entry.echo_id)
        group["expected_pg_titles"].append(entry.pg_title)
        group["expected_doc_ids"].append(entry.doc_id)
    return grouped


def alert_practice_areas(entries: Iterable[GDSEntry]) -> dict[str, str]:
    """Map every alert ID in the GDS (evaluated or not) to its practice area."""
    return {entry.alert_id: entry.practice_area for entry in entries}


# ---------------------------------------------------------------------------
# Exclude list (load_pg_corpus.py)
# ---------------------------------------------------------------------------
def load_exclude_ids(path: Optional[str | Path] = None) -> frozenset[str]:
    """Load the PG exclude list.

    ``path`` overrides PG_EXCLUDE_PATH and the default location. Raises
    GDSNotFoundError when the file is missing and GDSFormatError when it does
    not match ``{"exclude_echo_ids": [...]}``.
    """
    exclude_path, _explicit = resolve_exclude_path(str(path) if path else None)
    data = _read_json(
        exclude_path, "PG exclude list", EXCLUDE_ENV_VAR, "--exclude-file", EXCLUDE_EXAMPLE_PATH,
    )
    ids = data.get("exclude_echo_ids") if isinstance(data, dict) else None
    if not isinstance(ids, list):
        raise GDSFormatError(
            f"{exclude_path}: expected a JSON object with an 'exclude_echo_ids' list"
        )
    out: set[str] = set()
    for i, value in enumerate(ids):
        if isinstance(value, int) and not isinstance(value, bool):
            value = str(value)
        if not isinstance(value, str) or not value.strip():
            raise GDSFormatError(
                f"{exclude_path}: exclude_echo_ids[{i}] must be a non-empty string"
            )
        out.add(value.strip())
    return frozenset(out)


__all__ = [
    "KNOWN_PRACTICE_AREAS",
    "GDS_ENV_VAR",
    "DEFAULT_GDS_PATH",
    "EXCLUDE_ENV_VAR",
    "DEFAULT_EXCLUDE_PATH",
    "GDSError",
    "GDSNotFoundError",
    "GDSFormatError",
    "GDSEntry",
    "resolve_gds_path",
    "resolve_exclude_path",
    "load_gds",
    "load_gds_or_exit",
    "group_by_alert",
    "alert_practice_areas",
    "load_exclude_ids",
]
