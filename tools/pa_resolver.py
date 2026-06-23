# tools/pa_resolver.py
"""
tools/pa_resolver.py -- Practice-Area resolver for the Government pipeline
==========================================================================

Resolves which practice area (PA) an alert belongs to, so the pipeline can
select the correct PA-specific Prompt 2 (and, later, matching/reasoning
prompts).

Resolution priority (highest first):

  1. EXPLICIT  -- the GOV_PA environment variable, if set to a known PA.
                 This is the PRODUCTION-correct path: in production the
                 ingestion layer/routing knows the PA and passes it in.
                 Also useful as a manual override during the POC.

  2. GDS LOOKUP -- look the alert's ID up in the user-supplied golden data
                 set (tools/gds.py; data/gds.json by default, or GDS_PATH).
                 POC-only convenience so you don't have to set GOV_PA on
                 every evaluation run. Has no value in production (no GDS).
                 A missing or invalid GDS file just skips this step.

  3. DEFAULT   -- fall back to BANKINGANDFINANCE so the pipeline never
                 crashes on an unknown alert.

Known PA codes (must match the doc_id prefixes used in the RAG):
    BANKINGANDFINANCE, FINANCIALSERVICES, DISPUTERESOLUTION
"""

from __future__ import annotations

import functools
import logging
import os

from tools.gds import (
    KNOWN_PRACTICE_AREAS,
    GDSError,
    GDSNotFoundError,
    alert_practice_areas,
    load_gds,
    resolve_gds_path,
)

KNOWN_PAS = set(KNOWN_PRACTICE_AREAS)
DEFAULT_PA = "BANKINGANDFINANCE"

_log = logging.getLogger(__name__)


@functools.lru_cache(maxsize=8)
def _gds_pa_map(gds_path: str, explicit: bool) -> dict[str, str]:
    """Alert ID -> PA map from the GDS file, cached per path. {} if unavailable."""
    try:
        return alert_practice_areas(load_gds(gds_path))
    except GDSNotFoundError as exc:
        # The default location being empty is normal outside evaluation runs.
        if explicit:
            _log.warning("PA lookup skipped: %s", exc)
        return {}
    except GDSError as exc:
        _log.warning("PA lookup skipped, GDS file is invalid: %s", exc)
        return {}


def clear_cache() -> None:
    """Forget cached GDS lookups (tests, or after editing the GDS file)."""
    _gds_pa_map.cache_clear()


def resolve_pa(news_lni: str | None) -> tuple[str, str]:
    """
    Resolve the practice area for an alert.

    Returns (pa, source) where source is one of:
        "explicit"  -- from GOV_PA env var
        "gds"       -- from the LNI->PA lookup
        "default"   -- fell back to DEFAULT_PA

    The `source` is returned so the caller can log HOW the PA was decided,
    making it easy to spot an accidental default in production or a forgotten
    override in the POC.
    """
    # 1. Explicit override / production routing
    env_pa = (os.getenv("GOV_PA", "") or "").strip().upper()
    if env_pa in KNOWN_PAS:
        return env_pa, "explicit"

    # 2. GDS lookup by LNI (POC convenience)
    if news_lni:
        gds_path, explicit = resolve_gds_path()
        gds_pa = _gds_pa_map(str(gds_path), explicit).get(news_lni.strip())
        if gds_pa in KNOWN_PAS:
            return gds_pa, "gds"

    # 3. Safe default
    return DEFAULT_PA, "default"