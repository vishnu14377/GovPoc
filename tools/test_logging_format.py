"""Self-check for the `practice=` log field added to logging_setup._FMT.

Run: python -m tools.test_logging_format   (from the poc1 2 dir)
No framework: plain asserts, fails loudly if the format/injection breaks.
"""
from __future__ import annotations

import logging

from tools.logging_setup import _FMT, _ContextFilter, _PA_SHORT, _resolve_practice_code


def _format(**extra) -> str:
    rec = logging.LogRecord(
        name="agents.matching", level=logging.INFO, pathname=__file__, lineno=1,
        msg="matched 3/4 sections", args=(), exc_info=None,
    )
    for k, v in extra.items():
        setattr(rec, k, v)
    _ContextFilter().filter(rec)
    return logging.Formatter(_FMT).format(rec)


def demo() -> None:
    # 1. Field order matches the Cases structure: alert_id -> practice -> step.
    line = _format(alert_id="0AAA-1111-BBBB-2222-00000-00", practice="fs", step="matching")
    assert "alert_id=0AAA-1111-BBBB-2222-00000-00 practice=fs step=matching" in line, line

    # 2. Missing practice/step default to "-" (filter never KeyErrors the formatter).
    bare = _format(alert_id="-")
    assert "alert_id=- practice=- step=-" in bare, bare

    # 3. PA names map to the short codes the Cases pipeline uses.
    assert _PA_SHORT["FINANCIALSERVICES"] == "fs"
    assert _PA_SHORT["BANKINGANDFINANCE"] == "bf"
    assert _PA_SHORT["DISPUTERESOLUTION"] == "ds"

    # 4. Unknown / unset alert resolves to "-".
    assert _resolve_practice_code("-") == "-"
    assert _resolve_practice_code("") == "-"

    # 5. RUNTIME CONFIGURATION block matches the create_results_summary parser
    #    contract: a header line then indented KEY=VALUE lines.
    import io
    import re
    from tools.logging_setup import log_runtime_config
    cap = logging.getLogger("test.runtime")
    cap.handlers.clear()
    cap.propagate = False
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    # Use the REAL prefix format so the title MUST land on its own line, not
    # appended after "...step=...". This is what the parser keys on.
    h.setFormatter(logging.Formatter(_FMT))
    h.addFilter(_ContextFilter())
    cap.addHandler(h)
    cap.setLevel(logging.INFO)
    log_runtime_config(cap, {"LLM_FAST_MODEL": "x", "CHUNK_SIZE": "2500"})
    out = buf.getvalue()
    # Header must be on its own line (no log prefix before it).
    assert re.search(r"^\s*RUNTIME CONFIGURATION\s*$", out, re.M), repr(out)
    assert re.search(r"^\s+LLM_FAST_MODEL=x\s*$", out, re.M), repr(out)
    assert re.search(r"^\s+CHUNK_SIZE=2500\s*$", out, re.M), repr(out)

    # 6. Chunk logger writes a framed record to <LOG_DIR>/Chunks/<LNI>_chunk.log.
    import glob
    import os
    import tempfile
    from tools.logging_setup import get_chunk_logger, log_chunk
    tmp = tempfile.mkdtemp()
    os.environ["LOG_DIR"] = tmp
    cl = get_chunk_logger("0AAA-1111-BBBB-2222-00000-00", case_id="CASE")
    log_chunk(cl, 1, "hello body", total=2, header="SOURCE: http://x")
    files = glob.glob(os.path.join(tmp, "Chunks", "*_chunk.log"))
    assert files, "no chunk file written"
    content = open(files[0], encoding="utf-8").read()
    assert "CHUNK NUMBER: 1 / 2" in content, content
    assert "CHUNK TEXT:" in content and "hello body" in content, content
    assert "chunk_id=1" in content and "case_id=CASE" in content, content
    assert ("=" * 120) in content, content

    print("OK logging format self-check passed")


if __name__ == "__main__":
    demo()
