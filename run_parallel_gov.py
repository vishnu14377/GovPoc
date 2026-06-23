#!/usr/bin/env python3
"""
run_parallel_gov.py -- Run many Government alerts concurrently
==============================================================

Runs the existing Government pipeline (run_government.run_pipeline) for every
GOVNewsAlert_*.xml in a folder, N alerts at a time, using a thread pool.

WHY THREADS (not processes, not pure asyncio):
  - The embedded local Qdrant is a SINGLE-PROCESS file store: you cannot run
    multiple OS processes against it.  Threads share one process, so they
    share the one Qdrant client -- no lock collision.
  - Embeddings are SYNCHRONOUS, BLOCKING HTTP calls (see tools/embeddings.py).
    Under pure asyncio.gather they would block the event loop and NOT overlap.
    Threads DO overlap blocking I/O (the GIL releases during network waits),
    so thread-level concurrency is the right model here.
  - Each thread runs its own event loop via asyncio.run(run_pipeline(path)).
  - Logging is thread-safe + per-PA (see tools/logging_setup.py): each thread
    writes only its own records to data/logs/<PA>/<short-LNI>.log.

WHAT THIS DOES NOT CHANGE:
  - run_government.run_pipeline is called exactly as the CLI calls it.
  - PA routing happens INSIDE the pipeline (pa_resolver), so this runner is
    PA-agnostic: point --folder at B&F, FS, or DR alerts -- each alert
    self-routes.  A mixed-PA folder also works.

IMPORTANT -- shared .env flags still apply to ALL alerts in the run:
  GOV_RETRIEVAL_ONLY, GOV_L1/L2/L3 flags, GOV_PA, etc. are read from the
  environment by the pipeline.  If GOV_PA is set it overrides per-alert PA
  resolution for EVERY alert -- leave it unset for a mixed/auto run.

Usage:
    python3 run_parallel_gov.py --folder "data/Government FS Alerts"
    python3 run_parallel_gov.py --folder "data/Government alerts" --concurrency 3
    python3 run_parallel_gov.py --folder "data/Government FS Alerts" -c 2 --timeout 1200
    python3 run_parallel_gov.py --folder "data/Government alerts" --gds data/gds.json

Exit code is 0 only if every alert succeeded.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Import the existing pipeline entry point unchanged.
# (run_government performs its own module-level setup on import.)
import run_government  # noqa: E402


def _find_alerts(folder: str) -> list[Path]:
    p = Path(folder)
    if not p.is_dir():
        print(f"ERROR: not a folder -- {folder}")
        sys.exit(1)
    files = sorted(p.glob("GOVNewsAlert_*.xml"))
    return files


def _short_lni(path: Path) -> str:
    stem = path.stem.replace("GOVNewsAlert_", "")
    parts = stem.split("-")
    return "-".join(parts[:2]) if len(parts) >= 2 else stem


def _run_one(path: Path, timeout: float) -> dict:
    """
    Run a single alert in this worker thread.

    Each thread gets its OWN event loop via asyncio.run.  The pipeline's own
    setup_logging(force=True) call inside run_pipeline installs THIS thread's
    per-alert, per-PA file handler (thread-isolated -- see logging_setup.py).

    Returns a result dict; never raises (errors are captured per-alert so one
    bad alert can't kill the batch).
    """
    t0 = time.perf_counter()
    name = path.name
    short = _short_lni(path)
    try:
        # asyncio.run gives this thread a fresh event loop, runs the coroutine
        # to completion, and tears the loop down -- clean per-alert isolation.
        async def _go():
            return await asyncio.wait_for(
                run_government.run_pipeline(str(path)),
                timeout=timeout,
            )

        result = asyncio.run(_go())
        dt = time.perf_counter() - t0

        # Best-effort recall extraction for retrieval-only mode.
        recall = None
        if isinstance(result, dict):
            ev = result.get("evaluation") or {}
            recall = ev.get("recall_pct")
            if recall is None:
                # full-pipeline reports nest differently; leave as None
                recall = (result.get("retrieval", {}) or {}).get("recall_pct")

        return {
            "ok": True,
            "file": name,
            "short": short,
            "seconds": dt,
            "recall_pct": recall,
            "error": None,
        }
    except asyncio.TimeoutError:
        dt = time.perf_counter() - t0
        return {
            "ok": False,
            "file": name,
            "short": short,
            "seconds": dt,
            "recall_pct": None,
            "error": f"TIMEOUT after {timeout:.0f}s",
        }
    except Exception as exc:  # noqa: BLE001 -- isolate per alert
        dt = time.perf_counter() - t0
        return {
            "ok": False,
            "file": name,
            "short": short,
            "seconds": dt,
            "recall_pct": None,
            "error": f"{type(exc).__name__}: {exc}",
            "trace": traceback.format_exc(),
        }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run Government alerts concurrently (thread pool)."
    )
    ap.add_argument(
        "--folder", required=True,
        help='Folder of GOVNewsAlert_*.xml (e.g. "data/Government FS Alerts")',
    )
    ap.add_argument(
        "-c", "--concurrency", type=int, default=2,
        help="How many alerts to run at once (default 2). See notes on 3-5.",
    )
    ap.add_argument(
        "--timeout", type=float, default=1800.0,
        help="Per-alert timeout in seconds (default 1800 = 30 min).",
    )
    ap.add_argument(
        "--limit", type=int, default=0,
        help="Only run the first N alerts (0 = all). Handy for a 2-alert test.",
    )
    ap.add_argument(
        "--gds",
        help="Golden data set JSON for PA lookup and retrieval-only recall "
             "(default: $GDS_PATH, else data/gds.json).",
    )
    args = ap.parse_args()

    if args.concurrency < 1:
        print("ERROR: --concurrency must be >= 1")
        sys.exit(1)

    alerts = _find_alerts(args.folder)
    if args.limit > 0:
        alerts = alerts[: args.limit]
    if not alerts:
        print(f"No GOVNewsAlert_*.xml found in {args.folder}")
        sys.exit(1)

    run_government.configure_gds(args.gds)

    gov_pa = os.getenv("GOV_PA", "").strip()
    retrieval_only = os.getenv("GOV_RETRIEVAL_ONLY", "0") == "1"

    print("=" * 70)
    print("  PARALLEL GOVERNMENT RUN")
    print("=" * 70)
    print(f"  Folder       : {args.folder}")
    print(f"  Alerts found : {len(alerts)}")
    print(f"  Concurrency  : {args.concurrency}")
    print(f"  Per-alert TO : {args.timeout:.0f}s")
    print(f"  Mode         : {'RETRIEVAL_ONLY' if retrieval_only else 'FULL'}")
    if gov_pa:
        print(f"  GOV_PA       : {gov_pa}  (overrides per-alert PA for ALL alerts!)")
    else:
        print(f"  GOV_PA       : <unset>  (each alert self-routes by LNI)")
    print("=" * 70)

    wall_t0 = time.perf_counter()
    results: list[dict] = []

    # ThreadPoolExecutor: at most `concurrency` alerts run at once.  All
    # threads share run_government's singletons (Qdrant client, OpenAI
    # client) -- that's intentional and required for the local Qdrant.
    with ThreadPoolExecutor(
        max_workers=args.concurrency,
        thread_name_prefix="gov",
    ) as pool:
        future_to_path = {
            pool.submit(_run_one, path, args.timeout): path
            for path in alerts
        }
        done = 0
        for fut in as_completed(future_to_path):
            res = fut.result()  # _run_one never raises
            results.append(res)
            done += 1
            status = "OK " if res["ok"] else "FAIL"
            rc = res.get("recall_pct")
            rc_str = f" recall={rc:.0f}%" if isinstance(rc, (int, float)) else ""
            print(
                f"  [{done}/{len(alerts)}] [{status}] {res['short']:<12} "
                f"{res['seconds']:6.1f}s{rc_str}"
                + ("" if res["ok"] else f"  -- {res['error']}")
            )

    wall = time.perf_counter() - wall_t0
    sum_individual = sum(r["seconds"] for r in results)
    ok_count = sum(1 for r in results if r["ok"])
    fail_count = len(results) - ok_count

    print("=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    print(f"  Alerts run        : {len(results)}")
    print(f"  Succeeded         : {ok_count}")
    print(f"  Failed            : {fail_count}")
    print(f"  Wall-clock total  : {wall:6.1f}s")
    print(f"  Sum of individual : {sum_individual:6.1f}s")
    if wall > 0:
        print(f"  Effective speedup : {sum_individual / wall:.2f}x  "
              f"(at concurrency={args.concurrency})")
    print("=" * 70)

    if fail_count:
        print("\n  FAILURES:")
        for r in results:
            if not r["ok"]:
                print(f"    {r['short']:<12} {r['error']}")
                # Uncomment for full tracebacks:
                # if r.get("trace"):
                #     print(r["trace"])

    # Exit non-zero if anything failed (useful for scripted runs).
    sys.exit(0 if fail_count == 0 else 2)


if __name__ == "__main__":
    main()