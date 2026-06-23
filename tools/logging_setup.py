"""
tools/logging_setup.py -- Python logging configuration (thread-safe, per-PA)
============================================================================
Centralised logging setup for the POC-1 pipeline.

Design goals:
  - Console handler at INFO (human-friendly) and a rotating file handler
    at DEBUG (deep diagnostics).
  - Each alert gets its OWN log file named after the alert's short ID,
    organised into a PER-PRACTICE-AREA subfolder:
        data/logs/BANKINGANDFINANCE/0AAA-1111.log
        data/logs/FINANCIALSERVICES/0BBB-2222.log
        data/logs/DISPUTERESOLUTION/0CCC-3333.log
    The PA is resolved from the alert ID via tools.pa_resolver.resolve_pa
    (or the GOV_PA override), so it is known at logging-setup time -- before
    the pipeline's own PA resolution runs.
  - THREAD-SAFE: when multiple alerts run concurrently (one alert per
    thread), each thread's file handler ONLY receives log records emitted
    by that thread.  Handlers are never torn down out from under a running
    thread, so concurrent alerts produce clean, separate log files.
  - Every log record carries ``alert_id`` and ``step`` as structured fields
    so lines can be filtered per-alert with ``grep 'alert_id=<id>'``.
  - Single-alert (single-thread) behaviour is identical to before: one file
    handler for the current alert, same line format, same API.
  - Any module can get a logger with :func:`get_logger` and optionally bind a
    per-alert context with :func:`bind_alert`.
  - Configuration is idempotent.
  - pdfminer/PIL DEBUG noise is suppressed to keep log files clean.

Env vars:
  LOG_LEVEL_CONSOLE   -- console log level (default INFO)
  LOG_LEVEL_FILE      -- file log level (default DEBUG)
  LOG_DIR             -- base directory for log files (default data/logs)
  LOG_FILE            -- filename override (default: {alert_id}.log)
  LOG_PER_PA          -- 1 (default) = use per-PA subfolders; 0 = flat dir
  LOG_MAX_BYTES       -- rotation size in bytes (default 10 MB)
  LOG_BACKUP_COUNT    -- number of rotated backups to keep (default 5)
"""

from __future__ import annotations

import logging
import os
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Module state
# ---------------------------------------------------------------------------
_BASE_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_LOG_DIR = _BASE_DIR / "data" / "logs"
_DEFAULT_LOG_FILE = "poc1.log"

_FMT = (
    "%(asctime)s %(levelname)-5s [%(name)s] "
    "alert_id=%(alert_id)s practice=%(practice)s step=%(step)s %(message)s"
)

# Short practice codes for the `practice=` log field, mirroring the Cases
# pipeline (which logs `practice=ds`).  Government/FS alerts now share the same
# line structure: alert_id=... practice=... step=...
# ponytail: 3-entry map; extend if new practice areas appear.
_PA_SHORT = {
    "BANKINGANDFINANCE": "bf",
    "FINANCIALSERVICES": "fs",
    "DISPUTERESOLUTION": "ds",
}

# Guards all mutations of the root logger's handler list.  Logging calls
# themselves are already thread-safe; this lock only protects SETUP.
_SETUP_LOCK = threading.RLock()

# Whether the shared console handler + base config has been installed.
_CONSOLE_INITIALISED = False

# Map: thread_id -> RotatingFileHandler currently installed for that thread.
# Lets a thread replace its own handler (e.g. force=True / new alert) without
# touching any other thread's handler.
_THREAD_FILE_HANDLERS: dict[int, RotatingFileHandler] = {}

# Map: thread_id -> alert_id currently bound on that thread (for idempotency).
_THREAD_ALERT_IDS: dict[int, str] = {}

# Map: thread_id -> short practice code (bf/fs/ds) for the `practice=` field.
# Populated in setup_logging from the alert ID so every record on the thread
# carries the practice without each agent having to pass it explicitly.
_THREAD_PRACTICE: dict[int, str] = {}

_NOISY_LIBS = [
    "httpx",
    "httpcore",
    "openai",
    "qdrant_client",
    "urllib3",
    "pdfminer",
    "pdfminer.psparser",
    "pdfminer.pdfinterp",
    "pdfminer.pdfpage",
    "pdfminer.pdfdevice",
    "pdfminer.pdfdocument",
    "pdfminer.converter",
    "pdfminer.layout",
    "pdfminer.image",
    "PIL",
]


class _ContextFilter(logging.Filter):
    """Ensure every record has ``alert_id`` and ``step`` so the formatter never KeyErrors."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "alert_id"):
            record.alert_id = "-"
        if not hasattr(record, "practice"):
            # Default to the practice bound on the thread that emitted the
            # record (record.thread is set automatically by logging).
            record.practice = _THREAD_PRACTICE.get(record.thread, "-")
        if not hasattr(record, "step"):
            record.step = "-"
        return True


class _ThreadFilter(logging.Filter):
    """
    Pass ONLY records emitted by a specific thread.

    Each per-alert file handler gets one of these so that, under concurrent
    runs, a thread's log file receives only that thread's records.  Records
    carry the originating thread id in ``record.thread`` automatically.
    """

    def __init__(self, thread_id: int):
        super().__init__()
        self._thread_id = thread_id

    def filter(self, record: logging.LogRecord) -> bool:
        return record.thread == self._thread_id


def _get_log_filename(alert_id: str) -> str:
    """
    Derive the log filename from the alert ID.

    Uses the first two LNI segments to avoid collisions between alerts that
    share the same first 4 characters (e.g. 0AAA-1111 and 0AAA-2222).

        0AAA-1111-BBBB-2222-00000-00  ->  0AAA-1111.log
        0AAA-2222-CCCC-3333-00000-00  ->  0AAA-2222.log
        -                              ->  poc1.log  (fallback)
    """
    if not alert_id or alert_id == "-":
        return _DEFAULT_LOG_FILE
    parts = alert_id.split("-")
    if len(parts) >= 2:
        short_id = f"{parts[0]}-{parts[1]}"
    else:
        short_id = parts[0]
    return f"{short_id}.log"


def _resolve_pa_folder(alert_id: str) -> str:
    """
    Resolve the practice-area subfolder for an alert's log file.

    Uses tools.pa_resolver.resolve_pa (GOV_PA override -> GDS lookup ->
    default).  Imported lazily so this module has no import-time dependency
    on pa_resolver (avoids circular-import risk during early startup).

    Returns "" when per-PA logging is disabled or the PA can't be resolved,
    in which case logs fall back to the flat base directory.
    """
    if os.getenv("LOG_PER_PA", "1") != "1":
        return ""
    if not alert_id or alert_id == "-":
        return ""
    try:
        from tools.pa_resolver import resolve_pa
        pa, _src = resolve_pa(alert_id)
        return pa or ""
    except Exception:
        # Never let PA resolution break logging.
        return ""


def _resolve_practice_code(alert_id: str) -> str:
    """
    Resolve the short practice code (bf/fs/ds) for the `practice=` log field.

    Uses the same tools.pa_resolver.resolve_pa lookup as the log folder, then
    maps the full PA name to the short code the Cases pipeline uses.  Returns
    "-" when the practice can't be resolved so logging never breaks.
    """
    if not alert_id or alert_id == "-":
        return "-"
    try:
        from tools.pa_resolver import resolve_pa
        pa, _src = resolve_pa(alert_id)
        return _PA_SHORT.get(pa, (pa or "-").lower())
    except Exception:
        return "-"


def _level_from_env(env_var: str, default: int) -> int:
    val = os.getenv(env_var, "")
    if not val:
        return default
    try:
        return int(val)
    except ValueError:
        return getattr(logging, val.upper(), default)


def _ensure_console(formatter: logging.Formatter, ctx_filter: _ContextFilter) -> None:
    """Install the shared console handler + base root config exactly once."""
    global _CONSOLE_INITIALISED
    if _CONSOLE_INITIALISED:
        return

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    console_level = _level_from_env("LOG_LEVEL_CONSOLE", logging.INFO)
    stream = logging.StreamHandler()
    stream.setLevel(console_level)
    stream.setFormatter(formatter)
    stream.addFilter(ctx_filter)
    root.addHandler(stream)

    for lib in _NOISY_LIBS:
        logging.getLogger(lib).setLevel(logging.WARNING)

    _CONSOLE_INITIALISED = True


def setup_logging(alert_id: str = "-", force: bool = False) -> None:
    """
    Configure logging: a shared console handler plus a per-alert, per-thread
    rotating file handler written to ``data/logs/<PA>/<short-LNI>.log``.

    THREAD-SAFE: each calling thread installs/replaces only ITS OWN file
    handler; other threads' handlers are untouched.  This lets multiple
    alerts run concurrently (one per thread) without clobbering each other's
    log files.

    Single-thread behaviour is unchanged from before: the first call sets up
    console + the current alert's file; subsequent calls with a new alert_id
    (or force=True) swap THIS thread's file handler to the new alert.

    Args:
        alert_id: The LNI of the current alert being processed.
        force:    If True, replace this thread's file handler even if the
                  alert_id is unchanged.
    """
    tid = threading.get_ident()

    with _SETUP_LOCK:
        ctx_filter = _ContextFilter()
        formatter = logging.Formatter(_FMT)

        # Shared console handler (installed once, never torn down).
        _ensure_console(formatter, ctx_filter)

        # Idempotency: if this thread already has a handler for this same
        # alert and we're not forcing, do nothing.
        existing_alert = _THREAD_ALERT_IDS.get(tid)
        if (
            not force
            and existing_alert == alert_id
            and tid in _THREAD_FILE_HANDLERS
        ):
            return

        root = logging.getLogger()

        # Remove only THIS thread's previous file handler (if any).
        old = _THREAD_FILE_HANDLERS.pop(tid, None)
        if old is not None:
            try:
                root.removeHandler(old)
                old.close()
            except Exception:
                pass

        # Resolve directory: base [+ optional per-PA subfolder].
        file_level = _level_from_env("LOG_LEVEL_FILE", logging.DEBUG)
        raw_log_dir = os.getenv("LOG_DIR", str(_DEFAULT_LOG_DIR))
        raw_log_file = os.getenv("LOG_FILE", "")

        raw_path = Path(raw_log_dir)
        if raw_path.suffix.lower() == ".log":
            base_dir = raw_path.parent if str(raw_path.parent) else Path(".")
            log_file = raw_log_file or raw_path.name
        else:
            base_dir = raw_path
            log_file = raw_log_file or _get_log_filename(alert_id)

        pa_folder = _resolve_pa_folder(alert_id)
        log_dir = base_dir / pa_folder if pa_folder else base_dir

        try:
            log_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            log_dir = _DEFAULT_LOG_DIR
            log_dir.mkdir(parents=True, exist_ok=True)

        max_bytes = int(os.getenv("LOG_MAX_BYTES", str(10 * 1024 * 1024)))
        backup_count = int(os.getenv("LOG_BACKUP_COUNT", "5"))

        # New per-(thread, alert) file handler, filtered to this thread only.
        file_handler = RotatingFileHandler(
            str(log_dir / log_file),
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(file_level)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(ctx_filter)
        file_handler.addFilter(_ThreadFilter(tid))
        root.addHandler(file_handler)

        _THREAD_FILE_HANDLERS[tid] = file_handler
        _THREAD_ALERT_IDS[tid] = alert_id
        _THREAD_PRACTICE[tid] = _resolve_practice_code(alert_id)

        console_level = _level_from_env("LOG_LEVEL_CONSOLE", logging.INFO)
        root.info(
            "logging initialised  alert_id=%s  console=%s file=%s path=%s",
            alert_id,
            logging.getLevelName(console_level),
            logging.getLevelName(file_level),
            log_dir / log_file,
            extra={"alert_id": alert_id, "step": "logging_setup"},
        )


def get_logger(name: str) -> logging.Logger:
    """Return a logger; initialises the base config on first call."""
    setup_logging()
    return logging.getLogger(name)


def bind_alert(
    logger: logging.Logger,
    alert_id: str,
    step: Optional[str] = None,
    practice: Optional[str] = None,
) -> logging.LoggerAdapter:
    """
    Return a :class:`LoggerAdapter` that injects ``alert_id`` / ``practice`` /
    ``step`` on every record emitted through it.

    Also (re)initialises THIS thread's per-alert log file so its records go
    to the right file.  Under concurrency this only affects the calling
    thread's handler.

    ``step`` can be overridden per-call via ``extra={"step": ...}``.
    ``practice`` is optional: when omitted it is auto-resolved from the alert
    LNI (so Government/FS logs carry ``practice=bf|fs|ds`` like the Cases
    pipeline); pass it explicitly only to override the resolved code.
    """
    setup_logging(alert_id=alert_id)
    extra = {"alert_id": alert_id or "-", "step": step or "-"}
    if practice is not None:
        extra["practice"] = practice
    return _BoundAdapter(logger, extra)


class _BoundAdapter(logging.LoggerAdapter):
    """LoggerAdapter that merges per-call ``extra`` on top of the bound context."""

    def process(self, msg, kwargs):
        extra = dict(self.extra)
        if "extra" in kwargs and isinstance(kwargs["extra"], dict):
            extra.update(kwargs["extra"])
        kwargs["extra"] = extra
        return msg, kwargs

    def with_step(self, step: str) -> "_BoundAdapter":
        """Return a new adapter with ``step`` rebound but same alert_id."""
        new_extra = dict(self.extra)
        new_extra["step"] = step
        return _BoundAdapter(self.logger, new_extra)


class StepTimer:
    """
    Context manager that logs the start/end of a step and its wall time.

    Usage::

        log = bind_alert(get_logger(__name__), "ABC123")
        with StepTimer(log, "case_lookup"):
            ...
    """

    def __init__(self, log: logging.Logger, step: str, level: int = logging.INFO):
        self._log = log
        self._step = step
        self._level = level
        self._t0 = 0.0

    def __enter__(self) -> "StepTimer":
        self._t0 = time.perf_counter()
        self._log.log(self._level, "START %s", self._step, extra={"step": self._step})
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        dt_ms = (time.perf_counter() - self._t0) * 1000.0
        if exc_type is None:
            self._log.log(
                self._level,
                "END   %s elapsed_ms=%.1f",
                self._step,
                dt_ms,
                extra={"step": self._step},
            )
        else:
            self._log.error(
                "FAIL  %s elapsed_ms=%.1f exc=%s: %s",
                self._step,
                dt_ms,
                exc_type.__name__,
                exc,
                extra={"step": self._step},
            )
        return False


# ===========================================================================
# Cases-structure parity helpers: RUNTIME CONFIGURATION header + chunk dumps.
# These let the Government/FS pipeline emit the same two artefacts the Cases
# pipeline does -- a startup config block and a per-alert Chunks/<LNI>_chunk.log
# -- without changing the main log format.
# ===========================================================================

# Chunk-log line format: same prefix as the main log but carries case_id /
# chunk_id instead of step (mirrors the Cases chunk_debug logger).
_CHUNK_FMT = (
    "%(asctime)s %(levelname)-5s [%(name)s] "
    "alert_id=%(alert_id)s practice=%(practice)s "
    "case_id=%(case_id)s chunk_id=%(chunk_id)s %(message)s"
)
_CHUNK_FRAME = "=" * 120  # outer record frame, as in the Cases chunk log
_CHUNK_RULE = "=" * 60    # inner metadata divider
_RUNTIME_CFG_INDENT = " " * 16

# Map: (thread_id, alert_id) -> chunk LoggerAdapter, so repeated calls reuse
# one file handler per alert instead of stacking duplicates.
_CHUNK_LOGGERS: dict[tuple[int, str], "_BoundAdapter"] = {}


class _ChunkContextFilter(logging.Filter):
    """Default the chunk-record fields so the chunk formatter never KeyErrors."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "alert_id"):
            record.alert_id = "-"
        if not hasattr(record, "practice"):
            record.practice = _THREAD_PRACTICE.get(record.thread, "-")
        if not hasattr(record, "case_id"):
            record.case_id = "-"
        if not hasattr(record, "chunk_id"):
            record.chunk_id = "-"
        return True


def log_runtime_config(
    log: logging.Logger,
    config: dict,
    *,
    title: str = "RUNTIME CONFIGURATION",
) -> None:
    """
    Emit a one-record ``RUNTIME CONFIGURATION`` block (header + indented
    ``KEY=VALUE`` lines), matching the Cases pipeline and the
    create_results_summary.py parser (``^\\s*RUNTIME[ _]CONFIGURATION\\s*$`` then
    ``^\\s+KEY=VALUE``).  ``log`` should be an alert-bound adapter so the block
    inherits the alert_id/practice/step prefix.
    """
    lines = [title]
    for key, value in config.items():
        lines.append(f"{_RUNTIME_CFG_INDENT}{key}={value}")
    # Lead with a newline so the title lands on ITS OWN line (no log prefix),
    # matching the Cases pipeline and the parser's ``^\s*RUNTIME CONFIGURATION\s*$``.
    log.info("\n" + "\n".join(lines))


def get_chunk_logger(alert_id: str, case_id: str = "") -> "_BoundAdapter":
    """
    Return an adapter that writes to ``data/logs/Chunks/<short-LNI>_chunk.log``.

    The chunk logger is isolated (``propagate=False``) so its big text dumps do
    NOT leak into the main per-alert log or the console.  One file handler is
    created per (thread, alert); subsequent calls reuse it.
    """
    tid = threading.get_ident()
    key = (tid, alert_id or "-")
    cached = _CHUNK_LOGGERS.get(key)
    if cached is not None:
        return cached

    with _SETUP_LOCK:
        cached = _CHUNK_LOGGERS.get(key)
        if cached is not None:
            return cached

        short_id = _get_log_filename(alert_id).removesuffix(".log")
        base_dir = Path(os.getenv("LOG_DIR", str(_DEFAULT_LOG_DIR)))
        if base_dir.suffix.lower() == ".log":
            base_dir = base_dir.parent if str(base_dir.parent) else Path(".")
        chunk_dir = base_dir / "Chunks"
        try:
            chunk_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            chunk_dir = _DEFAULT_LOG_DIR / "Chunks"
            chunk_dir.mkdir(parents=True, exist_ok=True)

        file_name = f"{short_id}_chunk.log"
        logger_name = f"chunk_debug.custom.{chunk_dir.name}_{file_name}".replace("/", "_")
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False  # keep chunk dumps out of root/console/main file

        # Install exactly one file handler for this chunk file.
        target = str(chunk_dir / file_name)
        already = any(
            isinstance(h, RotatingFileHandler)
            and getattr(h, "baseFilename", "") == str(Path(target).resolve())
            for h in logger.handlers
        )
        if not already:
            max_bytes = int(os.getenv("LOG_MAX_BYTES", str(10 * 1024 * 1024)))
            backup_count = int(os.getenv("LOG_BACKUP_COUNT", "5"))
            handler = RotatingFileHandler(
                target, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8",
            )
            handler.setLevel(logging.DEBUG)
            handler.setFormatter(logging.Formatter(_CHUNK_FMT))
            handler.addFilter(_ChunkContextFilter())
            logger.addHandler(handler)

        adapter = _BoundAdapter(
            logger,
            {
                "alert_id": alert_id or "-",
                "practice": _resolve_practice_code(alert_id),
                "case_id": case_id or "-",
                "chunk_id": "-",
            },
        )
        _CHUNK_LOGGERS[key] = adapter
        return adapter


def log_chunk(
    chunk_log: "_BoundAdapter",
    chunk_number: int,
    text: str,
    *,
    total: Optional[int] = None,
    header: str = "",
) -> None:
    """
    Write one framed chunk record to the chunk log, matching the Cases layout::

        <120 '='>
        CHUNK NUMBER: {n}[ / total]
        <blank>
        CHUNK TEXT:
        [header + 60 '=' divider]
        {text}
        <120 '='>
    """
    body = text or ""
    if header:
        body = f"{header}\n{_CHUNK_RULE}\n\n{body}"
    num = f"{chunk_number}" + (f" / {total}" if total else "")
    message = (
        f"\n{_CHUNK_FRAME}\n"
        f"CHUNK NUMBER: {num}\n\n"
        f"CHUNK TEXT:\n{body}\n"
        f"{_CHUNK_FRAME}\n"
    )
    chunk_log.info(message, extra={"chunk_id": chunk_number})