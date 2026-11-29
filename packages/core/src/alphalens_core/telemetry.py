"""Record every Claude call in llm_calls, and eval results in eval_runs.

    with telemetry.track("answer", model) as call:
        response = client.messages.create(...)
        call.done(response)            # tokens and the model that actually answered
    ...
    telemetry.flush()                  # end of a request, task or command

Calls are buffered in memory and written in one INSERT per flush: news extraction makes
hundreds of calls per run, and one round trip each would add up. The buffer is also
flushed at process exit and whenever it reaches FLUSH_AT records.

Telemetry must never break the work it measures: recording and flushing log their
errors and carry on. Set RECORD_LLM_CALLS=false (the test suites do) to turn it off.
"""

import atexit
import logging
import os
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import insert

from alphalens_core.pricing import cost_usd

log = logging.getLogger(__name__)

FLUSH_AT = 200

_lock = threading.Lock()
_buffer: list[dict[str, Any]] = []


def enabled() -> bool:
    return os.environ.get("RECORD_LLM_CALLS", "true").lower() not in ("0", "false", "no")


@dataclass
class _Record:
    purpose: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    batch: bool = False
    latency_ms: int | None = None
    ok: bool = True
    error: str | None = None

    def row(self) -> dict[str, Any]:
        row = asdict(self)
        row["cost_usd"] = cost_usd(
            self.model,
            self.input_tokens,
            self.output_tokens,
            cache_write_tokens=self.cache_write_tokens,
            cache_read_tokens=self.cache_read_tokens,
            batch=self.batch,
        )
        row["created_at"] = datetime.now(UTC)
        return row


def _usage(record: _Record, message: Any) -> None:
    record.model = getattr(message, "model", None) or record.model
    usage = getattr(message, "usage", None)
    if usage is None:
        return
    record.input_tokens = getattr(usage, "input_tokens", 0) or 0
    record.output_tokens = getattr(usage, "output_tokens", 0) or 0
    record.cache_write_tokens = getattr(usage, "cache_creation_input_tokens", 0) or 0
    record.cache_read_tokens = getattr(usage, "cache_read_input_tokens", 0) or 0


def _add(record: _Record) -> None:
    if not enabled():
        return
    with _lock:
        _buffer.append(record.row())
        full = len(_buffer) >= FLUSH_AT
    if full:
        flush()


class _Call:
    def __init__(self, record: _Record) -> None:
        self.record = record

    def done(self, message: Any) -> None:
        """Take tokens and the answering model from a Messages API response."""
        _usage(self.record, message)


@contextmanager
def track(purpose: str, model: str) -> Iterator[_Call]:
    """Time one live call and record it, including calls that raise."""
    record = _Record(purpose=purpose, model=model)
    start = time.monotonic()
    try:
        yield _Call(record)
    except Exception as exc:
        record.ok = False
        record.error = f"{type(exc).__name__}: {exc}"[:200]
        raise
    finally:
        record.latency_ms = int((time.monotonic() - start) * 1000)
        try:
            _add(record)
        except Exception:  # never let telemetry fail the call
            log.exception("could not record LLM call")


def record_batch_result(purpose: str, message: Any) -> None:
    """A Message Batches API result: billed at half price, no latency."""
    record = _Record(purpose=purpose, model="", batch=True)
    _usage(record, message)
    try:
        _add(record)
    except Exception:
        log.exception("could not record LLM call")


def flush(sessions: Any = None) -> int:
    """Write buffered calls to llm_calls. Returns how many were written. `sessions` is a
    sessionmaker (default: the app database)."""
    with _lock:
        rows = list(_buffer)
        _buffer.clear()
    if not rows or not enabled():
        return 0
    try:
        from alphalens_core.db.models import LlmCall
        from alphalens_core.db.session import get_sync_sessionmaker

        with (sessions or get_sync_sessionmaker())() as session:
            session.execute(insert(LlmCall), rows)
            session.commit()
        return len(rows)
    except Exception:
        log.exception("could not write %d LLM call records", len(rows))
        return 0


atexit.register(flush)


# ---------- eval runs ----------


def git_sha() -> str | None:
    """The commit being evaluated: from the deploy environment, else the local checkout."""
    for var in ("GIT_SHA", "RAILWAY_GIT_COMMIT_SHA", "GITHUB_SHA"):
        if os.environ.get(var):
            return os.environ[var][:40]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        )
        return out.stdout.strip()[:40] or None
    except (OSError, subprocess.SubprocessError):
        return None


def record_eval_run(
    suite: str,
    dataset: str,
    metrics: dict[str, Any],
    *,
    model: str | None = None,
    cost: float | None = None,
) -> None:
    if not enabled():
        return
    try:
        from alphalens_core.db.models import EvalRun
        from alphalens_core.db.session import get_sync_sessionmaker

        with get_sync_sessionmaker()() as session:
            session.add(
                EvalRun(
                    suite=suite,
                    git_sha=git_sha(),
                    model=model,
                    dataset=dataset,
                    metrics=metrics,
                    cost_usd=cost,
                )
            )
            session.commit()
    except Exception:
        log.exception("could not record eval run")
