from collections.abc import Iterator
from types import SimpleNamespace

import pytest
from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import sessionmaker

from alphalens_core import telemetry
from alphalens_core.db.models import LlmCall


@pytest.fixture
def recording(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict]]:  # type: ignore[type-arg]
    """Telemetry on, with the buffer captured instead of written."""
    monkeypatch.setenv("RECORD_LLM_CALLS", "true")
    monkeypatch.setattr(telemetry, "FLUSH_AT", 10_000)
    telemetry._buffer.clear()
    yield telemetry._buffer
    telemetry._buffer.clear()


def _message(model: str = "claude-haiku-5-5") -> SimpleNamespace:
    usage = SimpleNamespace(
        input_tokens=1000, output_tokens=100, cache_creation_input_tokens=0,
        cache_read_input_tokens=2000,
    )  # fmt: skip
    return SimpleNamespace(model=model, usage=usage)


def test_track_records_tokens_cost_and_latency(recording: list) -> None:  # type: ignore[type-arg]
    with telemetry.track("answer", "claude-haiku-5-5") as call:
        call.done(_message())
    (row,) = recording
    assert (row["purpose"], row["ok"], row["batch"]) == ("answer", True, False)
    assert row["cache_read_tokens"] == 2000
    # 1000 in + 2000 cache reads at 0.1x, 100 out, Haiku $0.10 / $0.50 per MTok
    assert row["cost_usd"] == pytest.approx((1200 * 0.10 + 100 * 0.50) / 1e6)
    assert row["latency_ms"] >= 0


def test_failures_are_recorded_and_still_raised(recording: list) -> None:  # type: ignore[type-arg]
    with pytest.raises(RuntimeError), telemetry.track("agent", "claude-haiku-5-5"):
        raise RuntimeError("overloaded")
    assert recording[0]["ok"] is False
    assert recording[0]["error"] == "RuntimeError: overloaded"


def test_batch_results_cost_half(recording: list) -> None:  # type: ignore[type-arg]
    telemetry.record_batch_result("extraction", _message())
    assert recording[0]["batch"] is True and recording[0]["latency_ms"] is None
    assert recording[0]["cost_usd"] == pytest.approx((1200 * 0.10 + 100 * 0.50) / 1e6 / 2)


def test_disabled_records_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECORD_LLM_CALLS", "false")
    telemetry._buffer.clear()
    with telemetry.track("answer", "m") as call:
        call.done(_message())
    assert telemetry._buffer == []


def test_flush_failures_do_not_raise(recording: list) -> None:  # type: ignore[type-arg]
    telemetry.record_batch_result("extraction", _message())

    def broken() -> None:
        raise ConnectionError("database down")

    assert telemetry.flush(sessions=broken) == 0  # logged, not raised


# ---- against a real Postgres (CI) ----


def test_flush_writes_rows(pg_engine: Engine, recording: list) -> None:  # type: ignore[type-arg]
    with telemetry.track("zz_test", "claude-haiku-5-5") as call:
        call.done(_message())
    sessions = sessionmaker(pg_engine)
    assert telemetry.flush(sessions) == 1
    assert recording == []
    with sessions() as s:
        assert s.scalar(select(LlmCall.input_tokens).where(LlmCall.purpose == "zz_test")) == 1000
        s.execute(delete(LlmCall).where(LlmCall.purpose == "zz_test"))
        s.commit()
