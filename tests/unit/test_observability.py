"""Logging redaction and the metric inventory."""

from __future__ import annotations

import json
import logging
from io import StringIO

import pytest

from app.observability import (
    REGISTRY,
    configure_logging,
    get_logger,
    truncate_user_text,
)

SECRET = "sk-super-secret-value-12345"


@pytest.fixture
def captured() -> tuple[StringIO, logging.Logger]:
    configure_logging("DEBUG")
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    root = logging.getLogger()
    handler.setFormatter(root.handlers[0].formatter)
    root.addHandler(handler)
    yield stream, root  # type: ignore[misc]
    root.removeHandler(handler)


def test_logs_are_json(captured: tuple[StringIO, logging.Logger]) -> None:
    stream, _ = captured
    get_logger("t").info("hello", extra={"event": "test", "request_id": "r1"})
    record = json.loads(stream.getvalue().strip().splitlines()[-1])
    assert record["message"] == "hello"
    assert record["event"] == "test"
    assert record["request_id"] == "r1"
    assert record["level"] == "INFO"
    assert "ts" in record


@pytest.mark.parametrize(
    "field",
    [
        "api_key",
        "apikey",
        "authorization",
        "openai_api_key",
        "openrouter_api_key",
        "qdrant_api_key",
        "langchain_api_key",
        "postgres_dsn",
        "password",
        "token",
        "secret",
    ],
)
def test_sensitive_fields_are_redacted(
    captured: tuple[StringIO, logging.Logger], field: str
) -> None:
    stream, _ = captured
    get_logger("t").info("boom", extra={field: SECRET})
    output = stream.getvalue()
    assert SECRET not in output, f"{field} leaked into the log stream"
    assert "[redacted]" in output


def test_redaction_is_case_insensitive(captured: tuple[StringIO, logging.Logger]) -> None:
    stream, _ = captured
    get_logger("t").info("boom", extra={"API_KEY": SECRET, "Authorization": SECRET})
    assert SECRET not in stream.getvalue()


def test_non_sensitive_fields_survive(captured: tuple[StringIO, logging.Logger]) -> None:
    stream, _ = captured
    get_logger("t").info("ok", extra={"doc_id": "paper_1", "latency_ms": 12})
    record = json.loads(stream.getvalue().strip().splitlines()[-1])
    assert record["doc_id"] == "paper_1"
    assert record["latency_ms"] == 12


def test_user_text_is_withheld_above_debug() -> None:
    assert truncate_user_text("a private question", level=logging.INFO) is None
    assert truncate_user_text("a private question", level=logging.WARNING) is None


def test_user_text_is_truncated_at_debug() -> None:
    value = truncate_user_text("x" * 5000, level=logging.DEBUG)
    assert value is not None
    assert len(value) == 200


# --- metrics --------------------------------------------------------------


def _metric_names() -> set[str]:
    return {m.name for m in REGISTRY.collect()}


@pytest.mark.parametrize(
    "metric",
    [
        "bloomee_turns",
        "bloomee_tool_calls",
        "bloomee_rerank_failures",
        "bloomee_upstream_errors",
        "bloomee_agent_iterations_exhausted",
        "bloomee_rate_limited",
        "bloomee_tokens",
        "bloomee_ttft_seconds",
        "bloomee_turn_seconds",
        "bloomee_retrieval_seconds",
        "bloomee_tool_duration_seconds",
        "bloomee_llm_duration_seconds",
        "bloomee_active_streams",
        "bloomee_regions_cache_age_seconds",
        "bloomee_readiness",
    ],
)
def test_metric_is_registered(metric: str) -> None:
    assert metric in _metric_names()


def test_tool_call_counter_records_outcomes() -> None:
    from app.observability import TOOL_CALLS

    TOOL_CALLS.labels(tool="probe_tool", outcome="ok").inc()
    samples = {
        (s.labels.get("tool"), s.labels.get("outcome")): s.value
        for m in REGISTRY.collect()
        if m.name == "bloomee_tool_calls"
        for s in m.samples
    }
    assert samples.get(("probe_tool", "ok"), 0) >= 1


def test_registry_is_isolated_from_the_default() -> None:
    # A private registry keeps process-level collectors out of the export.
    names = _metric_names()
    assert not any(n.startswith("python_") or n.startswith("process_") for n in names)
