"""Structured logging and Prometheus metrics.

Secrets and full user messages never reach the log stream; see ``configure_logging``
and the truncation helper.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import MutableMapping
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from pythonjsonlogger.json import JsonFormatter

REGISTRY = CollectorRegistry()

# --- counters -----------------------------------------------------------
TURNS = Counter("bloomee_turns_total", "Chat turns", ["outcome"], registry=REGISTRY)
TOOL_CALLS = Counter(
    "bloomee_tool_calls_total", "Tool invocations", ["tool", "outcome"], registry=REGISTRY
)
RERANK_FAILURES = Counter(
    "bloomee_rerank_failures_total", "Rerank calls that degraded", registry=REGISTRY
)
UPSTREAM_ERRORS = Counter(
    "bloomee_upstream_errors_total",
    "Upstream dependency errors",
    ["service", "status"],
    registry=REGISTRY,
)
ITERATIONS_EXHAUSTED = Counter(
    "bloomee_agent_iterations_exhausted_total",
    "Turns that hit the agent iteration ceiling",
    registry=REGISTRY,
)
RATE_LIMITED = Counter(
    "bloomee_rate_limited_total", "Rejected by rate limit", ["key_hash"], registry=REGISTRY
)
TOKENS = Counter("bloomee_tokens_total", "LLM tokens", ["direction"], registry=REGISTRY)

# --- histograms ---------------------------------------------------------
TTFT = Histogram(
    "bloomee_ttft_seconds",
    "Time to first answer token",
    ["turn_type"],
    registry=REGISTRY,
)
TURN_SECONDS = Histogram(
    "bloomee_turn_seconds", "Full turn duration", ["turn_type"], registry=REGISTRY
)
RETRIEVAL_SECONDS = Histogram(
    "bloomee_retrieval_seconds", "Retrieval stage duration", ["stage"], registry=REGISTRY
)
TOOL_DURATION = Histogram(
    "bloomee_tool_duration_seconds", "Tool call duration", ["tool"], registry=REGISTRY
)
LLM_DURATION = Histogram("bloomee_llm_duration_seconds", "LLM call duration", registry=REGISTRY)

# --- gauges -------------------------------------------------------------
ACTIVE_STREAMS = Gauge("bloomee_active_streams", "In-flight SSE streams", registry=REGISTRY)
REGIONS_CACHE_AGE = Gauge(
    "bloomee_regions_cache_age_seconds", "Age of the region cache", registry=REGISTRY
)
READINESS = Gauge(
    "bloomee_readiness", "1 when a dependency is healthy", ["dependency"], registry=REGISTRY
)

_SENSITIVE_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "x-api-key",
        "openai_api_key",
        "openrouter_api_key",
        "langchain_api_key",
        "qdrant_api_key",
        "postgres_dsn",
        "password",
        "token",
        "secret",
    }
)


class _RedactingFormatter(JsonFormatter):
    def add_fields(
        self,
        log_record: dict[str, Any],
        record: logging.LogRecord,
        message_dict: dict[str, Any],
    ) -> None:
        super().add_fields(log_record, record, message_dict)
        log_record["ts"] = self.formatTime(record, self.datefmt)
        log_record["level"] = record.levelname
        log_record.pop("taskName", None)
        for key in list(log_record):
            if key.lower() in _SENSITIVE_KEYS:
                log_record[key] = "[redacted]"


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_RedactingFormatter("%(ts)s %(level)s %(name)s %(message)s"))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())
    # uvicorn duplicates records through its own handlers otherwise
    for noisy in ("uvicorn.access", "uvicorn.error", "httpx", "httpcore"):
        logging.getLogger(noisy).propagate = True
        logging.getLogger(noisy).handlers.clear()
    logging.getLogger("httpx").setLevel("WARNING")
    logging.getLogger("httpcore").setLevel("WARNING")


def truncate_user_text(text: str, level: int = logging.INFO) -> str | None:
    """User messages are logged only at DEBUG, and only truncated."""
    if level > logging.DEBUG:
        return None
    return text[:200]


class _ContextAdapter(logging.LoggerAdapter):  # type: ignore[type-arg]
    """Merges per-call ``extra`` with adapter context.

    The stdlib adapter *replaces* ``kwargs["extra"]`` with its own, which
    silently discards every structured field passed at the call site.
    """

    def process(
        self, msg: object, kwargs: MutableMapping[str, Any]
    ) -> tuple[object, MutableMapping[str, Any]]:
        merged = {**(self.extra or {}), **(kwargs.get("extra") or {})}
        kwargs["extra"] = merged
        return msg, kwargs


def get_logger(name: str, **context: Any) -> _ContextAdapter:
    return _ContextAdapter(logging.getLogger(name), context)


__all__ = [
    "ACTIVE_STREAMS",
    "ITERATIONS_EXHAUSTED",
    "LLM_DURATION",
    "RATE_LIMITED",
    "READINESS",
    "REGIONS_CACHE_AGE",
    "REGISTRY",
    "RERANK_FAILURES",
    "RETRIEVAL_SECONDS",
    "TOKENS",
    "TOOL_CALLS",
    "TOOL_DURATION",
    "TTFT",
    "TURNS",
    "TURN_SECONDS",
    "UPSTREAM_ERRORS",
    "configure_logging",
    "get_logger",
    "truncate_user_text",
]
