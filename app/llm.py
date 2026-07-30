"""LLM client.

OpenRouter is OpenAI-compatible, so ChatOpenAI with a custom base_url is enough;
no provider-specific package is needed.
"""

from __future__ import annotations

from typing import Any

from langchain_openai import ChatOpenAI

from app.config import Settings


def build_llm(settings: Settings) -> ChatOpenAI:
    kwargs: dict[str, Any] = {
        "model": settings.llm_model,
        "base_url": settings.openrouter_base_url,
        "api_key": settings.openrouter_api_key,
        "timeout": settings.llm_timeout_seconds,
        "max_retries": 2,
        "default_headers": {
            "HTTP-Referer": "https://bloomee.earth",
            "X-Title": "Bloomee Chatbot",
        },
    }
    # Only sent when explicitly configured: the app this was ported from sent no
    # completion params, and defaulting them would change behaviour against the
    # comparison baseline.
    if settings.llm_temperature is not None:
        kwargs["temperature"] = settings.llm_temperature
    if settings.llm_max_tokens is not None:
        kwargs["max_tokens"] = settings.llm_max_tokens
    return ChatOpenAI(**kwargs)


__all__ = ["build_llm"]
