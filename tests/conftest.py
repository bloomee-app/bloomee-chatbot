"""Shared fixtures."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.config import Settings

#: Every date assertion is relative to this instant.
FROZEN_NOW = datetime(2026, 7, 30, 0, 0, 0, tzinfo=UTC)
FROZEN_TODAY = "2026-07-30"


@pytest.fixture
def frozen_now() -> datetime:
    return FROZEN_NOW


@pytest.fixture
def now_provider() -> object:
    def _now() -> datetime:
        return FROZEN_NOW

    return _now


@pytest.fixture
def settings() -> Settings:
    return Settings(
        openrouter_api_key="or-test",
        openai_api_key="oa-test",
        ndvi_api_base_url="https://ndvi.test",
        ndvi_api_retries=2,
        qdrant_url="http://qdrant.test:6333",
        allow_anonymous=True,
        _env_file=None,  # type: ignore[call-arg]
    )
