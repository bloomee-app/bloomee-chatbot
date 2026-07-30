"""Application settings.

Values are environment-overridable. Required secrets are validated at import of
``get_settings()`` so the process fails fast rather than at first request.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

AppEnv = Literal["development", "staging", "production"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    app_env: AppEnv = "development"
    log_level: str = "INFO"
    version: str = "1.0.0"

    # --- LLM -------------------------------------------------------------
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_model: str = "ibm-granite/granite-4.1-8b"
    # Deliberately unset by default: the source app sent no completion params.
    # Inventing values would change behaviour relative to the parity baseline.
    llm_temperature: float | None = None
    llm_max_tokens: int | None = None
    llm_timeout_seconds: float = 60.0
    agent_max_iterations: int = 5

    # --- Embeddings ------------------------------------------------------
    openai_api_key: str = ""
    openai_base_url: str | None = None
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    embedding_batch_size: int = 64

    # --- Rerank ----------------------------------------------------------
    rerank_enabled: bool = True
    rerank_model: str = "nvidia/llama-nemotron-rerank-vl-1b-v2:free"
    rerank_fallback_model: str | None = "cohere/rerank-v3.5"
    rerank_timeout_seconds: float = 10.0

    # --- Retrieval -------------------------------------------------------
    qdrant_url: str = "http://qdrant:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "bloomee_knowledge"
    retrieval_candidate_k: int = 12
    retrieval_top_n: int = 4
    context_max_tokens: int = 2000

    # --- State -----------------------------------------------------------
    postgres_dsn: str = ""
    history_max_turns: int = 8
    thread_ttl_days: int = 30
    postgres_pool_size: int = 10
    # Advisory locks are held for a whole turn, so they get their own pool;
    # sharing the checkpointer's would let concurrent turns strand every
    # connection and block the very writes they are protecting.
    postgres_lock_pool_size: int = 20

    # --- Upstream NDVI ---------------------------------------------------
    ndvi_api_base_url: str = "https://ai.bloomee.earth"
    ndvi_api_timeout_seconds: float = 20.0
    ndvi_api_connect_timeout_seconds: float = 5.0
    ndvi_api_retries: int = 2
    regions_cache_ttl_seconds: int = 900

    # Upstream forecast cost scales with the horizon (measured ~1.2s per requested
    # day: 7d~12s, 14d~21s, 30d~35s, 90d>180s), so a flat read timeout would fail
    # every horizon past about a fortnight. Budget per day instead.
    ndvi_forecast_timeout_base_seconds: float = 15.0
    ndvi_forecast_timeout_per_day_seconds: float = 2.0
    ndvi_forecast_timeout_max_seconds: float = 200.0

    def forecast_timeout(self, days: int) -> float:
        return min(
            self.ndvi_forecast_timeout_max_seconds,
            self.ndvi_forecast_timeout_base_seconds
            + days * self.ndvi_forecast_timeout_per_day_seconds,
        )

    # --- API -------------------------------------------------------------
    api_keys: str = ""
    # Open access has to be asked for. Deriving it from "no keys configured"
    # means a failed env injection silently serves an unauthenticated API.
    allow_anonymous: bool = False
    cors_allow_origins: str = "https://bloomee.earth,https://www.bloomee.earth"
    rate_limit_per_minute: int = 30
    rate_limit_burst: int = 10
    max_input_chars: int = 4000

    # --- Observability ---------------------------------------------------
    langchain_tracing_v2: bool = False
    langchain_api_key: str | None = None
    metrics_enabled: bool = True

    @field_validator("retrieval_top_n")
    @classmethod
    def _top_n_positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError("retrieval_top_n must be >= 1")
        return v

    @model_validator(mode="after")
    def _candidate_k_gte_top_n(self) -> Settings:
        if self.retrieval_candidate_k < self.retrieval_top_n:
            raise ValueError(
                f"retrieval_candidate_k ({self.retrieval_candidate_k}) must be >= "
                f"retrieval_top_n ({self.retrieval_top_n})"
            )
        return self

    @property
    def api_key_set(self) -> frozenset[str]:
        return frozenset(k.strip() for k in self.api_keys.split(",") if k.strip())

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]

    @property
    def auth_required(self) -> bool:
        return bool(self.api_key_set)

    def validate_runtime(self) -> None:
        """Fail fast on missing configuration. Called from the app lifespan.

        Kept separate from field validation so tests can build a Settings object
        without a full production environment.
        """
        missing: list[str] = []
        if not self.openrouter_api_key:
            missing.append("OPENROUTER_API_KEY")
        if not self.openai_api_key:
            missing.append("OPENAI_API_KEY")

        if not self.api_keys and not self.allow_anonymous:
            missing.append("API_KEYS (or set ALLOW_ANONYMOUS=true deliberately)")

        if self.app_env == "production":
            if not self.postgres_dsn:
                missing.append("POSTGRES_DSN")
            if "*" in self.cors_origin_list:
                raise ValueError("wildcard CORS origin is not permitted when APP_ENV=production")

        if missing:
            raise ValueError(f"missing required configuration: {', '.join(missing)}")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    """Test helper -- drop the memoised Settings instance.

    Tolerates ``get_settings`` having been monkeypatched, which removes the
    lru_cache wrapper.
    """
    clear = getattr(get_settings, "cache_clear", None)
    if clear is not None:
        clear()


settings_field_count: int = len(Settings.model_fields)

__all__ = ["Settings", "get_settings", "reset_settings_cache", "settings_field_count"]
