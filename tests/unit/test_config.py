"""Settings validation and fail-fast behaviour."""

from __future__ import annotations

import pytest

from app.config import Settings


def _settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "openrouter_api_key": "or-test",
        "openai_api_key": "oa-test",
        "_env_file": None,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def test_defaults_match_the_parity_baseline() -> None:
    s = _settings()
    assert s.llm_model == "ibm-granite/granite-4.1-8b"
    assert s.embedding_model == "text-embedding-3-small"
    assert s.embedding_dimensions == 1536
    assert s.retrieval_top_n == 4, "final context size must stay at 4"
    assert s.retrieval_candidate_k == 12
    assert s.ndvi_api_base_url == "https://ai.bloomee.earth"


def test_completion_params_are_unset_by_default() -> None:
    # The source app sent no completion params; inventing values would change
    # behaviour relative to the baseline.
    s = _settings()
    assert s.llm_temperature is None
    assert s.llm_max_tokens is None


def test_candidate_k_must_not_be_below_top_n() -> None:
    with pytest.raises(ValueError, match="must be >="):
        _settings(retrieval_candidate_k=2, retrieval_top_n=4)


def test_top_n_must_be_positive() -> None:
    with pytest.raises(ValueError, match="retrieval_top_n"):
        _settings(retrieval_top_n=0)


def test_missing_llm_secrets_fail_fast() -> None:
    s = Settings(openrouter_api_key="", openai_api_key="", _env_file=None)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        s.validate_runtime()


def test_production_requires_dsn_and_api_keys() -> None:
    s = _settings(app_env="production", postgres_dsn="", api_keys="")
    with pytest.raises(ValueError) as exc:
        s.validate_runtime()
    assert "POSTGRES_DSN" in str(exc.value)
    assert "API_KEYS" in str(exc.value)


def test_production_rejects_wildcard_cors() -> None:
    s = _settings(
        app_env="production",
        postgres_dsn="postgresql://x",
        api_keys="k",
        cors_allow_origins="*",
    )
    with pytest.raises(ValueError, match="wildcard CORS"):
        s.validate_runtime()


def test_development_tolerates_absent_dsn_and_keys() -> None:
    _settings(app_env="development").validate_runtime()


def test_api_key_set_parses_and_trims() -> None:
    s = _settings(api_keys=" a , b ,, c ")
    assert s.api_key_set == frozenset({"a", "b", "c"})
    assert s.auth_required is True


def test_auth_not_required_when_no_keys_configured() -> None:
    assert _settings(api_keys="").auth_required is False


def test_cors_origin_list_parses() -> None:
    s = _settings(cors_allow_origins="https://a.test, https://b.test")
    assert s.cors_origin_list == ["https://a.test", "https://b.test"]
