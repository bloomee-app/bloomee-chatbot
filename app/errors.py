"""Typed errors and the uniform HTTP error envelope."""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class ToolErrorCode(StrEnum):
    """Codes a tool may return to the model. Never leak internals through these."""

    INVALID_REGION = "invalid_region"
    INVALID_DATE = "invalid_date"
    UPSTREAM_UNAVAILABLE = "upstream_unavailable"
    UPSTREAM_TIMEOUT = "upstream_timeout"
    UPSTREAM_VALIDATION = "upstream_validation"
    RATE_LIMITED = "rate_limited"


class ApiErrorCode(StrEnum):
    BAD_REQUEST = "bad_request"
    MISSING_API_KEY = "missing_api_key"
    INVALID_API_KEY = "invalid_api_key"
    THREAD_NOT_FOUND = "thread_not_found"
    THREAD_BUSY = "thread_busy"
    VALIDATION_ERROR = "validation_error"
    INPUT_TOO_LONG = "input_too_long"
    RATE_LIMITED = "rate_limited"
    INTERNAL_ERROR = "internal_error"
    UPSTREAM_LLM_UNAVAILABLE = "upstream_llm_unavailable"
    SERVICE_DOWN = "service_down"


_STATUS_BY_CODE: dict[ApiErrorCode, int] = {
    ApiErrorCode.BAD_REQUEST: 400,
    ApiErrorCode.MISSING_API_KEY: 401,
    ApiErrorCode.INVALID_API_KEY: 403,
    ApiErrorCode.THREAD_NOT_FOUND: 404,
    ApiErrorCode.THREAD_BUSY: 409,
    ApiErrorCode.VALIDATION_ERROR: 422,
    ApiErrorCode.INPUT_TOO_LONG: 422,
    ApiErrorCode.RATE_LIMITED: 429,
    ApiErrorCode.INTERNAL_ERROR: 500,
    ApiErrorCode.UPSTREAM_LLM_UNAVAILABLE: 503,
    ApiErrorCode.SERVICE_DOWN: 503,
}


class BloomeeError(Exception):
    """Base for errors that map onto the HTTP error envelope."""

    code: ApiErrorCode = ApiErrorCode.INTERNAL_ERROR

    def __init__(self, message: str, *, extra: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.extra = extra or {}

    @property
    def status_code(self) -> int:
        return _STATUS_BY_CODE[self.code]

    def envelope(self, request_id: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "error": {"code": str(self.code), "message": self.message, "request_id": request_id}
        }
        body["error"].update(self.extra)
        return body


class BadRequestError(BloomeeError):
    code = ApiErrorCode.BAD_REQUEST


class ValidationFailedError(BloomeeError):
    code = ApiErrorCode.VALIDATION_ERROR


class MissingApiKeyError(BloomeeError):
    code = ApiErrorCode.MISSING_API_KEY


class InvalidApiKeyError(BloomeeError):
    code = ApiErrorCode.INVALID_API_KEY


class ThreadNotFoundError(BloomeeError):
    code = ApiErrorCode.THREAD_NOT_FOUND


class ThreadBusyError(BloomeeError):
    code = ApiErrorCode.THREAD_BUSY


class InputTooLongError(BloomeeError):
    code = ApiErrorCode.INPUT_TOO_LONG


class RateLimitedError(BloomeeError):
    code = ApiErrorCode.RATE_LIMITED

    def __init__(self, message: str, *, retry_after: int) -> None:
        super().__init__(message, extra={"retry_after": retry_after})
        self.retry_after = retry_after


class UpstreamLlmUnavailableError(BloomeeError):
    code = ApiErrorCode.UPSTREAM_LLM_UNAVAILABLE


def tool_error(code: ToolErrorCode, detail: str) -> dict[str, str]:
    """Build the structured payload a failing tool returns to the model.

    Detail text must be safe to show a user: no tracebacks, no internal hosts.
    """
    return {"error": str(code), "detail": detail}


__all__ = [
    "ApiErrorCode",
    "BadRequestError",
    "BloomeeError",
    "InputTooLongError",
    "InvalidApiKeyError",
    "MissingApiKeyError",
    "RateLimitedError",
    "ThreadBusyError",
    "ThreadNotFoundError",
    "ToolErrorCode",
    "UpstreamLlmUnavailableError",
    "ValidationFailedError",
    "tool_error",
]
