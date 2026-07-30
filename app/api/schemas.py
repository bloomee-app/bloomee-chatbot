"""Request and response models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    thread_id: str | None = None
    stream: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class CitationModel(BaseModel):
    index: int
    doc_id: str
    title: str
    source: str
    page: int | None = None
    snippet: str
    score: float | None = None


class ToolCallModel(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    duration_ms: int | None = None
    ok: bool = True
    error: str | None = None


class UsageModel(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatResponse(BaseModel):
    thread_id: str
    message_id: str
    message: str
    citations: list[CitationModel] = Field(default_factory=list)
    tool_calls: list[ToolCallModel] = Field(default_factory=list)
    usage: UsageModel = Field(default_factory=UsageModel)
    degraded: list[str] = Field(default_factory=list)


class ThreadMessage(BaseModel):
    role: Literal["user", "assistant", "tool"]
    content: str
    tool_calls: list[ToolCallModel] = Field(default_factory=list)


class ThreadResponse(BaseModel):
    thread_id: str
    messages: list[ThreadMessage]


class OpenAIMessage(BaseModel):
    role: str
    content: str | list[dict[str, Any]] | None = None


class OpenAIChatRequest(BaseModel):
    messages: list[OpenAIMessage]
    model: str | None = None
    stream: bool = False
    user: str | None = None


__all__ = [
    "ChatRequest",
    "ChatResponse",
    "CitationModel",
    "OpenAIChatRequest",
    "OpenAIMessage",
    "ThreadMessage",
    "ThreadResponse",
    "ToolCallModel",
    "UsageModel",
]
