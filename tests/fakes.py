"""Test doubles for the graph: a scriptable chat model and stub subsystems."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Sequence
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from app.rag.retriever import RetrievalResult


class ScriptedChatModel(BaseChatModel):
    """Replays a fixed list of AIMessages, recording what it was sent.

    Lets graph behaviour be asserted without a live model, whose tool choices
    would vary between runs.
    """

    responses: list[AIMessage] = []
    calls: list[list[BaseMessage]] = []
    bound_tools: list[Any] = []

    model_config = {"arbitrary_types_allowed": True}

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChatModel:
        self.bound_tools = list(tools)
        return self

    def _generate(
        self, messages: list[BaseMessage], stop: list[str] | None = None, **kwargs: Any
    ) -> ChatResult:
        self.calls.append(list(messages))
        index = min(len(self.calls) - 1, len(self.responses) - 1)
        scripted = self.responses[index] if self.responses else AIMessage(content="")
        # A fresh id per reply: add_messages dedupes by id, so replaying the same
        # object would overwrite the previous turn instead of appending to it.
        reply = AIMessage(
            content=scripted.content,
            tool_calls=[dict(c) for c in (scripted.tool_calls or [])],
            id=str(uuid.uuid4()),
        )
        return ChatResult(generations=[ChatGeneration(message=reply)])

    async def _agenerate(
        self, messages: list[BaseMessage], stop: list[str] | None = None, **kwargs: Any
    ) -> ChatResult:
        return self._generate(messages, stop, **kwargs)

    async def _astream(
        self, messages: list[BaseMessage], stop: list[str] | None = None, **kwargs: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        """Emit the scripted reply word by word.

        Without this the double returns one whole message and any assertion
        about incremental streaming passes vacuously.
        """
        result = self._generate(messages, stop, **kwargs)
        reply = result.generations[0].message
        assert isinstance(reply, AIMessage)

        if reply.tool_calls:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_calls=reply.tool_calls,
                    id=reply.id,  # type: ignore[arg-type]
                )
            )
            return

        words = str(reply.content).split(" ")
        for i, word in enumerate(words):
            text = word if i == len(words) - 1 else word + " "
            yield ChatGenerationChunk(message=AIMessageChunk(content=text, id=reply.id))

    @property
    def last_system_message(self) -> str:
        if not self.calls:
            return ""
        return str(self.calls[-1][0].content)


class StubRetriever:
    """Returns fixed documents, or simulates a degraded/empty retrieval."""

    def __init__(
        self,
        documents: list[Document] | None = None,
        degraded: list[str] | None = None,
    ) -> None:
        self.documents = documents if documents is not None else _default_docs()
        self.degraded = degraded or []
        self.queries: list[str] = []

    async def retrieve(self, query: str) -> RetrievalResult:
        self.queries.append(query)
        return RetrievalResult(list(self.documents), list(self.degraded))


def _default_docs() -> list[Document]:
    return [
        Document(
            page_content=f"Reference passage {i} about bloom detection from orbit.",
            metadata={
                "doc_id": f"doc_{i}",
                "title": f"Paper {i}",
                "source": f"paper_{i}.pdf",
                "page": i + 1,
                "rerank_score": 0.9 - i / 20,
            },
        )
        for i in range(4)
    ]


def tool_call(name: str, args: dict[str, Any], call_id: str = "call_1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


__all__ = ["ScriptedChatModel", "StubRetriever", "tool_call"]
