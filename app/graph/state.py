"""Graph state.

Only ``messages`` is persisted by the checkpointer. Context and citations are
recomputed every turn, so a corpus change takes effect immediately on existing
threads rather than being frozen into history.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class ChatState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    context_block: str
    citations: list[dict[str, Any]]
    degraded: list[str]
    now_utc: datetime
    iterations: int


__all__ = ["ChatState"]
