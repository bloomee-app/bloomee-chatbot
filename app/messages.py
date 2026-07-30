"""Message helpers shared by the graph and the API layer."""

from __future__ import annotations

from langchain_core.messages import BaseMessage


def message_text(message: BaseMessage) -> str:
    """Plain text of a message, flattening multi-part content."""
    content = message.content
    if isinstance(content, str):
        return content
    return " ".join(
        text
        for part in content
        if isinstance(part, dict) and part.get("type") == "text"
        for text in [str(part.get("text", ""))]
        if text
    )


__all__ = ["message_text"]
