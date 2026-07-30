"""Conversation history windowing.

The invariant that matters: an AIMessage carrying tool_calls and the ToolMessages
answering it move together. Splitting that pair produces a hard 400 from
OpenAI-compatible endpoints, so the window boundary is always moved earlier
rather than cutting through a group.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from app.messages import message_text


def _has_tool_calls(message: BaseMessage) -> bool:
    return bool(getattr(message, "tool_calls", None))


def group_messages(messages: list[BaseMessage]) -> list[list[BaseMessage]]:
    """Split history into atomic groups that must not be broken apart.

    A group is either a single standalone message, or an AIMessage with
    tool_calls followed by the ToolMessages that answer it (and the final
    AIMessage that consumes them, when present).
    """
    groups: list[list[BaseMessage]] = []
    i = 0
    while i < len(messages):
        message = messages[i]
        if isinstance(message, AIMessage) and _has_tool_calls(message):
            group: list[BaseMessage] = [message]
            i += 1
            while i < len(messages) and isinstance(messages[i], ToolMessage):
                group.append(messages[i])
                i += 1
            groups.append(group)
            continue
        groups.append([message])
        i += 1
    return groups


def _orphaned_tool_messages(messages: list[BaseMessage]) -> bool:
    """True when a ToolMessage has no preceding AIMessage requesting it."""
    pending: set[str] = set()
    for message in messages:
        if isinstance(message, AIMessage) and _has_tool_calls(message):
            pending.update(str(c.get("id")) for c in message.tool_calls)
        elif isinstance(message, ToolMessage) and str(message.tool_call_id) not in pending:
            return True
    return False


def unanswered_tool_calls(messages: list[BaseMessage]) -> set[str]:
    """Tool-call ids that were requested but never answered.

    The mirror of ``_orphaned_tool_messages``. A history carrying one of these is
    rejected outright by OpenAI-compatible endpoints, so it must be repaired
    rather than sent.
    """
    requested: dict[str, None] = {}
    answered: set[str] = set()
    for message in messages:
        if isinstance(message, AIMessage) and _has_tool_calls(message):
            for call in message.tool_calls:
                requested[str(call.get("id"))] = None
        elif isinstance(message, ToolMessage):
            answered.add(str(message.tool_call_id))
    return set(requested) - answered


def drop_unanswered_tool_calls(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Remove AIMessages whose tool calls were never answered.

    Self-heals threads written before the responder learned to close the loop.
    """
    orphans = unanswered_tool_calls(messages)
    if not orphans:
        return messages
    return [
        m
        for m in messages
        if not (
            isinstance(m, AIMessage)
            and _has_tool_calls(m)
            and any(str(c.get("id")) in orphans for c in m.tool_calls)
        )
    ]


def window(messages: list[BaseMessage], *, max_turns: int) -> list[BaseMessage]:
    """Keep the most recent ``max_turns`` human/AI exchanges.

    Tool groups are preserved whole; the cut moves earlier when it would land
    inside one.
    """
    if max_turns <= 0 or not messages:
        return []

    groups = group_messages(messages)

    kept: list[list[BaseMessage]] = []
    human_seen = 0
    for group in reversed(groups):
        if isinstance(group[0], HumanMessage):
            human_seen += 1
            if human_seen > max_turns:
                break
        kept.append(group)

    flattened = [m for group in reversed(kept) for m in group]

    # Start on a human turn: walking backwards can otherwise pick up the trailing
    # assistant message of the turn just outside the window, leaving a reply with
    # nothing it replies to.
    first_human = next((i for i, m in enumerate(flattened) if isinstance(m, HumanMessage)), None)
    flattened = flattened[first_human:] if first_human is not None else flattened

    return repair(flattened)


def repair(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Make a message list acceptable to an OpenAI-compatible endpoint.

    Both directions have to hold: a ToolMessage needs a request, and a request
    needs a response. Offenders are removed surgically -- an earlier version
    truncated from the front, so one stray ToolMessage in the middle silently
    discarded every message before it.
    """
    # Run to a fixed point: removing an AIMessage with an unanswered call
    # orphans the results of its *answered* siblings, which then need removing
    # too. One pass leaves the list still invalid.
    cleaned = list(messages)
    for _ in range(len(messages) + 1):
        requested: set[str] = set()
        for message in cleaned:
            if isinstance(message, AIMessage) and _has_tool_calls(message):
                requested.update(str(c.get("id")) for c in message.tool_calls)

        without_orphans = [
            m
            for m in cleaned
            if not (isinstance(m, ToolMessage) and str(m.tool_call_id) not in requested)
        ]
        repaired = drop_unanswered_tool_calls(without_orphans)
        if repaired == cleaned:
            return repaired
        cleaned = repaired
    return cleaned


def latest_human_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message_text(message)
    return ""


def previous_human_text(messages: list[BaseMessage]) -> str:
    """The human turn before the latest one, if any."""
    seen = 0
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            seen += 1
            if seen == 2:
                return message_text(message)
    return ""


def build_retrieval_query(messages: list[BaseMessage], *, max_chars: int = 500) -> str:
    """Retrieval query for this turn.

    A first turn uses the raw question. Follow-ups prepend the previous human
    turn so a pronoun-only message ("what about next week?") still retrieves
    something useful. Deliberately a concatenation, not an extra model call.
    """
    latest = latest_human_text(messages)
    previous = previous_human_text(messages)
    if not previous:
        return latest[:max_chars]
    return f"{previous} {latest}"[:max_chars]


__all__ = [
    "build_retrieval_query",
    "drop_unanswered_tool_calls",
    "group_messages",
    "latest_human_text",
    "previous_human_text",
    "repair",
    "unanswered_tool_calls",
    "window",
]
