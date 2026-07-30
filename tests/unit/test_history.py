"""History windowing.

The load-bearing property: an AIMessage carrying tool_calls and its ToolMessages
are never separated. Splitting them produces a hard 400 from OpenAI-compatible
endpoints.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from app.graph.history import (
    build_retrieval_query,
    group_messages,
    latest_human_text,
    previous_human_text,
    window,
)


def _tool_turn(user: str, tool: str, call_id: str, answer: str) -> list[BaseMessage]:
    return [
        HumanMessage(content=user),
        AIMessage(
            content="",
            tool_calls=[{"name": tool, "args": {}, "id": call_id, "type": "tool_call"}],
        ),
        ToolMessage(content='{"ok": true}', tool_call_id=call_id, name=tool),
        AIMessage(content=answer),
    ]


def _plain_turn(user: str, answer: str) -> list[BaseMessage]:
    return [HumanMessage(content=user), AIMessage(content=answer)]


def openai_violations(messages: list[BaseMessage]) -> list[str]:
    """Independent oracle: the rule an OpenAI-compatible endpoint enforces.

    Written from the API contract rather than from the implementation. An earlier
    version of this helper was a line-for-line copy of the guard it validated, so
    it agreed with the guard's blind spot and could never fail.

    Rule: every AIMessage carrying tool_calls must be followed immediately by
    ToolMessages covering every one of its tool_call_ids, and no ToolMessage may
    appear without a request.
    """
    problems: list[str] = []
    requested: set[str] = set()

    for i, m in enumerate(messages):
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            ids = {str(c["id"]) for c in m.tool_calls}
            requested |= ids
            answered: set[str] = set()
            for follower in messages[i + 1 :]:
                if not isinstance(follower, ToolMessage):
                    break
                answered.add(str(follower.tool_call_id))
            if missing := ids - answered:
                problems.append(f"idx {i}: tool_calls {sorted(missing)} unanswered")
        elif isinstance(m, ToolMessage) and str(m.tool_call_id) not in requested:
            problems.append(f"idx {i}: ToolMessage {m.tool_call_id} has no request")

    return problems


def _pairs_intact(messages: list[BaseMessage]) -> bool:
    return not openai_violations(messages)


# --- grouping -----------------------------------------------------------


def test_tool_call_and_result_form_one_group() -> None:
    groups = group_messages(_tool_turn("q", "t", "c1", "a"))
    assert [len(g) for g in groups] == [1, 2, 1]


def test_plain_messages_are_singleton_groups() -> None:
    assert [len(g) for g in group_messages(_plain_turn("q", "a"))] == [1, 1]


def test_parallel_tool_calls_stay_together() -> None:
    messages: list[BaseMessage] = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "a", "args": {}, "id": "1", "type": "tool_call"},
                {"name": "b", "args": {}, "id": "2", "type": "tool_call"},
            ],
        ),
        ToolMessage(content="{}", tool_call_id="1", name="a"),
        ToolMessage(content="{}", tool_call_id="2", name="b"),
    ]
    assert [len(g) for g in group_messages(messages)] == [3]


# --- windowing ----------------------------------------------------------


def test_recent_turns_are_kept() -> None:
    history: list[BaseMessage] = []
    for i in range(10):
        history += _plain_turn(f"q{i}", f"a{i}")

    kept = window(history, max_turns=3)
    humans = [m.content for m in kept if isinstance(m, HumanMessage)]
    assert latest_human_text(kept) == "q9"
    assert humans == ["q7", "q8", "q9"]


def test_long_thread_is_trimmed() -> None:
    history: list[BaseMessage] = []
    for i in range(20):
        history += _plain_turn(f"q{i}", f"a{i}")

    kept = window(history, max_turns=8)
    humans = [m for m in kept if isinstance(m, HumanMessage)]
    assert len(humans) == 8
    assert len(kept) == 16
    # The window opens on a user turn, never on a reply to something outside it.
    assert isinstance(kept[0], HumanMessage)


def test_tool_pairs_are_never_split_across_a_long_thread() -> None:
    history: list[BaseMessage] = []
    for i in range(20):
        history += _tool_turn(f"q{i}", "predict", f"call_{i}", f"a{i}")

    for max_turns in range(1, 12):
        kept = window(history, max_turns=max_turns)
        assert _pairs_intact(kept), f"orphaned tool message at max_turns={max_turns}"


def test_window_never_starts_with_an_orphaned_tool_message() -> None:
    history: list[BaseMessage] = _tool_turn("q0", "t", "c0", "a0") + _plain_turn("q1", "a1")
    kept = window(history, max_turns=1)
    assert not isinstance(kept[0], ToolMessage)
    assert _pairs_intact(kept)


def test_partially_answered_parallel_calls_are_repaired() -> None:
    """One of two parallel calls answered: the pair is unusable, so it must go."""
    history: list[BaseMessage] = [
        HumanMessage(content="q"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "a", "args": {}, "id": "1", "type": "tool_call"},
                {"name": "b", "args": {}, "id": "2", "type": "tool_call"},
            ],
        ),
        ToolMessage(content="{}", tool_call_id="1", name="a"),
        AIMessage(content="done"),
    ]
    assert openai_violations(history), "the fixture itself must be invalid"
    assert not openai_violations(window(history, max_turns=8))


def test_unanswered_tool_call_is_repaired() -> None:
    """The shape an exhausted iteration loop used to persist."""
    history: list[BaseMessage] = [
        HumanMessage(content="q"),
        AIMessage(
            content="", tool_calls=[{"name": "t", "args": {}, "id": "z", "type": "tool_call"}]
        ),
        AIMessage(content="I could not complete that lookup."),
        HumanMessage(content="follow up"),
    ]
    assert openai_violations(history)
    repaired = window(history, max_turns=8)
    assert not openai_violations(repaired)
    # The surrounding conversation must survive the repair.
    assert [m.content for m in repaired if isinstance(m, HumanMessage)] == ["q", "follow up"]


def test_a_stray_tool_message_does_not_erase_preceding_context() -> None:
    history: list[BaseMessage] = [
        *_plain_turn("q0", "a0"),
        *_plain_turn("q1", "a1"),
        ToolMessage(content="{}", tool_call_id="ghost", name="t"),
        *_plain_turn("q2", "a2"),
    ]
    kept = window(history, max_turns=8)
    humans = [m.content for m in kept if isinstance(m, HumanMessage)]
    assert humans == ["q0", "q1", "q2"], "only the stray message should be removed"
    assert not openai_violations(kept)


def test_zero_turns_yields_nothing() -> None:
    assert window(_plain_turn("q", "a"), max_turns=0) == []


def test_empty_history() -> None:
    assert window([], max_turns=8) == []


# --- retrieval query ----------------------------------------------------


def test_first_turn_uses_the_raw_question() -> None:
    messages: list[BaseMessage] = [HumanMessage(content="what is a superbloom?")]
    assert build_retrieval_query(messages) == "what is a superbloom?"


def test_follow_up_prepends_the_previous_turn() -> None:
    messages: list[BaseMessage] = [
        HumanMessage(content="what is a superbloom?"),
        AIMessage(content="A dense wildflower bloom."),
        HumanMessage(content="how is it measured?"),
    ]
    query = build_retrieval_query(messages)
    assert "superbloom" in query and "measured" in query


def test_retrieval_query_is_bounded() -> None:
    messages: list[BaseMessage] = [
        HumanMessage(content="x" * 5000),
        AIMessage(content="a"),
        HumanMessage(content="y" * 5000),
    ]
    assert len(build_retrieval_query(messages)) <= 500


def test_previous_human_text_is_empty_on_a_first_turn() -> None:
    assert previous_human_text([HumanMessage(content="only")]) == ""


def test_text_extraction_handles_structured_content() -> None:
    messages: list[BaseMessage] = [
        HumanMessage(content=[{"type": "text", "text": "hello"}])  # type: ignore[list-item]
    ]
    assert latest_human_text(messages) == "hello"
