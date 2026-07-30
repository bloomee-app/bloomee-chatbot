"""Server-sent event encoding.

Ordering contract, asserted in the integration suite:

    message.start → (tool.start, tool.end)* → message.delta* → citations → done

A stream ends with exactly one of ``done`` or ``error`` -- never both, never
neither.
"""

from __future__ import annotations

import json
from enum import StrEnum
from typing import Any

HEARTBEAT = ": heartbeat\n\n"
HEARTBEAT_INTERVAL_SECONDS = 15.0


class Event(StrEnum):
    MESSAGE_START = "message.start"
    TOOL_START = "tool.start"
    TOOL_END = "tool.end"
    MESSAGE_DELTA = "message.delta"
    CITATIONS = "citations"
    DONE = "done"
    ERROR = "error"


#: Events that terminate a stream.
TERMINAL = frozenset({Event.DONE, Event.ERROR})


def encode(event: Event, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"


__all__ = ["HEARTBEAT", "HEARTBEAT_INTERVAL_SECONDS", "TERMINAL", "Event", "encode"]
