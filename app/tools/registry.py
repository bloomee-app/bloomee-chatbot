"""The bound tool set.

Exactly four tools, with names fixed by the prompt. ``TOOL_NAMES`` is asserted in
the parity suite -- adding a fifth tool or renaming one is a behavioural change,
not a refactor.
"""

from __future__ import annotations

from app.tools.ndvi_tools import (
    TOOL_CURRENT_TIME,
    TOOL_FORECAST,
    TOOL_LIST_REGIONS,
    TOOL_PREDICT,
    build_tools,
)

TOOL_NAMES: frozenset[str] = frozenset(
    {TOOL_CURRENT_TIME, TOOL_LIST_REGIONS, TOOL_PREDICT, TOOL_FORECAST}
)

__all__ = [
    "TOOL_CURRENT_TIME",
    "TOOL_FORECAST",
    "TOOL_LIST_REGIONS",
    "TOOL_NAMES",
    "TOOL_PREDICT",
    "build_tools",
]
