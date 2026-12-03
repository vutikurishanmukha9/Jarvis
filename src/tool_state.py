"""State carried by a Jarvis session and its tool calls."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import local
from typing import TYPE_CHECKING, Any, Iterator

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from PIL.Image import Image

    from src.core.permission_gate import BrowserPermissionGate
    from src.tools.browser import BrowserSessionState


@dataclass
class ToolState:
    browser: "BrowserSessionState | None" = None
    permission_gate: "BrowserPermissionGate | None" = None
    active_images: dict[str, dict[str, Any]] = field(default_factory=dict)
    annotated_images: "list[tuple[str, Image]]" = field(default_factory=list)
    figures: "list[Figure]" = field(default_factory=list)


_TOOL_STATE: ContextVar[ToolState | None] = ContextVar("jarvis_tool_state", default=None)
_LOCAL_STATE = local()


def get_tool_state() -> ToolState:
    state = _TOOL_STATE.get()
    if state is not None:
        return state
    if not hasattr(_LOCAL_STATE, "state"):
        _LOCAL_STATE.state = ToolState()
    return _LOCAL_STATE.state


@contextmanager
def tool_state_scope(state: ToolState) -> Iterator[None]:
    token = _TOOL_STATE.set(state)
    try:
        yield
    finally:
        _TOOL_STATE.reset(token)
