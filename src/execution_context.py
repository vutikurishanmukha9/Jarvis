"""Ownership and work limits shared by the agent and its tools."""

import hashlib
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path


class ExecutionStopped(RuntimeError):
    """A deadline or an explicit cancellation stopped work."""


@dataclass(frozen=True)
class ExecutionContext:
    owner: str = "local"
    workspace: Path | None = None
    deadline: float | None = None
    cancelled: Callable[[], bool] | None = None
    artifact: Callable[[Path, str], None] | None = None
    effect: Callable[[], None] | None = None


_DEFAULT_CONTEXT = ExecutionContext()
_CONTEXT = ContextVar("jarvis_execution", default=_DEFAULT_CONTEXT)


def current_execution() -> ExecutionContext:
    return _CONTEXT.get()


@contextmanager
def execution_scope(**changes) -> Iterator[None]:
    token = _CONTEXT.set(replace(_CONTEXT.get(), **changes))
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def owner_directory(parent: Path, owner: str) -> Path:
    root = parent.resolve()
    digest = hashlib.sha256(owner.encode()).hexdigest()[:32]
    path = root / digest
    if parent.is_symlink() or path.is_symlink() or path.resolve() != path:
        raise ValueError("Owner storage must be a regular directory.")
    return path


def active_workspace(default: Path) -> Path:
    context = current_execution()
    if context.workspace is not None:
        return context.workspace
    if context.owner == "local":
        return default
    return owner_directory(default.parent / "private-workspaces", context.owner)


def private_data_file(default: Path) -> Path:
    owner = current_execution().owner
    if owner == "local":
        return default
    return owner_directory(default.parent / "owners", owner) / default.name


def remaining_timeout(maximum: float) -> float:
    context = current_execution()
    if context.cancelled is not None and context.cancelled():
        raise ExecutionStopped("Mission cancelled.")
    if context.deadline is not None:
        remaining = context.deadline - time.monotonic()
        if remaining <= 0:
            raise ExecutionStopped("Mission deadline exceeded.")
        return min(maximum, remaining)
    return maximum
