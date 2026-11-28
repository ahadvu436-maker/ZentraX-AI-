"""Compatibility wrapper over app.services.toolkit_service."""
from __future__ import annotations

from typing import Any
from app.services.toolkit_service import (
    PermissionLevel,
    ToolContext,
    ToolExecutionError,
    ToolNotFoundError,
    ToolPermissionError,
    ToolRegistry,
    ToolValidationError,
    ToolkitService,
)

ToolAuthorizationError = ToolPermissionError

_registry = ToolRegistry()
_service = ToolkitService(_registry)


def list_tools(*args: Any, **kwargs: Any):
    return _service.list_tools(*args, **kwargs)


async def execute_tool(*args: Any, **kwargs: Any):
    return await _service.execute(*args, **kwargs)


__all__ = [
    "ToolAuthorizationError",
    "ToolExecutionError",
    "ToolNotFoundError",
    "ToolPermissionError",
    "ToolValidationError",
    "ToolkitService",
    "ToolRegistry",
    "ToolContext",
    "PermissionLevel",
    "list_tools",
    "execute_tool",
]
