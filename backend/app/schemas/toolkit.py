from __future__ import annotations
from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, Field

class ToolInfo(BaseModel):
    name: str
    description: str = ""
    parameters_schema: dict[str, Any] = Field(default_factory=dict)

class ToolListResponse(BaseModel):
    tools: list[ToolInfo] = []

class ToolExecuteRequest(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)

class ToolExecuteResponse(BaseModel):
    tool_name: str
    success: bool
    output: Any = None
    executed_at: datetime
