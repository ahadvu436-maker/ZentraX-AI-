from __future__ import annotations
import uuid
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, ConfigDict

class AdminUserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    email: str
    full_name: Optional[str] = None
    is_active: bool = True
    is_superuser: bool = False
    created_at: Optional[datetime] = None

class AdminUserListResponse(BaseModel):
    users: list[AdminUserResponse] = []
    total: int = 0

class AdminUserUpdateRequest(BaseModel):
    is_active: Optional[bool] = None
    is_superuser: Optional[bool] = None

class SystemMetricsResponse(BaseModel):
    total_users: int = 0
    total_conversations: int = 0
    total_messages: int = 0
    total_documents: int = 0
    timestamp: datetime
