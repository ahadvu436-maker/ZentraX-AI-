from __future__ import annotations
import uuid
from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, ConfigDict, Field

class SendMessageRequest(BaseModel):
    content: str = Field(min_length=1)
    conversation_id: Optional[uuid.UUID] = None

class MessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    conversation_id: uuid.UUID
    sender_type: str
    content: str
    token_usage: Optional[int] = None
    created_at: Optional[datetime] = None

class ConversationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    title: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

class ConversationHistoryResponse(BaseModel):
    conversation: ConversationResponse
    messages: list[MessageResponse] = []

class SendMessageResponse(BaseModel):
    conversation_id: uuid.UUID
    user_message: MessageResponse
    ai_message: MessageResponse
