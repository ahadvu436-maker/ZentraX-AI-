from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, EmailStr, Field

class UserUpdateRequest(BaseModel):
    full_name: Optional[str] = Field(default=None, max_length=120)
    email: Optional[EmailStr] = None
