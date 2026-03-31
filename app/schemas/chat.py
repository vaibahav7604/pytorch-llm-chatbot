# app/schemas/chat.py
from pydantic import BaseModel, Field, field_validator
from typing import Optional
import re


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    session_id: Optional[str] = Field(default="default", max_length=64)

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, v):
        if not v.strip():
            raise ValueError("Message cannot be blank or whitespace only")
        return v.strip()  # clean leading/trailing whitespace

    @field_validator("session_id")
    @classmethod
    def session_id_alphanumeric(cls, v):
        if not re.match(r"^[a-zA-Z0-9_-]+$", v):
            raise ValueError("session_id must be alphanumeric (underscores and hyphens allowed)")
        return v


class ChatResponse(BaseModel):
    response: str
    session_id: str
    status: str = "success"


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str