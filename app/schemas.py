"""Schemas (Pydantic) da API do chatbot."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    session_id: str = Field(default="default", max_length=100)


class ChatResponse(BaseModel):
    answer: str
    source: str | None = None
    score: float | None = None
    message_id: int
    session_id: str
    found: bool


class HistoryMessage(BaseModel):
    id: int
    role: str
    content: str
    source: str | None = None
    created_at: str | None = None


class FeedbackRequest(BaseModel):
    message_id: int
    useful: bool
    comment: str | None = None


class KnowledgeEntry(BaseModel):
    id: str
    category: str
    question: str
    answer: str
    source: str
