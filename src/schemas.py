"""Pydantic v2 schema definitions mirroring the RAG service API contract."""

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """Request payload for the ask endpoint (Contract: Ask Request)."""

    question: str = Field(..., min_length=1, max_length=1000)


class Citation(BaseModel):
    """Supporting source citation included in an answer (Contract: Citation)."""

    doc_id: str
    section: str
    quote: str


class AskResponse(BaseModel):
    """Response payload returned by the ask endpoint (Contract: Ask Response)."""

    question: str
    answered: bool
    answer: str
    citations: list[Citation]


class HealthResponse(BaseModel):
    """Response payload returned by the health check endpoint (Contract: Health Response)."""

    status: str


class ErrorResponse(BaseModel):
    """Standard error payload returned on failed requests (Contract: Error Response)."""

    error: str