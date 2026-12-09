"""FastAPI application entry point for the policy RAG service."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.answer import GroundingError, answer
from src.generate import ModelProviderError
from src.ingest import ingest_policies
from src.retrieve import build_index
from src.schemas import AskRequest, AskResponse, ErrorResponse, HealthResponse

POLICIES_DIR = Path(__file__).resolve().parent.parent / "policies"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build the BM25 index once at startup and store it on app.state."""
    chunks = ingest_policies(POLICIES_DIR)
    app.state.index = build_index(chunks)
    yield


app = FastAPI(title="Policy RAG Service", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    messages = [
        f"{'.'.join(str(loc) for loc in err.get('loc', ()))}: {err.get('msg', 'invalid input')}"
        for err in exc.errors()
    ]
    payload = ErrorResponse(error="; ".join(messages) if messages else "validation error")
    return JSONResponse(status_code=422, content=payload.model_dump())


@app.exception_handler(GroundingError)
async def grounding_exception_handler(
    _request: Request, exc: GroundingError
) -> JSONResponse:
    payload = ErrorResponse(error=exc.error or "could not ground citation")
    return JSONResponse(status_code=500, content=payload.model_dump())


@app.exception_handler(ModelProviderError)
@app.exception_handler(TimeoutError)
async def provider_exception_handler(_request, _exc) -> JSONResponse:
    message = str(_exc) or "model provider unavailable"
    payload = ErrorResponse(error=message[:300])  # cap length
    return JSONResponse(status_code=500, content=payload.model_dump())


@app.exception_handler(Exception)
async def unhandled_exception_handler(
    _request: Request, _exc: Exception
) -> JSONResponse:
    payload = ErrorResponse(error=f"internal server error: {type(exc).__name__}")
    return JSONResponse(status_code=500, content=payload.model_dump())


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, request: Request) -> AskResponse:
    return answer(req.question, request.app.state.index)