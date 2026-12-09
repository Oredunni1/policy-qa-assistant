"""Unit tests for the API contract schemas in src/schemas.py."""

import pytest
from pydantic import ValidationError

from src.schemas import AskRequest, AskResponse, Citation, ErrorResponse, HealthResponse


def test_valid_question_passes() -> None:
    req = AskRequest(question="hi")
    assert req.question == "hi"


def test_empty_question_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        AskRequest(question="")


def test_overlong_question_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        AskRequest(question="x" * 1001)


def test_ask_response_model_dump_keys_exact() -> None:
    resp = AskResponse(
        question="What is the meal limit?",
        answered=True,
        answer="Client meals are covered up to **NGN 20,000 per person**.",
        citations=[
            Citation(
                doc_id="01_expense_reimbursement_policy",
                section="5",
                quote="Client meals: up to **NGN 20,000 per person**, with the names of attendees listed on the claim.",
            )
        ],
    )
    assert set(resp.model_dump().keys()) == {"question", "answered", "answer", "citations"}


def test_citation_model_dump_keys_exact() -> None:
    cit = Citation(
        doc_id="04_business_travel_policy",
        section="3",
        quote="Items **above NGN 50,000**: line manager **and** Finance approval.",
    )
    assert set(cit.model_dump().keys()) == {"doc_id", "section", "quote"}