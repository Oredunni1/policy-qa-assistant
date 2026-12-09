"""Unit tests for RAG orchestration and quote verification in src/answer.py."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from src import answer as answer_mod
from src.answer import GroundingError, REFUSAL_TEXT
from src.retrieve import build_index
from src.schemas import AskResponse

CHUNKS = [
    {
        "doc_id": "01_annual_leave_policy",
        "section_number": "3",
        "section_title": "Entitlement",
        "text": (
            "## 3. Entitlement\n"
            "- Full-time employees receive **20 working days** of paid annual leave per "
            "calendar year after completing probation.\n"
        ),
    },
    {
        "doc_id": "05_expense_reimbursement_policy",
        "section_number": "3",
        "section_title": "Approvals",
        "text": (
            "## 3. Approvals\n"
            "- Items up to NGN 50,000: line manager approval.\n"
            "- Items **above NGN 50,000**: line manager **and** Finance approval.\n"
        ),
    },
]

VALID_QUOTE = (
    "Full-time employees receive **20 working days** of paid annual leave per "
    "calendar year after completing probation."
)


def _make_index():
    return build_index(CHUNKS)


def test_valid_response_returns_verified_quote() -> None:
    index = _make_index()

    with patch.object(
        answer_mod.generate,
        "call",
        return_value={
            "answered": True,
            "answer": "Full-time employees get 20 working days of paid annual leave after probation.",
            "citations": [
                {
                    "doc_id": "01_annual_leave_policy",
                    "section": "3",
                    "quote": VALID_QUOTE,
                }
            ],
        },
    ) as mock_call:
        resp = answer_mod.answer("How many annual leave days do full-time employees get?", index)

    assert isinstance(resp, AskResponse)
    assert resp.answered is True
    assert resp.question == "How many annual leave days do full-time employees get?"
    assert len(resp.citations) == 1
    assert resp.citations[0].doc_id == "01_annual_leave_policy"
    assert resp.citations[0].section == "3"
    assert resp.citations[0].quote == VALID_QUOTE
    assert mock_call.call_count == 1


def test_fabricated_quote_retries_once_then_raises_grounding_error() -> None:
    index = _make_index()
    bad_payload = {
        "answered": True,
        "answer": "Employees get 99 days of leave.",
        "citations": [
            {
                "doc_id": "01_annual_leave_policy",
                "section": "3",
                "quote": "Full-time employees receive **99 working days** of paid annual leave.",
            }
        ],
    }

    with patch.object(
        answer_mod.generate,
        "call",
        side_effect=[bad_payload, bad_payload],
    ) as mock_call:
        with pytest.raises(GroundingError) as exc_info:
            answer_mod.answer("How many leave days?", index)

    assert mock_call.call_count == 2
    assert mock_call.call_args_list[0].kwargs.get("retry_note") is False
    assert mock_call.call_args_list[1].kwargs.get("retry_note") is True
    assert exc_info.value.error == "could not ground citation"


def test_empty_answer_with_valid_citation_retries_then_raises_grounding_error() -> None:
    index = _make_index()
    empty_answer_payload = {
        "answered": True,
        "answer": "   ",
        "citations": [
            {
                "doc_id": "01_annual_leave_policy",
                "section": "3",
                "quote": VALID_QUOTE,
            }
        ],
    }

    with patch.object(
        answer_mod.generate,
        "call",
        side_effect=[empty_answer_payload, empty_answer_payload],
    ) as mock_call:
        with pytest.raises(GroundingError) as exc_info:
            answer_mod.answer("How many leave days?", index)

    assert mock_call.call_count == 2
    assert exc_info.value.error == "could not ground citation"


def test_refusal_path_returns_hardcoded_refusal_and_empty_citations() -> None:
    index = _make_index()

    with patch.object(
        answer_mod.generate,
        "call",
        return_value={
            "answered": False,
            "answer": "Maybe check with HR about pension rules.",
            "citations": [
                {
                    "doc_id": "01_annual_leave_policy",
                    "section": "3",
                    "quote": VALID_QUOTE,
                }
            ],
        },
    ):
        resp = answer_mod.answer("What is the company pension contribution?", index)

    assert resp.answered is False
    assert resp.answer == REFUSAL_TEXT
    assert resp.citations == []


def test_timeout_error_propagates_without_swallowing() -> None:
    index = _make_index()

    with patch.object(
        answer_mod.generate,
        "call",
        side_effect=TimeoutError("request timed out"),
    ):
        with pytest.raises(TimeoutError):
            answer_mod.answer("What is the approval limit?", index)