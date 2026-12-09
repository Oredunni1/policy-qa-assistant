"""API tests for GET /health and POST /ask in src/main.py."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from src import main as main_mod
from src.generate import ModelProviderError
from src.retrieve import build_index
from src.schemas import AskResponse, Citation

SAMPLE_CHUNKS = [
    {
        "doc_id": "01_annual_leave_policy",
        "section_number": "3",
        "section_title": "Entitlement",
        "text": (
            "## 3. Entitlement\n"
            "- Full-time employees receive **20 working days** of paid annual leave per "
            "calendar year after completing probation.\n"
        ),
    }
]


def _client(*, raise_server_exceptions: bool = True) -> TestClient:
    client = TestClient(main_mod.app, raise_server_exceptions=raise_server_exceptions)
    client.app.state.index = build_index(SAMPLE_CHUNKS)
    return client


def test_health_returns_200_ok() -> None:
    with _client() as client:
        res = client.get("/health")

    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_ask_valid_question_returns_ask_response_shape() -> None:
    mocked = AskResponse(
        question="How many days of annual leave?",
        answered=True,
        answer="Full-time employees receive **20 working days** of paid annual leave after probation.",
        citations=[
            Citation(
                doc_id="01_annual_leave_policy",
                section="3",
                quote="Full-time employees receive **20 working days** of paid annual leave per calendar year after completing probation.",
            )
        ],
    )

    with _client() as client, patch.object(main_mod, "answer", return_value=mocked):
        res = client.post("/ask", json={"question": "How many days of annual leave?"})

    assert res.status_code == 200
    body = res.json()
    assert set(body.keys()) == {"question", "answered", "answer", "citations"}
    assert body["answered"] is True


def test_ask_missing_question_field_returns_422_with_error_key() -> None:
    with _client() as client:
        res = client.post("/ask", json={})

    assert res.status_code == 422
    body = res.json()
    assert "error" in body


def test_ask_empty_question_returns_422_with_error_key() -> None:
    with _client() as client:
        res = client.post("/ask", json={"question": ""})

    assert res.status_code == 422
    body = res.json()
    assert "error" in body


def test_ask_overlong_question_returns_422_with_error_key() -> None:
    with _client() as client:
        res = client.post("/ask", json={"question": "x" * 1001})

    assert res.status_code == 422
    body = res.json()
    assert "error" in body


def test_ask_model_provider_error_returns_500_not_fake_refusal() -> None:
    with _client(raise_server_exceptions=False) as client, patch.object(
        main_mod, "answer", side_effect=ModelProviderError("model provider unavailable")
    ):
        res = client.post("/ask", json={"question": "What is the leave policy?"})

    assert res.status_code == 500
    assert res.status_code != 200
    body = res.json()
    assert "error" in body
    assert body.get("answered") is not False