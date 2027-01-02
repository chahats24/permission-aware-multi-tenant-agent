import pytest
from types import SimpleNamespace

import llm_service
from fastapi.testclient import TestClient
import main


def test_missing_api_key(monkeypatch):

    monkeypatch.delenv(
        "GROQ_API_KEY",
        raising=False,
    )

    with pytest.raises(
        llm_service.LLMServiceError,
        match="AI service is not configured",
    ):
        llm_service.generate_answer(
            question="What is the leave policy?",
            context="Employees receive 24 paid leave days.",
        )


def test_groq_api_failure(monkeypatch):

    monkeypatch.setenv(
        "GROQ_API_KEY",
        "fake-test-key",
    )

    class FakeGroq:

        def __init__(self, api_key):
            pass

        @property
        def chat(self):
            return self

        @property
        def completions(self):
            return self

        def create(self, **kwargs):
            raise Exception("Simulated API failure")

    monkeypatch.setattr(
        llm_service,
        "Groq",
        FakeGroq,
    )

    with pytest.raises(
        llm_service.LLMServiceError,
        match="could not generate a response",
    ):
        llm_service.generate_answer(
            question="What is the leave policy?",
            context="Employees receive 24 paid leave days.",
        )


def test_empty_llm_response(monkeypatch):

    monkeypatch.setenv(
        "GROQ_API_KEY",
        "fake-test-key",
    )

    class FakeGroq:

        def __init__(self, api_key):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(
                                    content="   "
                                )
                            )
                        ]
                    )
                )
            )

    monkeypatch.setattr(
        llm_service,
        "Groq",
        FakeGroq,
    )

    with pytest.raises(
        llm_service.LLMServiceError,
        match="returned an empty response",
    ):
        llm_service.generate_answer(
            question="What is the leave policy?",
            context="Employees receive 24 paid leave days.",
        )

def test_ask_returns_503_when_llm_fails(monkeypatch):

    user = {
        "id": 5,
        "organization_id": 1,
        "role": "employee",
    }

    def fake_answer_question(
        question,
        current_user,
        top_k,
    ):
        raise llm_service.LLMServiceError(
            "Simulated Groq failure"
        )

    monkeypatch.setattr(
        main,
        "answer_question",
        fake_answer_question,
    )

    main.app.dependency_overrides[
        main.get_current_user
    ] = lambda: user

    try:
        client = TestClient(main.app)

        response = client.post(
            "/ask",
            json={
                "question": "What is the leave policy?",
                "top_k": 3,
            },
        )

        assert response.status_code == 503

        assert response.json() == {
            "detail": (
                "AI service is temporarily unavailable. "
                "Please try again."
            )
        }

    finally:
        main.app.dependency_overrides.clear()