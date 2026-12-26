"""Скопировать в tests/test_chat.py проекта после применения lab5-chat.patch."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service import app as service_app


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setitem(service_app.tokens, "test-ci-token", "ci_user")
    monkeypatch.setitem(service_app.app.config, "TESTING", True)
    with service_app.app.test_client() as test_client:
        yield test_client


def test_chat_requires_auth_and_question(client):
    assert client.post("/api/chat", json={"question": "квартира"}).status_code == 401
    response = client.post(
        "/api/chat", json={"question": " "}, headers={"Authorization": "Bearer test-ci-token"}
    )
    assert response.status_code == 400


def test_chat_response_contains_answer_and_documents(client, monkeypatch):
    result = {"answer": "Найдена квартира", "documents": [{"id": "1", "price": 10_000_000}]}
    monkeypatch.setattr(service_app, "llm_chat", SimpleNamespace(ask=lambda question: result))
    response = client.post(
        "/api/chat", json={"question": "квартира"}, headers={"Authorization": "Bearer test-ci-token"}
    )
    assert response.status_code == 200
    assert response.json == {"status": "success", "data": result}


def test_chat_backend_error_returns_503(client, monkeypatch):
    class ChatError(RuntimeError):
        pass

    def unavailable(question):
        raise ChatError("Ollama unavailable in test")

    monkeypatch.setattr(service_app, "llm_chat", SimpleNamespace(ask=unavailable, ChatError=ChatError))
    response = client.post(
        "/api/chat", json={"question": "квартира"}, headers={"Authorization": "Bearer test-ci-token"}
    )
    assert response.status_code == 503
    assert "Ollama unavailable" in response.json["data"]


def test_missing_rag_dependencies_returns_503(client, monkeypatch):
    monkeypatch.setattr(service_app, "llm_chat", None)
    monkeypatch.setattr(service_app, "LLM_IMPORT_ERROR", "test missing integration")
    response = client.post(
        "/api/chat", json={"question": "квартира"}, headers={"Authorization": "Bearer test-ci-token"}
    )
    assert response.status_code == 503
    assert "test missing integration" in response.json["data"]
