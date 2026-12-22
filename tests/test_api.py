"""Testes da API do chatbot (TestClient, banco SQLite temporário)."""

import os
import tempfile

import pytest

# Banco temporário por sessão de testes, antes de importar a app.
_tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
_tmp.close()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp.name}"

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)


def test_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["rag_mode"] == "tfidf"
    assert data["knowledge_entries"] >= 20


def test_chat_known_question_returns_source():
    res = client.post(
        "/api/chat",
        json={"message": "Qual é o prazo de entrega?", "session_id": "test-known"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["found"] is True
    assert data["source"] is not None
    assert "prazo" in data["answer"].lower()
    assert "entrega" in data["source"].lower() or "entrega" in data["answer"].lower()


def test_chat_retrieval_returns_right_document():
    res = client.post(
        "/api/chat",
        json={"message": "Como pago com Pix?", "session_id": "test-pix"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["found"] is True
    assert "Pix" in data["answer"]


def test_chat_out_of_scope_says_it_does_not_know():
    res = client.post(
        "/api/chat",
        json={"message": "Qual é a capital da França?", "session_id": "test-unknown"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["found"] is False
    assert data["source"] is None
    assert "não encontrei" in data["answer"].lower()


def test_history_is_saved():
    session = "test-history"
    client.post("/api/chat", json={"message": "Quanto custa o frete?", "session_id": session})
    res = client.get(f"/api/history/{session}")
    assert res.status_code == 200
    messages = res.json()
    assert len(messages) >= 2
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"


def test_feedback_is_recorded():
    res = client.post(
        "/api/chat",
        json={"message": "Como cancelo meu pedido?", "session_id": "test-feedback"},
    )
    message_id = res.json()["message_id"]
    fb = client.post(
        "/api/feedback", json={"message_id": message_id, "useful": True}
    )
    assert fb.status_code == 200
    assert fb.json()["useful"] is True
    stats = client.get("/api/stats").json()
    assert stats["feedback_useful"] >= 1


def test_feedback_unknown_message_404():
    res = client.post(
        "/api/feedback", json={"message_id": 999999, "useful": False}
    )
    assert res.status_code == 404


def test_knowledge_lists_entries():
    res = client.get("/api/knowledge")
    assert res.status_code == 200
    entries = res.json()
    assert len(entries) >= 20
    assert all("question" in e and "answer" in e and "source" in e for e in entries)


def test_frontend_served():
    res = client.get("/")
    assert res.status_code == 200
    assert "Atendimento" in res.text
