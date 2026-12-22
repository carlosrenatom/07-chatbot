"""Chatbot de Atendimento com IA — API FastAPI + frontend estático."""

import os
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from .database import Base, SessionLocal, engine, get_db
from .models import Feedback, Message
from .rag import get_retriever, load_knowledge_base
from .schemas import (
    ChatRequest,
    ChatResponse,
    FeedbackRequest,
    HistoryMessage,
    KnowledgeEntry,
)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="Chatbot de Atendimento com IA",
    description=(
        "Assistente que responde perguntas sobre pedidos, entrega, troca, "
        "pagamento, garantia e conta, sempre com base na base de conhecimento "
        "e citando a fonte."
    ),
    version="1.0.0",
)

Base.metadata.create_all(bind=engine)


@app.get("/api/health")
def health():
    """Saúde da API e modo de RAG ativo."""
    retriever = get_retriever()
    return {
        "status": "ok",
        "rag_mode": retriever.active_mode,
        "knowledge_entries": len(retriever.entries),
    }


@app.get("/api/knowledge", response_model=list[KnowledgeEntry])
def list_knowledge():
    """Lista as perguntas e respostas da base de conhecimento."""
    return load_knowledge_base()


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, db: Session = Depends(get_db)):
    """Envia uma mensagem e recebe a resposta fundamentada do chatbot."""
    retriever = get_retriever()
    result = retriever.answer(payload.message)

    db.add(Message(session_id=payload.session_id, role="user", content=payload.message))
    db.commit()
    assistant = Message(
        session_id=payload.session_id,
        role="assistant",
        content=result["answer"],
        source=result["source"],
    )
    db.add(assistant)
    db.commit()
    db.refresh(assistant)

    return ChatResponse(
        answer=result["answer"],
        source=result["source"],
        score=result["score"],
        message_id=assistant.id,
        session_id=payload.session_id,
        found=result["found"],
    )


@app.get("/api/history/{session_id}", response_model=list[HistoryMessage])
def history(session_id: str, db: Session = Depends(get_db)):
    """Histórico da conversa de uma sessão, em ordem cronológica."""
    messages = (
        db.query(Message)
        .filter(Message.session_id == session_id)
        .order_by(Message.id)
        .all()
    )
    return [
        HistoryMessage(
            id=m.id,
            role=m.role,
            content=m.content,
            source=m.source,
            created_at=m.created_at.isoformat() if m.created_at else None,
        )
        for m in messages
    ]


@app.post("/api/feedback")
def feedback(payload: FeedbackRequest, db: Session = Depends(get_db)):
    """Registra se uma resposta foi útil ou não."""
    message = db.query(Message).filter(Message.id == payload.message_id).first()
    if message is None or message.role != "assistant":
        raise HTTPException(status_code=404, detail="Mensagem não encontrada.")
    existing = db.query(Feedback).filter(Feedback.message_id == payload.message_id).first()
    if existing:
        existing.useful = payload.useful
        existing.comment = payload.comment
    else:
        db.add(
            Feedback(
                message_id=payload.message_id,
                useful=payload.useful,
                comment=payload.comment,
            )
        )
    db.commit()
    return {"status": "ok", "message_id": payload.message_id, "useful": payload.useful}


@app.get("/api/stats")
def stats(db: Session = Depends(get_db)):
    """Estatísticas simples: mensagens, sessões e feedback."""
    total_messages = db.query(Message).count()
    total_sessions = db.query(Message.session_id).distinct().count()
    useful = db.query(Feedback).filter(Feedback.useful.is_(True)).count()
    not_useful = db.query(Feedback).filter(Feedback.useful.is_(False)).count()
    return {
        "messages": total_messages,
        "sessions": total_sessions,
        "feedback_useful": useful,
        "feedback_not_useful": not_useful,
    }


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    """Página do chat."""
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"status": "ok", "message": "Chatbot de Atendimento com IA — use /docs"}
