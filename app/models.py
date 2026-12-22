"""Modelos: mensagens do histórico e feedback por resposta."""

from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Integer, String, Text, func

from .database import Base


class Message(Base):
    """Uma mensagem de uma conversa (usuário ou assistente)."""

    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String, index=True, nullable=False)
    role = Column(String, nullable=False)  # "user" ou "assistant"
    content = Column(Text, nullable=False)
    source = Column(String, nullable=True)  # fonte citada, só para o assistente
    created_at = Column(DateTime, server_default=func.now(), nullable=False)


class Feedback(Base):
    """Feedback (útil / não útil) dado a uma mensagem do assistente."""

    __tablename__ = "feedback"

    id = Column(Integer, primary_key=True, index=True)
    message_id = Column(Integer, ForeignKey("messages.id"), nullable=False)
    useful = Column(Boolean, nullable=False)
    comment = Column(Text, nullable=True)
    created_at = Column(DateTime, server_default=func.now(), nullable=False)
