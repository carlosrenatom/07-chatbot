"""RAG simples do chatbot.

Modo ativo por padrão: ``tfidf`` (scikit-learn).

Como funciona:
1. A base de conhecimento (``data/knowledge_base.json``) é carregada na
   inicialização. Cada entrada vira um documento ``pergunta + resposta``.
2. O TF-IDF (``TfidfVectorizer``, n-gramas 1-2) transforma a pergunta do
   usuário e os documentos em vetores, e a similaridade de cosseno escolhe
   o documento mais próximo.
3. Se a melhor similaridade ficar abaixo do limiar, o chatbot responde
   que não sabe — ele nunca inventa uma resposta fora da base.
4. Se encontrar, a resposta é a resposta da base, com a fonte citada.

Modo opcional ``embeddings`` (``RAG_MODE=embeddings``):
    Usa sentence-transformers (``all-MiniLM-L6-v2``) no lugar do TF-IDF.
    Exige instalar ``requirements-optional.txt`` (torch + sentence-
    transformers, ~1 GB) e baixar o modelo do Hugging Face (~90 MB).
    Se a biblioteca ou o modelo não estiver disponível, o chatbot volta
    sozinho para o TF-IDF e registra o motivo no log.

QA opcional (``RAG_QA=1``):
    Um pipeline de question-answering do Transformers
    (``distilbert-base-cased-distilled-squad``, ~260 MB) pode extrair
    um trecho da resposta recuperada. Neste ambiente ele está desligado
    por padrão: o modo principal é recuperação + resposta da base, que
    já é fundamentada e citável. O código de ativação está em
    :func:`_try_load_qa` e só roda quando a variável está ligada.
"""

import json
import logging
import os
import re
import unicodedata
from pathlib import Path

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
KB_PATH = BASE_DIR / "data" / "knowledge_base.json"

NOT_FOUND_ANSWER = (
    "Não encontrei essa informação na nossa base de conhecimento. "
    "Posso ajudar com pedidos, entrega, troca, pagamento, garantia ou conta. "
    "Se preferir, fale com o atendimento humano: segunda a sexta, das 9h às 18h, "
    "e aos sábados, das 9h às 13h."
)

GREETINGS = {"oi", "olá", "ola", "bom dia", "boa tarde", "boa noite", "hey", "hello"}
GREETING_ANSWER = (
    "Olá! Sou o assistente da Loja Exemplo. Posso ajudar com pedidos, "
    "entrega, troca, pagamento, garantia ou conta. O que você precisa?"
)

# Palavras muito comuns em português, removidas pelo TF-IDF.
STOP_WORDS = [
    "a", "o", "os", "as", "um", "uma", "uns", "umas", "de", "do", "da", "dos",
    "das", "em", "no", "na", "nos", "nas", "por", "para", "com", "sem", "e",
    "ou", "que", "se", "como", "qual", "quais", "onde", "quando", "meu",
    "minha", "meus", "minhas", "seu", "sua", "você", "voce", "eu", "é", "eh",
    "são", "ser", "estar", "tem", "tenho", "posso", "quero", "gostaria",
    "por", "favor", "obrigado", "obrigada",
]


def _normalize(text: str) -> str:
    """Minúsculas, sem acentos e sem pontuação — ajuda o TF-IDF em pt-BR."""
    text = text.lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 ]+", " ", text)


def load_knowledge_base(path: Path = KB_PATH) -> list[dict]:
    """Carrega as entradas da base de conhecimento."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["entries"]


class Retriever:
    """Recupera a entrada mais relevante da base para uma pergunta."""

    def __init__(self, entries: list[dict] | None = None):
        self.entries = entries if entries is not None else load_knowledge_base()
        self.mode = os.environ.get("RAG_MODE", "tfidf").lower()
        self.threshold = float(os.environ.get("SIMILARITY_THRESHOLD", "0.15"))
        self._embed_model = None
        self._vectorizer = None
        self._matrix = None
        self._embeddings = None
        self.active_mode = "tfidf"
        self._build_index()

    def _build_index(self):
        texts = [_normalize(f"{e['question']} {e['answer']}") for e in self.entries]
        if self.mode == "embeddings":
            try:
                from sentence_transformers import SentenceTransformer

                self._embed_model = SentenceTransformer("all-MiniLM-L6-v2")
                self._embeddings = self._embed_model.encode(
                    texts, normalize_embeddings=True
                )
                self.active_mode = "embeddings"
                logger.info("RAG em modo embeddings (all-MiniLM-L6-v2).")
                return
            except Exception as exc:  # noqa: BLE001 - volta para TF-IDF
                logger.warning("Embeddings indisponíveis (%s); usando TF-IDF.", exc)
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity  # noqa: F401

        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), stop_words=STOP_WORDS, min_df=1
        )
        self._matrix = self._vectorizer.fit_transform(texts)
        self.active_mode = "tfidf"

    def retrieve(self, query: str, top_k: int = 1) -> list[dict]:
        """Retorna as entradas mais relevantes com o score de similaridade."""
        query_norm = _normalize(query)
        if self.active_mode == "embeddings" and self._embed_model is not None:
            import numpy as np

            q = self._embed_model.encode([query_norm], normalize_embeddings=True)
            scores = (self._embeddings @ q[0]).tolist()
        else:
            from sklearn.metrics.pairwise import cosine_similarity

            q = self._vectorizer.transform([query_norm])
            scores = cosine_similarity(q, self._matrix)[0].tolist()
        ranked = sorted(
            zip(self.entries, scores), key=lambda pair: pair[1], reverse=True
        )
        return [
            {**entry, "score": float(score)} for entry, score in ranked[:top_k]
        ]

    def answer(self, query: str) -> dict:
        """Gera a resposta fundamentada (ou 'não sei') para uma pergunta."""
        clean = query.strip()
        if _normalize(clean) in GREETINGS or clean.lower().strip("!?. ") in GREETINGS:
            return {"answer": GREETING_ANSWER, "source": None, "score": None, "found": True}
        results = self.retrieve(clean, top_k=1)
        if not results or results[0]["score"] < self.threshold:
            return {
                "answer": NOT_FOUND_ANSWER,
                "source": None,
                "score": results[0]["score"] if results else 0.0,
                "found": False,
            }
        best = results[0]
        return {
            "answer": best["answer"],
            "source": best["source"],
            "score": best["score"],
            "found": True,
        }


def _try_load_qa():
    """Tenta carregar o pipeline de QA do Transformers (opcional, desligado)."""
    if os.environ.get("RAG_QA", "0") != "1":
        return None
    try:
        from transformers import pipeline

        return pipeline(
            "question-answering",
            model="distilbert-base-cased-distilled-squad",
        )
    except Exception as exc:  # noqa: BLE001 - QA é opcional
        logger.warning("Pipeline de QA indisponível (%s); seguindo sem ele.", exc)
        return None


_qa_pipeline = None


def get_qa_pipeline():
    """Singleton preguiçoso do pipeline de QA (só carrega se RAG_QA=1)."""
    global _qa_pipeline
    if _qa_pipeline is None and os.environ.get("RAG_QA", "0") == "1":
        _qa_pipeline = _try_load_qa()
    return _qa_pipeline


_retriever: Retriever | None = None


def get_retriever() -> Retriever:
    """Singleton do retriever, carregado uma vez por processo."""
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever
