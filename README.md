# Chatbot de Atendimento com IA

Assistente de atendimento ao cliente que responde perguntas sobre pedidos, entrega, troca, pagamento, garantia e conta — sempre com base na base de conhecimento da loja e citando a fonte. Quando não sabe, ele diz que não sabe, em vez de inventar uma resposta.

## O que faz

- **Chat na web**: interface simples em `http://127.0.0.1:8000/`, com sugestões de perguntas.
- **Respostas fundamentadas**: cada resposta traz a fonte citada (ex.: "Central de Ajuda > Entrega > Prazos de entrega").
- **Sem invenção**: se a pergunta está fora da base, a resposta é que a informação não foi encontrada, com o horário do atendimento humano.
- **Histórico salvo**: as conversas ficam registradas por sessão em SQLite e podem ser consultadas.
- **Feedback**: cada resposta pode ser avaliada como útil ou não útil.
- **Estatísticas**: `/api/stats` mostra mensagens, sessões e feedback.

## Como funciona o RAG

1. A base de conhecimento (`data/knowledge_base.json`, 24 perguntas e respostas) é carregada na inicialização. Cada entrada vira um documento `pergunta + resposta`.
2. O modo ativo por padrão é **TF-IDF** (scikit-learn): a pergunta do usuário e os documentos viram vetores e a similaridade de cosseno escolhe o mais próximo.
3. Se a melhor similaridade ficar abaixo do limiar (`SIMILARITY_THRESHOLD`, padrão 0,15), o chatbot responde que não sabe.
4. A resposta devolvida é a resposta da base, com a fonte citada.

### Modo embeddings (opcional)

Com `RAG_MODE=embeddings`, o chatbot usa sentence-transformers (`all-MiniLM-L6-v2`) no lugar do TF-IDF. Para ativar:

```bash
pip install -r requirements-optional.txt
RAG_MODE=embeddings uvicorn app.main:app --reload
```

Isso exige torch (~1 GB) e o download do modelo (~90 MB) do Hugging Face. Neste ambiente o modo ativo é o TF-IDF, que é leve, não precisa baixar modelo e passa em todos os testes — o código de embeddings está pronto em `app/rag.py` e volta sozinho para o TF-IDF se a biblioteca ou o modelo não estiver disponível.

### Question-answering (opcional, desligado)

Um pipeline de QA do Transformers (`distilbert-base-cased-distilled-squad`, ~260 MB) pode extrair um trecho da resposta recuperada, com `RAG_QA=1`. Ele está desligado por padrão porque o modo principal — recuperação + resposta da base — já é fundamentado e citável, e o modelo é pesado para baixar e rodar. O código de ativação está em `app/rag.py`.

## Tecnologias

- **Python 3.12 + FastAPI** — API e frontend estático
- **SQLAlchemy + SQLite** — histórico de conversas e feedback
- **scikit-learn (TF-IDF)** — recuperação dos trechos relevantes
- **HTML, CSS e JavaScript puro** — chat sem build
- **pytest + TestClient** — testes de integração

## Como rodar localmente

```bash
# 1. Criar e ativar o ambiente virtual
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Instalar dependências
pip install -r requirements.txt

# 3. (Opcional) configurar variáveis de ambiente
cp .env.example .env

# 4. Subir o servidor
uvicorn app.main:app --reload
```

Acesse:

- **Chat:** http://127.0.0.1:8000/
- **Documentação interativa (Swagger):** http://127.0.0.1:8000/docs
- **Health check:** http://127.0.0.1:8000/api/health

### Com Docker

```bash
docker compose up --build
```

## Base de conhecimento

`data/knowledge_base.json` tem 24 perguntas e respostas em 6 categorias: pedidos, entrega, troca, pagamento, garantia e conta. Os documentos de referência estão em `data/docs/` (política de trocas, entregas e pagamentos).

Para adicionar uma pergunta, edite o JSON (campos `id`, `category`, `question`, `answer`, `source`) e reinicie o servidor — o índice TF-IDF é reconstruído na inicialização.

## Endpoints principais

| Método | Rota | Descrição |
| ------ | ---- | --------- |
| GET | `/api/health` | Status da API e modo de RAG ativo |
| POST | `/api/chat` | Enviar mensagem e receber resposta com fonte |
| GET | `/api/history/{session_id}` | Histórico da conversa de uma sessão |
| POST | `/api/feedback` | Avaliar uma resposta como útil ou não |
| GET | `/api/knowledge` | Listar a base de conhecimento |
| GET | `/api/stats` | Estatísticas de mensagens e feedback |

Exemplo com curl:

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Qual é o prazo de entrega?", "session_id": "demo"}'
```

## Testes

```bash
pytest -v
```

Os testes cobrem: health, resposta com fonte para pergunta conhecida, recuperação do documento certo, pergunta fora da base retornando "não sei", histórico salvo, feedback registrado e frontend servido.

## Estrutura

```text
app/            # FastAPI: main, rag, database, models, schemas
data/           # knowledge_base.json e docs/ de referência
static/         # frontend do chat (index.html, app.js, styles.css)
tests/          # testes de API com TestClient
.github/workflows/ci.yml
```

## Créditos

- [Hugging Face Transformers](https://github.com/huggingface/transformers) — inspiração e modelos opcionais (embeddings e QA).
- [sentence-transformers](https://www.sbert.net/) — modelo `all-MiniLM-L6-v2`, usado no modo embeddings opcional.

## Licença

MIT — veja `LICENSE`.
