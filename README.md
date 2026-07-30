# Bloomee Chatbot

Conversational agent for flower-bloom timing. It combines retrieval over a curated corpus of
phenology and remote-sensing literature with live calls to the Blomee NDVI Forecasting API, and
answers questions such as "will the tulips be blooming in the Netherlands next week?".

Built on Python 3.12, LangChain/LangGraph and FastAPI.

## Quick start

```bash
cp .env.example .env          # fill in OPENROUTER_API_KEY and OPENAI_API_KEY
docker compose -f docker/compose.yaml up --build
curl localhost:8080/healthz
```

Local development without Docker:

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"
uvicorn app.main:app --reload --port 8080
```

## Ingesting the knowledge corpus

```bash
python -m ingest --source data/knowledge              # incremental, idempotent by content hash
python -m ingest --source data/knowledge --recreate   # drop and rebuild the collection
python -m ingest --source data/knowledge --dry-run    # plan only, no writes, no embedding calls
```

## Testing

```bash
pytest -m "not integration and not live"    # fast unit suite
pytest -m integration                       # needs docker services up
ruff check . && ruff format --check .
mypy --strict app ingest
```

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/chat` | Send a turn; SSE stream or single JSON response |
| `POST` | `/v1/chat/completions` | OpenAI-compatible shim |
| `GET` | `/v1/threads/{id}` | Conversation history |
| `DELETE` | `/v1/threads/{id}` | Delete a thread |
| `GET` | `/healthz` | Liveness |
| `GET` | `/readyz` | Readiness with per-dependency breakdown |
| `GET` | `/metrics` | Prometheus metrics |

Requests carry `X-API-Key` when `API_KEYS` is configured. See `app/api/schemas.py` for the
request and response models, and the SSE event taxonomy in `app/api/sse.py`.

## Architecture

```
FastAPI (app/api) → LangGraph (app/graph) → { RAG (app/rag), LLM, Tools (app/tools) }
                                              ↓            ↓         ↓
                                       Qdrant + OpenAI  OpenRouter  ai.bloomee.earth
                    Postgres — LangGraph AsyncPostgresSaver (thread state)
```

The graph is `retrieve → agent ⇄ tools → respond`, compiled once per process. Retrieval runs
unconditionally on every turn as a graph node rather than as a tool, so the model cannot skip it.
