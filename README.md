<div align="center">
  <img src="assets/logo.png" alt="Bloomee Logo"/>

# 🌸 bloomee-chatbot

**Self-hosted agent answering flowering-phenology questions from retrieved literature and live NDVI forecasts**

*Retrieval it cannot skip, tool arguments it cannot get wrong, and an answer even when everything upstream is down*

[![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![API](https://img.shields.io/badge/API-FastAPI_·_SSE-009688?style=for-the-badge&logo=fastapi&logoColor=white)](#-api)
[![Graph](https://img.shields.io/badge/Graph-LangGraph-purple?style=for-the-badge&logo=langchain&logoColor=white)](#-architecture)
[![Tests](https://img.shields.io/badge/Tests-275-orange?style=for-the-badge&logo=pytest&logoColor=white)](#-testing)
[![LLM](https://img.shields.io/badge/LLM-granite--4.1--8b-yellow?style=for-the-badge&logo=ibm&logoColor=white)](#-related-repositories)

**🏆 Part of the Bloomee platform — NASA Space Apps Challenge 2025**

Built by [Team Ganespace](https://www.spaceappschallenge.org/2025/find-a-team/ganespace/) for [Bandung, Indonesia](https://www.spaceappschallenge.org/2025/local-events/bandung/)

</div>

---

## 🌍 About

A conversational service for questions like *"will the tulips be blooming in the Netherlands next
week?"*. Every turn combines two sources: retrieval over a curated corpus of phenology and
remote-sensing literature, and live calls to the [Bloomee](https://bloomee.earth/) NDVI Forecasting
API at `ai.bloomee.earth`.

The agent is a four-node LangGraph graph, compiled **once per process** at startup:

```
retrieve → agent ⇄ tools → respond
```

`retrieve` runs unconditionally, before the model sees the turn. It is a graph node rather than a
tool on purpose — an 8B model offered retrieval as a tool will skip it on questions it believes it
already knows, and be confidently wrong about bloom timing. As a node it cannot be skipped.

Only `messages` is persisted by the checkpointer. Retrieved context, citations, the current UTC
instant and the iteration counter are recomputed every turn, so a resumed thread never replays stale
NDVI numbers or stale literature.

---

## 🚀 Quick start

```bash
cp .env.example .env          # fill in OPENROUTER_API_KEY and OPENAI_API_KEY
docker compose -f docker/compose.yaml up --build
curl localhost:8080/healthz
```

That brings up three services: `api`, `qdrant` and `postgres`.

Local development without Docker:

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"
uvicorn app.main:app --reload --port 8080
```

---

## 📚 Knowledge corpus

```bash
python -m ingest --source data/knowledge              # incremental, idempotent by content hash
python -m ingest --source data/knowledge --recreate   # drop and rebuild the collection
python -m ingest --source data/knowledge --dry-run    # plan only, no writes, no embedding calls
```

Six documents back retrieval:

| Document | Kind |
|---|---|
| *California's superblooms are so large they can be seen from space* | popular-science article |
| *Deciphering the spectra of flowers to map landscape-scale blooming dynamics* | Ecosphere 2025, Angel et al. |
| *Flowering Tree Phenology from Ground to Space* | notes |
| *NASA Takes to the Air to Study Wildflowers* | NASA JPL press |
| *Unlocking ecological insights from sub-seasonal visible-to-shortwave infrared imaging* | Ecosphere 2025, Chadwick et al. |
| *Wildflower Blooms — GLOBE Observer* | citizen-science protocol |

The source files are **not** in the repository — rights in them belong to their authors and
publishers. `data/knowledge/manifest.json` is tracked and pins each one by title, byte length and
SHA-256, so an ingest run can tell you exactly which document it is missing.

Ingestion is idempotent by content hash: re-running it after adding one file re-embeds that file
alone.

---

## 🔌 API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/chat` | Send a turn; SSE stream or single JSON response |
| `POST` | `/v1/chat/completions` | OpenAI-compatible shim |
| `GET` | `/v1/threads/{id}` | Conversation history |
| `DELETE` | `/v1/threads/{id}` | Delete a thread |
| `GET` | `/healthz` | Liveness |
| `GET` | `/readyz` | Readiness with a per-dependency breakdown |
| `GET` | `/metrics` | Prometheus metrics |

Streaming responses follow an ordering contract asserted in the integration suite:

```
message.start → (tool.start, tool.end)* → message.delta* → citations → done
```

A stream ends with **exactly one** of `done` or `error` — never both, never neither. Heartbeats go
out every 15 seconds so an idle proxy does not close a slow forecast mid-flight.

Requests carry `X-API-Key` when `API_KEYS` is configured, and are rate limited per key
(30/minute with a burst of 10 by default). Request and response models live in `app/api/schemas.py`;
the event taxonomy is `app/api/sse.py`.

---

## 🏗️ Architecture

```
FastAPI (app/api) → LangGraph (app/graph) → { RAG (app/rag), LLM, Tools (app/tools) }
                                              ↓            ↓         ↓
                                       Qdrant + OpenAI  OpenRouter  ai.bloomee.earth
                    Postgres — LangGraph AsyncPostgresSaver (thread state)
```

Retrieval fetches **12 candidates**, reranks them, and passes the **top 4** into the prompt with no
score threshold.

The agent is bound to four tools, named to match the upstream operation ids:

```
current_time
list_regions_regions_get
predict_ndvi_predict__region__get
forecast_ndvi_predict__region__forecast_get
```

---

## ⚖️ Design decisions

These are deliberate. Each one exists because the straightforward alternative failed in a specific
way.

| | |
|---|---|
| **Retrieval is a node, not a tool** | It runs on every turn, including pure tool queries. Exposed as a tool, a small model skips it. |
| **Exactly four documents, no score threshold** | A threshold silently empties the context on unusual phrasings, and an empty context reads to the model as "no evidence exists" rather than "retrieval had a bad day". |
| **The reranker may never raise** | Primary model → fallback model → plain vector order. Every step is a degradation, not a failure; the turn still completes. |
| **Every dependency has a degradation path** | Qdrant unreachable starts the service degraded rather than dead. Upstream 5xx becomes a stated limitation in the answer. Degraded dependencies are reported on `/readyz` and named in the response. |
| **Date defaults live in the tool wrapper** | `date` and `start_date` are required upstream, and the model omits them — producing HTTP 422. The wrapper fills today-UTC and clamps `days` to 1–90. Putting this in the prompt instead makes correctness depend on the model complying. |
| **Region codes are validated against the live catalogue** | Never hard-coded, never taken straight from model output. This is the SSRF and 404 guard: an invented region name never reaches a URL. |
| **`confidence` is not a probability** | Upstream returns a model-identity string such as `"Using full (37 features, 0 historical records)"`. It is surfaced as `model_used`; rendering it as a percentage would invent a number. |
| **History windowing keeps tool-call pairs together** | An assistant message with `tool_calls` and its `tool` replies move as a unit. Splitting them makes OpenAI-compatible endpoints hard-400. |

---

## ⚙️ Configuration

`pydantic-settings` in `app/config.py`, loaded from `.env`. Startup fails fast on a missing required
secret rather than erroring on the first request. In production it additionally refuses to start with
an empty `API_KEYS` or a wildcard CORS origin.

| Variable | Default | Notes |
|---|---|---|
| `OPENROUTER_API_KEY` | — | Required |
| `OPENAI_API_KEY` | — | Required — embeddings |
| `LLM_MODEL` | `ibm-granite/granite-4.1-8b` | Any OpenRouter-served model |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | 1536-d; **must match between ingest and query** |
| `RETRIEVAL_CANDIDATE_K` / `RETRIEVAL_TOP_N` | `12` / `4` | Candidates fetched, documents kept |
| `RERANK_MODEL` / `RERANK_FALLBACK_MODEL` | `nvidia/llama-nemotron-rerank-vl-1b-v2:free` / `cohere/rerank-v3.5` | Second is tried when the first fails |
| `QDRANT_URL` / `QDRANT_COLLECTION` | `http://localhost:6333` / `bloomee_knowledge` | |
| `POSTGRES_DSN` | — | Required when `APP_ENV=production` |
| `NDVI_API_BASE_URL` | `https://ai.bloomee.earth` | No authentication upstream |
| `API_KEYS` | — | Required when `APP_ENV=production` |
| `HISTORY_MAX_TURNS` / `THREAD_TTL_DAYS` | `8` / `30` | |

Changing the embedding model without re-ingesting degrades retrieval **silently** — the dimensions
still match, the neighbours are just wrong. Re-run with `--recreate` after any embedding change.

Forecast read timeouts are budgeted per requested day rather than flat, because upstream cost grows
with the horizon (roughly 1.2 s/day: ~12 s at 7 days, ~35 s at 30, over 180 s at 90).

---

## 🧪 Testing

```bash
pytest -m "not integration and not live"    # fast unit suite
pytest -m integration                       # needs the docker services up
ruff check . && ruff format --check .
mypy --strict app ingest
```

**275 test functions** — 245 unit, 30 integration.

```bash
python evals/run_eval.py --retrieval         # recall@4 / recall@12 / MRR@4 over 22 golden QA pairs
python evals/run_eval.py --conversations     # inventory of the 15 golden scenarios
python evals/run_eval.py --all
```

`--retrieval` scores against targets of 0.85 recall@4, 0.95 recall@12 and 0.70 MRR@4, and fails on a
regression against the stored baseline. `--conversations` **reports** the scenarios and their expected
tools rather than executing them — running those needs a live model, and the deterministic behaviour
they encode is covered offline by the unit suite. The documented bar for a live run is 13/15 with
three runs each.

Golden conversations assert **tool names and effective arguments**, not exact prose — a small model's
wording varies between runs, so content checks are `contains` / `not_contains` / regex. Running each
scenario three times is what surfaces tool-choice flakiness instead of hiding it behind a lucky
sample. In the offline suite `now_utc` is frozen and all upstream HTTP is stubbed from
`tests/fixtures/`, so date assertions are stable.

Chaos coverage is a merge gate: with the reranker down, Qdrant down, or upstream returning 503,
every turn must still produce an answer.

---

## 🔗 Related repositories

| Repository | Role |
|---|---|
| [`bloomee-ai`](https://github.com/bloomee-app/bloomee-ai) | The upstream NDVI prediction and forecasting API this service calls |
| [`bloomee-web`](https://github.com/bloomee-app/bloomee-web) | The web app that consumes this service |
| [`bloomee-sft-nasasmd-grounded-5m`](https://huggingface.co/datasets/bloomee-app/bloomee-sft-nasasmd-grounded-5m) | Fine-tuning corpus distilled by running *this* graph against recorded fixtures |
| [`bloomee-v1-clm-nasasmd-granite4.1-3b-adapter`](https://huggingface.co/bloomee-app/bloomee-v1-clm-nasasmd-granite4.1-3b-adapter) | QLoRA adapter for Granite 4.1 3B trained on that corpus |
| [`bloomee-v1-clm-nasasmd-granite4.1-3b`](https://huggingface.co/bloomee-app/bloomee-v1-clm-nasasmd-granite4.1-3b) | The same fine-tune as full merged weights |

**The fine-tuned models are not what this service runs.** `LLM_MODEL` defaults to
`ibm-granite/granite-4.1-8b` via OpenRouter — the 8B teacher the corpus was distilled *from*. The 3B
fine-tune is a swap-in for self-hosting, not the current default: it selects tools far more
accurately than its base but calls the region catalogue more often than strictly needed, so it trades
tool economy for tool accuracy. The adapter card documents that trade in full.

---

## 🌟 Acknowledgments

- **NASA Earth Science Division** for the Earth observation data behind Bloomee
- **NASA Space Apps Challenge** for the challenge this was built for
- **IBM Granite** for the language and embedding models
- **The authors of the six source documents** listed above

---

<div align="center">

**🌸 Bloomee — Unveiling Earth's Flowering Rhythms Through Space and Time 🌸**

*Built with ❤️ by Team Ganespace for NASA Space Apps Challenge 2025*

</div>
