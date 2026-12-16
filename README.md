# Enterprise Agentic RAG

A production-grade, multi-agent Retrieval-Augmented Generation (RAG) system built with **LangGraph**, **FastAPI**, **Cloudflare AI Gateway (BYOK)**, **Groq**, **Supabase (`pgvector`)**, **Gemini Embeddings**, **Jina Reranker v3.5**, **Upstash Redis**, **NVIDIA NeMo Guardrails**, and **LangSmith**.

The pipeline separates technical **True Data** (Kubernetes documentation) from distractor **Noisy Data** using semantic retrieval + Jina Reranker v3.5, persists multi-turn conversation memory in Postgres, caches repeatable technical answers in Redis, and enforces safety and topic boundaries before any retrieval runs.

---

## Key Features

- **Universal Local Ingestion Pipeline**: Parses `.pdf` (`pypdf` with `pdfplumber` fallback), `.html`/`.htm` (`BeautifulSoup4`), `.docx`, `.pptx` (`python-docx`, `python-pptx`), and `.txt` locally without external OCR services, chunks paragraphs (`<= 1500` chars), embeds with Gemini (`models/gemini-embedding-2-preview`, `3072`-dim), and indexes into Supabase `pgvector` (`document_chunks`).
- **Cloudflare AI Gateway (BYOK) + Automatic Key Failover**: Routes LLM calls (`/compat`) and Gemini Embeddings (`/google-ai-studio`) through Cloudflare AI Gateway (`cf-aig-authorization`), keeping both Groq and Google AI Studio provider keys (`default` + `fallback` alias) stored inside Cloudflare BYOK rather than `.env`, with automatic retry failover.
- **NeMo Guardrails Gate**: Screens every uncached query with `qwen/qwen3.8-27b` (`max_tokens=256`) across stacked Colang flows for greetings, farewells, capability questions, off-topic refusals, and jailbreak/prompt-injection protection.
- **Agentic LangGraph Orchestration**:
  - **Planner Node** (`openai/gpt-oss-20b`): Inspects conversation history to skip retrieval for memory/conversational turns (`CONVERSATIONAL`) or rewrite technical queries into sharp search terms.
  - **Retriever Node**: Fetches top-15 candidates from Supabase `match_document_chunks` RPC and reranks them to top-5 using **Jina Reranker v3.5** (`jina-reranker-v3.5`).
  - **Responder Node**: Generates strictly grounded, scope-adaptive technical answers (concise for broad `"What is X?"` questions, structured and detailed for deep architectural questions).
- **Durable Conversation Memory (`PostgresSaver`)**: Persists LangGraph checkpoints in Supabase Postgres (`POSTGRES_URI`), enabling multi-turn follow-ups across restarts.
- **Upstash Redis Caching & Rate Limiting**:
  - **Rate Limiting**: `slowapi` backed by Upstash Redis (default `20/minute` per IP).
  - **24-Hour Technical Query Cache**: Normalizes technical queries (`CACHE_TTL_SECONDS=86400`), caches grounded RAG responses in Redis, skips conversational/non-source replies, and automatically invalidates cached entries whenever new data is ingested.
- **Security, Observability & Probes**:
  - Bearer token authentication (`RAG_API_KEY`) on `/query` and `/graph`.
  - End-to-end distributed tracing in **LangSmith** (`production-grade-rag`) across ingestion, guardrails, planner, retrieval, embeddings, reranking, and generation.
  - Prometheus metrics (`/metrics`) plus Kubernetes-style `/health` and `/ready` probes checking 7 external services.
- **Streamlit Chat UI**: Displays LangSmith status, thread memory ID, reasoning steps, Redis cache-hit indicators, and retrieved source chunks.

---

## Architecture & Agent Flow

```mermaid
flowchart TD
    User((User)) --> UI[Streamlit UI]
    UI -->|Bearer RAG_API_KEY| API[FastAPI POST /query]
    API --> Rate[Upstash Redis Rate Limiter]
    Rate --> Cache{Redis 24h Query Cache}
    Cache -->|Hit| UI
    Cache -->|Miss| Guard{NeMo Guardrails via Cloudflare BYOK}
    Guard -->|Blocked / Greeting / Off-topic| UI
    Guard -->|Pass| Planner[Planner Node]
    Planner -->|CONVERSATIONAL| Responder[Responder Node]
    Planner -->|Technical Search Query| Retriever[Retriever Node - Supabase pgvector]
    Retriever --> Reranker[Jina Reranker v3.5]
    Reranker --> Responder
    Responder --> RedisSet[Store in Redis Cache]
    RedisSet --> UI
    Planner -.-> PG[(Supabase PostgresSaver Checkpoints)]
    Responder -.-> PG
    API -.-> LS[LangSmith Traces]
```

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Backend API | FastAPI + Uvicorn |
| Frontend UI | Streamlit |
| Agent Orchestration | LangChain + LangGraph (`PostgresSaver`) |
| LLM Gateway | Cloudflare AI Gateway BYOK (`/compat`, `default` -> `fallback` alias) |
| LLMs | Groq `openai/gpt-oss-120b` (Responder), `openai/gpt-oss-20b` (Planner), `qwen/qwen3.8-27b` (Guardrails) |
| Safety Guardrails | NVIDIA NeMo Guardrails (Colang intent & jailbreak flows) |
| Vector Database | Supabase (`pgvector` + `match_document_chunks` RPC) |
| Embeddings | Gemini `models/gemini-embedding-2-preview` (3072-dim) |
| Reranking | Jina AI `jina-reranker-v3.5` |
| Caching & Rate Limit | Upstash Redis (`slowapi` + normalized query cache) |
| Document Parsing | `pypdf`, `pdfplumber`, `python-docx`, `python-pptx`, `beautifulsoup4` |
| Observability | LangSmith + Prometheus (`/metrics`) |
| Linting | Ruff |

---

## Project Structure

```text
├── app/
│   ├── agents/
│   │   ├── graph.py                 # LangGraph StateGraph + PostgresSaver checkpointer
│   │   ├── state.py                 # AgentState definition
│   │   └── nodes/
│   │       ├── planner.py           # Conversational vs technical intent router
│   │       ├── retriever.py         # Supabase search + Jina Reranker v3.5
│   │       └── responder.py         # Grounded, scope-adaptive response synthesizer
│   ├── gateway/
│   │   └── client.py                # Cloudflare AI Gateway BYOK & Groq failover client
│   ├── guardrails/
│   │   ├── colang_rules.py          # Colang flows (off-topic, jailbreak, greetings, help)
│   │   └── rails.py                 # NeMo Guardrails singleton + fallback execution
│   ├── ingestion/
│   │   ├── chunking/splitter.py     # Paragraph chunker (1500-char limit)
│   │   ├── loaders/                 # Local parsers: pdf, html, office, text
│   │   └── processor.py             # Parse -> chunk -> embed -> Supabase upsert + cache clear
│   ├── services/
│   │   ├── cache/query_cache.py     # Upstash Redis normalized 24h RAG cache
│   │   ├── health/connection_checker.py # 7-service connectivity probe
│   │   └── retrieval/
│   │       ├── embedding.py         # Gemini embedding client with backoff retries
│   │       ├── ranking_service.py   # Jina Reranker v3.5 client with retries
│   │       └── supabase_service.py  # Supabase pgvector RPC wrapper
│   ├── config.py                    # Centralized environment settings
│   ├── health.py                    # /health and /ready endpoints
│   ├── logging.py                   # Request-scoped logging & LangSmith setup
│   └── main.py                      # FastAPI entrypoint, auth, rate limiting & /query
├── ui/
│   └── app.py                       # Streamlit chat interface
├── DATA/
│   ├── true_data/                   # Kubernetes technical documentation (6 files)
│   └── noisy_sample_10/             # Distractor documents for retrieval testing (10 files)
├── .env.example                     # Environment variables template
├── .gitignore
└── requirements.txt
```

---

## Setup & Configuration

### 1. Create Virtual Environment & Install Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your credentials:

- **Stored in Cloudflare AI Gateway BYOK** (`Provider Keys`): your primary (`default`) and optional backup (`fallback`) keys for **Groq** and **Google AI Studio**. Keep only `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_GATEWAY_ID`, and `CLOUDFLARE_API_TOKEN` in `.env`.
- **Stored in `.env`**: `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`, `POSTGRES_URI`, `REDIS_URL`, `JINA_API_KEY`, `LANGSMITH_API_KEY`, and `RAG_API_KEY` (with optional `GEMINI_API_KEY` / `GEMINI_FALLBACK_API_KEY` only if not using Cloudflare BYOK for Gemini).

---

## Usage

### 1. Verify External Connections

```bash
python -m app.services.health.connection_checker
```

Checks Postgres, Upstash Redis, Supabase (`document_chunks`), Cloudflare BYOK LLM gateway, Gemini Embeddings, Jina Reranker v3.5, and LangSmith.

### 2. Ingest Documents

Wipe existing chunks and ingest `true_data`, then append `noisy_sample_10` (ingestion automatically clears the Redis query cache):

```bash
python -m app.ingestion.processor DATA/true_data true --wipe
python -m app.ingestion.processor DATA/noisy_sample_10 noisy
```

### 3. Run the FastAPI Backend & Streamlit UI

Terminal 1 — FastAPI API:

```bash
uvicorn app.main:app --reload --port 8000
```

Terminal 2 — Streamlit UI:

```bash
streamlit run ui/app.py
```

---

## API Endpoints

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| `GET` | `/` | Public | Service status message |
| `GET` | `/health` | Public | Liveness probe |
| `GET` | `/ready` | Public | Readiness probe verifying all 7 external dependencies |
| `POST` | `/query` | Bearer `RAG_API_KEY` | Runs Redis cache -> Guardrails -> LangGraph RAG pipeline (rate limited) |
| `GET` | `/graph` | Bearer `RAG_API_KEY` | Renders the compiled LangGraph workflow as PNG |
| `GET` | `/metrics` | Public | Prometheus metrics (`rag_requests_total`, `rag_request_duration_seconds`, `guardrails_blocks_total`) |

---

## Next Planned Step

- **Automated Evaluation Pipeline**: RAGAS + DeepEval evaluation harness (`evals/`) to benchmark faithfulness, answer relevancy, context precision/recall, and guardrail accuracy.
