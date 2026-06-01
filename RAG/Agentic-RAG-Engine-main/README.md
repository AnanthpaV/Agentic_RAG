# 🧠 Agentic RAG Engine

> Production-grade Agentic Retrieval-Augmented Generation platform built with LangGraph, FastAPI, and Streamlit.

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.0-green.svg)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109-teal.svg)](https://fastapi.tiangolo.com)
[![Tests](https://img.shields.io/badge/Tests-75%20passing-brightgreen.svg)](#testing)

Traditional RAG retrieves blindly. **Agentic RAG retrieves intelligently** — analyzing queries, decomposing complex questions, evaluating retrieval quality, and iteratively refining until the answer is grounded and trustworthy.

---

## Architecture

```
User Question
     │
     ▼
QUERY_ANALYZER ──(simple)──────────────► GENERATOR
     │                                       │
     └──(complex)──► DECOMPOSER              │
                          │                  │
                          ▼                  │
                      RETRIEVER ◄────────────┘
                    ┌────┴────┐
              vector│  web   │sql   ← parallel (ThreadPoolExecutor)
                    └────┬────┘
                         ▼
                     EVALUATOR
               semantic·completeness·freshness·authority
                         │
              ┌──────────┴──────────┐
          (good)                (poor, iter<3)
              ▼                     ▼
          GENERATOR             RETRIEVER (loop)
              │
          FACT_CHECKER
              │
           ANSWER + CITATIONS
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Add GROQ_API_KEY (free at console.groq.com — no credit card)

# 3. Test LLM connection
python diagnose.py

# 4. Launch demo UI
streamlit run src/demo.py

# 5. Launch REST API (optional, separate terminal)
uvicorn src.api:app --reload --port 8000
```

---

## Configuration

Copy `.env.example` → `.env` and fill in values:

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | Yes* | Free LLM — [console.groq.com](https://console.groq.com) |
| `GEMINI_API_KEY` | Yes* | Free LLM — [aistudio.google.com](https://aistudio.google.com/apikey) |
| `OPENAI_API_KEY` | Yes* | Paid LLM — [platform.openai.com](https://platform.openai.com) |
| `TAVILY_API_KEY` | No | Web search free tier — [tavily.com](https://tavily.com) |
| `ENABLE_AUTH` | No | Enable JWT auth (default: `false`) |
| `REDIS_URL` | No | Redis for caching + rate limiting |
| `LOCAL_FOLDERS` | No | Comma-separated folder paths to index |

*At least one LLM provider required. Priority: `GROQ > GEMINI > OPENAI`.

---

## API Reference

### Query
```bash
POST /query
Content-Type: application/json

{
  "question": "How does face recognition work?",
  "sources": ["vector", "web", "sql"],
  "max_iterations": 3,
  "session_id": "my-session"
}
```

### Streaming (Server-Sent Events)
```bash
POST /query/stream
# Streams tokens: data: {"type":"token","content":"..."}\n\n
```

### Upload Documents
```bash
POST /upload
Content-Type: multipart/form-data
# files[]: PDF, TXT, or MD files (max 20 MB each)
```

### Authentication
```bash
POST /auth/register    # {"username","password","email"}
POST /auth/login       # {"username","password"} → {access_token, refresh_token}
POST /auth/refresh     # {"refresh_token"} → new access_token
POST /auth/logout      # {"refresh_token"}
GET  /auth/me          # current user info
```

### Monitoring
```bash
GET /health            # {"status":"ok"}
GET /metrics           # latency stats, per-node timings, last 500 requests
GET /sources           # retriever availability status
```

---

## Retrieval Sources

| Source | Key Needed | Install |
|--------|-----------|---------|
| `vector` | — | Auto (ChromaDB) |
| `web` | `TAVILY_API_KEY` | Included |
| `sql` | — | Auto (SQLite) |
| `github` | `GITHUB_TOKEN` | `pip install PyGithub` |
| `youtube` | `YOUTUBE_API_KEY` | `pip install youtube-transcript-api` |
| `notion` | `NOTION_API_KEY` | `pip install notion-client` |
| `gdrive` | `GOOGLE_SERVICE_ACCOUNT_JSON` | `pip install google-api-python-client` |
| `local` | `LOCAL_FOLDERS=path1,path2` | — |

---

## Evaluation

```bash
# Run RAGAS-style benchmark
python -m evaluation.benchmark

# Custom dataset
python -m evaluation.benchmark --dataset evaluation/sample_dataset.json --output results.json
```

**Metrics:** Faithfulness · Context Precision · Context Recall · Answer Relevancy

---

## Testing

```bash
pytest tests/test_workflow.py tests/test_phases.py tests/test_auth.py tests/test_retrievers_advanced.py -v
# 75 tests, all passing
```

---

## Project Structure

```
src/
├── api.py              FastAPI REST API
├── demo.py             Streamlit chat UI
├── llm.py              Multi-provider LLM adapter (Groq/Gemini/OpenAI)
├── config.py           Centralised configuration + validation
├── security.py         Rate limiting, injection detection, sanitization
├── cache.py            Query cache (Redis + in-memory TTL)
├── ingest.py           Document extraction + smart chunking
├── graph/
│   ├── state.py        LangGraph TypedDict state
│   ├── nodes.py        5 node implementations
│   ├── workflow.py     Graph builder + AgenticRAGEngine
│   └── decomposer.py   Sub-query decomposition node
├── memory/             Conversation memory (InMemory + Redis backends)
├── retrievers/         8 retriever implementations + registry
├── evaluators/         Relevance, Completeness, Freshness + HybridEvaluator
├── observability/      MetricsStore + structured logging
└── auth/               JWT tokens + bcrypt + SQLite user store
evaluation/
├── ragas_eval.py       RAGAS metrics (Faithfulness/Precision/Recall/Relevancy)
├── benchmark.py        Automated benchmark runner
└── sample_dataset.json 5 sample evaluation questions
docs/
├── ARCHITECTURE_REVIEW.md   Full audit + diagrams
├── DEPLOYMENT.md            Docker + environment configs
├── FEATURES.md              Feature reference table
└── ROADMAP.md               Phases 17-20 + future plans
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `"Based on retrieved evidence [1]..."` in answer | LLM not working — run `python diagnose.py` |
| `needs_retrieval: false` on document questions | Restart Streamlit (don't click Rerun) |
| Groq `429` error | Free tier rate limit — wait 1 minute |
| Chroma import error | `pip install chromadb>=0.5.0` |
| `bcrypt` error | `pip install bcrypt==4.0.1` |

---

## License

MIT — see [LICENSE](LICENSE)
