# Automated Customer Support — LangGraph Corrective RAG

A production-grade, bilingual (**Persian / English**) customer support system powered by a stateful **LangGraph Corrective RAG** workflow, **Hybrid Retrieval (BM25 + ChromaDB via Reciprocal Rank Fusion)**, and a unified `SupportService` serving **CLI**, **FastAPI**, and **Telegram**.

---

## Architecture

```mermaid
flowchart TD
    START([START]) --> triage[triage_and_rewrite]
    triage -->|intent == greeting| greeting[handle_greeting]
    triage -->|intent == escalate| escalate[escalate_to_human]
    triage -->|intent == support_rag| retrieve[hybrid_retrieve]

    retrieve --> grade[grade_documents]
    grade -->|relevant_docs found| answer[generate_answer]
    grade -->|none & retry_count < max_retries| rewrite[rewrite_for_retry]
    rewrite --> retrieve
    grade -->|retries exhausted| escalate

    greeting --> END([END])
    answer --> END
    escalate --> END
```

### Key Capabilities
- **Stateful Corrective RAG (`src/support_rag/graph.py`)**: Intent triage, conversation-aware query rewriting, document relevance grading, bounded query-rewrite retry loop, and polite human escalation without hallucination—persisted per `thread_id` via LangGraph `MemorySaver`.
- **Bilingual Hybrid Retrieval (`src/support_rag/retrieval.py`)**: Persian/English text normalization (`ي`/`ك` unification, digit normalization, ZWNJ handling), Okapi `BM25`, and dense `ChromaDB` retrieval fused with **Reciprocal Rank Fusion (RRF)**.
- **Flexible Providers & Embeddings (`src/support_rag/config.py`, `llm.py`)**:
  - LLMs: `gemini` (`gemini-3.5-flash` default), `openai_compatible` (GitHub Models / OpenRouter), `ollama`, and `mock` (offline deterministic testing).
  - Embeddings: `local_tfidf` (zero-download offline default), `sentence_transformers` (`paraphrase-multilingual-mpnet-base-v2`), `gemini` (`gemini-embedding-001`), and `openai_compatible`.
- **PII-Safe Ingestion (`src/support_rag/ingestion.py`)**: Redacts emails, IPv4 addresses, Iranian phone numbers, and national IDs from `.jsonl`, `.json`, or raw `.txt` chat transcripts before chunking and indexing.
- **Unified Interfaces**: Typer + Rich CLI (`support-rag`), FastAPI REST server, and `python-telegram-bot` adapter all share `SupportService`.

---

## Quickstart

### 1. Install with `uv` (Python 3.11+)

```bash
python3 -m venv .venv
.venv/bin/pip install uv
.venv/bin/uv pip install -e ".[dev]"
```

Optional: install `sentence-transformers` for local neural multilingual embeddings:

```bash
.venv/bin/uv pip install -e ".[dev,embeddings]"
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY (or GITHUB_TOKEN / OPENAI_API_KEY / TELEGRAM_BOT_TOKEN)
```

### 3. Ingest Sample Knowledge Base & Query

```bash
# Index the bundled bilingual cloud/GPU support KB
.venv/bin/support-rag ingest --reset

# Inspect system & index stats
.venv/bin/support-rag stats

# Ask a single question (uses .env provider, or --provider mock for offline)
.venv/bin/support-rag ask "شرایط اجاره GPU 3080 چیست؟" --provider mock

# Start an interactive multi-turn terminal chat
.venv/bin/support-rag chat --thread-id demo-1
```

---

## Interfaces

### FastAPI Server

```bash
.venv/bin/support-rag serve --host 0.0.0.0 --port 8000
```

Endpoints:
- `GET /health` — liveness check
- `GET /stats` — provider, embedding backend, and indexed chunk counts
- `POST /ingest` — ingest `.jsonl` / `.json` / `.txt` data (`{"data_path": "...", "reset": true}`)
- `POST /chat` — stateful Corrective RAG turn (`{"query": "...", "thread_id": "..."}`)

### Telegram Bot

```bash
export TELEGRAM_BOT_TOKEN="your_telegram_bot_token"
.venv/bin/support-rag telegram
```

---

## Evaluation & Benchmarks

The evaluation suite (`evals/runner.py`) compares **Baseline Naive 1-Shot RAG** against **LangGraph Corrective RAG** across 16 bilingual cases (`evals/benchmark.jsonl`: Persian & English in-scope queries, out-of-scope queries, and adversarial/explicit escalation cases).

Run offline benchmark:

```bash
.venv/bin/python -m evals.runner --provider mock
```

Observed offline (`--provider mock`, `local_tfidf` embeddings, `top_k=5`) results:

| Metric | Baseline 1-Shot RAG | LangGraph Corrective RAG |
| :--- | ---: | ---: |
| **Retrieval Recall@5** | 100.0% | 100.0% |
| **Groundedness / Citation Rate** | 100.0% | 100.0% |
| **Escalation / Abstention Accuracy** | 75.0% | 93.8% |
| **Avg Latency (ms)** | 1.74 | 6.04 |

> **Note:** `--provider mock` measures pipeline mechanics, routing, and hybrid retrieval deterministically without network calls. For live LLM quality evaluation, run `--provider gemini` or `--provider openai_compatible` with valid API credentials.

---

## Development & Quality Checks

```bash
.venv/bin/ruff format --check src tests evals
.venv/bin/ruff check src tests evals
.venv/bin/mypy src
.venv/bin/pytest -v
```
