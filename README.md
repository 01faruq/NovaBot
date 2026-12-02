# NovaBot — Agentic RAG Internal Company Assistant

> **Disclaimer:** **NovaPay Technologies** and all policy documents in `docs/` are **fictional sample artifacts** created specifically to demonstrate and evaluate a grounded Retrieval-Augmented Generation (RAG) architecture.

## Overview
NovaBot is a modular, framework-free **Agentic RAG** CLI assistant built with Python, `uv`, ChromaDB, and the OpenAI Responses API (`client.responses.create`). Instead of querying a vector database blindly on every turn, the LLM acts as a reasoning router—invoking `search_company_docs` only when company policy facts are needed and answering conversational prompts directly.

## Architecture

```text
User Prompt ──► ConversationMemory (Sliding Window)
                      │
                      ▼
            client.responses.create()
               ├── Conversational ──► Direct Response
               └── Policy Query   ──► search_company_docs() ──► ChromaDB (Cosine + Cutoff)
                                              │
                                              ▼
                                 Grounded Answer + [Source, Page] Citation

## Project Structure
novapay-rag-assistant/
├── docs/                  # Source PDFs (Employee Handbook & Security Policy)
├── config.py              # API client setup, hyperparameters & guarded system prompt
├── db_setup.py            # Persistent ChromaDB collection factory
├── ingest.py              # PDF/Markdown text extractor & overlapping chunker
├── tools.py               # Semantic search tool with cosine distance filtering
├── memory.py              # Bounded sliding-window history with orphan-output guard
├── main.py                # Responses API tool-execution loop & CLI (--debug supported)
├── eval.py                # Automated retrieval hit-rate & out-of-scope test suite
├── .env.example           # Environment variable template
└── pyproject.toml         # uv dependency manifest

## Key Engineering Decisions
Agentic RAG vs. Naive RAG: Exposing vector search as a function tool eliminates unnecessary embedding lookups on greetings/clarifications and allows multi-query refinement.

Overlapping Chunking (500 chars / 100 overlap): Prevents sentences split across chunk boundaries from losing semantic context.

Idempotent Ingestion: Deterministic chunk IDs ({filename}_p{page}_c{idx}) paired with collection.upsert() allow safe re-indexing without duplicate vectors.

Guardrails & Distance Filtering: Combines a cosine distance cutoff (<= 0.65) with strict citation rules and prompt-injection boundaries to prevent hallucination.

Quickstart (with uv)
Install dependencies:

Bash
uv sync
Configure environment variables:

Bash
cp .env.example .env
# Open .env and add your real GROQ_API_KEY
Ingest the PDF documents into ChromaDB:

Bash
uv run python ingest.py
Run the retrieval evaluation suite:

Bash
uv run python eval.py
Start the assistant (normal or debug mode):

Bash
uv run python main.py
uv run python main.py --debug