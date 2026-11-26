# Sarathi: Project Context

## What
A RAG assistant that answers questions about MP and central government schemes
(Hindi, English, Hinglish) with citations. Portfolio project; quality and
explainability matter more than feature count.

## Non-negotiable rules
- Answers come ONLY from retrieved sources. Cite as [n]. If sources do not
  support an answer, say "I don't know" (in the user's language).
- Reply in the language the user wrote in.
- Write the RAG pipeline ourselves. Do NOT add LangChain or LlamaIndex.
- Never commit secrets. .env is gitignored. Never print API keys.
- Small readable modules, type hints, a test for each module, ruff clean.
- Developer is on Windows 11 + PowerShell. Use Windows-compatible commands.
- Do only what the current task asks. No extra features.
-Every retrieval or prompt change must be measured with the eval harness. Record results in docs/EXPERIMENTS.md

## Stack
Python 3.12, FastAPI, SQLAlchemy 2 (async), Alembic, PostgreSQL + pgvector,
PyMuPDF, Gemini (embeddings + LLM) via google-genai, React (Vite) frontend.

## Layout
app/{api,core,db,ingest,retrieval,llm}, scripts/, data/raw (gitignored),
data/sources.csv, eval/, tests/, frontend/, docs/

## Config (.env)
DATABASE_URL, GEMINI_API_KEY, EMBEDDING_MODEL, EMBEDDING_DIM, LLM_MODEL

## Commands
- Start DB: docker compose up -d
- Run API: uvicorn app.main:app --reload
- Tests: pytest
- Lint: ruff check .

## Status
- [ ] Phase 0 foundation
- [ ] CP1: schema, ingestion, retrieval + cited streaming answers, UI, deploy

## Decisions log
(append short decisions here as we go)