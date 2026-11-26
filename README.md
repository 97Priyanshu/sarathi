# Sarathi (सारथी)

**Sarathi** is a citation-grounded RAG assistant that answers questions about Madhya Pradesh (MP) and Central Government welfare schemes in **Hindi, English, and Hinglish**.

Government scheme circulars and guidelines are often long PDFs scattered across portals, making it hard for citizens and field workers to verify eligibility, benefits, and application steps. Sarathi indexes official PDFs into PostgreSQL + `pgvector`, retrieves the most relevant passages, and streams answers strictly grounded in those sources with clickable `[n]` citations—or abstains (`"I don't know"`) when the retrieved documents do not support an answer.

> **Disclaimer:** Informational only; verify with the official office.

---

## Architecture

```mermaid
flowchart LR
    U["User Browser (React + Vite + Tailwind)"] -->|POST /chat/stream SSE| API["FastAPI Backend"]
    PDF["Official Scheme PDFs (data/raw)"] -->|PyMuPDF + Chunking + chunk_set| ING["Ingest CLI (app.ingest.cli)"]
    ING -->|Gemini Embeddings + Cache| DB[("PostgreSQL + pgvector + FTS")]
    API -->|Rate Limit & Daily Cap| RL["Per-IP + Daily Quota Guard"]
    RL -->|Query Rewrite (off/auto/always)| RW["Gemini Query Rewriter"]
    RW -->|Vector + Keyword + RRF| RET["Hybrid Retrieval (chunk_set filter)"]
    RET -->|Optional LLM / Cohere Rerank| RR["Reranker"]
    RR -->|Score < MIN_SCORE| ABST["Abstain (No Hallucination)"]
    RR -->|Top-K Chunks + Prompt| GEM_L["Gemini LLM (Streaming)"]
    GEM_L -->|SSE Tokens + Citations + QueryLog| U
    U -->|Thumbs Up/Down| FB["POST /feedback -> feedback table"]
```

Key design choices:
- **No orchestration frameworks**: Custom RAG pipeline (`app/ingest`, `app/retrieval`, `app/llm`) for full transparency and debuggability.
- **Hybrid retrieval + reranking**: Combines `pgvector` cosine similarity and PostgreSQL `simple` FTS via Reciprocal Rank Fusion (RRF), with optional query rewriting and LLM/Cohere reranking.
- **Chunking experiments (`chunk_set`)**: Chunks are tagged with `chunk_set` (default `"default"`) and tracked in `chunk_sets`, reusing `embedding_cache` whenever chunk text is unchanged.
- **Strict grounding**: Answers are restricted to retrieved chunks; citations are validated against retrieved indices, and low-confidence queries (`score < MIN_SCORE`) abstain automatically.
- **Public demo protection**: In-memory sliding-window per-IP rate limiting (`RATE_LIMIT_PER_MINUTE`) and a global UTC daily request cap (`DAILY_REQUEST_CAP`) prevent quota exhaustion.

---

## Quickstart (Docker Compose)

### 1. Clone and configure environment

```powershell
git clone <your-repo-url> sarathi
cd sarathi
Copy-Item .env.example .env
```

Edit `.env` and set your `GEMINI_API_KEY` (and optionally strong `POSTGRES_PASSWORD` for production).

### 2. Start PostgreSQL + Backend

```powershell
docker compose -f docker-compose.prod.yml up --build -d
```

This starts `pgvector/pgvector:pg16`, waits for Postgres to become healthy, runs `alembic upgrade head` automatically on startup, and launches FastAPI on `http://localhost:8000`.

Verify health:

```powershell
Invoke-RestMethod http://localhost:8000/health
```

### 3. Ingest scheme PDFs

Place your PDFs in `data/raw/` (matching entries in `data/sources.csv`), then run the ingestion CLI inside the running `api` container:

```powershell
docker compose -f docker-compose.prod.yml exec api python -m app.ingest.cli data/raw --sources data/sources.csv
```

### 4. Start the frontend (local preview)

```powershell
Set-Location frontend
Copy-Item .env.example .env
npm install
npm run dev
```

Open `http://localhost:5173`.

---

## Local Development (without Docker for API)

```powershell
# 1. Start Postgres + pgvector
docker compose up -d

# 2. Run migrations
.\.venv\Scripts\alembic.exe upgrade head

# 3. Start FastAPI
.\.venv\Scripts\uvicorn.exe app.main:app --reload

# 4. Run tests & lint
.\.venv\Scripts\pytest.exe
.\.venv\Scripts\ruff.exe check .
```

---

## Evaluation Results

Run the full experiment matrix (`mode x reranker x rewrite x chunk_set` at `temperature=0`) and regenerate `eval/results/summary.md` in one command:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_experiments
```

You can also customize dimensions or ingest an experimental `chunk_set` first:

```powershell
.\.venv\Scripts\python.exe -m app.ingest.cli data/raw --sources data/sources.csv --chunk-size 600 --overlap 100 --chunk-set small_600
.\.venv\Scripts\python.exe -m scripts.run_experiments --modes vector hybrid --rerankers none llm --rewrites off auto --chunk-sets default small_600
```

Baseline runs recorded on `eval/questions.sample.jsonl` (5 questions: 3 answerable, 2 unanswerable; `gemini-3.5-flash-lite`):

| Mode | Reranker | Rewrite | Chunk Set | Hit@5 | MRR | Faithfulness | Correctness | Correct-Abstain | False-Abstain | p50 (ms) | p95 (ms) | Cost / Q (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid | llm | off | default | 0.333 | 0.333 | - | - | 1.000 | 1.000 | 6931.6 | 16355.0 | - |
| vector | none | auto | default | - | - | 0.800 | 0.200 | 0.000 | 0.000 | 10220.2 | 24126.8 | - |

> Run `python -m scripts.run_experiments` against your indexed PostgreSQL database to populate the full matrix in `eval/results/summary.md`.

---

## Known Limitations

- **Hinglish vs Devanagari keyword matching**: PostgreSQL full-text search uses `to_tsvector('simple', ...)` on exact script tokens. A Latin-script Hinglish query cannot keyword-match Devanagari text in Hindi PDFs (`vector` or `hybrid` mode is required for cross-script retrieval).
- **Legacy-font PDFs not ingested**: PyMuPDF extracts Unicode text only; scanned image-only PDFs without an OCR layer and older government circulars encoded in legacy non-Unicode fonts (e.g., Kruti Dev) are skipped or produce garbled text.
- **LLM-judge bias**: End-to-end answer evaluation uses a single Gemini LLM-as-judge (`GeminiJudge`), which can exhibit self-preference, verbosity bias, or sensitivity to prompt wording.
- **Static PDF corpus & in-memory rate limiter**: Answers come only from PDFs ingested into `data/raw/`, and rate limits/daily caps reset on container restart.

---

## What I Would Do Next

1. **Cross-script Hinglish-to-Devanagari normalization**: Add phonetic transliteration or bilingual query expansion before FTS so Hinglish queries hit Hindi-only circulars in keyword search.
2. **OCR + legacy-font conversion**: Add a pre-ingestion pipeline (Tesseract/Document AI for scans, Kruti Dev-to-Unicode converter for legacy MP circulars) so older scheme orders are searchable.
3. **Larger human-verified eval set & multi-judge calibration**: Expand `eval/questions.jsonl` beyond the sample set and calibrate `GeminiJudge` against human annotations to measure judge agreement.
4. **Production state**: Move rate limiting and daily quota counters to Redis, and add a lightweight admin UI for inspecting `weak-answers` and `chunk_sets`.

---

## Deployment Guide

### Option A: Backend + Database on a Small VPS (Docker Compose)

1. **Provision a VPS** (e.g., Ubuntu 24.04, 1–2 vCPU, 2 GB RAM) with Docker and Docker Compose installed, and open ports `80` and `443`.
2. **Clone the repository and configure `.env`**:
   ```bash
   git clone <your-repo-url> sarathi
   cd sarathi
   cp .env.example .env
   ```
   Update `.env`:
   - `GEMINI_API_KEY=<your-key>`
   - `POSTGRES_USER=sarathi`
   - `POSTGRES_PASSWORD=<strong-random-password>`
   - `POSTGRES_DB=sarathi`
   - `CORS_ORIGINS=https://your-frontend-domain.pages.dev` (or your Vercel URL)
   - `RATE_LIMIT_PER_MINUTE=10`
   - `DAILY_REQUEST_CAP=200`
3. **Start the stack**:
   ```bash
   docker compose -f docker-compose.prod.yml up -d --build
   ```
   Alembic migrations run automatically before `uvicorn` starts.
4. **Ingest PDFs**:
   Copy your PDFs into `data/raw/` on the VPS, then run:
   ```bash
   docker compose -f docker-compose.prod.yml exec api python -m app.ingest.cli data/raw --sources data/sources.csv
   ```
5. **Put HTTPS in front (Caddy example)**:
   Point an `A` record (`api.yourdomain.com`) to your VPS IP, install Caddy, and add to `/etc/caddy/Caddyfile`:
   ```caddyfile
   api.yourdomain.com {
       reverse_proxy 127.0.0.1:8000 {
           flush_interval -1
       }
   }
   ```
   (`flush_interval -1` ensures SSE tokens stream immediately without buffering.) Reload Caddy: `sudo systemctl reload caddy`.

### Option B: Backend + Database on Render

1. **Create a PostgreSQL database** in Render (PostgreSQL 16). Connect to it once and enable `pgvector`:
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   ```
2. **Create a Web Service** in Render connected to your GitHub repo:
   - **Runtime**: Docker (Render will use `Dockerfile` at the repo root, which runs `alembic upgrade head` on startup and binds to `$PORT`).
   - **Health Check Path**: `/health`
   - **Environment Variables**:
     - `DATABASE_URL`: Render's Internal Database URL, changing the scheme from `postgres://` or `postgresql://` to `postgresql+asyncpg://`
     - `GEMINI_API_KEY`: your Gemini API key
     - `CORS_ORIGINS`: `https://your-frontend.pages.dev` (or Vercel URL)
     - `RATE_LIMIT_PER_MINUTE`: `10`
     - `DAILY_REQUEST_CAP`: `200`
3. **Ingest PDFs**:
   From your local machine (using Render's *External* Database URL with `postgresql+asyncpg://`), run:
   ```powershell
   $env:DATABASE_URL="postgresql+asyncpg://<user>:<pass>@<render-external-host>/<db>"
   .\.venv\Scripts\python.exe -m app.ingest.cli data/raw --sources data/sources.csv
   ```

### Frontend on Cloudflare Pages

1. In the Cloudflare Dashboard, go to **Workers & Pages → Create → Pages → Connect to Git** and select your repository.
2. Configure the build settings:
   - **Root directory**: `frontend`
   - **Build command**: `npm run build`
   - **Build output directory**: `dist`
3. Add environment variable (for Production and Preview):
   - `VITE_API_URL` = `https://api.yourdomain.com` (your VPS or Render backend URL, no trailing slash)
4. Deploy. Update `CORS_ORIGINS` on your backend to include the `*.pages.dev` URL (and custom domain, if any).

### Frontend on Vercel

1. In the Vercel Dashboard, click **Add New → Project** and import your repository.
2. Configure **Project Settings**:
   - **Framework Preset**: Vite
   - **Root Directory**: `frontend`
   - **Build Command**: `npm run build`
   - **Output Directory**: `dist`
3. Add Environment Variable:
   - `VITE_API_URL` = `https://api.yourdomain.com` (your VPS or Render backend URL, no trailing slash)
4. Deploy. Update `CORS_ORIGINS` on your backend to include your `*.vercel.app` URL (and custom domain, if any).
