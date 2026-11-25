# Sarathi (सारथी)

**Sarathi** is a citation-grounded RAG assistant that answers questions about Madhya Pradesh (MP) and Central Government welfare schemes in **Hindi, English, and Hinglish**.

Government scheme circulars and guidelines are often long PDFs scattered across portals, making it hard for citizens and field workers to verify eligibility, benefits, and application steps. Sarathi indexes official PDFs into PostgreSQL + `pgvector`, retrieves the most relevant passages, and streams answers strictly grounded in those sources with clickable `[n]` citations—or abstains (`"I don't know"`) when the retrieved documents do not support an answer.

> **Disclaimer:** Informational only; verify with the official office.

---

## Architecture

```mermaid
flowchart LR
    U["User Browser (React + Vite + Tailwind)"] -->|POST /chat/stream SSE| API["FastAPI Backend"]
    PDF["Official Scheme PDFs (data/raw)"] -->|PyMuPDF + Chunking| ING["Ingest CLI (app.ingest.cli)"]
    ING -->|Gemini Embeddings| DB[("PostgreSQL + pgvector")]
    API -->|Rate Limit & Daily Cap| RL["Per-IP + Daily Quota Guard"]
    RL -->|Query Embedding| GEM_E["Gemini Embeddings API"]
    GEM_E -->|Cosine Similarity| DB
    DB -->|Top-K Chunks| API
    API -->|Score < MIN_SCORE| ABST["Abstain (No Hallucination)"]
    API -->|Prompt + Chunks| GEM_L["Gemini LLM (Streaming)"]
    GEM_L -->|SSE Tokens + Sources| U
```

Key design choices:
- **No orchestration frameworks**: Custom RAG pipeline (`app/ingest`, `app/retrieval`, `app/llm`) for full transparency and debuggability.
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

> Placeholder — populate after running the evaluation suite in `eval/`.

| Metric | Value | Notes |
| --- | --- | --- |
| Retrieval Recall@5 | _TBD_ | |
| Citation Precision | _TBD_ | |
| Groundedness / Faithfulness | _TBD_ | |
| Abstention Accuracy (Out-of-Scope) | _TBD_ | |
| Median First-Token Latency | _TBD_ | |

---

## Limitations

- **Static PDF corpus**: Only answers from PDFs explicitly ingested into `data/raw/`; does not browse live government portals.
- **Text-based PDFs**: Uses PyMuPDF text extraction; scanned/image-only PDFs without an OCR layer are skipped during extraction.
- **In-memory rate limiter**: Rate limits and daily caps reset if the API container restarts and are per-instance (sufficient for a single-instance public demo).
- **No conversational memory**: Each question is answered independently without multi-turn chat history.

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
