"""FastAPI application entrypoint and health check."""

from fastapi import Depends, FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db

app = FastAPI(title="Sarathi")


@app.get("/health")
async def health(db: AsyncSession = Depends(get_db)) -> dict[str, str | bool]:  # noqa: B008
    """Check database connectivity and pgvector extension availability."""
    try:
        await db.execute(text("SELECT 1"))
        result = await db.execute(
            text("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
        )
        pgvector_enabled = bool(result.scalar())
        return {"status": "ok", "db": "ok", "pgvector": pgvector_enabled}
    except Exception:
        return {"status": "error", "db": "error", "pgvector": False}
