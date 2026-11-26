"""FastAPI application entrypoint and health check."""

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.admin import router as admin_router
from app.api.chat import router as chat_router
from app.api.feedback import router as feedback_router
from app.core.config import get_settings
from app.db.session import get_db

app = FastAPI(title="Sarathi")
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(chat_router)
app.include_router(feedback_router)
app.include_router(admin_router)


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
