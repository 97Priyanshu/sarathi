"""Tests for the /health endpoint."""

from httpx import ASGITransport, AsyncClient

from app.main import app


async def test_health_ok() -> None:
    """Verify /health reports db ok and pgvector enabled."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "db": "ok", "pgvector": True}
