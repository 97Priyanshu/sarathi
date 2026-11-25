"""Unit and endpoint tests for per-IP rate limiting and daily request cap."""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from app.core.rate_limit import RateLimiter, extract_client_ip


def _make_request(client_host: str = "192.0.2.1", xff: str | None = None) -> Request:
    headers = []
    if xff is not None:
        headers.append((b"x-forwarded-for", xff.encode("latin-1")))
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/chat/stream",
        "headers": headers,
        "client": (client_host, 12345),
    }
    return Request(scope)


def test_extract_client_ip_prefers_x_forwarded_for() -> None:
    """extract_client_ip uses the first address in X-Forwarded-For when present."""
    req = _make_request(client_host="10.0.0.1", xff="203.0.113.9, 10.0.0.1")
    assert extract_client_ip(req) == "203.0.113.9"
    assert extract_client_ip(_make_request(client_host="198.51.100.7")) == "198.51.100.7"


def test_per_ip_rate_limit_and_window_recovery() -> None:
    """Requests beyond per_minute raise 429 for that IP until the window elapses."""
    now = [100.0]
    limiter = RateLimiter(
        per_minute=2,
        daily_cap=100,
        window_seconds=60.0,
        clock=lambda: now[0],
    )

    limiter.check_and_record("1.1.1.1")
    limiter.check_and_record("1.1.1.1")

    with pytest.raises(HTTPException) as exc_info:
        limiter.check_and_record("1.1.1.1")
    assert exc_info.value.status_code == 429
    assert exc_info.value.headers is not None
    assert int(exc_info.value.headers["Retry-After"]) >= 1

    # Different IP is unaffected.
    limiter.check_and_record("2.2.2.2")

    # Advancing past the 60s window allows requests again.
    now[0] = 161.0
    limiter.check_and_record("1.1.1.1")


def test_daily_cap_blocks_across_ips_and_resets_next_day() -> None:
    """Daily cap blocks all IPs once reached and resets on UTC day rollover."""
    current_day = [date(2026, 11, 25)]
    limiter = RateLimiter(
        per_minute=10,
        daily_cap=3,
        clock=lambda: 100.0,
        today_fn=lambda: current_day[0],
    )

    limiter.check_and_record("1.1.1.1")
    limiter.check_and_record("2.2.2.2")
    limiter.check_and_record("3.3.3.3")

    with pytest.raises(HTTPException) as exc_info:
        limiter.check_and_record("4.4.4.4")
    assert exc_info.value.status_code == 429
    assert "Daily" in exc_info.value.detail

    current_day[0] = current_day[0] + timedelta(days=1)
    limiter.check_and_record("4.4.4.4")
