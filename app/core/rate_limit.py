"""In-memory per-IP rate limiter and global daily request cap."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Callable
from datetime import UTC, date, datetime
from functools import lru_cache

from fastapi import Depends, HTTPException, Request

from app.core.config import get_settings


def extract_client_ip(request: Request) -> str:
    """Return the client IP address, honoring X-Forwarded-For behind a proxy."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        first = forwarded.split(",")[0].strip()
        if first:
            return first
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class RateLimiter:
    """Sliding-window per-IP rate limiter with a UTC daily global request cap."""

    def __init__(
        self,
        *,
        per_minute: int = 10,
        daily_cap: int = 200,
        window_seconds: float = 60.0,
        clock: Callable[[], float] | None = None,
        today_fn: Callable[[], date] | None = None,
    ) -> None:
        self.per_minute = per_minute
        self.daily_cap = daily_cap
        self.window_seconds = window_seconds
        self._clock = clock or time.monotonic
        self._today_fn = today_fn or (lambda: datetime.now(UTC).date())
        self._ip_hits: dict[str, deque[float]] = defaultdict(deque)
        self._day: date = self._today_fn()
        self._daily_count: int = 0

    def _rollover_day_if_needed(self) -> None:
        current_day = self._today_fn()
        if current_day != self._day:
            self._day = current_day
            self._daily_count = 0

    def check_and_record(self, client_ip: str) -> None:
        """Enforce daily cap and per-IP rate limit, recording the request if allowed."""
        self._rollover_day_if_needed()

        if self.daily_cap > 0 and self._daily_count >= self.daily_cap:
            raise HTTPException(
                status_code=429,
                detail="Daily demo request limit reached. Please try again tomorrow.",
            )

        now = self._clock()
        hits = self._ip_hits[client_ip]
        cutoff = now - self.window_seconds
        while hits and hits[0] <= cutoff:
            hits.popleft()

        if self.per_minute > 0 and len(hits) >= self.per_minute:
            retry_after = max(1, int(self.window_seconds - (now - hits[0])) + 1)
            raise HTTPException(
                status_code=429,
                detail="Too many requests. Please wait a minute before trying again.",
                headers={"Retry-After": str(retry_after)},
            )

        hits.append(now)
        self._daily_count += 1


@lru_cache
def get_rate_limiter() -> RateLimiter:
    """Return a singleton RateLimiter configured from application settings."""
    settings = get_settings()
    return RateLimiter(
        per_minute=settings.RATE_LIMIT_PER_MINUTE,
        daily_cap=settings.DAILY_REQUEST_CAP,
    )


def enforce_rate_limit(
    request: Request,
    limiter: RateLimiter = Depends(get_rate_limiter),  # noqa: B008
) -> None:
    """FastAPI dependency that enforces per-IP and daily request limits."""
    limiter.check_and_record(extract_client_ip(request))
