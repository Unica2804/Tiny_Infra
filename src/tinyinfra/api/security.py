"""Optional bearer auth and per-client rate limiting."""

import os
import secrets
import time

from fastapi import HTTPException, Request


class RateLimiter:
    def __init__(self, limit: int, window: float = 60.0):
        self.limit = limit
        self.window = window
        self.hits: dict[str, tuple[float, int]] = {}

    def allow(self, key: str) -> tuple[bool, float]:
        now = time.monotonic()
        start, count = self.hits.get(key, (now, 0))
        if now - start >= self.window:
            start, count = now, 0
        if count >= self.limit:
            return False, self.window - (now - start)
        self.hits[key] = (start, count + 1)
        return True, 0.0


async def authorize(request: Request) -> None:
    expected = os.environ.get("TINYINFRA_API_KEY", "")
    header = request.headers.get("authorization", "")
    token = header[7:] if header.lower().startswith("bearer ") else ""

    if expected and not secrets.compare_digest(token, expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    limiter: RateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is not None:
        client = token or (request.client.host if request.client else "anonymous")
        ok, retry = limiter.allow(client)
        if not ok:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded",
                headers={"Retry-After": str(max(1, int(retry)))},
            )
