"""Per-IP sliding-window rate limiter and structured latency logging middleware."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import defaultdict, deque

from fastapi import Request
from fastapi.responses import JSONResponse

logger = logging.getLogger("finbase.api")


class InMemoryRateLimiter:
    """Thread-safe sliding-window rate limiter keyed by client IP."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._hits[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - q[0])) + 1)
                return False, retry_after
            q.append(now)
            return True, 0


async def request_logging_and_rate_limit(
    request: Request,
    call_next,
    limiter: InMemoryRateLimiter,
):
    """Apply rate limiting to /api/chat and emit structured JSON logs (no secrets/PII)."""
    t0 = time.perf_counter()
    if request.url.path == "/api/chat" and request.method == "POST":
        client_ip = request.client.host if request.client else "unknown"
        allowed, retry_after = limiter.allow(client_ip)
        if not allowed:
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(retry_after)},
                content={
                    "error": "rate_limit_exceeded",
                    "message": f"Too many requests. Please wait {retry_after}s and try again.",
                },
            )

    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if request.url.path.startswith("/api/"):
        logger.info(
            json.dumps(
                {
                    "event": "api_request",
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "latency_ms": elapsed_ms,
                }
            )
        )
    return response
