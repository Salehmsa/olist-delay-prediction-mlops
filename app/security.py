"""
API protection for the prediction routes (Dec 2026).

Three controls, all configured through environment variables so the same
image runs locally with zero setup and in a public deployment locked down:

API key (X-API-Key header)
    API_KEYS = comma-separated list of accepted keys. When it is set, the
    protected routes reject a missing or wrong key with 401. When it is
    unset or empty, authentication is OFF and a warning is logged once at
    startup - that keeps `docker compose up --build` and the test suite
    working on a clean machine, and makes "off" a visible, deliberate state
    rather than a silent default. Keys are compared in constant time.

Rate limit
    RATE_LIMIT_PER_MINUTE (default 60) requests per client per rolling
    60 seconds on the protected routes; beyond it the API answers 429 with
    a Retry-After header. A client is its API key when one is used,
    otherwise its IP address. The counter lives in this process's memory:
    correct for a single container (this project's deployment), not shared
    across replicas - a multi-instance deployment would move it to Redis or
    the API gateway.

CORS
    CORS_ALLOW_ORIGINS = comma-separated origins allowed to call the API
    from a browser. Unset means no CORS headers at all, so browsers block
    cross-origin calls by default - the safe default for an API that has
    no browser front end of its own.
"""

import os
import secrets
import threading
import time
from collections import defaultdict, deque

from fastapi import Header, HTTPException, Request

from src.utils.logger import logger

WINDOW_SECONDS = 60


def _csv_env(name: str) -> list[str]:
    return [v.strip() for v in os.getenv(name, "").split(",") if v.strip()]


def configured_api_keys() -> list[str]:
    return _csv_env("API_KEYS")


def cors_origins() -> list[str]:
    return _csv_env("CORS_ALLOW_ORIGINS")


def rate_limit_per_minute() -> int:
    return int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))


def log_security_posture() -> None:
    if configured_api_keys():
        logger.info("API key authentication ON for prediction routes")
    else:
        logger.warning(
            "API key authentication OFF (API_KEYS not set) - fine for local "
            "use, never for a public deployment"
        )
    logger.info("rate limit: %s requests/minute per client", rate_limit_per_minute())


class RateLimiter:
    """Sliding-window counter per client id, safe across worker threads."""

    def __init__(self) -> None:
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(self, client_id: str, limit: int) -> int | None:
        """Record one request. Returns None if allowed, else seconds to wait."""
        now = time.monotonic()
        with self._lock:
            window = self._hits[client_id]
            while window and now - window[0] >= WINDOW_SECONDS:
                window.popleft()
            if len(window) >= limit:
                return max(1, int(WINDOW_SECONDS - (now - window[0])) + 1)
            window.append(now)
            return None

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = RateLimiter()


def require_api_key(
    request: Request, x_api_key: str | None = Header(default=None)
) -> None:
    """FastAPI dependency for the protected routes: auth first, then rate limit."""

    keys = configured_api_keys()
    if keys:
        if not x_api_key or not any(secrets.compare_digest(x_api_key, k) for k in keys):
            raise HTTPException(
                status_code=401,
                detail="missing or invalid API key (send it as X-API-Key)",
                headers={"WWW-Authenticate": "ApiKey"},
            )
        client_id = "key:" + x_api_key[-6:]
    else:
        client_id = "ip:" + (request.client.host if request.client else "unknown")

    retry_after = rate_limiter.hit(client_id, rate_limit_per_minute())
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail="rate limit exceeded",
            headers={"Retry-After": str(retry_after)},
        )
