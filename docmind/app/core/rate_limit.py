"""Simple in-memory sliding-window rate limiter for chat endpoints."""

import threading
import time
from collections import defaultdict, deque

from fastapi import Request

from app.core.exceptions import RateLimitExceededError


class InMemoryRateLimiter:
    """Thread-safe sliding window rate limiter keyed by client IP."""

    def __init__(self, max_requests: int, window_seconds: int) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        """Record a hit for key and raise RateLimitExceededError if over limit."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])))
                raise RateLimitExceededError(
                    f"Rate limit exceeded ({self.max_requests} requests per {self.window_seconds}s). "
                    f"Retry in {retry_after}s.",
                    details={"retry_after_seconds": retry_after},
                )
            bucket.append(now)

    def reset(self) -> None:
        """Clear all recorded hits (useful for testing)."""
        with self._lock:
            self._hits.clear()


def get_client_ip(request: Request) -> str:
    """Extract client IP respecting X-Forwarded-For if present."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
