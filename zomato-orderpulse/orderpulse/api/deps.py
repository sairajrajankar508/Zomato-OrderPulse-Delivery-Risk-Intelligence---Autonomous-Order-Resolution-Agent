"""Dependencies and request guards."""

import secrets
import time
from collections import defaultdict, deque

from fastapi import Header, HTTPException, Request

from orderpulse.runtime import Runtime


def get_runtime(request: Request) -> Runtime:
    """The objects built in the application lifespan."""
    runtime: Runtime = request.app.state.runtime
    return runtime


def require_api_key(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    """Enforce ``ORDERPULSE_API_KEY`` when it is configured."""
    expected = request.app.state.settings.api_key
    if expected is None or not expected.get_secret_value():
        return
    if x_api_key is None or not secrets.compare_digest(x_api_key, expected.get_secret_value()):
        raise HTTPException(status_code=401, detail="invalid API key")


class RateLimiter:
    """Sliding one-minute window per client address (single process only)."""

    def __init__(self, per_minute: int) -> None:
        """Allow ``per_minute`` requests per client."""
        self.per_minute = per_minute
        self.hits: defaultdict[str, deque[float]] = defaultdict(deque)

    def __call__(self, request: Request) -> None:
        """Reject the request with 429 when over the limit."""
        now = time.monotonic()
        window = self.hits[request.client.host if request.client else "unknown"]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= self.per_minute:
            raise HTTPException(status_code=429, detail="rate limit exceeded")
        window.append(now)
