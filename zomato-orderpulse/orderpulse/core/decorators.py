"""Reusable typed decorators."""

import asyncio
import functools
import random
import time
from collections.abc import Awaitable, Callable
from typing import ParamSpec, TypeVar

import httpx

from orderpulse.core.logging import get_logger

P = ParamSpec("P")
R = TypeVar("R")


def async_retry_with_backoff(
    max_attempts: int = 3,
    base_delay: float = 0.5,
    jitter: bool = True,
    retry_on: tuple[type[Exception], ...] = (httpx.HTTPError, TimeoutError),
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    """Retry a coroutine with exponential backoff.

    Args:
        max_attempts: Total number of attempts.
        base_delay: Delay before the first retry, in seconds.
        jitter: Add up to 100% random extra delay.
        retry_on: Exception types that trigger a retry.

    Returns:
        A decorator preserving the wrapped signature.
    """

    def decorator(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            for attempt in range(1, max_attempts + 1):
                try:
                    return await fn(*args, **kwargs)
                except retry_on:
                    if attempt == max_attempts:
                        raise
                    delay = base_delay * 2 ** (attempt - 1)
                    await asyncio.sleep(delay + (random.random() * delay if jitter else 0))
            raise RuntimeError("unreachable")

        return wrapper

    return decorator


def log_execution_latency(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
    """Log the wall-clock latency of a coroutine."""

    @functools.wraps(fn)
    async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        start = time.perf_counter()
        try:
            return await fn(*args, **kwargs)
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            get_logger().info("latency", function=fn.__qualname__, latency_ms=round(elapsed, 2))

    return wrapper


def ttl_cache(
    ttl_seconds: float = 300.0, maxsize: int = 1024
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    """Cache coroutine results for ``ttl_seconds``, keyed on the ``repr`` of the arguments.

    Args:
        ttl_seconds: Lifetime of an entry.
        maxsize: Oldest entries are evicted beyond this size.

    Returns:
        A decorator preserving the wrapped signature.
    """

    def decorator(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        store: dict[str, tuple[float, R]] = {}

        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            key = repr((args, sorted(kwargs.items())))
            now = time.monotonic()
            hit = store.get(key)
            if hit is not None and now - hit[0] < ttl_seconds:
                return hit[1]
            value = await fn(*args, **kwargs)
            store[key] = (now, value)
            while len(store) > maxsize:
                del store[next(iter(store))]
            return value

        return wrapper

    return decorator
