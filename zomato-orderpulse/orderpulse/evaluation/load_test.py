"""Latency under load against a running server."""

import asyncio
import json
import time
from typing import Any

import httpx
import numpy as np

from orderpulse.config import Settings


def _summary(samples: list[float], errors: int) -> dict[str, float]:
    return {
        "requests": len(samples),
        "errors": errors,
        "p50_ms": float(np.percentile(samples, 50)),
        "p95_ms": float(np.percentile(samples, 95)),
        "max_ms": float(max(samples)),
    }


async def _fire(
    client: httpx.AsyncClient, path: str, bodies: list[dict[str, Any]], concurrency: int
) -> dict[str, float]:
    gate = asyncio.Semaphore(concurrency)
    samples: list[float] = []
    errors = 0

    async def one(body: dict[str, Any]) -> None:
        nonlocal errors
        async with gate:
            start = time.perf_counter()
            response = await client.post(path, json=body)
            samples.append((time.perf_counter() - start) * 1000)
            errors += response.status_code != 200

    start = time.perf_counter()
    await asyncio.gather(*(one(b) for b in bodies))
    out = _summary(samples, errors)
    out["requests_per_s"] = len(bodies) / (time.perf_counter() - start)
    return out


async def _run(settings: Settings, url: str, requests: int) -> dict[str, Any]:
    lines = (settings.eval_dir / "agent_cases.jsonl").read_text("utf-8").splitlines()
    cases = [json.loads(line) for line in lines]
    resolve = [
        {k: c[k] for k in ("order_id", "customer_id", "message", "as_of")}
        for c in (cases[i % len(cases)] for i in range(requests))
    ]
    score = [
        {
            "order_id": c["order_id"],
            "restaurant_id": "RST-BLR-00001",
            "zone_id": "BLR-GRID01-01",
            "order_placed_at": "2022-04-01T20:41:00+05:30",
            "distance_km": 4.8,
            "weather": "Stormy",
            "traffic_density": "Jam",
            "kitchen_note": "bulk order ahead",
        }
        for c in resolve
    ]
    headers = {}
    if settings.api_key:
        headers["X-API-Key"] = settings.api_key.get_secret_value()
    async with httpx.AsyncClient(base_url=url, timeout=60, headers=headers) as client:
        return {
            "score_sequential": await _fire(client, "/v1/risk/score", score[:100], 1),
            "score_50_users": await _fire(client, "/v1/risk/score", score, 50),
            "resolve_sequential": await _fire(client, "/v1/agent/resolve", resolve[:100], 1),
            "resolve_50_users": await _fire(client, "/v1/agent/resolve", resolve, 50),
        }


def load_test(settings: Settings, url: str, requests: int = 300) -> dict[str, Any]:
    """Run the four scenarios and save ``reports/load_test.json``."""
    result = asyncio.run(_run(settings, url, requests))
    (settings.reports_dir / "load_test.json").write_text(json.dumps(result, indent=2), "utf-8")
    return result
