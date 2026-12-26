"""FastAPI application."""

import time
from collections import Counter
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from orderpulse.api.deps import RateLimiter, get_runtime, require_api_key
from orderpulse.api.schemas import (
    HealthResponse,
    ResolveRequest,
    ResolveResponse,
    RiskScoreRequest,
    RiskScoreResponse,
)
from orderpulse.config import Settings, get_settings
from orderpulse.core.logging import get_logger
from orderpulse.core.types import OrderFeatures
from orderpulse.runtime import Runtime, build_runtime

Service = Annotated[Runtime, Depends(get_runtime)]
BUCKETS_MS = (10, 25, 40, 100, 250, 500, 1000, 3500)


class Metrics:
    """Latency histograms in Prometheus text format."""

    def __init__(self) -> None:
        """Start empty."""
        self.buckets: Counter[tuple[str, str]] = Counter()
        self.total: Counter[str] = Counter()
        self.sum_ms: Counter[str] = Counter()

    def observe(self, path: str, ms: float) -> None:
        """Record one request."""
        self.total[path] += 1
        self.sum_ms[path] += ms  # type: ignore[assignment]
        for bound in BUCKETS_MS:
            if ms <= bound:
                self.buckets[path, str(bound)] += 1

    def render(self) -> str:
        """Exposition text."""
        lines = ["# TYPE orderpulse_latency_ms histogram"]
        for path, count in self.total.items():
            for bound in BUCKETS_MS:
                value = self.buckets[path, str(bound)]
                lines.append(f'orderpulse_latency_ms_bucket{{path="{path}",le="{bound}"}} {value}')
            lines.append(f'orderpulse_latency_ms_bucket{{path="{path}",le="+Inf"}} {count}')
            lines.append(f'orderpulse_latency_ms_sum{{path="{path}"}} {self.sum_ms[path]:.1f}')
            lines.append(f'orderpulse_latency_ms_count{{path="{path}"}} {count}')
        return "\n".join(lines) + "\n"


def create_app(
    settings: Settings | None = None, factory: Callable[[Settings], Runtime] = build_runtime
) -> FastAPI:
    """Build the app; ``factory`` lets tests inject a small runtime."""
    config = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.runtime = factory(config)
        yield

    app = FastAPI(title="OrderPulse", version="1.0.0", lifespan=lifespan)
    app.state.settings = config
    metrics = Metrics()
    limiter = RateLimiter(config.rate_limit_per_minute)
    guarded = [Depends(require_api_key), Depends(limiter)]

    @app.middleware("http")
    async def record(request: Request, call_next):  # type: ignore[no-untyped-def]
        start = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        metrics.observe(getattr(route, "path", "unmatched"), (time.perf_counter() - start) * 1000)
        return response

    @app.exception_handler(Exception)
    async def unhandled(request: Request, error: Exception) -> JSONResponse:
        get_logger().error("unhandled", path=request.url.path, error=type(error).__name__)
        return JSONResponse(status_code=500, content={"detail": "internal error"})

    @app.post("/v1/risk/score", response_model=RiskScoreResponse, dependencies=guarded)
    async def score(body: RiskScoreRequest, runtime: Service) -> RiskScoreResponse:
        start = time.perf_counter()
        order = OrderFeatures(**body.model_dump())
        prediction = await runtime.predictor.predict(order)
        return RiskScoreResponse(
            **prediction.model_dump(), latency_ms=round((time.perf_counter() - start) * 1000)
        )

    async def run(body: ResolveRequest, runtime: Runtime) -> ResolveResponse:
        start = time.perf_counter()
        state = await runtime.agent.resolve(
            body.order_id, body.customer_id, body.message, body.channel, body.as_of
        )
        decision = state.get("decision")
        if decision is None:
            raise HTTPException(status_code=500, detail="agent produced no decision")
        return ResolveResponse(
            decision=decision["action"],
            credit_inr=decision["credit_inr"],
            policy_clauses=decision["policy_clauses"],
            customer_message=decision["customer_message"],
            escalated=decision["action"] == "ESCALATE",
            guardrail_flags=state["flags"],
            trace_id=state["trace_id"],
            latency_ms=round((time.perf_counter() - start) * 1000),
        )

    @app.post("/v1/agent/resolve", response_model=ResolveResponse, dependencies=guarded)
    async def resolve(body: ResolveRequest, runtime: Service) -> ResolveResponse:
        return await run(body, runtime)

    @app.post("/v1/agent/resolve/stream", dependencies=guarded)
    async def resolve_stream(body: ResolveRequest, runtime: Service) -> StreamingResponse:
        # The reply is streamed only after the guardrails have approved the whole text.
        result = await run(body, runtime)

        async def words() -> AsyncIterator[str]:
            for word in result.customer_message.split(" "):
                yield word + " "

        return StreamingResponse(
            words(), media_type="text/plain", headers={"X-Trace-Id": result.trace_id}
        )

    @app.get("/v1/health", response_model=HealthResponse)
    async def health(runtime: Service) -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_version=runtime.predictor.bundle.version,
            llm_provider=config.llm_provider,
            clauses=len(runtime.retriever.clauses),
        )

    @app.get("/metrics", response_class=PlainTextResponse)
    async def prometheus() -> str:
        return metrics.render()

    return app
