"""Interfaces the agent depends on."""

from collections.abc import AsyncIterator
from typing import Protocol

from pydantic import BaseModel

from orderpulse.core.types import (
    LLMResponse,
    Message,
    OrderFeatures,
    PolicyChunk,
    RiskPrediction,
    ToolSpec,
)


class Predictor(Protocol):
    """Predicts delay risk for an order."""

    async def predict(self, order: OrderFeatures) -> RiskPrediction:
        """Return the risk prediction for ``order``."""
        ...


class Retriever(Protocol):
    """Searches the policy corpus."""

    async def search(
        self, query: str, k: int = 5, filters: dict[str, str] | None = None
    ) -> list[PolicyChunk]:
        """Return the ``k`` most relevant clauses."""
        ...


class LLMClient(Protocol):
    """Chat completion provider."""

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResponse:
        """Return one completion, constrained to ``response_model`` if given."""
        ...

    def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Yield the completion in pieces."""
        ...


class ActionExecutor(Protocol):
    """Carries out one kind of resolution action."""

    def execute(
        self, order_id: str, credit_inr: int, message: str, trace_id: str
    ) -> dict[str, str | int | None]:
        """Perform the action and return its receipt."""
        ...
