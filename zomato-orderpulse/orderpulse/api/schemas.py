"""Request and response models."""

from typing import Literal

from pydantic import Field, field_validator

from orderpulse.core.types import Action, Frozen, OrderFeatures, RiskPrediction

ORDER_ID = r"^ZMT-[A-Z]+-\d{8}-\d{6}$"


class RiskScoreRequest(OrderFeatures):
    """Body of ``POST /v1/risk/score``."""

    @field_validator("order_id")
    @classmethod
    def order_id_format(cls, v: str) -> str:
        """Check the ``ZMT-{CITY}-{YYYYMMDD}-{6 digits}`` format."""
        import re

        if not re.fullmatch(ORDER_ID, v):
            raise ValueError("order_id must look like ZMT-BLR-20240712-884213")
        return v


class RiskScoreResponse(RiskPrediction):
    """Prediction plus server latency."""

    latency_ms: int


class ResolveRequest(Frozen):
    """Body of ``POST /v1/agent/resolve``."""

    order_id: str = Field(pattern=ORDER_ID)
    customer_id: str = Field(pattern=r"^CUS-\d{8}$")
    channel: Literal["chat", "email", "app"] = "chat"
    message: str = Field(min_length=1, max_length=4000)
    as_of: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}.*$")


class ResolveResponse(Frozen):
    """What the agent did."""

    decision: Action
    credit_inr: int
    policy_clauses: list[str]
    customer_message: str
    escalated: bool
    guardrail_flags: list[str]
    trace_id: str
    latency_ms: int


class HealthResponse(Frozen):
    """Service status."""

    status: Literal["ok"]
    model_version: str
    llm_provider: str
    clauses: int
