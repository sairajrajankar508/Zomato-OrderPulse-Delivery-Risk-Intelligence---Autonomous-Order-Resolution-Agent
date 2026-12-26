"""State carried through the agent graph."""

from typing import Any, TypedDict

from orderpulse.core.types import PolicyChunk, RiskPrediction


class OrderTimeline(TypedDict):
    """Timestamps and value of one order as seen at ``as_of``."""

    order_id: str
    customer_id: str
    placed_at: str
    accepted_at: str | None
    food_ready_at: str | None
    picked_up_at: str | None
    delivered_at: str | None
    last_ping: dict[str, float | str] | None
    current_eta_at: str
    promised_eta_min: int
    delay_min: float | None
    order_value_inr: float
    refund_count_30d: int
    zone_congested: bool


class AgentState(TypedDict, total=False):
    """Everything the nodes read and write."""

    trace_id: str
    order_id: str
    customer_id: str
    channel: str
    message: str
    as_of: str | None
    language: str
    intents: list[str]
    is_gold: bool
    flags: list[str]
    timeline: OrderTimeline | None
    risk: RiskPrediction | None
    clauses: list[PolicyChunk]
    proposal: dict[str, Any]
    decision: dict[str, Any]
    result: dict[str, Any]
    tool_calls: list[dict[str, Any]]
    step_count: int
