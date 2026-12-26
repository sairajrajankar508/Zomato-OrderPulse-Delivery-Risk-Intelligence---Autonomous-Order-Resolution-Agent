"""Domain models shared by the model, retrieval and agent layers."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Action = Literal["NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE"]
Weather = Literal["Sunny", "Cloudy", "Windy", "Fog", "Stormy", "Sandstorms", "unknown"]
Traffic = Literal["Low", "Medium", "High", "Jam", "unknown"]


class Frozen(BaseModel):
    """Immutable model that rejects unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


class OrderFeatures(Frozen):
    """Inputs known when an order is placed; unset fields are filled from history."""

    order_id: str
    restaurant_id: str
    zone_id: str
    order_placed_at: datetime
    distance_km: float = Field(ge=0, le=100)
    weather: Weather = "unknown"
    traffic_density: Traffic = "unknown"
    is_festival: bool = False
    kitchen_note: str = Field(default="", max_length=300)


class RiskPrediction(Frozen):
    """Model output for one order."""

    order_id: str
    predicted_delay_min: float
    sla_breach_probability: float = Field(ge=0, le=1)
    risk_band: Literal["LOW", "MEDIUM", "HIGH"]
    top_drivers: list[str]
    model_version: str
    delay_interval_min: tuple[float, float] | None = None


class PolicyChunk(Frozen):
    """One retrieved policy clause."""

    clause_id: str
    section: str
    text: str
    max_credit_inr: float | None = None
    score: float = 0.0


class Message(Frozen):
    """One chat message sent to an LLM."""

    role: Literal["system", "user", "assistant"]
    content: str


class ToolSpec(Frozen):
    """Tool description offered to an LLM."""

    name: str
    description: str
    parameters: dict[str, Any]


class LLMResponse(Frozen):
    """Text returned by an LLM."""

    content: str
    model: str
