"""Structured LLM output."""

import re
from typing import Literal

from pydantic import Field, field_validator

from orderpulse.core.types import Action, Frozen


class ResolutionDecision(Frozen):
    """The action the agent wants to take."""

    action: Action
    credit_inr: int = Field(default=0, ge=0, le=500)
    policy_clauses: list[str] = Field(min_length=1)
    customer_message: str = Field(min_length=20, max_length=600)
    language: Literal["en", "hinglish"]
    reasoning_summary: str = Field(max_length=300)

    @field_validator("policy_clauses")
    @classmethod
    def clause_format(cls, v: list[str]) -> list[str]:
        """Reject strings that are not clause IDs."""
        if not all(re.fullmatch(r"[A-Z]+-[A-Z]*-?\d+(\.\d+)?", c) for c in v):
            raise ValueError("invalid clause id")
        return v
