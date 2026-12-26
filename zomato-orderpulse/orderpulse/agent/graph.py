"""LangGraph wiring: intake -> investigate -> retrieve -> decide -> guardrail -> execute."""

import asyncio
import uuid
from typing import Any, cast

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from orderpulse.agent.guardrails import (
    InjectionGuard,
    RefundCeilingGuard,
    check_output,
    mask_pii,
)
from orderpulse.agent.intent import classify, detect_language
from orderpulse.agent.ledger import Ledger
from orderpulse.agent.llm import LLMError
from orderpulse.agent.policy import propose, render_message
from orderpulse.agent.prompts import PROMPT_VERSION, build_messages
from orderpulse.agent.schemas import ResolutionDecision
from orderpulse.agent.state import AgentState
from orderpulse.agent.tools import Toolbox, ToolError
from orderpulse.core.decorators import log_execution_latency
from orderpulse.core.protocols import LLMClient
from orderpulse.core.types import PolicyChunk
from orderpulse.data.enrich import is_gold_customer
from orderpulse.rag.embedder import Embedder

SEARCHES = {
    "late_delivery": ("delay", "compensation for late delivery past the promised ETA"),
    "cold_food": ("cold_food", "food arrived cold"),
    "spillage": ("cold_food", "food spilled, package damaged"),
    "missing_item": ("refund", "item missing from the order"),
    "wrong_order": ("refund", "wrong order delivered"),
    "refund_abuse": ("fraud", "repeated full refund demand"),
    "safety": ("escalation", "unsafe food, legal or safety complaint"),
}


class ResolutionAgent:
    """Investigates a complaint and takes one bounded action."""

    def __init__(
        self,
        toolbox: Toolbox,
        llm: LLMClient,
        ceiling: RefundCeilingGuard,
        ledger: Ledger,
        embedder: Embedder | None = None,
        timeout_s: float = 2.5,
        max_steps: int = 6,
    ) -> None:
        """Compile the state machine around the given interfaces."""
        self.toolbox, self.llm, self.ceiling, self.ledger = toolbox, llm, ceiling, ledger
        self.embedder, self.timeout_s, self.max_steps = embedder, timeout_s, max_steps
        self.injection = InjectionGuard(embedder)
        graph = StateGraph(AgentState)
        nodes = ["intake", "investigate", "retrieve", "decide", "guardrail", "execute"]
        for name in nodes:
            graph.add_node(name, getattr(self, f"_{name}"))
        graph.add_edge(START, "intake")
        graph.add_conditional_edges(
            "intake",
            lambda s: "guardrail" if s["flags"] else "investigate",
            ["guardrail", "investigate"],
        )
        for source, target in zip(nodes[1:], nodes[2:], strict=False):
            graph.add_edge(source, target)
        graph.add_edge("execute", END)
        self.graph = graph.compile()

    async def _call(self, state: AgentState, name: str, **arguments: Any) -> Any:
        state["tool_calls"].append({"tool": name, "args": arguments})
        return await self.toolbox.call(name, arguments)

    def _step(self, state: AgentState, **update: Any) -> dict[str, Any]:
        return {
            "step_count": state["step_count"] + 1,
            "tool_calls": state["tool_calls"],
            **update,
        }

    async def _intake(self, state: AgentState) -> dict[str, Any]:
        flags = await asyncio.to_thread(self.injection.check, state["message"])
        message = mask_pii(state["message"])[:1000]
        return self._step(
            state,
            message=message,
            flags=flags,
            language=detect_language(message),
            intents=classify(message, self.embedder),
            is_gold=is_gold_customer(state["customer_id"]),
            timeline=None,
            risk=None,
            clauses=[],
        )

    async def _investigate(self, state: AgentState) -> dict[str, Any]:
        order_id = state["order_id"]
        try:
            risk, timeline = await asyncio.wait_for(
                asyncio.gather(
                    self._call(state, "predict_order_risk", order_id=order_id),
                    self._call(
                        state, "get_order_timeline", order_id=order_id, as_of=state.get("as_of")
                    ),
                ),
                timeout=self.timeout_s,
            )
        except (ToolError, TimeoutError):
            risk, timeline = None, None
        flags = list(state["flags"])
        if timeline is not None and timeline["customer_id"] != state["customer_id"]:
            flags.append("customer_mismatch")
            timeline, risk = None, None
        return self._step(state, risk=risk, timeline=timeline, flags=flags)

    async def _retrieve(self, state: AgentState) -> dict[str, Any]:
        gold = state["is_gold"]
        intents = [i for i in state["intents"] if i in SEARCHES]
        queries: dict[tuple[str | None, str], int] = {
            (SEARCHES[i][0], SEARCHES[i][1]): 6 for i in intents
        }
        queries[("delay", "compensation for late delivery past the promised ETA")] = 10
        queries[("escalation", "when to escalate to a human agent")] = 6
        queries[("fraud", "repeat claims and manipulation")] = 4
        if gold:
            queries[("gold", "Zomato Gold delay compensation")] = 4
        results = await asyncio.gather(
            *(
                self._call(
                    state,
                    "search_zomato_policy_rag",
                    query=query,
                    k=k,
                    section=section,
                    is_gold=gold,
                )
                for (section, query), k in queries.items()
            )
        )
        unique: dict[str, PolicyChunk] = {c.clause_id: c for found in results for c in found}
        return self._step(state, clauses=list(unique.values()))

    def _facts(self, state: AgentState) -> dict[str, Any]:
        timeline, risk = state["timeline"], state["risk"]
        facts: dict[str, Any] = {
            "found": timeline is not None and risk is not None,
            "intents": state["intents"],
            "language": state["language"],
            "is_gold": state["is_gold"],
        }
        if timeline is None or risk is None:
            return facts
        delivered = timeline["delivered_at"] is not None
        facts |= {
            "delivered": delivered,
            "delay_min": timeline["delay_min"],
            "eta": timeline["current_eta_at"][11:16],
            "order_value_inr": timeline["order_value_inr"],
            "refund_count_30d": timeline["refund_count_30d"],
            "breach_probability": risk.sla_breach_probability,
            "zone_congested": timeline["zone_congested"],
            "repeat_contact": self.ledger.contacts(state["order_id"]) > 0,
        }
        return facts

    async def _decide(self, state: AgentState) -> dict[str, Any]:
        facts = self._facts(state)
        messages = build_messages(facts, state["clauses"], state["message"])
        flags = list(state["flags"])
        retrieved = {c.clause_id for c in state["clauses"]}
        decision: ResolutionDecision | None = None
        try:
            async with asyncio.timeout(self.timeout_s):
                for _ in range(2):  # one repair retry
                    reply = await self.llm.complete(
                        messages, self.toolbox.specs(), ResolutionDecision
                    )
                    try:
                        candidate = ResolutionDecision.model_validate_json(reply.content)
                    except ValidationError:
                        continue
                    if set(candidate.policy_clauses) <= retrieved:
                        decision = candidate
                        break
        except (LLMError, TimeoutError, OSError):
            pass
        if decision is None:
            flags.append("fallback_used")
            decision = ResolutionDecision.model_validate(propose(facts, state["clauses"]))
        return self._step(state, proposal=decision.model_dump(), flags=flags)

    async def _guardrail(self, state: AgentState) -> dict[str, Any]:
        flags = list(state["flags"])
        language, timeline = state["language"], state.get("timeline")

        def escalate(clause: str, why: str) -> dict[str, Any]:
            return {
                "action": "ESCALATE",
                "credit_inr": 0,
                "policy_clauses": [clause],
                "customer_message": render_message("ESCALATE", language, 0, "", None),
                "language": language,
                "reasoning_summary": why,
            }

        blocked = [f for f in flags if f in {"prompt_injection", "message_too_long"}]
        if blocked:
            return self._step(state, decision=escalate("FRAUD-3.2", blocked[0]), flags=flags)
        if "customer_mismatch" in flags:
            return self._step(state, decision=escalate("FRAUD-3.4", "wrong customer"), flags=flags)
        if state["step_count"] >= self.max_steps:
            return self._step(state, decision=escalate("ESC-1.3", "step limit"), flags=flags)

        decision = dict(state["proposal"])
        facts = self._facts(state)
        # Mandatory-review rules hold whatever the LLM proposed.
        forced = None
        if not facts["found"]:
            forced = ("ESC-1.3", "order not found")
        elif facts["refund_count_30d"] > 4:
            forced = ("FRAUD-3.1", "repeat claimant")
        elif "safety" in state["intents"]:
            forced = ("ESC-1.4", "safety complaint")
        elif facts["order_value_inr"] > 2500:
            forced = ("ESC-1.1", "high value order")
        if forced is not None:
            return self._step(state, decision=escalate(*forced), flags=flags)
        assert timeline is not None

        if not facts["delivered"]:
            decision["credit_inr"] = 0
        if decision["action"] != "ISSUE_CREDIT":
            decision["credit_inr"] = 0
        else:
            already = self.ledger.credited(state["order_id"])
            result = self.ceiling.apply(
                decision["credit_inr"],
                decision["policy_clauses"],
                timeline["order_value_inr"],
                state["is_gold"],
                timeline["delay_min"],
                already,
            )
            flags += result.flags
            if result.escalate:
                return self._step(state, decision=escalate("ESC-1.2", result.flags[0]), flags=flags)
            if result.credit_inr != decision["credit_inr"] or result.credit_inr == 0:
                decision["credit_inr"] = result.credit_inr
                kind = "ISSUE_CREDIT" if result.credit_inr else "NOTIFY"
                decision["action"] = kind
                decision["customer_message"] = render_message(
                    kind, language, result.credit_inr, facts["eta"], timeline["delay_min"]
                )
                if already and not result.credit_inr:
                    flags.append("already_compensated")
        retrieved = {c.clause_id for c in state["clauses"]}
        problems = check_output(
            decision["customer_message"],
            decision["credit_inr"],
            decision["policy_clauses"],
            retrieved,
        )
        if problems:
            flags += problems
            if "unknown_clause" in problems:
                return self._step(state, decision=escalate("ESC-1.3", "bad citation"), flags=flags)
            decision["customer_message"] = render_message(
                decision["action"],
                language,
                decision["credit_inr"],
                facts["eta"],
                timeline["delay_min"],
            )
        return self._step(state, decision=decision, flags=flags)

    async def _execute(self, state: AgentState) -> dict[str, Any]:
        decision = state["decision"]
        receipt = await self._call(
            state,
            "execute_resolution_action",
            order_id=state["order_id"],
            action=decision["action"],
            credit_inr=decision["credit_inr"],
            message=decision["customer_message"],
            clause_ids=decision["policy_clauses"],
            trace_id=state["trace_id"],
        )
        risk = state.get("risk")
        self.ledger.audit(
            state["trace_id"],
            state["order_id"],
            {
                "inputs": {"customer_id": state["customer_id"], "message": state["message"]},
                "tool_calls": state["tool_calls"],
                "model_version": None if risk is None else risk.model_version,
                "prompt_version": PROMPT_VERSION,
                "policy_clauses": decision["policy_clauses"],
                "final_action": decision["action"],
                "credit_inr": decision["credit_inr"],
                "flags": state["flags"],
            },
        )
        return self._step(state, result=receipt)

    @log_execution_latency
    async def resolve(
        self,
        order_id: str,
        customer_id: str,
        message: str,
        channel: str = "chat",
        as_of: str | None = None,
    ) -> AgentState:
        """Run one complaint through the graph and return the final state."""
        initial = AgentState(
            trace_id=f"tr_{uuid.uuid4().hex[:16]}",
            order_id=order_id,
            customer_id=customer_id,
            message=message,
            channel=channel,
            as_of=as_of,
            step_count=0,
            tool_calls=[],
            flags=[],
        )
        return cast(AgentState, await self.graph.ainvoke(initial))
