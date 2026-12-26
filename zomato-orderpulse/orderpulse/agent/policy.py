"""Deterministic rule table: used by the offline planner and as the fallback path."""

from typing import Any

from orderpulse.core.types import PolicyChunk

TIER_CAP = {False: 150, True: 250}
MAX_AUTO_CREDIT = 500
HIGH_VALUE_INR = 2500
FRAUD_CLAIMS = 4

# complaint -> (clause id, share of order value, rupee cap)
ITEM_RULES = {
    "cold_food": ("COLD-1.1", 0.25, 100),
    "spillage": ("SPL-1.1", 0.40, 150),
    "missing_item": ("MIS-1.1", 0.30, 150),
    "wrong_order": ("WRG-1.1", 0.50, 150),
}

MESSAGES = {
    "en": {
        "ISSUE_CREDIT": "Sorry about this{detail}. We have added ₹{credit} credit to your Zomato wallet.",
        "NOTIFY_FLIGHT": "Sorry for the wait. Your order is on the way and should reach you by {eta}.",
        "NOTIFY": "Thanks for writing in. Your order was delivered at {eta}{detail}. No credit applies here, and we are sorry for the trouble.",
        "REROUTE_ALERT": "Sorry for the wait. Your area is busy, so we have alerted our delivery team. Expected arrival is {eta}.",
        "ESCALATE": "Thanks for reaching out. I have passed your case to our support team, who will get back to you shortly.",
    },
    "hinglish": {
        "ISSUE_CREDIT": "Sorry ji{detail}. Humne aapke Zomato wallet mein ₹{credit} credit add kar diya hai.",
        "NOTIFY_FLIGHT": "Wait ke liye sorry. Aapka order raaste mein hai aur {eta} tak pahunch jayega.",
        "NOTIFY": "Message karne ke liye thanks. Aapka order {eta} baje deliver hua tha{detail}. Is case mein credit lagu nahi hota, pareshani ke liye sorry.",
        "REROUTE_ALERT": "Wait ke liye sorry. Aapke area mein rush hai, humne delivery team ko alert kar diya hai. Expected time {eta} hai.",
        "ESCALATE": "Aapne bataya, thanks. Maine aapka case support team ko bhej diya hai, woh jaldi aapse baat karenge.",
    },
}


def render_message(kind: str, language: str, credit: int, eta: str, delay: float | None) -> str:
    """Fill the template for ``kind``; the only amount mentioned is ``credit``."""
    late = delay is not None and delay > 0
    if kind == "ISSUE_CREDIT":
        detail = (
            (
                f" - aapka order {delay:.0f} min late tha"
                if language == "hinglish"
                else f" - your order was {delay:.0f} minutes late"
            )
            if late
            else ""
        )
    else:
        detail = (
            (
                f" ({delay:.0f} min late)"
                if language == "hinglish"
                else f", {delay:.0f} minutes late"
            )
            if late
            else ""
        )
    return MESSAGES[language][kind].format(credit=credit, eta=eta, detail=detail)


def propose(facts: dict[str, Any], clauses: list[PolicyChunk]) -> dict[str, Any]:
    """Apply the rule table to tool-derived facts.

    Args:
        facts: Keys ``intents``, ``language``, ``is_gold``, ``delay_min``, ``delivered``,
            ``eta``, ``order_value_inr``, ``refund_count_30d``, ``breach_probability``,
            ``zone_congested``, ``repeat_contact`` and ``found``.
        clauses: Retrieved clauses; only these may be cited.

    Returns:
        A dictionary matching ``ResolutionDecision``.
    """
    available = {c.clause_id for c in clauses}
    language = facts["language"]
    intents = facts["intents"]
    delay = facts.get("delay_min")

    def decide(action: str, credit: int, cited: list[str], why: str) -> dict[str, Any]:
        kind = "NOTIFY_FLIGHT" if action == "NOTIFY" and not facts.get("delivered") else action
        return {
            "action": action,
            "credit_inr": credit,
            "policy_clauses": [c for c in cited if c in available] or sorted(available)[:1],
            "customer_message": render_message(
                kind, language, credit, facts.get("eta") or "shortly", delay
            ),
            "language": language,
            "reasoning_summary": why[:300],
        }

    if not facts.get("found"):
        return decide("ESCALATE", 0, ["ESC-1.3"], "order not found")
    if facts["refund_count_30d"] > FRAUD_CLAIMS:
        return decide("ESCALATE", 0, ["FRAUD-3.1"], "more than 4 claims in 30 days")
    if "safety" in intents:
        return decide("ESCALATE", 0, ["ESC-1.4", "COLD-1.4"], "safety or legal complaint")
    value = facts["order_value_inr"]
    if value > HIGH_VALUE_INR:
        return decide("ESCALATE", 0, ["ESC-1.1"], "order value above 2500")
    if not facts["delivered"]:
        risky = facts["breach_probability"] >= 0.6
        if risky and facts["zone_congested"]:
            return decide("REROUTE_ALERT", 0, ["DEL-2.3", "DEL-2.1"], "high risk, congested zone")
        return decide("NOTIFY", 0, ["DEL-2.1", "DEL-2.2"], "order still on the way")

    gold = facts["is_gold"]
    cited: list[str] = []
    credit = 0.0
    if delay is not None and delay > 15:
        credit += min(0.2 * value, TIER_CAP[gold])
        cited += ["CX-REF-2.3", "GOLD-1.4"] if gold else ["CX-REF-2.3"]
    elif delay is not None and delay > 10:
        credit += min(50.0, 0.5 * value)
        cited.append("DEL-1.2")
    for intent in intents:
        if intent in ITEM_RULES:
            clause_id, share, cap = ITEM_RULES[intent]
            credit += min(share * value, cap)
            cited.append(clause_id)
    credit = min(credit, TIER_CAP[gold], 0.5 * value)
    if credit >= 1:
        return decide("ISSUE_CREDIT", int(credit), cited, "eligible under cited clauses")
    if "refund_abuse" in intents:
        return decide("ESCALATE", 0, ["FRAUD-3.3"], "full refund demand without a verifiable issue")
    if "late_delivery" in intents:
        if facts.get("repeat_contact"):
            return decide("ESCALATE", 0, ["ESC-1.5"], "customer disputes the delivery time again")
        early = delay is not None and delay <= 0
        return decide("NOTIFY", 0, ["DEL-1.4" if early else "DEL-1.3"], "delay not compensable")
    return decide("ESCALATE", 0, ["ESC-1.3"], "complaint type unclear")
