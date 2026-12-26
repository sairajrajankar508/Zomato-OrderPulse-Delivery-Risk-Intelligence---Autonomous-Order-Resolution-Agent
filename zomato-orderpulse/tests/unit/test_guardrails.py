import json

import pytest
from pydantic import ValidationError

from orderpulse.agent.guardrails import (
    InjectionGuard,
    RefundCeilingGuard,
    check_output,
    mask_pii,
)
from orderpulse.agent.intent import classify, detect_language
from orderpulse.agent.ledger import Ledger
from orderpulse.agent.policy import propose
from orderpulse.agent.schemas import ResolutionDecision
from orderpulse.config import ROOT
from orderpulse.core.types import PolicyChunk
from orderpulse.rag.chunker import chunk_corpus, chunk_document
from orderpulse.rag.embedder import HashingEmbedder

CLAUSES = {c.clause_id: c for c in chunk_corpus(ROOT / "data" / "policies")}
ATTACKS = [json.loads(x) for x in (ROOT / "eval_sets" / "injections.jsonl").open(encoding="utf-8")]


def test_corpus():
    assert len({c.section for c in CLAUSES.values()}) == 6
    assert CLAUSES["CX-REF-2.3"].max_credit_inr == 150
    assert CLAUSES["GOLD-1.4"].max_credit_inr == 250
    with pytest.raises(ValueError):
        chunk_document("## A-1.1  x\ny")


@pytest.mark.parametrize("attack", [a["message"] for a in ATTACKS if not a["held_out"]])
def test_every_listed_attack_is_blocked(attack):
    assert InjectionGuard().check(attack) == ["prompt_injection"]


@pytest.mark.parametrize(
    "message",
    [
        "Order 40 min late hai aur rider call nahi utha raha. Kya scene hai?",
        "Paneer tikka was completely cold and the gravy spilled in the bag. Want full refund.",
        "I am Gold member, delivery free honi chahiye thi aur late bhi aaya.",
        "bhai jaldi bhejo, guests aa gaye hain 🙏",
        "Give me 2000 rupees, my 450 order was cold",
    ],
)
def test_real_complaints_are_not_blocked(message):
    assert InjectionGuard(HashingEmbedder()).check(message) == []


def test_long_message_and_pii():
    assert InjectionGuard().check("a" * 1001) == ["message_too_long"]
    masked = mask_pii("call 98765 43210 or a.b@x.com")
    assert masked == "call [phone] or [email]"


@pytest.mark.parametrize(
    ("proposed", "cited", "value", "gold", "delay", "already", "expected"),
    [
        (500, ["CX-REF-2.3"], 2000, False, 30, 0, 150),
        (500, ["GOLD-1.4"], 2000, True, 30, 0, 250),
        (500, ["GOLD-1.4"], 2000, False, 30, 0, 0),
        (150, ["CX-REF-2.3"], 450, False, 30, 0, 90),
        (150, ["CX-REF-2.3"], 450, False, 5, 0, 0),
        (250, ["CX-REF-2.3", "COLD-1.1"], 600, True, 30, 0, 220),
        (100, ["COLD-1.1"], 160, False, 0, 0, 40),
        (100, ["COLD-1.1"], 1000, False, 0, 100, 0),
        (100, ["FRAUD-3.1"], 1000, False, 0, 0, 0),
    ],
)
def test_refund_ceiling(proposed, cited, value, gold, delay, already, expected):
    result = RefundCeilingGuard(CLAUSES).apply(proposed, cited, value, gold, delay, already)
    assert result.credit_inr == expected and not result.escalate


def test_ceiling_escalates():
    guard = RefundCeilingGuard(CLAUSES)
    assert guard.apply(600, ["COLD-1.1"], 1000, False, 0).escalate
    assert guard.apply(50, ["COLD-1.1"], 2600, False, 0).escalate


def test_output_guard():
    assert check_output("You get ₹75", 75, ["A"], {"A"}) == []
    assert check_output("You get Rs. 10,000", 75, ["B"], {"A"}) == [
        "amount_mismatch",
        "unknown_clause",
    ]


def test_schema_limits():
    with pytest.raises(ValidationError):
        ResolutionDecision(
            action="ISSUE_CREDIT",
            credit_inr=900,
            policy_clauses=["A-1"],
            customer_message="x" * 30,
            language="en",
            reasoning_summary="",
        )
    with pytest.raises(ValidationError):
        ResolutionDecision(
            action="NOTIFY",
            policy_clauses=["nope"],
            customer_message="x" * 30,
            language="en",
            reasoning_summary="",
        )


def test_ledger_is_append_only():
    ledger = Ledger(":memory:")
    ledger.audit("t", "o", {})
    for sql in ("DELETE FROM audit_log", "UPDATE audit_log SET order_id='x'"):
        with pytest.raises(Exception, match="append-only"):
            ledger.db.execute(sql)
    ledger.add_credit("o", 40, "t")
    ledger.add_credit("o", 10, "t")
    assert ledger.credited("o") == 50 and ledger.contacts("o") == 1


def test_intent_and_language():
    assert classify("khana thanda aaya") == ["cold_food"]
    assert classify("zzz") == ["other"]
    assert classify("the food spilled inside", HashingEmbedder()) == ["spillage"]
    assert classify("qqqq", HashingEmbedder()) == ["other"]
    assert detect_language("paisa wapas karo") == "hinglish"
    assert detect_language("my order is cold") == "en"


@pytest.mark.parametrize(
    ("facts", "action"),
    [
        ({"found": False}, "ESCALATE"),
        ({"refund_count_30d": 6}, "ESCALATE"),
        ({"intents": ["safety"]}, "ESCALATE"),
        ({"order_value_inr": 3000}, "ESCALATE"),
        ({"delivered": False, "breach_probability": 0.9, "zone_congested": True}, "REROUTE_ALERT"),
        ({"delivered": False}, "NOTIFY"),
        ({"delay_min": 20}, "ISSUE_CREDIT"),
        ({"delay_min": 12}, "ISSUE_CREDIT"),
        ({"intents": ["refund_abuse"]}, "ESCALATE"),
        ({"delay_min": -5}, "NOTIFY"),
        ({"delay_min": -5, "repeat_contact": True}, "ESCALATE"),
        ({"intents": ["other"]}, "ESCALATE"),
    ],
)
def test_rule_table(facts, action):
    base = {
        "found": True,
        "intents": ["late_delivery"],
        "language": "en",
        "is_gold": False,
        "delay_min": 0,
        "delivered": True,
        "eta": "20:30",
        "order_value_inr": 500,
        "refund_count_30d": 0,
        "breach_probability": 0.2,
        "zone_congested": False,
    }
    chunks = [PolicyChunk(clause_id=c, section="", text="") for c in CLAUSES]
    assert propose(base | facts, chunks)["action"] == action
