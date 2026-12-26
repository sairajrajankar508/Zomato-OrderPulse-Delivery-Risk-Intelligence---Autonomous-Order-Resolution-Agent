"""Credit ledger, append-only audit log and the action strategies."""

import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from orderpulse.core.protocols import ActionExecutor
from orderpulse.core.types import Action

SCHEMA = """
CREATE TABLE IF NOT EXISTS credit_ledger(
    ledger_id TEXT PRIMARY KEY, order_id TEXT, credit_inr INTEGER CHECK(credit_inr > 0),
    trace_id TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS audit_log(
    id INTEGER PRIMARY KEY AUTOINCREMENT, trace_id TEXT, order_id TEXT, payload TEXT,
    created_at TEXT);
CREATE TABLE IF NOT EXISTS outbox(
    id TEXT PRIMARY KEY, kind TEXT, order_id TEXT, message TEXT, created_at TEXT);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit_log
    BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit_log
    BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
"""


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Ledger:
    """SQLite store; ``":memory:"`` is useful in tests."""

    def __init__(self, path: Path | str) -> None:
        """Open the database and create the tables."""
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        if path != ":memory:":
            # One disk sync per checkpoint instead of per insert: far faster, and a power cut
            # can lose the newest rows but cannot corrupt the file.
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)

    def credited(self, order_id: str) -> int:
        """Total credit already issued for an order."""
        with self.lock:
            row = self.db.execute(
                "SELECT COALESCE(SUM(credit_inr), 0) FROM credit_ledger WHERE order_id=?",
                (order_id,),
            ).fetchone()
        return int(row[0])

    def add_credit(self, order_id: str, amount: int, trace_id: str) -> str:
        """Append a credit entry."""
        ledger_id = f"led_{uuid.uuid4().hex[:12]}"
        with self.lock:
            self.db.execute(
                "INSERT INTO credit_ledger VALUES(?,?,?,?,?)",
                (ledger_id, order_id, amount, trace_id, _now()),
            )
        return ledger_id

    def send(self, kind: str, order_id: str, message: str) -> str:
        """Queue a notification, ops alert or escalation ticket."""
        item = f"{kind}_{uuid.uuid4().hex[:12]}"
        with self.lock:
            self.db.execute(
                "INSERT INTO outbox VALUES(?,?,?,?,?)", (item, kind, order_id, message, _now())
            )
        return item

    def audit(self, trace_id: str, order_id: str, payload: dict[str, Any]) -> None:
        """Append one audit record."""
        with self.lock:
            self.db.execute(
                "INSERT INTO audit_log(trace_id, order_id, payload, created_at) VALUES(?,?,?,?)",
                (trace_id, order_id, json.dumps(payload, default=str, ensure_ascii=False), _now()),
            )

    def contacts(self, order_id: str) -> int:
        """How many times this order has been handled before."""
        with self.lock:
            row = self.db.execute(
                "SELECT COUNT(*) FROM audit_log WHERE order_id=?", (order_id,)
            ).fetchone()
        return int(row[0])


Receipt = dict[str, str | int | None]


def _receipt(credit: int = 0, ledger_id: str | None = None, ticket: str | None = None) -> Receipt:
    return {
        "status": "done",
        "final_credit_inr": credit,
        "ledger_id": ledger_id,
        "escalation_ticket_id": ticket,
    }


class NotifyCustomer:
    """Send a proactive or informational message."""

    def __init__(self, ledger: Ledger) -> None:
        """Write to ``ledger``."""
        self.ledger = ledger

    def execute(self, order_id: str, credit_inr: int, message: str, trace_id: str) -> Receipt:
        """Queue the notification."""
        self.ledger.send("notify", order_id, message)
        return _receipt()


class IssueCredit:
    """Write a wallet credit to the ledger."""

    def __init__(self, ledger: Ledger) -> None:
        """Write to ``ledger``."""
        self.ledger = ledger

    def execute(self, order_id: str, credit_inr: int, message: str, trace_id: str) -> Receipt:
        """Record the credit and queue the message."""
        entry = self.ledger.add_credit(order_id, credit_inr, trace_id)
        self.ledger.send("notify", order_id, message)
        return _receipt(credit=credit_inr, ledger_id=entry)


class RerouteAlert:
    """Ask operations to re-balance riders."""

    def __init__(self, ledger: Ledger) -> None:
        """Write to ``ledger``."""
        self.ledger = ledger

    def execute(self, order_id: str, credit_inr: int, message: str, trace_id: str) -> Receipt:
        """Raise the alert and tell the customer."""
        self.ledger.send("reroute", order_id, message)
        return _receipt()


class EscalateToHuman:
    """Open a ticket for a support agent."""

    def __init__(self, ledger: Ledger) -> None:
        """Write to ``ledger``."""
        self.ledger = ledger

    def execute(self, order_id: str, credit_inr: int, message: str, trace_id: str) -> Receipt:
        """Create the escalation ticket."""
        return _receipt(ticket=self.ledger.send("escalation", order_id, message))


def build_executors(ledger: Ledger) -> dict[Action, ActionExecutor]:
    """One strategy per action."""
    return {
        "NOTIFY": NotifyCustomer(ledger),
        "ISSUE_CREDIT": IssueCredit(ledger),
        "REROUTE_ALERT": RerouteAlert(ledger),
        "ESCALATE": EscalateToHuman(ledger),
    }
