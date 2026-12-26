"""Splits SOP markdown into one chunk per clause."""

import re
from pathlib import Path

from orderpulse.core.types import Frozen

HEADER = re.compile(r"^## (?P<id>[A-Z]+-[A-Z]*-?\d+(?:\.\d+)?)\s+(?P<title>.+)$", re.MULTILINE)
META = re.compile(r"^(max_credit_inr|max_credit_pct|min_delay_min):\s*([\d.]+)\s*$", re.MULTILINE)
SECTION = re.compile(r"<!--\s*section:\s*(\w+)\s*-->")


class Clause(Frozen):
    """One policy clause with its machine-readable limits."""

    clause_id: str
    section: str
    title: str
    text: str
    max_credit_inr: float | None = None
    max_credit_pct: float | None = None
    min_delay_min: float | None = None


def chunk_document(markdown: str) -> list[Clause]:
    """Parse one SOP file.

    Raises:
        ValueError: If the file has no section marker.
    """
    section = SECTION.search(markdown)
    if section is None:
        raise ValueError("policy file is missing its '<!-- section: x -->' marker")
    headers = list(HEADER.finditer(markdown))
    clauses = []
    for i, head in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(markdown)
        body = markdown[head.end() : end]
        meta = {k: float(v) for k, v in META.findall(body)}
        clauses.append(
            Clause(
                clause_id=head["id"],
                section=section[1],
                title=head["title"].strip(),
                text=META.sub("", body).strip(),
                **meta,
            )
        )
    return clauses


def chunk_corpus(folder: Path) -> list[Clause]:
    """Parse every ``*.md`` file, rejecting duplicate clause IDs."""
    clauses = [c for f in sorted(folder.glob("*.md")) for c in chunk_document(f.read_text("utf-8"))]
    ids = [c.clause_id for c in clauses]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate clause_id in the policy corpus")
    return clauses
